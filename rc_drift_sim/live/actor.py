"""The real-time half of live RL: drives the car every control step and cuts the driving into episodes.

One step per car reading (50 Hz): observation (``deploy.runtime``: the same history and scaling as on
the car), the current policy's mean, exploration noise, the safety filter, the command back to the car.
The learner (``live.learner``, another process) never blocks this loop: finished episodes go to it
through a queue and new weights come back the same way, switched in only between episodes.

Episodes (hold task, as trained): the trigger is held and the car stands still -> a run of
``episode_s`` towards a commanded drift -> neutral until the car stands still again -> the next one.
An episode ends early on a spin-out (penalized, as in training), when the car leaves the geofence,
when the OTOS warns, or when the driver releases the trigger or takes over (cut, not penalized).
"""
from __future__ import annotations

import collections
import csv
import gc
import json
import math
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..deploy import rc_protocol as P
from ..deploy.car_loop import CarInterface
from ..deploy.runtime import PolicyRuntime
from ..rl.config import EnvConfig
from ..rl.env import MOVING
from .config import LiveConfig
from .reward import measured_reward

LOG2PI = math.log(2.0 * math.pi)


class LiveStatus:
    """What the dashboard shows; written by the actor (and the learner's messages), read by the server."""

    def __init__(self, history: int = 500):
        self.lock = threading.Lock()
        self.steps: collections.deque = collections.deque(maxlen=history)
        self.episodes: list[dict] = []
        self.updates: list[dict] = []
        self.state: dict[str, Any] = dict(phase="starting", version=0, learn=True, paused=False, evaluate=False)
        self.controls: queue.Queue = queue.Queue()

    def set(self, **kw) -> None:
        with self.lock:
            self.state.update(kw)

    def snapshot(self, since_step: float = -1.0) -> dict:
        with self.lock:
            return dict(state=dict(self.state), steps=[s for s in self.steps if s["t"] > since_step],
                        episodes=self.episodes[-200:], updates=self.updates[-200:])


class LiveActor:
    def __init__(self, runtime: PolicyRuntime, car: CarInterface, cfg: LiveConfig, env_cfg: EnvConfig,
                 log_std: np.ndarray, out: str | Path | None = None, to_learner: Any = None, from_learner: Any = None,
                 status: LiveStatus | None = None):
        self.rt, self.car, self.cfg, self.env_cfg = runtime, car, cfg, env_cfg
        if env_cfg.task != "hold":
            raise ValueError("live learning supports hold-task policies (the track task needs a position fix)")
        self.std = np.exp(np.asarray(log_std, dtype=np.float64))     # the behaviour policy's std (explore applied)
        self.to_learner, self.from_learner = to_learner, from_learner
        self.status = status or LiveStatus()
        self.out = Path(out) if out is not None else None
        self.rng = np.random.default_rng([cfg.seed, 0x11FE])
        self.dt = runtime.control_dt
        self.version = 0
        self.pending: tuple[int, dict, np.ndarray] | None = None
        self.phase, self.still, self.phase_t = "idle", 0.0, 0.0
        self.spins_in_row = 0
        self.evaluate = cfg.explore <= 0 or not cfg.learn
        self.paused = False
        self.ep: dict | None = None
        self.n_episodes = 0
        self.t = 0.0
        self._csv = None
        self._last_step: float | None = None
        self.status.set(learn=cfg.learn, evaluate=self.evaluate, explore=cfg.explore)

    # ------------------------------------------------------------- learner messages and dashboard controls
    def _poll(self) -> None:
        while self.from_learner is not None:
            try:
                msg = self.from_learner.get_nowait()
            except (queue.Empty, EOFError, OSError):
                break
            if msg[0] == "weights":
                _, version, weights, log_std, note = msg
                self.pending = (version, weights, np.exp(np.asarray(log_std, dtype=np.float64)))
                if note:
                    self.status.set(note=note)
            elif msg[0] == "update":
                with self.status.lock:
                    self.status.updates.append(msg[1])
            elif msg[0] == "state":
                self.status.set(**msg[1])
        while True:
            try:
                action, value = self.status.controls.get_nowait()
            except queue.Empty:
                break
            if action == "evaluate":
                self.evaluate = bool(value) or self.cfg.explore <= 0 or not self.cfg.learn
                self.status.set(evaluate=self.evaluate)
            elif action == "pause":
                self.paused = bool(value)
                self.status.set(paused=self.paused)
            if self.to_learner is not None and action in ("pause", "revert"):
                self.to_learner.put(("control", action, value))

    def _switch_weights(self) -> None:
        if self.pending is None:
            return
        version, weights, std = self.pending
        self.rt.w = {k: np.asarray(v) for k, v in weights.items()}
        self.std = std
        self.version = version
        self.pending = None
        self.status.set(version=version)

    # ------------------------------------------------------------- episodes
    def _targets(self) -> tuple[float, float]:
        rng, c = self.rng, self.cfg
        b_lo, b_hi = self.rt.beta_range
        v_lo, v_hi = self.rt.speed_range
        beta = math.radians(c.target_beta_deg) if c.target_beta_deg is not None else rng.uniform(b_lo, b_hi)
        speed = c.target_speed if c.target_speed is not None else rng.uniform(v_lo, v_hi)
        return min(max(beta, b_lo), b_hi), min(max(speed, v_lo), v_hi)

    def _start(self, sensors: dict) -> None:
        self._switch_weights()
        self.rt.reset()
        beta, speed = self._targets()
        self.rt.target_beta, self.rt.target_speed = beta, speed
        pos = getattr(self.car, "position", lambda: None)()
        self.ep = dict(index=self.n_episodes + 1, version=self.version, eval=self.evaluate or self.paused,
                       target_beta_deg=round(math.degrees(beta), 1), target_speed=round(speed, 2), start=pos,
                       obs=[], act=[], logp=[], rew=[], ret=0.0, last=None, betas=[], speeds=[], overrides=0,
                       grips=[], t0=self.t, max_gap=0.0)
        self.phase = "run"
        self.status.set(phase="run", episode=self.ep["index"], target_beta_deg=self.ep["target_beta_deg"],
                        target_speed=self.ep["target_speed"])

    def _end(self, sensors: dict, reason: str, terminated: bool) -> None:
        ep = self.ep
        self.ep = None
        n = len(ep["rew"])
        if n:
            final_obs = self.rt.observation(sensors).astype(np.float32)
            if terminated:
                ep["rew"][-1] -= self.env_cfg.reward.spin
                ep["ret"] -= self.env_cfg.reward.spin
        half = max(1, n // 2)
        row = dict(index=ep["index"], version=ep["version"], eval=ep["eval"], steps=n, seconds=round(n * self.dt, 2),
                   end=reason, spun=terminated, ret=round(ep["ret"], 2), target_beta_deg=ep["target_beta_deg"],
                   target_speed=ep["target_speed"],
                   beta_deg=round(float(np.mean(np.abs(ep["betas"][-half:]))), 1) if n else None,
                   beta_std_deg=round(float(np.std(np.abs(ep["betas"][-half:]))), 2) if n else None,
                   speed=round(float(np.mean(ep["speeds"][-half:])), 2) if n else None,
                   override_share=round(ep["overrides"] / max(n, 1), 3),
                   grip=round(float(np.mean(ep["grips"][-half:])), 3) if ep["grips"] else None,
                   max_step_gap_ms=round(ep["max_gap"] * 1000, 1), wall_t=round(self.t, 2))
        self.n_episodes += 1
        with self.status.lock:
            self.status.episodes.append(row)
        if self.out is not None:
            with open(self.out / "episodes.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
        if n >= 10 and self.to_learner is not None:
            self.to_learner.put(("episode", dict(row, obs=np.asarray(ep["obs"], dtype=np.float32),
                                                 act=np.asarray(ep["act"], dtype=np.float32),
                                                 logp=np.asarray(ep["logp"], dtype=np.float32),
                                                 rew=np.asarray(ep["rew"], dtype=np.float32), terminated=terminated,
                                                 final_obs=final_obs)))
        self.spins_in_row = self.spins_in_row + 1 if terminated else 0
        cut = reason in ("released", "takeover", "geofence", "otos warning")
        if self.spins_in_row >= self.cfg.max_spins_in_row or cut or not self.cfg.auto_continue:
            self.phase = "wait_release"
            if getattr(self.car, "has_deadman", False):
                self.status.set(note=f"episode {row['index']} ended ({reason}): release the trigger, then hold it again"
                                if reason != "released" else "trigger released")
        else:
            self.phase = "stop"
        self.phase_t = 0.0
        self.still = 0.0
        self.status.set(phase=self.phase)

    # ------------------------------------------------------------- one step
    def _policy(self, sensors: dict) -> tuple[np.ndarray, dict]:
        ep = self.ep
        obs = self.rt.observation(sensors)
        mu, grip = self.rt.forward(obs, clip=False)
        if ep["eval"]:
            a = mu.astype(np.float64)
            logp = 0.0
        else:
            a = mu + self.std * self.rng.standard_normal(2)
            logp = float(np.sum(-0.5 * ((a - mu) / self.std) ** 2 - np.log(self.std) - 0.5 * LOG2PI))
        a_pol = np.clip(a, -1.0, 1.0)
        cmd, override = self.rt.filter(a_pol, sensors, grip)
        ep["last"] = dict(cmd=cmd.copy(), prev=self.rt.prev.copy(), a_pol=a_pol)
        self.rt.prev = np.asarray(cmd, dtype=np.float64)
        ep["obs"].append(obs.astype(np.float32))
        ep["act"].append(a.astype(np.float32))
        ep["logp"].append(logp)
        ep["overrides"] += override > 0.01
        if grip is not None:
            ep["grips"].append(grip)
        return cmd, dict(grip=grip, override=override, raw_steer=float(a_pol[0]), raw_throttle=float(a_pol[1]))

    def _finish_reward(self, sensors: dict) -> bool:
        """Reward of the previous step from this reading; True if the car spun."""
        ep = self.ep
        last = ep["last"]
        if last is None:
            return False
        r, spun, terms = measured_reward(sensors, last["cmd"], last["prev"], last["a_pol"], self.rt.target_beta,
                                         self.rt.target_speed, self.env_cfg.reward, self.env_cfg.spin_beta_deg)
        ep["rew"].append(r)
        ep["ret"] += r
        ep["betas"].append(terms["beta_deg"])
        ep["speeds"].append(terms["speed"])
        return spun

    def step(self) -> dict:
        self._poll()
        sensors = self.car.read()
        now = time.perf_counter()
        if self.ep is not None and self._last_step is not None:   # host-side pauses (they look like link losses)
            self.ep["max_gap"] = max(self.ep["max_gap"], now - self._last_step)
        self._last_step = now
        armed = self.car.armed()
        speed = math.hypot(sensors["vel_x"], sensors["vel_y"])
        cmd, info = np.zeros(2), {}
        if self.phase == "run":
            spun = self._finish_reward(sensors)
            pos, start = getattr(self.car, "position", lambda: None)(), self.ep["start"]
            far = (self.cfg.geofence_m > 0 and pos is not None and start is not None
                   and math.hypot(pos[0] - start[0], pos[1] - start[1]) > self.cfg.geofence_m)
            warn = bool(getattr(self.car, "t", None) is not None and self.car.t.flags & P.F_OTOS_WARN)
            if not armed:
                why = getattr(self.car, "status", lambda: "")()
                self._end(sensors, {"driver took over": "takeover", "link lost": "link lost"}.get(why, "released"), False)
            elif spun:
                self._end(sensors, "spin", True)
            elif far:
                self._end(sensors, "geofence", False)
            elif warn:
                self._end(sensors, "otos warning", False)
            elif len(self.ep["rew"]) >= int(round(self.cfg.episode_s / self.dt)):
                self._end(sensors, "time", False)
            else:
                cmd, info = self._policy(sensors)
        if self.phase != "run":
            self.phase_t += self.dt
            if not armed:
                if self.phase != "idle":
                    self.status.set(phase="idle")
                self.phase, self.still = "idle", 0.0
            elif self.phase == "idle":
                self.phase, self.phase_t, self.still = "settle", 0.0, 0.0
                self.status.set(phase="settle")
            if self.phase == "wait_release" and not getattr(self.car, "has_deadman", False):
                self.phase, self.phase_t, self.still = "stop", 0.0, 0.0     # no driver to release a trigger: go on
                self.spins_in_row = 0
            if self.phase in ("settle", "stop"):
                self._switch_weights()
                self.still = self.still + self.dt if speed < self.cfg.stop_speed else 0.0
                if self.still >= self.cfg.settle_s:
                    self._start(sensors)
                    cmd, info = self._policy(sensors)
                elif self.phase == "stop" and self.phase_t > self.cfg.stop_timeout_s:
                    if getattr(self.car, "has_deadman", False):
                        self.phase = "wait_release"
                        self.status.set(phase=self.phase, note="the car did not come to rest; release the trigger")
                    else:
                        self._start(sensors)                    # a simulator: start from where it is
                        cmd, info = self._policy(sensors)
        self.car.write(float(cmd[0]), float(cmd[1]))
        self.car.advance()
        row = dict(t=round(self.t, 3), phase=self.phase, version=self.version, armed=int(armed),
                   episode=self.ep["index"] if self.ep else 0, steer=round(float(cmd[0]), 4),
                   throttle=round(float(cmd[1]), 4), **{f"s_{k}": round(float(v), 4) for k, v in sensors.items()},
                   speed=round(speed, 3),
                   beta_deg=round(math.degrees(math.atan2(sensors["vel_y"], abs(sensors["vel_x"]))), 2) if speed > MOVING else None,
                   grip_est=round(info["grip"], 3) if info.get("grip") is not None else None,
                   override=round(info.get("override", 0.0), 3),
                   reward=round(self.ep["rew"][-1], 4) if self.ep and self.ep["rew"] else None)
        tr = self.car.truth()
        for k in ("rtt_ms", "reason", "grip_true", "beta_deg"):
            if k in tr:
                row[f"car_{k}"] = tr[k]
        with self.status.lock:
            self.status.steps.append(row)
        self._log(row)
        self.t += self.dt
        return row

    def _log(self, row: dict) -> None:
        if self.out is None:
            return
        if self._csv is None:
            self._csv_f = open(self.out / "steps.csv", "w", newline="")
            self._csv = csv.DictWriter(self._csv_f, fieldnames=list(row), extrasaction="ignore")
            self._csv.writeheader()
        self._csv.writerow(row)

    def run(self, seconds: float | None = None, episodes: int | None = None,
            stop: Callable[[], bool] | None = None) -> None:
        self.car.start(self.rt)
        self.status.set(phase="idle")
        gc.collect()
        gc.freeze()                    # the set-up's objects (torch, the model) out of the collector's way:
                                       # a full collection over them pauses the loop for 100 ms and more
        t_next = time.perf_counter()
        try:
            while (seconds is None or self.t < seconds) and (episodes is None or self.n_episodes < episodes):
                if stop is not None and stop():
                    break
                self.step()
                if self.car.realtime:
                    t_next += self.dt
                    pause = t_next - time.perf_counter()
                    if pause > 0:
                        time.sleep(pause)
        finally:
            try:
                self.car.write(0.0, 0.0)
            finally:
                self.car.stop()
                if self._csv is not None:
                    self._csv_f.close()
                self.status.set(phase="stopped")


__all__ = ["LiveActor", "LiveStatus"]
