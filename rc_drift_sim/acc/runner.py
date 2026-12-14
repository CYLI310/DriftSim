"""The real-time loop: telemetry + your pedal in, controlled throttle out, episodes to the learner.

One ``Runner.tick()`` handles one new physics packet. The same loop drives ACC (wall clock, vJoy) and the
stand-in (simulated clock, lockstep), so what is tested here is what runs against the game.

Guards, every packet:
* the output is ``min(your pedal, controller)``: the add-on can only take throttle away;
* not driving (menu, replay, pause), telemetry frozen for ``stale_s``, an online session, or a NaN
  anywhere -> your pedal passes straight through;
* on exit (Ctrl+C, an error) the vJoy throttle is set to 0, so the car never keeps a throttle you
  are not giving it.
"""
from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .agent import EpisodeTracker, NumpyPolicy, n_obs, observe, step_reward
from .config import RLConfig, TCConfig
from .shm import Telemetry
from .tc import GripMap, SlipController, SlipEstimator

MODES = ("off", "pi", "pi-preview", "rl")


@dataclass
class LapStats:
    mode: str = ""
    cut_s: float = 0.0           # time the controller held the throttle below the pedal
    spins: int = 0
    max_slip: float = 0.0
    exit_ax: list = field(default_factory=list)
    ret: list = field(default_factory=list)


class Runner:
    def __init__(self, source, pedal, output, mode: str = "pi", tc: TCConfig | None = None, rl: RLConfig | None = None,
                 out: Path | None = None, learner=None, learn: bool = True, explore: bool = True,
                 ab: str | None = None, radii: list | None = None, grip: GripMap | None = None,
                 stale_s: float = 0.25, log_steps: bool = True, quiet: bool = False, settings=None,
                 map_dir: Path | None = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.src, self.pedal, self.output = source, pedal, output
        self.mode, self.ab = mode, ab
        self.tc_cfg, self.rl_cfg = tc or TCConfig(), rl or RLConfig()
        self.tc = SlipController(self.tc_cfg)
        self.est = SlipEstimator(radii, v_min=self.tc_cfg.v_slip_min)
        self.grip = grip
        self.settings, self.map_dir = settings, map_dir
        self._car_known = False
        self._map_path: Path | None = None
        self.learner, self.learn, self.explore = learner, learn, explore
        self.policy = NumpyPolicy(None, n_obs(self.rl_cfg), self.rl_cfg.explore_std, self.rl_cfg.seed)
        self.version = 0
        self.tracker = EpisodeTracker(self.rl_cfg)
        self.out, self.quiet, self.stale_s = out, quiet, stale_s
        self.action = np.zeros(2, dtype=np.float32)
        self.prev_action = np.zeros(2, dtype=np.float32)
        self._p = None                         # (obs, raw action, logp) waiting for its reward
        self.last_packet = None
        self.last_new = None
        self.t_prev = None
        self.vx_prev = None
        self.ax_g = 0.0
        self.slip = 0.0
        self.slip_prev = 0.0
        self.slip_rate = 0.0
        self.next_decision = 0.0
        self.lap_no = None
        self.lap = LapStats(mode=self._lap_mode(0))
        self.laps: list[dict] = []
        self.spinning = False
        self.updates: list[dict] = []
        self.notes: list[str] = []
        self.passthrough_reason = ""
        self.out_value = 0.0
        self.driver = 0.0
        self.tel: Telemetry | None = None
        self._steps_f = self._steps_w = None
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            if log_steps:
                self._steps_f = open(out / "steps.csv", "w", newline="")
                self._steps_w = csv.writer(self._steps_f)
                self._steps_w.writerow(["t", "lap", "pos", "mode", "vx", "ay_g", "ax_g", "beta_deg", "gear", "rpm",
                                        "driver", "out", "slip", "target", "limit", "a_slip", "a_gain", "version"])

    # ------------------------------------------------------------------ helpers
    def _lap_mode(self, lap: int) -> str:
        if self.ab:
            return self.mode if lap % 2 == 0 else self.ab
        return self.mode

    def cycle_mode(self) -> str:
        self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
        self.tc.reset()
        self._end_episode(None, False, discard=True)
        self.notes.append(f"mode -> {self.mode}")
        return self.mode

    def _poll_learner(self) -> None:
        if self.learner is None:
            return
        for msg in self.learner.poll():
            if msg[0] == "weights":
                _, self.version, w, note = msg
                self.policy.w = w
                if note:
                    self.notes.append(f"policy v{self.version}: {note}")
            elif msg[0] == "update":
                self.updates.append(msg[1])
                if msg[1].get("note"):
                    self.notes.append(msg[1]["note"])
            elif msg[0] == "state":
                self.notes.append(json.dumps(msg[1]))

    def _passthrough(self, driver: float, reason: str) -> float:
        self.passthrough_reason = reason
        self.tc.reset()
        self._end_episode(None, False, discard=True)
        self.output.set(driver)
        self.out_value = driver
        return driver

    def _end_episode(self, final_obs, terminated: bool, discard: bool = False) -> None:
        if not self.tracker.running:
            return
        ep = self.tracker.finish(final_obs if final_obs is not None else np.zeros(n_obs(self.rl_cfg), np.float32),
                                 terminated)
        self._p = None
        self.action[:] = 0.0
        if ep is None or discard:
            return
        self.lap.ret.append(ep["ret"])
        if self.learner is not None and self.learn:
            self.learner.send(("episode", ep))
        if self.out is not None:
            with open(self.out / "episodes.jsonl", "a") as f:
                f.write(json.dumps(dict(version=ep["version"], ret=round(ep["ret"], 4), steps=len(ep["rew"]),
                                        spun=terminated, explore=ep["explore"], lap=self.lap_no)) + "\n")

    def _finish_lap(self, tel: Telemetry) -> None:
        row = dict(lap=self.lap_no, mode=self.lap.mode, time_s=round(tel.last_lap_ms / 1000.0, 3),
                   valid=tel.lap_valid, cut_s=round(self.lap.cut_s, 2), spins=self.lap.spins,
                   max_slip=round(self.lap.max_slip, 3),
                   exit_ax_g=round(float(np.mean(self.lap.exit_ax)), 4) if self.lap.exit_ax else None,
                   mean_return=round(float(np.mean(self.lap.ret)), 3) if self.lap.ret else None,
                   version=self.version, radii_ok=self.est.calibrated)
        row.update(tel.extra.get("lap_extra", {}))
        self.laps.append(row)
        if self.out is not None:
            new = not (self.out / "laps.csv").exists()
            with open(self.out / "laps.csv", "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
        if not self.quiet:
            print(f"lap {row['lap']:3d} [{row['mode']:10s}] {row['time_s']:8.3f} s  cut {row['cut_s']:5.1f} s  "
                  f"spins {row['spins']}  max slip {row['max_slip']:.2f}  policy v{self.version}", flush=True)
        if self.ab and self.tracker.running:
            self._end_episode(None, False, discard=True)

    # ------------------------------------------------------------------ one packet
    def tick(self) -> bool:
        """Read the game once; returns True if it was a new physics packet (and the throttle was updated)."""
        self._poll_learner()
        tel = self.src.read()
        now = self.src.clock()
        driver, toggled = self.pedal.read()
        self.driver = driver
        if toggled:
            self.cycle_mode()
        if tel.online:
            self._passthrough(driver, "online session: the add-on stays out of online races")
            return False
        if tel.status != "live":
            self._passthrough(driver, f"game {tel.status}")
            return False
        if tel.packet == self.last_packet:
            if self.last_new is not None and now - self.last_new > self.stale_s:
                self._passthrough(driver, "telemetry frozen")
            else:                               # no new packet yet: keep the last limit, follow the pedal down
                v = min(driver, self.out_value) if self.mode != "off" else driver
                self.output.set(v)
                self.out_value = v
            return False
        self.last_packet, self.last_new = tel.packet, now
        self.tel = tel
        dt = 0.0 if self.t_prev is None else max(now - self.t_prev, 1e-4)
        self.t_prev = now
        if not all(math.isfinite(x) for x in (tel.vx, tel.vy, tel.ay_g, *tel.wheel_w)):
            self._passthrough(driver, "telemetry not finite")
            return True
        self.passthrough_reason = ""
        # ---- laps
        if self.lap_no is None:
            self.lap_no = tel.lap
        elif tel.lap != self.lap_no:
            self._finish_lap(tel)
            self.lap_no = tel.lap
            self.lap = LapStats(mode=self._lap_mode(tel.lap))
            self.tc.reset()
        mode = self.lap.mode if self.ab else self.mode
        # ---- estimates
        if dt > 0 and self.vx_prev is not None:
            a = (tel.vx - self.vx_prev) / dt / 9.81
            k = min(dt / 0.05, 1.0)
            self.ax_g += k * (a - self.ax_g)
        self.vx_prev = tel.vx
        self.est.learn(tel, self.ax_g)
        self.slip = self.est.slip(tel)
        if dt > 0:
            k = min(dt / 0.05, 1.0)
            self.slip_rate += k * ((self.slip - self.slip_prev) / dt - self.slip_rate)
        self.slip_prev = self.slip
        if not self._car_known and tel.car:
            self._car_known = True
            if self.settings is not None and tel.car in self.settings.radii and not self.est.calibrated:
                self.est = SlipEstimator(self.settings.radii[tel.car], v_min=self.tc_cfg.v_slip_min)
                self.notes.append(f"rolling radii of {tel.car} loaded")
        if self.grip is None and tel.track_len > 0:
            if self.map_dir is not None and tel.track:
                safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in f"{tel.track}__{tel.car}")
                self._map_path = self.map_dir / f"{safe}.npz"
                if self._map_path.is_file():
                    self.grip = GripMap.load(self._map_path)
                    self.notes.append(f"grip map {self._map_path.name} loaded")
            if self.grip is None:
                self.grip = GripMap(tel.track_len)
        if self.grip is not None:
            self.grip.update(tel, self.ax_g, self.slip, self.tc.target_slip)
        # ---- decisions (RL) at decision_hz
        if mode == "rl" and now >= self.next_decision:
            self.next_decision = now + 1.0 / self.rl_cfg.decision_hz
            self._decide(tel, driver)
        elif mode != "rl" and self.tracker.running:
            self._end_episode(None, False, discard=True)
        # ---- throttle
        if mode == "off" or dt == 0.0:
            out = driver
        else:
            preview = 1.0
            if mode == "pi-preview" or mode == "rl":
                if self.grip is not None:
                    preview = self.grip.preview_ratio(tel.pos, self.tc_cfg.preview_s * max(tel.vx, 5.0))
            off, gain = 0.0, 1.0
            if mode == "rl":
                off = float(self.action[0]) * self.rl_cfg.slip_authority
                gain = math.exp(float(self.action[1]) * self.rl_cfg.gain_authority)
            out = self.tc.step(driver, self.slip, tel.ay_g, tel.vx, dt, off, gain, preview)
        out = min(out, driver)
        self.output.set(out)
        self.out_value = out
        # ---- lap statistics
        if driver - out > 0.02:
            self.lap.cut_s += dt
        if tel.vx > 8.0 and tel.brake < 0.05:
            self.lap.max_slip = max(self.lap.max_slip, self.slip)
        spin = tel.vx > 5.0 and tel.beta > math.radians(self.rl_cfg.spin_beta_deg)
        if spin and not self.spinning:
            self.lap.spins += 1
        self.spinning = spin if spin else (self.spinning and tel.beta > math.radians(10.0))
        if driver > 0.9 and tel.ay_g < 0.6 and tel.vx > 8 and tel.vx < 45:
            self.lap.exit_ax.append(self.ax_g)
        if self._steps_w is not None and (int(now * 50) != int((now - dt) * 50)):
            self._steps_w.writerow([round(now, 3), tel.lap, round(tel.pos, 5), mode, round(tel.vx, 2),
                                    round(tel.ay_g, 3), round(self.ax_g, 3), round(math.degrees(tel.beta), 2),
                                    tel.gear, tel.rpm, round(driver, 3), round(out, 3), round(self.slip, 4),
                                    round(self.tc.target_slip, 4), round(min(self.tc.limit, 1.0), 3),
                                    round(float(self.action[0]), 3), round(float(self.action[1]), 3), self.version])
        return True

    def _decide(self, tel: Telemetry, driver: float) -> None:
        cfg = self.rl_cfg
        obs = observe(tel, driver, self.slip, self.tc.target_slip, self.tc.limit, self.ax_g, self.slip_rate,
                      self.grip, cfg, self.action)
        gate = self.tracker.gate(tel, driver)
        if self.tracker.running:
            r, spun, _ = step_reward(tel, self.ax_g, self.slip, self.action, self.prev_action, cfg)
            obs_p, raw_p, logp_p = self._p
            self.tracker.add(obs_p, raw_p, logp_p, r, 1.0 / cfg.decision_hz)
            self.tracker.closed_s = 0.0 if gate else self.tracker.closed_s + 1.0 / cfg.decision_hz
            if spun or self.tracker.closed_s >= cfg.episode_end_s or self.tracker.t >= cfg.episode_max_s:
                self._end_episode(obs, spun)
                return
        elif gate:
            self.tracker.start(self.version, self.explore)
        else:
            self.prev_action[:] = self.action
            self.action[:] = 0.0
            return
        raw, a, logp = self.policy.act(obs, self.tracker.explore)
        self._p = (obs, raw, logp)
        self.prev_action[:] = self.action
        self.action[:] = a

    def save_memory(self) -> None:
        """Keep the learnt rolling radii and grip map for the next session."""
        tel = self.tel
        if self.settings is not None and tel is not None and tel.car and self.est.calibrated:
            self.settings.radii[tel.car] = [round(r, 5) for r in self.est.radii]
            self.settings.save()
        if self.grip is not None and self._map_path is not None:
            self._map_path.parent.mkdir(parents=True, exist_ok=True)
            self.grip.save(self._map_path)
        if self.grip is not None and self.out is not None:
            self.grip.save(self.out / "gripmap.npz")

    def close(self) -> None:
        try:
            self.output.close()
            self.save_memory()
        finally:
            if self._steps_f is not None:
                self._steps_f.close()
            if self.learner is not None:
                self.learner.close()


def run_realtime(runner: Runner, minutes: float | None = None, status_every: float = 1.0, poll_s: float = 0.001) -> None:
    """Drive the loop on the wall clock until Ctrl+C (or ``minutes``)."""
    t_end = None if minutes is None else time.monotonic() + 60.0 * minutes
    t_status = 0.0
    try:
        while t_end is None or time.monotonic() < t_end:
            runner.tick()
            now = time.monotonic()
            if now - t_status >= status_every:
                t_status = now
                for n in runner.notes:
                    print("  " + n, flush=True)
                runner.notes.clear()
                tel = runner.tel
                if runner.passthrough_reason or tel is None:
                    print(f"[pass-through] {runner.passthrough_reason or 'waiting for ACC'}", flush=True)
                else:
                    print(f"[{(runner.lap.mode if runner.ab else runner.mode):10s}] lap {tel.lap} "
                          f"{tel.vx * 3.6:5.0f} km/h  pedal {runner.driver:4.2f} -> {runner.out_value:4.2f}  "
                          f"slip {runner.slip:+.3f} (target {runner.tc.target_slip:.3f})  "
                          f"policy v{runner.version}  radii {'ok' if runner.est.calibrated else 'learning'}",
                          flush=True)
            time.sleep(poll_s)
    except KeyboardInterrupt:
        pass
    finally:
        runner.close()


__all__ = ["Runner", "run_realtime", "MODES", "LapStats"]
