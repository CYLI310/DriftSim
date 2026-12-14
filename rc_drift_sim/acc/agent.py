"""The RL side that runs inside the real-time loop: observation, the policy (NumPy), episodes and reward.

The policy never touches the throttle itself. Every 20 ms it picks two numbers in [-1, 1]:

* ``a[0]`` moves the slip target by up to +-``slip_authority`` (more or less wheelspin allowed), and
* ``a[1]`` scales the PI gains by ``exp(+-gain_authority)`` (cut and re-apply harder or softer),

and the ``SlipController`` turns that into throttle, which is still capped by your pedal. Its output
layer starts at zero, so an untrained policy *is* the PI controller; whatever it learns, the worst it can
do is a somewhat wrong slip target. Episodes are throttle applications (in practice: corner exits), from
the moment you press past ``gate_throttle`` until you lift, brake or ``episode_max_s`` runs out. The
reward is how hard the car drives forward, minus sideslip beyond ``beta_ok_deg``, gross wheelspin, a spin,
and jittery actions.
"""
from __future__ import annotations

import math

import numpy as np

from .config import RLConfig
from .shm import Telemetry
from .tc import GripMap

def observe(tel: Telemetry, driver: float, slip: float, target_slip: float, limit: float, ax_g: float,
            slip_rate: float, grip: GripMap | None, cfg: RLConfig, prev_action: np.ndarray) -> np.ndarray:
    """A hand-normalized observation (roughly unit scale, clipped to +-5)."""
    mu_ref = grip.reference() if grip is not None else float("nan")
    prev = []
    for s in cfg.preview_s:
        m = grip.ahead(tel.pos, s * max(tel.vx, 5.0)) if grip is not None else float("nan")
        prev.append(1.0 if (math.isnan(m) or math.isnan(mu_ref) or mu_ref < 0.2) else m / mu_ref)
    rpm_frac = tel.rpm / tel.max_rpm if tel.max_rpm > 0 else tel.rpm / 9000.0
    o = np.array([
        tel.vx / 50.0, tel.ay_g / 1.5, ax_g, tel.yaw_rate, tel.beta * 10.0, tel.steer,
        driver, min(limit, 1.0), slip * 10.0, (slip - target_slip) * 10.0, slip_rate,
        rpm_frac, *prev,
    ], dtype=np.float32)
    o = np.concatenate([o, prev_action.astype(np.float32)])
    return np.clip(o, -5.0, 5.0)


def n_obs(cfg: RLConfig) -> int:
    return 12 + len(cfg.preview_s) + 2


class NumpyPolicy:
    """The actor MLP (tanh hidden layers, linear output) from the learner's weight dict."""

    def __init__(self, weights: dict[str, np.ndarray] | None, n_in: int, std: float, seed: int = 0):
        self.w = weights
        self.n_in = n_in
        self.std = float(std)
        self.rng = np.random.default_rng(seed)

    def mean(self, obs: np.ndarray) -> np.ndarray:
        if self.w is None:
            return np.zeros(2, dtype=np.float32)
        x = obs.astype(np.float32)
        k = 0
        while f"a{k}_w" in self.w:
            x = self.w[f"a{k}_w"] @ x + self.w[f"a{k}_b"]
            if f"a{k + 1}_w" in self.w:
                x = np.tanh(x)
            k += 1
        return x

    def act(self, obs: np.ndarray, explore: bool) -> tuple[np.ndarray, np.ndarray, float]:
        """(raw sampled action, clipped action, log-prob of the raw one)."""
        mu = self.mean(obs)
        if explore and self.std > 0:
            raw = mu + self.std * self.rng.standard_normal(2).astype(np.float32)
            logp = float(np.sum(-0.5 * ((raw - mu) / self.std) ** 2 - math.log(self.std) - 0.5 * math.log(2 * math.pi)))
        else:
            raw, logp = mu.copy(), 0.0
        return raw, np.clip(raw, -1.0, 1.0), logp


def step_reward(tel: Telemetry, ax_g: float, slip: float, action: np.ndarray, prev_action: np.ndarray,
                cfg: RLConfig) -> tuple[float, bool, dict]:
    """(reward, spun, terms) of one decision step."""
    beta = tel.beta
    spun = tel.vx > 5.0 and beta > math.radians(cfg.spin_beta_deg)
    excess = max(0.0, beta - math.radians(cfg.beta_ok_deg))
    over = max(0.0, slip - cfg.overslip)
    rate = float(np.sum((action - prev_action) ** 2))
    r = cfg.w_accel * ax_g - cfg.w_beta * excess ** 2 - cfg.w_overslip * over - cfg.w_rate * rate
    if spun:
        r -= cfg.spin_penalty
    return r * 50.0 / cfg.decision_hz, spun, dict(ax_g=ax_g, beta_deg=math.degrees(beta), overslip=over)


class EpisodeTracker:
    """Cuts the decision stream into episodes (one throttle application each)."""

    def __init__(self, cfg: RLConfig):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.obs: list[np.ndarray] = []
        self.act: list[np.ndarray] = []
        self.logp: list[float] = []
        self.rew: list[float] = []
        self.version = -1
        self.closed_s = 0.0
        self.t = 0.0
        self.running = False
        self.explore = True

    def gate(self, tel: Telemetry, driver: float) -> bool:
        return (driver >= self.cfg.gate_throttle and tel.vx >= self.cfg.gate_speed and tel.brake < 0.05
                and tel.gear >= 1 and not tel.in_pit)

    def start(self, version: int, explore: bool) -> None:
        self.reset()
        self.running, self.version, self.explore = True, version, explore

    def add(self, obs: np.ndarray, raw: np.ndarray, logp: float, reward: float, dt: float) -> None:
        self.obs.append(obs)
        self.act.append(raw)
        self.logp.append(logp)
        self.rew.append(reward)
        self.t += dt

    def finish(self, final_obs: np.ndarray, terminated: bool) -> dict | None:
        """The finished episode (None if too short to learn from)."""
        self.running = False
        if len(self.rew) < 5:
            return None
        return dict(obs=np.array(self.obs, dtype=np.float32), act=np.array(self.act, dtype=np.float32),
                    logp=np.array(self.logp, dtype=np.float32), rew=np.array(self.rew, dtype=np.float32),
                    final_obs=final_obs.astype(np.float32), terminated=terminated, version=self.version,
                    ret=float(np.sum(self.rew)), explore=self.explore)


__all__ = ["observe", "n_obs", "NumpyPolicy", "step_reward", "EpisodeTracker"]
