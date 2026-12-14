"""Classical traction control for a rear-wheel-drive race car, and the grip map that previews the track.

``SlipEstimator``  rear slip ratio from the wheel speeds and the car's true forward speed (the game gives
                   it), with the rolling radii learnt on the fly while cruising
``SlipController`` a PI loop on rear slip that can only take throttle away: ``out = min(driver, limit)``.
                   The target slip falls with lateral g (a cornering tyre has less grip left to drive with),
                   like the lateral-g schedule of a GT3 ECU's slip target
``GripMap``        "surface prediction" without a camera: the grip the car has found at each point of the
                   lap (total g when the rear tyres were at their limit), so the controller can look up
                   what is coming instead of waiting to slip on it. It keeps learning lap after lap, so a
                   drying line or a new wet patch shows up after one pass
"""
from __future__ import annotations

import math

import numpy as np

from .config import TCConfig
from .shm import Telemetry

DEFAULT_RADIUS = 0.34   # m, a GT3 tyre: used until the car's own radii are known


class SlipEstimator:
    """Rear slip ratio ``(wheel speed x radius - forward speed) / forward speed`` (the faster rear wheel)."""

    def __init__(self, radii: list[float] | None = None, v_min: float = 5.0, need: int = 200):
        self.radii = list(radii) if radii else [DEFAULT_RADIUS] * 4
        self.n = need if radii else 0
        self.need, self.v_min = need, v_min

    @property
    def calibrated(self) -> bool:
        return self.n >= self.need

    def learn(self, tel: Telemetry, ax_g: float) -> None:
        """Cruising straight on a light throttle: every wheel rolls almost without slip."""
        if (tel.vx < 12.0 or tel.ay_g > 0.08 or abs(ax_g) > 0.15 or tel.brake > 0.02 or tel.gas > 0.4
                or tel.beta > math.radians(1.0) or min(tel.wheel_w) < 1.0):
            return
        rf = tel.vx / (0.5 * (tel.wheel_w[0] + tel.wheel_w[1]))
        rr = tel.vx / (0.5 * (tel.wheel_w[2] + tel.wheel_w[3]))
        if not 0.9 < rr / rf < 1.15:             # one axle is slipping: not a rolling sample
            return
        alpha = 0.05 if self.n < self.need else 0.003
        for k in range(4):
            r = tel.vx / tel.wheel_w[k]
            if 0.2 < r < 0.5:
                self.radii[k] += alpha * (r - self.radii[k])
        self.n += 1

    def slip(self, tel: Telemetry) -> float:
        v = max(tel.vx, self.v_min)
        rl = tel.wheel_w[2] * self.radii[2]
        rr = tel.wheel_w[3] * self.radii[3]
        return (max(rl, rr) - tel.vx) / v


class SlipController:
    """PI on rear slip that only ever lowers the driver's throttle."""

    def __init__(self, cfg: TCConfig | None = None):
        self.cfg = cfg or TCConfig()
        self.reset()

    def reset(self) -> None:
        self.limit = 1.0
        self.prev_err = 0.0
        self.active = False
        self.target_slip = self.cfg.base_slip

    def target(self, ay_g: float, slip_offset: float = 0.0, preview_ratio: float = 1.0) -> float:
        c = self.cfg
        room = math.sqrt(max(0.0, 1.0 - (min(ay_g, c.lat_g_max) / c.lat_g_max) ** 2))
        tgt = c.min_slip + (c.base_slip - c.min_slip) * room
        if preview_ratio < 1.0:
            tgt *= max(preview_ratio, 0.3) ** c.preview_gain
        return max(c.min_slip * 0.5, tgt + slip_offset)

    def step(self, driver: float, slip: float, ay_g: float, vx: float, dt: float, slip_offset: float = 0.0,
             gain: float = 1.0, preview_ratio: float = 1.0) -> float:
        c = self.cfg
        if vx < c.v_active:
            self.reset()
            return driver
        tgt = self.target(ay_g, slip_offset, preview_ratio)
        self.target_slip = tgt
        err = tgt - slip                         # > 0: room for more torque
        d = gain * (c.kp * (err - self.prev_err) + c.ki * err * dt)
        self.prev_err = err
        if d > 0.0:
            d = min(d, c.recover_rate * dt)
        self.limit = min(max(self.limit + d, c.cut_floor), 1.0, driver + c.track_margin)
        out = min(driver, self.limit)
        self.active = out < driver - 1e-3
        return out


class GripMap:
    """Rear-tyre friction found along the lap, in bins of about ``bin_m`` metres.

    A sample is taken only while the rear tyres are at their limit (slip past 80 % of the target, or the
    car sliding): then the rear axle's force over its load is the friction coefficient there,
    ``mu = hypot(ax, rear_share * ay) / (rear_share + h_ratio * ax)`` with accelerations in g (drag and
    downforce ignored). Points never driven at the limit stay unknown and preview as "no change"."""

    def __init__(self, track_len: float, bin_m: float = 10.0, rear_share: float = 0.55, h_ratio: float = 0.17):
        self.track_len = max(track_len, 100.0)
        self.n = max(50, int(round(self.track_len / bin_m)))
        self.mu = np.full(self.n, np.nan)
        self.sat = np.zeros(self.n, dtype=np.int32)    # samples taken at the limit
        self.rear_share, self.h_ratio = rear_share, h_ratio

    def _bin(self, pos: float) -> int:
        return int((pos % 1.0) * self.n) % self.n

    def update(self, tel: Telemetry, ax_g: float, slip: float, target_slip: float) -> None:
        if tel.vx < 8.0 or tel.in_pit or tel.brake > 0.05:
            return
        if not (slip > 0.8 * target_slip or tel.beta > math.radians(3.0)):
            return
        mu = math.hypot(ax_g, self.rear_share * tel.ay_g) / max(self.rear_share + self.h_ratio * ax_g, 0.2)
        b = self._bin(tel.pos)
        cur = self.mu[b]
        self.mu[b] = mu if np.isnan(cur) else cur + 0.1 * (mu - cur)
        self.sat[b] += 1

    def at(self, pos: float) -> float:
        """Grip at ``pos`` (NaN if never driven), averaged over the neighbouring bins."""
        b = self._bin(pos)
        vals = self.mu[[(b + k) % self.n for k in (-1, 0, 1)]]
        return float(np.nanmean(vals)) if np.any(~np.isnan(vals)) else float("nan")

    def reference(self) -> float:
        known = self.mu[~np.isnan(self.mu)]
        return float(np.median(known)) if known.size else float("nan")

    def ahead(self, pos: float, metres: float) -> float:
        return self.at(pos + metres / self.track_len)

    def preview_ratio(self, pos: float, metres: float) -> float:
        """Grip ahead / grip here (1.0 when either is unknown)."""
        here, there = self.at(pos), self.ahead(pos, metres)
        if np.isnan(here) or np.isnan(there) or here < 0.2:
            return 1.0
        return float(min(max(there / here, 0.2), 2.0))

    def save(self, path) -> None:
        np.savez_compressed(path, mu=self.mu, sat=self.sat, track_len=self.track_len)

    @classmethod
    def load(cls, path) -> "GripMap":
        d = np.load(path)
        gm = cls(float(d["track_len"]))
        if len(d["mu"]) == gm.n:
            gm.mu, gm.sat = d["mu"].copy(), d["sat"].copy()
        return gm


__all__ = ["SlipEstimator", "SlipController", "GripMap", "DEFAULT_RADIUS"]
