"""Python mirror of ``firmware/driftcar/supervisor.c`` (who drives the car and the hard limits) and of
``estimator.c`` (dead-wheel odometry), used by the car emulator. tests/test_rc_car.py compiles the C files
and checks both agree on random inputs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import rc_protocol as P


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


@dataclass
class SupParams:
    enable_thr: float = 0.3
    override_thr: float = 0.5
    aux_thr: float = 0.5
    use_aux: int = 0
    link_timeout_ms: int = 100
    rc_timeout_ms: int = 100
    v_hard: float = 2.5
    throttle_limit: float = 0.7


@dataclass
class SupInput:
    now_ms: int
    rc_ok: int
    rc_steer: float
    rc_throttle: float
    rc_aux: float
    sensors_ok: int
    speed: float
    hold: int = -1             # the dead-man: -1 = the trigger past enable_thr (a receiver), 0 / 1 = a key (use_rc 0)


@dataclass
class SupOutput:
    steer: float = 0.0
    throttle: float = 0.0
    raw: int = 0
    flags: int = 0
    reason: int = P.R_NONE


class Supervisor:
    def __init__(self):
        self.mode = P.MODE_MANUAL
        self.override_latched = 0
        self.have_cmd = 0
        self.cmd_ms = 0
        self.cmd_steer = self.cmd_throttle = 0.0
        self.cmd_kind = P.CMD_DRIVE
        self.cmd_ref = 0

    def set_mode(self, mode: int) -> None:
        if mode != self.mode:
            self.mode = mode
            self.have_cmd = 0
            self.override_latched = 0

    def command(self, now_ms: int, ref: int, steer: float, throttle: float, kind: int = P.CMD_DRIVE) -> None:
        if not (math.isfinite(steer) and math.isfinite(throttle)):
            return
        self.have_cmd, self.cmd_ms, self.cmd_ref = 1, int(now_ms), int(ref)
        self.cmd_steer, self.cmd_throttle = _clamp(steer, -1.0, 1.0), _clamp(throttle, -1.0, 1.0)
        self.cmd_kind = int(kind)

    def update(self, p: SupParams, i: SupInput) -> SupOutput:
        o = SupOutput()
        deadman = bool(i.rc_ok) and (i.hold > 0 if i.hold >= 0 else i.rc_throttle > p.enable_thr)
        aux_on = i.rc_aux > p.aux_thr
        host_ok = bool(self.have_cmd) and ((int(i.now_ms) - self.cmd_ms) & 0xFFFFFFFF) <= p.link_timeout_ms
        o.flags |= (P.F_RC_OK if i.rc_ok else 0) | (P.F_DEADMAN if deadman else 0) | (P.F_AUX_ON if aux_on else 0) \
            | (P.F_HOST_OK if host_ok else 0) | (P.F_SENSORS_OK if i.sensors_ok else 0)
        if self.mode == P.MODE_MANUAL:
            o.reason = P.R_MANUAL_MODE
            if i.rc_ok:
                o.steer, o.throttle = i.rc_steer, i.rc_throttle
            return o
        if not i.rc_ok:
            o.reason, self.override_latched = P.R_RC_LOST, 0
            return o
        if abs(i.rc_steer) > p.override_thr:
            self.override_latched = 1
        if not deadman:
            self.override_latched = 0
        if self.override_latched:
            o.flags |= P.F_OVERRIDE
            o.reason, o.steer, o.throttle = P.R_OVERRIDE, i.rc_steer, i.rc_throttle
            return o
        if p.use_aux and not aux_on:
            o.reason, o.steer, o.throttle = P.R_AUX_OFF, i.rc_steer, i.rc_throttle
            return o
        if not deadman:
            o.reason, o.steer, o.throttle = P.R_DEADMAN, i.rc_steer, i.rc_throttle if i.rc_throttle < 0 else 0.0
            return o
        if not host_ok:
            o.reason = P.R_HOST_LOST
            return o
        bench = self.mode == P.MODE_BENCH
        if not bench and not i.sensors_ok:
            o.reason = P.R_SENSORS
            return o
        o.flags |= P.F_ENABLED
        o.steer = self.cmd_steer
        o.throttle = _clamp(self.cmd_throttle, -1.0, p.throttle_limit)
        o.raw = int(bench and self.cmd_kind == P.CMD_RAW)
        if not bench and i.speed > p.v_hard and o.throttle > 0.0:
            o.throttle = 0.0
            o.flags |= P.F_SPEED_CAP
        return o


def motor_table(u: float, lut) -> float:
    k_ = P.LUT_KNOTS
    if u <= 0.0:
        return u
    if u >= 1.0:
        return float(lut[7])
    k = 0
    while k < 6 and u > k_[k + 1]:
        k += 1
    f = (u - k_[k]) / (k_[k + 1] - k_[k])
    return float(lut[k] + f * (lut[k + 1] - lut[k]))


def to_pulse(x: float, center: float, pos: float, neg: float) -> float:
    x = _clamp(x, -1.0, 1.0)
    return center + x * (pos - center) if x >= 0 else center - x * (neg - center)


def from_pulse(us: float, center: float, pos: float, neg: float, deadband: float) -> float:
    sp, sn = pos - center, neg - center
    if (us - center) * sp >= 0:
        x = (us - center) / sp if sp else 0.0
    else:
        x = -(us - center) / sn if sn else 0.0
    x = _clamp(x, -1.0, 1.0)
    if abs(x) < deadband:
        return 0.0
    return (x - deadband) / (1 - deadband) if x > 0 else (x + deadband) / (1 - deadband)


def body_frame(vfx, vfy, afx, afy, h, r, alpha, mount_yaw, mirror, ox, oy) -> tuple[tuple, tuple]:
    """Mirror of sup_body_frame: OTOS field-frame readings -> body frame at the CG ((vx, vy), (ax, ay))."""
    c, s = math.cos(h), math.sin(h)
    vsx, vsy = c * vfx + s * vfy, -s * vfx + c * vfy
    asx, asy = c * afx + s * afy, -s * afx + c * afy
    if mirror:
        vsy, asy = -vsy, -asy
    cm, sm = math.cos(mount_yaw), math.sin(mount_yaw)
    vbx, vby = cm * vsx - sm * vsy, sm * vsx + cm * vsy
    abx, aby = cm * asx - sm * asy, sm * asx + cm * asy
    return (vbx + r * oy, vby - r * ox), (abx + alpha * oy + r * r * ox, aby - alpha * ox + r * r * oy)


# ----------------------------------------------------------------------------- estimator.c
EST_COUNTS = 4096


def unwrap12(prev: int, now: int) -> int:
    """Signed counts between two 12-bit angle readings, the shortest way round."""
    d = ((now & 0x0FFF) - (prev & 0x0FFF)) & 0x0FFF
    return d - 4096 if d >= 2048 else d


def wheel_speed(counts: int, r_m: float, direction: float, dt: float) -> float:
    return direction * counts * (2.0 * math.pi / EST_COUNTS) * r_m / dt if dt > 0 else 0.0


def deadwheel_cg(va: float, vb: float, r: float, ya: float, xb: float) -> tuple[float, float]:
    """The CG's body velocity from wheel A's (along the car, at lateral offset ya) and wheel B's (across it,
    at longitudinal offset xb) surface speeds and the yaw rate."""
    return va + r * ya, vb - r * xb


def pose_step(pose, vx: float, vy: float, r: float, dt: float) -> list[float]:
    hm = pose[2] + 0.5 * r * dt
    c, s = math.cos(hm), math.sin(hm)
    h = pose[2] + r * dt
    while h > math.pi:
        h -= 2 * math.pi
    while h <= -math.pi:
        h += 2 * math.pi
    return [pose[0] + (c * vx - s * vy) * dt, pose[1] + (s * vx + c * vy) * dt, h]


__all__ = ["Supervisor", "SupParams", "SupInput", "SupOutput", "motor_table", "to_pulse", "from_pulse", "body_frame",
           "unwrap12", "wheel_speed", "deadwheel_cg", "pose_step"]
