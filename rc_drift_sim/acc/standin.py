"""A stand-in for ACC: a GT3-like rear-wheel-drive car on a made-up circuit, with a scripted driver.

Only for trying ``driftsim-acc`` without the game (and for its tests): it writes ACC's shared-memory
structs (``shm.Physics`` / ``Graphics`` / ``Static``) exactly as the game would, so the runner reads it
through the same decoder. It is not ACC's physics, and nothing tuned here carries over as is.

The car: single-track model (front and rear axle), 1300 kg, ~490 hp through six gears, aero drag and
downforce, magic-formula tyres with combined slip (similarity method, peak slip ratio ~0.13), and a rear
axle whose spin includes the engine inertia through the gearbox (so first gear spins up slowly, sixth
quickly). Front and rear tyres have different rolling radii, so the slip estimator has to learn them.

The circuit (``LAYOUT``): hairpins, medium and fast corners, and wet patches at some corner exits that
the driver does not know about. The driver: follows the centre line, brakes for each corner from a speed
profile built for dry grip, and goes to full throttle as soon as the corner opens, at a pace that varies
lap to lap, i.e. exactly the driver traction control is for. A spin or leaving the track (|offset| > 7 m)
costs ``INCIDENT_S`` seconds and restarts the car on the line at 12 m/s.
"""
from __future__ import annotations

import math
import random

import numpy as np

from .shm import STATUS_LIVE, AxisDetector, Graphics, Physics, Static, Telemetry, decode, set_wstr

G = 9.81
INCIDENT_S = 6.0

# (length m, curvature 1/m (+ left), wet grip scale over this segment or None)
LAYOUT = [
    (250, 0.0, None), (60, 1 / 22, None), (40, 0.0, 0.65), (300, 0.0, None),          # hairpin, wet exit
    (120, -1 / 70, None), (200, 0.0, None), (90, 1 / 45, None), (60, 0.0, None),
    (150, 1 / 150, None), (400, 0.0, None), (55, -1 / 25, None), (50, 0.0, 0.6),     # 2nd hairpin, wet exit
    (220, 0.0, None), (110, 1 / 60, None), (150, 0.0, None), (80, -1 / 40, None), (260, 0.0, None),
]


class Track:
    def __init__(self, layout=LAYOUT, ds: float = 1.0, mu_dry: float = 1.6, wet: bool = True):
        kappa, wetm = [], []
        for length, k, w in layout:
            n = int(round(length / ds))
            kappa += [k] * n
            wetm += [w if (w is not None and wet) else 1.0] * n
        self.ds = ds
        self.kappa = np.array(kappa)
        # smooth the curvature steps (real corners have entries and exits)
        win = int(25 / ds)
        ker = np.ones(win) / win
        self.kappa = np.convolve(np.concatenate([self.kappa[-win:], self.kappa, self.kappa[:win]]), ker, "same")[win:-win]
        self.mu_scale = np.array(wetm)
        self.length = len(self.kappa) * ds
        self.mu_dry = mu_dry

    def idx(self, s: float) -> int:
        return int((s % self.length) / self.ds) % len(self.kappa)

    def k(self, s: float) -> float:
        return float(self.kappa[self.idx(s)])

    def mu(self, s: float) -> float:
        return self.mu_dry * float(self.mu_scale[self.idx(s)])


class Car:
    m, Iz, a, b, h = 1300.0, 1900.0, 1.30, 1.30, 0.42
    Rf, Rr = 0.330, 0.345
    Iw = 2.4                      # both rear wheels + axle
    Ie = 0.12                     # engine + flywheel
    ratios = (11.0, 8.2, 6.6, 5.5, 4.7, 4.1)
    eta = 0.9
    rpm_limit = 8700.0
    CdA, ClA, rho, df_front = 0.85, 2.6, 1.2, 0.42
    B, C = 14.0, 1.55
    brake_g = 1.7
    brake_front = 0.62

    @staticmethod
    def engine_torque(rpm: float) -> float:
        if rpm > Car.rpm_limit:
            return 0.0
        if rpm < 7000.0:
            return 500.0 * (0.75 + 0.25 * min(1.0, max(0.0, (rpm - 2000.0) / 3000.0)))
        return 500.0 * (1.0 - 0.15 * (rpm - 7000.0) / 1700.0)


def _mf(sigma: float, B: float, C: float) -> float:
    return math.sin(C * math.atan(B * sigma))


class StandIn:
    """The game: ``read()`` -> Telemetry (via ACC's structs), ``clock()``, ``set(throttle)``, ``advance()``."""

    def __init__(self, seed: int = 0, wet: bool = True, packet_ms: float = 3.0, dt: float = 0.001,
                 pace: tuple[float, float] = (0.94, 1.0), ramp: tuple[float, float] = (3.0, 8.0)):
        self.rng = random.Random(seed)
        self.track = Track(wet=wet)
        self.car = Car()
        self.dt, self.sub = dt, max(1, int(round(packet_ms / 1000.0 / dt)))
        self.pace_range, self.ramp_range = pace, ramp
        self.vprof = self._speed_profile()
        self.axes = AxisDetector()
        self.ph, self.gr, self.st = Physics(), Graphics(), Static()
        set_wstr(self.st.carModel, "standin_gt3")
        set_wstr(self.st.track, "standin_ring")
        self.st.trackSPlineLength = self.track.length
        self.st.maxRpm = int(Car.rpm_limit)
        self.gr.status = STATUS_LIVE
        self.gr.isValidLap = 1
        self.gr.surfaceGrip = 1.0
        # state
        self.t = 0.0
        self.s, self.ey, self.epsi = 0.0, 0.0, 0.0
        self.vx, self.vy, self.r = 30.0, 0.0, 0.0
        self.gear = 3
        self.w = self.vx / Car.Rr
        self.delta = 0.0
        self.ax = 0.0
        self.ay = 0.0
        self.kappa_r = 0.0
        self.applied = 0.0          # throttle the game uses (from the add-on, or the driver when nobody sets it)
        self.external = False
        self.driver_thr = 0.0
        self.brake = 0.0
        self.shift_t = -1.0
        self.lap = 0
        self.lap_t = 0.0
        self.lap_incidents = 0
        self.incidents = 0
        self._new_lap()
        self._write()

    # ------------------------------------------------------------------ driver
    def _speed_profile(self) -> np.ndarray:
        tr, c = self.track, Car
        n = len(tr.kappa)
        mu = tr.mu_dry * 0.95                     # the driver plans for dry grip everywhere
        q = 0.5 * c.rho * c.ClA / c.m
        v = np.empty(n)
        for i in range(n):
            k = abs(tr.kappa[i])
            den = k - mu * q
            v[i] = 85.0 if den <= 1e-6 else min(85.0, math.sqrt(mu * G / den))
        a_b = c.brake_g * G * 0.85
        for _ in range(2):                         # braking zones, around the loop twice
            for i in range(n - 1, -1, -1):
                j = (i + 1) % n
                v[i] = min(v[i], math.sqrt(v[j] ** 2 + 2 * a_b * tr.ds))
        return v

    def _new_lap(self) -> None:
        self.pace = self.rng.uniform(*self.pace_range)
        self.ramp = self.rng.uniform(*self.ramp_range)

    def _driver(self, dt: float) -> None:
        tr, c = self.track, Car
        look = self.s + max(self.vx, 5.0) * 0.35
        vt = self.pace * float(self.vprof[tr.idx(look)])
        v_now = self.pace * float(self.vprof[tr.idx(self.s)])
        vt = min(vt, v_now + 3.0)
        # steering: curvature feed-forward + path error + yaw damping (catches a slide, partly)
        kff = tr.k(self.s + 0.25 * max(self.vx, 5.0))
        target = (c.a + c.b) * kff * 1.08 - 1.0 * self.epsi - (1.8 / max(self.vx, 10.0)) * self.ey \
            - 0.05 * (self.r - self.vx * tr.k(self.s))
        target = max(-0.5, min(0.5, target))
        self.delta += max(-6.0 * dt, min(6.0 * dt, target - self.delta))
        # pedals
        if self.vx > vt + 0.8:
            self.brake = min(1.0, (self.vx - vt) / 4.0 + 0.3)
            want = 0.0
        else:
            self.brake = 0.0
            want = 1.0 if self.vx < vt - 1.5 else max(0.0, min(1.0, 0.35 + 0.4 * (vt - self.vx)))
        step = self.ramp * dt
        self.driver_thr = min(want, self.driver_thr + step) if want > self.driver_thr else max(want, self.driver_thr - 4 * step)
        # gears
        rpm = self._rpm()
        if self.t - self.shift_t > 0.35:
            if rpm > 8300 and self.gear < 6:
                self.gear += 1
                self.shift_t = self.t
            elif self.gear > 1 and rpm * c.ratios[self.gear - 2] / c.ratios[self.gear - 1] < 7600 and rpm < 4800:
                self.gear -= 1
                self.shift_t = self.t

    def _rpm(self) -> float:
        return max(1500.0, self.w * Car.ratios[self.gear - 1] * 60.0 / (2 * math.pi))

    # ------------------------------------------------------------------ physics
    def _rear_fx(self, w: float, alpha_t: float, fz: float, mu: float) -> tuple[float, float, float]:
        kap = (w * Car.Rr - self.vx) / max(abs(self.vx), 3.0)
        kap = max(kap, -0.95)
        sx = kap / (1.0 + kap)
        sy = alpha_t / (1.0 + kap)
        sig = math.hypot(sx, sy)
        if sig < 1e-9:
            return 0.0, 0.0, kap
        F = mu * fz * _mf(sig, Car.B, Car.C)
        return F * sx / sig, -F * sy / sig, kap

    def _step(self, dt: float) -> None:
        c, tr = Car, self.track
        self._driver(dt)
        thr = self.applied if self.external else self.driver_thr
        if self.brake > 0:
            thr = 0.0
        mu = tr.mu(self.s)
        vx = max(self.vx, 1.0)
        L = c.a + c.b
        q = 0.5 * c.rho * vx * vx
        df = c.ClA * q
        fzf = c.m * G * c.b / L - c.m * self.ax * c.h / L + c.df_front * df
        fzr = c.m * G * c.a / L + c.m * self.ax * c.h / L + (1 - c.df_front) * df
        fzf, fzr = max(fzf, 500.0), max(fzr, 500.0)
        # front axle: lateral (+ braking)
        af = math.atan2(self.vy + c.a * self.r, vx) - self.delta
        fyf = -mu * fzf * _mf(math.tan(af), c.B, c.C)
        fxf = 0.0
        if self.brake > 0:
            fxf = -min(self.brake * c.brake_g * c.m * G * c.brake_front, 0.95 * mu * fzf)
            fyf *= math.sqrt(max(0.0, 1.0 - (fxf / (mu * fzf)) ** 2))
        # rear axle: combined slip with the wheel's spin
        ar_t = (self.vy - c.b * self.r) / vx
        ratio = c.ratios[self.gear - 1]
        I = c.Iw + c.Ie * ratio ** 2
        if self.brake > 0:                        # ABS-like: the rear wheel held at -5 % slip
            self.w = self.vx * 0.95 / c.Rr
            fxr0, fyr, kap = self._rear_fx(self.w, ar_t, fzr, mu)
            fxr = -min(self.brake * c.brake_g * c.m * G * (1 - c.brake_front), abs(fxr0))
        else:
            cut = self.t - self.shift_t < 0.06
            rpm = self._rpm()
            te = c.engine_torque(rpm) * thr if not cut else 0.0
            if thr < 0.02:
                te = -25.0 - 0.004 * rpm             # engine braking
            T = c.eta * ratio * te
            fxr, fyr, kap = self._rear_fx(self.w, ar_t, fzr, mu)
            dw = 1e-3 * max(self.w, 1.0)
            fx2, _, _ = self._rear_fx(self.w + dw, ar_t, fzr, mu)
            kstiff = max((fx2 - fxr) / dw, 0.0)
            self.w = max(0.0, self.w + dt * (T - fxr * c.Rr) / (I + dt * kstiff * c.Rr))
            if self._rpm() > c.rpm_limit + 200:
                self.w = (c.rpm_limit + 200) * 2 * math.pi / 60.0 / ratio
        self.kappa_r = kap
        drag = c.CdA * q * (1 if self.vx > 0 else -1)
        cd, sd = math.cos(self.delta), math.sin(self.delta)
        fx = fxr + fxf * cd - fyf * sd - drag
        fy = fyr + fyf * cd + fxf * sd
        mz = c.a * (fyf * cd + fxf * sd) - c.b * fyr
        dvx = fx / c.m + self.vy * self.r
        dvy = fy / c.m - self.vx * self.r
        self.ax = fx / c.m / 1.0
        self.ay = fy / c.m
        self.vx += dt * dvx
        self.vy += dt * dvy
        self.r += dt * mz / c.Iz
        k = tr.k(self.s)
        sdot = (self.vx * math.cos(self.epsi) - self.vy * math.sin(self.epsi)) / max(1.0 - k * self.ey, 0.2)
        self.ey += dt * (self.vx * math.sin(self.epsi) + self.vy * math.cos(self.epsi))
        self.epsi += dt * (self.r - k * sdot)
        self.s += dt * sdot
        self.t += dt
        self.lap_t += dt
        # incidents
        beta = math.atan2(self.vy, max(self.vx, 0.1))
        if abs(beta) > math.radians(60) or abs(self.ey) > 7.0 or abs(self.epsi) > 1.2 or self.vx < 2.0:
            self.last_incident = dict(s=round(self.s, 1), vx=round(self.vx, 1), beta_deg=round(math.degrees(beta), 1),
                                      offset=round(self.ey, 2), gear=self.gear, throttle=round(thr, 2),
                                      brake=round(self.brake, 2), mu=round(mu, 2), kappa=round(self.kappa_r, 3))
            self.incidents += 1
            self.lap_incidents += 1
            self.lap_t += INCIDENT_S
            self.ey = self.epsi = self.vy = self.r = 0.0
            self.vx = 12.0
            self.gear = 2
            self.w = self.vx / c.Rr
            self.delta = 0.0
            self.driver_thr = 0.0
            self.ax = 0.0
        if self.s >= tr.length:
            self.s -= tr.length
            self.lap += 1
            self.gr.iLastTime = int(round(self.lap_t * 1000))
            self.gr.isValidLap = 1
            self.last_lap_incidents = self.lap_incidents
            self.lap_t = 0.0
            self.lap_incidents = 0
            self._new_lap()

    def _write(self) -> None:
        ph, gr = self.ph, self.gr
        ph.packetId += 1
        ph.gas = self.applied if self.external else self.driver_thr
        ph.brake = self.brake
        ph.gear = self.gear + 1
        ph.rpms = int(self._rpm())
        ph.steerAngle = self.delta / 0.5
        ph.speedKmh = math.hypot(self.vx, self.vy) * 3.6
        ph.localVelocity[0], ph.localVelocity[1], ph.localVelocity[2] = self.vy, 0.0, self.vx
        ph.accG[0], ph.accG[1], ph.accG[2] = self.ay / G, 0.0, self.ax / G
        wf = self.vx / Car.Rf
        ph.wheelAngularSpeed[0], ph.wheelAngularSpeed[1] = wf, wf
        ph.wheelAngularSpeed[2], ph.wheelAngularSpeed[3] = self.w * 1.002, self.w * 0.998
        ph.localAngularVel[1] = self.r
        ph.slipRatio[2] = ph.slipRatio[3] = self.kappa_r
        gr.packetId += 1
        gr.normalizedCarPosition = self.s / self.track.length
        gr.completedLaps = self.lap
        gr.iCurrentTime = int(self.lap_t * 1000)

    # ------------------------------------------------------------------ the interface the runner uses
    def advance(self) -> None:
        for _ in range(self.sub):
            self._step(self.dt)
        self._write()

    def read(self) -> Telemetry:
        tel = decode(self.ph, self.gr, self.st, self.axes)
        tel.extra["lap_extra"] = dict(incidents=getattr(self, "last_lap_incidents", 0))
        return tel

    def clock(self) -> float:
        return self.t

    # output side (what vJoy is for the game)
    def set(self, value: float) -> None:
        self.external = True
        self.applied = min(max(float(value), 0.0), 1.0)

    def close(self) -> None:
        self.applied = 0.0


class StandInPedal:
    """The scripted driver's throttle pedal."""

    def __init__(self, game: StandIn):
        self.game = game

    def read(self) -> tuple[float, bool]:
        return (0.0 if self.game.brake > 0 else self.game.driver_thr), False


__all__ = ["StandIn", "StandInPedal", "Track", "Car", "LAYOUT", "INCIDENT_S"]
