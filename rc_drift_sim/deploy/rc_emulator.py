"""A stand-in for the real car: the firmware's protocol, console and supervisor on DriftSim physics.

    driftsim-car emulate                          # the car on 127.0.0.1:4210, real time, trigger held
    driftsim-live --car rc --host 127.0.0.1 ...   # then everything runs as with the real car
    driftsim-car emulate --bridge                 # and a USB bridge stand-in: --link espnow:/dev/ttysNNN@115200
    driftsim-car emulate --odom deadwheel         # dead wheels + IMU instead of the OTOS

It answers exactly like ``firmware/driftcar`` (same frames, same console commands, the supervisor's
Python mirror), so the whole host side - link, calibration tools, ``driftsim-drive --car rc`` and the
live learner - can be tried without the car. The car behind it is DriftSim's (``deploy.car_loop.SimCar``:
the training physics, latency and sensor noise) seen through the parts that need calibrating: an
unknown OTOS scale (or dead-wheel radii and gyro gain), hall-sensor distance per pulse, motor strength
and servo travel. Extra console commands drive the emulated world:

    emu rc <steer> <throttle> <aux>   the transmitter (normalized)
    emu deadman 1|0                   the driver holds the trigger whenever the mode is auto / bench (default 1)
    emu lift 1|0                      wheels off the ground (bench calibrations)
    emu push <speed> <seconds> [deg]  push the car by hand: straight ahead, or at an angle (90: to its left)
    emu spin <rad/s> <seconds>        turn the car on the spot by hand (counter-clockwise +)
    emu state                         true speed, sideslip, grip
"""
from __future__ import annotations

import argparse
import math
import select
import socket
import threading
import time

import numpy as np

from ..sim import state as S
from . import rc_protocol as P
from .rc_supervisor import SupInput, SupParams, Supervisor, deadwheel_cg, from_pulse, motor_table, pose_step, to_pulse

TRUE_TX = dict(st=(1500.0, 1960.0, 1040.0), th=(1500.0, 1940.0, 1080.0), aux=(1500.0, 1950.0, 1050.0))


def _default_meta() -> dict:
    """Training settings of the safe-adaptive preset (the car the emulator simulates without --model)."""
    from ..rl.catalog import build_configs
    from ..rl.presets import preset_body
    cfg, _, _, errors = build_configs(preset_body("safe-adaptive"))
    if errors:
        raise RuntimeError(errors)
    return dict(training=dict(env=cfg.to_dict()))


class CarEmulator:
    def __init__(self, meta: dict | None = None, port: int = P.PORT, bind: str = "127.0.0.1", grip: float | None = None,
                 seed: int = 0, deadman: bool = True, lockstep: bool = False, otos_scale: float = 1.04,
                 true_mpp: float = 0.0123, motor_gain: float = 1.25, steer_gain: float = 1.1, calibrated: bool = False,
                 odom: str = "otos", dw_radius: tuple[float, float] = (0.0207, 0.0193), gyro_gain: float = 1.03,
                 dw_pos: tuple[float, float] = (0.03, -0.05), dw_dir: tuple[float, float] = (1.0, -1.0), receiver: bool = True):
        """``otos_scale`` .. ``steer_gain``: the emulated car's true (hidden) sensor and actuator errors.
        ``odom``: "otos" or "deadwheel" (two dead wheels + an IMU: true rolling radii ``dw_radius`` (m), gyro
        gain ``gyro_gain``, wheel A's lateral and wheel B's longitudinal offset ``dw_pos`` from the CG (m), the
        sign each encoder counts in when its wheel rolls forward / to the left ``dw_dir``).
        ``calibrated``: start with the parameters a perfect calibration would find (else the defaults).
        ``receiver`` False: no receiver on the car (use_rc 0); the host's virtual transmitter drives it."""
        from .car_loop import SimCar
        self.meta = meta or _default_meta()
        self.car = SimCar(self.meta, grip=grip, seed=seed)
        self.car.env.reset(seed=seed)
        self.v0 = 9.3                              # no-load rear wheel speed at throttle 1 (trained motor)
        self.params = {k: float(v) for k, v in P.PARAM_DEFAULTS.items()}
        self.sup = Supervisor()
        self.otos_scale, self.true_mpp, self.motor_gain, self.steer_gain = otos_scale, true_mpp, motor_gain, steer_gain
        if odom not in ("otos", "deadwheel"):
            raise ValueError("odom must be otos or deadwheel")
        self.odom, self.dw_radius, self.gyro_gain, self.dw_pos = odom, tuple(dw_radius), gyro_gain, tuple(dw_pos)
        self.dw_dir = tuple(dw_dir)
        self.channel = 1
        self.vrc: tuple[float, float, float, int] | None = None   # the host's virtual transmitter (use_rc 0)
        self.vrc_ms = -10**9
        self.dw_pose = [0.0, 0.0, 0.0]             # the dead wheels' own pose estimate (as the firmware integrates it)
        self.spin: tuple[float, int] | None = None   # (rad/s, ticks left): turned on the spot by hand
        self.lockstep = lockstep
        if calibrated:
            self.params.update(self.true_calibration())
        if not receiver:
            self.params["use_rc"] = 0.0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((bind, port))
        self.port = self.sock.getsockname()[1]
        self.host = None
        self.host_seen = -1e9
        self.seq = 0
        self.k = 0                                  # ticks
        self.rc = [0.0, 0.0, 1.0]                  # transmitter: wheel, trigger, aux switch (normalized)
        self.hold = deadman                        # the emulated driver holds the trigger whenever the mode is not manual
        self.lift = False
        self.lift_w = 0.0
        self.push: tuple[float, int, float] | None = None   # (speed, ticks left, direction from the nose, rad)
        self.pos = np.zeros(2)
        self.origin = np.zeros(2)                  # where the OTOS tracking was last reset
        self.pushed = np.zeros(2)                  # how far the car was pushed by hand (on top of the physics)
        self.heading = 0.0
        self.turned = 0.0                          # how far the car was turned by hand (on top of the physics)
        self.out = None
        self.last_in: SupInput | None = None
        self.sent: dict[int, float] = {}
        self.rtt = 0.0
        self._stop = threading.Event()
        self.thread: threading.Thread | None = None

    def true_calibration(self) -> dict:
        st, th, aux = TRUE_TX["st"], TRUE_TX["th"], TRUE_TX["aux"]
        out = dict(rc_st_center=st[0], rc_st_left=st[1], rc_st_right=st[2], rc_th_neutral=th[0], rc_th_fwd=th[1],
                   rc_th_rev=th[2], rc_aux_on=aux[1], rc_aux_off=aux[2], esc_neutral=th[0], esc_fwd=th[1], esc_rev=th[2],
                   servo_left=1500.0 + 400.0 / self.steer_gain, servo_right=1500.0 - 400.0 / self.steer_gain,
                   otos_linear=1.0 / self.otos_scale, wheel_mpp=self.true_mpp, calibrated=float(P.CAL_REQUIRED | P.CAL_ESC),
                   dw_a_r=self.dw_radius[0], dw_b_r=self.dw_radius[1], gyro_scale=1.0 / self.gyro_gain,
                   dw_a_y=self.dw_pos[0], dw_b_x=self.dw_pos[1], dw_a_dir=self.dw_dir[0], dw_b_dir=self.dw_dir[1])
        out.update({f"lut{k}": min(1.0, u / self.motor_gain) for k, u in enumerate(P.LUT_KNOTS)})
        return out

    # ------------------------------------------------------------- clock
    def now_ms(self) -> int:
        return self.k * 20 if self.lockstep else int(time.perf_counter() * 1000)

    def sup_params(self) -> SupParams:
        p = self.params
        return SupParams(enable_thr=p["enable_thr"], override_thr=p["override_thr"], use_aux=int(p["use_aux"] > 0.5),
                         link_timeout_ms=int(p["link_timeout_ms"]), rc_timeout_ms=int(p["rc_timeout_ms"]),
                         v_hard=p["v_hard"], throttle_limit=p["throttle_limit"])

    # ------------------------------------------------------------- transmitter (through the receiver calibration)
    def rc_pulses(self) -> list[float]:
        th = 0.5 if self.hold and self.sup.mode != P.MODE_MANUAL else self.rc[1]
        return [to_pulse(self.rc[0], *TRUE_TX["st"]), to_pulse(th, *TRUE_TX["th"]), to_pulse(self.rc[2], *TRUE_TX["aux"])]

    def rc_normalized(self) -> tuple[float, float, float]:
        p, us = self.params, self.rc_pulses()
        st = from_pulse(us[0], p["rc_st_center"], p["rc_st_left"], p["rc_st_right"], p["rc_deadband"])
        th = from_pulse(us[1], p["rc_th_neutral"], p["rc_th_fwd"], p["rc_th_rev"], p["rc_deadband"])
        mid = 0.5 * (p["rc_aux_on"] + p["rc_aux_off"])
        return st, th, from_pulse(us[2], mid, p["rc_aux_on"], p["rc_aux_off"], 0.0)

    # ------------------------------------------------------------- actuators -> the simulated car
    def _physics_command(self, o) -> tuple[float, float]:
        p = self.params
        # servo: the pulse the firmware sends, and the road-wheel angle it gives on this car
        us = to_pulse(o.steer, p["servo_center"], p["servo_left"], p["servo_right"])
        steer = self.steer_gain * from_pulse(us, 1500.0, 1900.0, 1100.0, 0.0)
        esc = o.throttle if o.raw else (motor_table(o.throttle, [p[f"lut{k}"] for k in range(8)])
                                        if o.flags & P.F_ENABLED else o.throttle)
        us = to_pulse(esc, p["esc_neutral"], p["esc_fwd"], p["esc_rev"])
        thr = self.motor_gain * from_pulse(us, *TRUE_TX["th"], 0.0)   # the ESC was set up with the transmitter
        return float(np.clip(steer, -1, 1)), float(np.clip(thr, -1, 1))

    def tick(self) -> None:
        dt = 0.02
        if self.out is not None:
            steer, thr = self._physics_command(self.out)
            if self.lift:
                self.lift_w += (self.v0 * max(thr, 0.0) - self.lift_w) * dt / 0.15
            elif self.push is None and self.spin is None:
                self.car.write(steer, thr)
                self.car.advance()
        by_hand = self.lift or self.push is not None or self.spin is not None
        s = self.car.read() if not by_hand else None
        tr = self.car.truth()
        if self.push is not None:
            v, left, ang = self.push
            vx, vy, r, ax, ay, w = v * math.cos(ang), v * math.sin(ang), 0.0, 0.0, 0.0, v * math.cos(ang)
            self.pushed += dt * v * np.array([math.cos(self.heading + ang), math.sin(self.heading + ang)])
            self.pos = np.array([tr["x"], tr["y"]]) + self.pushed
            self.push = (v, left - 1, ang) if left > 1 else None
        elif self.spin is not None:
            rate, left = self.spin
            vx = vy = ax = ay = w = 0.0
            r = rate
            self.turned += rate * dt
            self.heading += rate * dt
            self.spin = (rate, left - 1) if left > 1 else None
        elif self.lift:
            vx = vy = r = ax = ay = 0.0
            w = self.lift_w
        else:
            vx, vy, r, ax, ay = s["vel_x"], s["vel_y"], s["gyro_z"], s["accel_x"], s["accel_y"]
            w = 0.5 * (s["wheel_rl"] + s["wheel_rr"])
            self.pos = np.array([tr["x"], tr["y"]]) + self.pushed
            self.heading = float(self.car.env.state[0][S.YAW]) + self.turned
        p = self.params
        hdg = self.heading
        if self.odom == "deadwheel":
            vx, vy, r = self._deadwheels(vx, vy, r, dt)
            px, py, hdg = self.dw_pose
        else:
            k = self.otos_scale * p["otos_linear"]
            vx, vy, ax, ay = k * vx, k * vy, k * ax, k * ay
            px, py = k * (self.pos - self.origin)
        w *= p["wheel_mpp"] / self.true_mpp
        st, th, aux = self.rc_normalized()
        rc_ok, hold = 1, -1
        if p["use_rc"] < 0.5:                  # no receiver: the host's virtual transmitter, as the firmware does
            rc_ok = int(self.vrc is not None and self.now_ms() - self.vrc_ms <= p["rc_timeout_ms"])
            st, th, aux = (max(-1.0, min(1.0, x)) for x in self.vrc[:3]) if rc_ok else (0.0, 0.0, -1.0)
            hold = int(bool(rc_ok and self.vrc[3]))
        inp = SupInput(now_ms=self.now_ms(), rc_ok=rc_ok, rc_steer=st, rc_throttle=th, rc_aux=aux, sensors_ok=1,
                       speed=math.hypot(vx, vy), hold=hold)
        self.last_in = inp
        self.out = self.sup.update(self.sup_params(), inp)
        self.k += 1
        self.seq += 1
        t = P.Telemetry(self.seq, (self.k * 20000 if self.lockstep else int(time.perf_counter() * 1e6)) & 0xFFFFFFFF,
                        r, ax, ay, vx, vy, w, float(px), float(py), hdg, st, th, aux, self.out.steer,
                        self.out.throttle, 7.4, self.sup.cmd_ref, self.out.flags, self.sup.mode, self.out.reason, 300,
                        min((self.now_ms() - self.sup.cmd_ms) & 0xFFFFFFFF, 65534) if self.sup.have_cmd else 65535,
                        min(int(self.rtt * 1e4), 65535))
        self.sent[self.seq] = time.perf_counter()
        self.sent.pop(self.seq - 64, None)
        self._send(P.TELEMETRY, self.seq, t.payload())

    def _deadwheels(self, vx: float, vy: float, r: float, dt: float) -> tuple[float, float, float]:
        """What the firmware's dead-wheel odometry reports for the true CG motion (vx, vy, r): each wheel
        rolls at its contact point's speed, scaled by the radius the firmware believes over the true one."""
        p, ya, xb = self.params, self.dw_pos[0], self.dw_pos[1]
        sa = self.dw_dir[0] * (1.0 if p["dw_a_dir"] >= 0 else -1.0)
        sb = self.dw_dir[1] * (1.0 if p["dw_b_dir"] >= 0 else -1.0)
        va = sa * (vx - r * ya) * p["dw_a_r"] / self.dw_radius[0]
        vb = sb * (vy + r * xb) * p["dw_b_r"] / self.dw_radius[1]
        rm = r * self.gyro_gain * p["gyro_scale"] * (-1.0 if p["imu_flip"] > 0.5 else 1.0)
        ex, ey = deadwheel_cg(va, vb, rm, p["dw_a_y"], p["dw_b_x"])
        self.dw_pose = pose_step(self.dw_pose, ex, ey, rm, dt)
        return ex, ey, rm

    # ------------------------------------------------------------- link
    def _send(self, kind: int, seq: int, payload: bytes) -> None:
        if self.host is not None and time.perf_counter() - self.host_seen < 2.0:
            self.sock.sendto(P.pack(kind, seq, payload), self.host)

    def reply(self, line: str) -> None:
        self._send(P.TEXT, 0, line.encode()[:P.TEXT_MAX])

    def handle(self, data: bytes, addr) -> bool:
        """Handle one frame; True if it was a command answering the latest telemetry."""
        got = P.unpack(data)
        if got is None:
            return False
        kind, _, payload = got
        self.host, self.host_seen = addr, time.perf_counter()
        if kind == P.COMMAND and len(payload) == P.COMMAND_FMT.size:
            ref, steer, thr, ck = P.decode_command(payload)
            if ref in self.sent:
                self.rtt = time.perf_counter() - self.sent[ref]
            self.sup.command(self.now_ms(), ref, steer, thr, ck)
            if self.last_in is not None:
                self.last_in.now_ms = self.now_ms()
                self.out = self.sup.update(self.sup_params(), self.last_in)
            return ref == self.seq
        if kind == P.VRC and len(payload) == P.VRC_FMT.size:
            v = P.decode_vrc(payload)
            if all(math.isfinite(x) for x in v[:3]):
                self.vrc, self.vrc_ms = v, self.now_ms()
            return False
        if kind == P.TEXT:
            self.console(payload.decode("utf-8", "replace"))
        return False

    def console(self, line: str) -> None:
        a = line.split()
        if not a:
            return
        cmd, p = a[0], self.params
        if cmd == "ping":
            self.reply("ok pong")
        elif cmd == "info":
            od = "odom=deadwheel imu=emulated enc_a=0x36 enc_b=0x40" if self.odom == "deadwheel" else "odom=otos"
            self.reply(f"ok driftcar emulator {od} link=udp ch=1 mode={self.sup.mode} seq={self.seq}")
        elif cmd == "enc":
            self.reply("ok enc a 0 ok b 0 ok fails 0 0 imu emulated fails 0 samples 0 bias 0" if self.odom == "deadwheel"
                       else "err raw readings are for the dead wheels (odom=otos)")
        elif cmd == "link" and len(a) == 1:
            self.reply(f"ok link udp ch={self.channel} host=127.0.0.1 alive=1 (emulated)")
        elif cmd == "link":                       # as the firmware on Wi-Fi: saved for the next boot
            if a[1] == "espnow" and len(a) > 2 and a[2].isdigit() and 1 <= int(a[2]) <= 13:
                self.channel = int(a[2])
                self.reply(f"ok link espnow ch={self.channel} saved, reboot to use it")
            elif a[1] == "espnow" and len(a) == 2:
                self.reply(f"ok link espnow ch={self.channel} saved, reboot to use it")
            elif a[1] in ("ap", "sta") and (a[1] == "ap" or len(a) > 3):
                self.reply(f"ok link {a[1]} {a[2] if len(a) > 2 else 'driftcar'} saved, reboot to use it")
            else:
                self.reply("err link espnow [channel] | ap [ssid password] | sta <ssid> <password>")
        elif cmd == "pair":
            self.reply(f"ok pair {a[1]}" if len(a) > 1 else "err pair <bridge mac>|any")
        elif cmd == "rc":
            us = self.rc_pulses()
            self.reply(f"ok rc {us[0]:.0f} {us[1]:.0f} {us[2]:.0f} 5 5 5")
        elif cmd == "list":
            if self.sup.mode != P.MODE_MANUAL:
                self.reply("err switch to mode manual first")
                return
            for name, v in p.items():
                self.reply(f"p {name} {v:.6g} {P.PARAM_DEFAULTS[name]:.6g} (emulated)")
            self.reply(f"ok {len(p)}")
        elif cmd == "get" and len(a) > 1:
            self.reply(f"ok {a[1]} {p[a[1]]:.6g}" if a[1] in p else f"err unknown param {a[1]}")
        elif cmd == "set" and len(a) > 2:
            if a[1] not in p:
                self.reply(f"err unknown param {a[1]}")
            elif self.sup.mode != P.MODE_MANUAL:
                self.reply("err switch to mode manual first")
            else:
                p[a[1]] = float(a[2])
                self.reply(f"ok {a[1]} {p[a[1]]:.6g}")
        elif cmd == "save":
            self.reply("ok saved")
        elif cmd == "defaults":
            self.params = {k: float(v) for k, v in P.PARAM_DEFAULTS.items()}
            self.reply("ok defaults (not saved)")
        elif cmd == "mode" and len(a) > 1 and a[1] in P.MODES:
            self.sup.set_mode(P.MODES[a[1]])
            self.reply(f"ok mode {a[1]}")
        elif cmd in ("otos_cal", "otos_reset", "imu_cal", "odom_reset"):
            self.origin = self.pos.copy()
            self.dw_pose = [0.0, 0.0, 0.0]
            self.reply("ok imu calibrated" if cmd.endswith("cal") else "ok tracking reset")
        elif cmd == "emu" and len(a) > 1:
            self.emu(a[1:])
        else:
            self.reply(f"err unknown command {cmd}")

    def emu(self, a: list[str]) -> None:
        if a[0] == "rc" and len(a) >= 3:
            self.rc = [float(a[1]), float(a[2]), float(a[3]) if len(a) > 3 else self.rc[2]]
        elif a[0] == "deadman" and len(a) > 1:
            self.hold = a[1] == "1"
        elif a[0] == "lift" and len(a) > 1:
            self.lift, self.lift_w = a[1] == "1", 0.0
        elif a[0] == "push" and len(a) > 2:
            self.push = (float(a[1]), max(1, int(round(float(a[2]) / 0.02))), math.radians(float(a[3])) if len(a) > 3 else 0.0)
        elif a[0] == "spin" and len(a) > 2:
            self.spin = (float(a[1]), max(1, int(round(float(a[2]) / 0.02))))
        elif a[0] == "state":
            tr = self.car.truth()
            self.reply(f"ok state speed {tr['speed']:.3f} beta {tr['beta_deg']:.1f} grip {tr['grip_true']:.3f} "
                       f"x {tr['x']:.2f} y {tr['y']:.2f}")
            return
        else:
            self.reply("err emu rc|deadman|lift|push|spin|state")
            return
        self.reply("ok " + " ".join(a))

    # ------------------------------------------------------------- loop
    def run(self, seconds: float | None = None) -> None:
        """Serve until ``stop()`` (or ``seconds``). Real time: a tick every 20 ms. Lockstep: the next tick
        as soon as the host answers the last telemetry (or after 20 ms of silence) - faster than real time."""
        t_end = None if seconds is None else time.perf_counter() + seconds
        next_tick = time.perf_counter()
        answered = True
        while not self._stop.is_set() and (t_end is None or time.perf_counter() < t_end):
            now = time.perf_counter()
            due = next_tick <= now or (self.lockstep and answered)
            if due:
                self.tick()
                answered = False
                next_tick = max(next_tick + 0.02, now) if not self.lockstep else now + 0.02
                continue
            r, _, _ = select.select([self.sock], [], [], max(0.0, next_tick - now))
            if r:
                data, addr = self.sock.recvfrom(2048)
                answered = self.handle(data, addr) or answered

    def start(self) -> "CarEmulator":
        self.thread = threading.Thread(target=self.run, daemon=True, name="car-emulator")
        self.thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        self.sock.close()


def _serve(meta: dict | None, ports, kw: dict) -> None:
    import gc
    emu = CarEmulator(meta, port=0, **kw)
    ports.put(emu.port)
    gc.collect()
    gc.freeze()                       # fewer collector pauses in the 50 Hz tick
    emu.run()


def start_process(meta: dict | None = None, **kw):
    """The emulator in its own process (its physics then never competes with the host's loop for the
    GIL, as on the real car): returns (process, port); ``process.terminate()`` stops it."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    ports = ctx.Queue()
    proc = ctx.Process(target=_serve, args=(meta, ports, kw), daemon=True, name="car-emulator")
    proc.start()
    return proc, int(ports.get(timeout=120))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="driftsim-car emulate", description="Emulate the DriftCar on DriftSim physics.")
    ap.add_argument("--model", default=None, help="exported policy (its training car and randomization); default safe-adaptive")
    ap.add_argument("--port", type=int, default=P.PORT)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--grip", type=float, default=None, help="surface grip multiplier (default: random as trained)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--released", action="store_true", help="start with the trigger released (dead-man off)")
    ap.add_argument("--lockstep", action="store_true", help="tick when the host answers (faster than real time)")
    ap.add_argument("--uncalibrated", action="store_true", help="start with the default parameters (to try driftsim-car calibrate)")
    ap.add_argument("--odom", default="otos", choices=["otos", "deadwheel"], help="the car's odometry sensor")
    ap.add_argument("--bridge", action="store_true", help="also emulate the USB ESP-NOW bridge (a pseudo-terminal)")
    ap.add_argument("--no-receiver", action="store_true", help="no receiver on the car (use_rc 0): the laptop's "
                    "virtual transmitter (driftsim-live's Drive panel) drives it")
    a = ap.parse_args(argv)
    meta = None
    if a.model:
        from .runtime import PolicyRuntime
        meta = PolicyRuntime(a.model).meta
    emu = CarEmulator(meta, port=a.port, bind=a.bind, grip=a.grip, seed=a.seed, deadman=not a.released,
                      lockstep=a.lockstep, calibrated=not a.uncalibrated, odom=a.odom,
                      receiver=not a.no_receiver)
    print(f"emulated DriftCar ({a.odom}) on {a.bind}:{emu.port} ({'lockstep' if a.lockstep else 'real time'}); "
          "Ctrl-C stops", flush=True)
    bridge = None
    if a.bridge:
        from .rc_link import BridgeEmulator
        bridge = BridgeEmulator(emu.port).start()
        print(f"emulated ESP-NOW bridge on {bridge.path}: use --link {bridge.spec}", flush=True)
    try:
        emu.run()
    except KeyboardInterrupt:
        pass
    finally:
        if bridge is not None:
            bridge.stop()
    return 0


__all__ = ["CarEmulator", "start_process", "main"]
