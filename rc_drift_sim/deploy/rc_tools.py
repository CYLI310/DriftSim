"""``driftsim-car``: set up the real car - connect, check every sensor's sign, calibrate, emulate.

    driftsim-car info                      # firmware, link, odometry sensors, mode, calibrations
    driftsim-car monitor                   # live readings, 5 lines a second
    driftsim-car check                     # guided: each sensor and the transmitter, sign by sign
    driftsim-car calibrate rc              # transmitter centre / end points (and the ESC's)
    driftsim-car calibrate steer           # servo centre and the trained lock each side
    driftsim-car calibrate odom            # the odometry: OTOS scale, or dead-wheel radii + gyro scale
    driftsim-car calibrate wheel           # hall sensor distance per pulse, pushing the car
    driftsim-car calibrate motor           # wheels up: ESC fraction -> rear wheel speed table
    driftsim-car calibrate steer-drive     # on the floor: slow circles, steering gain against DriftSim
    driftsim-car params | set NAME VALUE | save | latency | reboot
    driftsim-car forward [thr] [s] [steer] # wiring test: wheels up, trigger held: a raw forward command
    driftsim-car receiver off|on           # no receiver on the car: the laptop is the transmitter (use_rc 0)
    driftsim-car enc [seconds]             # dead wheels: raw encoder angles and magnet status
    driftsim-car link                      # the radio link: state and counters (car and bridge)
    driftsim-car link channel N            # move the car and the bridge to Wi-Fi channel N (1-13)
    driftsim-car link espnow|ap|sta ...    # the car's link for the next boot (see docs/REAL_CAR.md)
    driftsim-car pair <bridge mac>|any     # the car answers only that bridge (any: whichever talks first)
    driftsim-car bridge [command]          # the USB bridge alone (info, stats, channel N, peer MAC|any, ...)
    driftsim-car emulate                   # the car emulator (deploy.rc_emulator)

How the laptop reaches the car: ``--link auto`` (the default) uses the ESP-NOW bridge on USB if one is
plugged in, else the car's Wi-Fi access point; ``--link espnow[:/dev/cu.usbmodemXXXX]``, ``--link udp``
or ``--host <ip>`` choose. Calibrations save to the car's flash and set its ``calibrated`` bits;
``driftsim-drive --car rc`` and ``driftsim-live --car rc`` refuse to drive until rc, steer, odom, wheel and
motor are done.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Callable

import numpy as np

from . import rc_protocol as P
import contextlib

from .rc_car import CarError, CarLink, VirtualTransmitter, open_link, uses_receiver

Ask = Callable[[str], str]


@contextlib.contextmanager
def _trigger(link: CarLink, say=print):
    """The dead-man for a bounded test: on a car without a receiver (use_rc 0) the laptop holds it for the
    duration (Ctrl-C lets go); with a receiver the person holds the trigger and this does nothing."""
    if uses_receiver(link):
        yield None
        return
    say("  (no receiver: the laptop holds the dead-man for this test; Ctrl-C stops the car)")
    with VirtualTransmitter(link) as vt:
        vt.pin(0.0, 0.0, hold=True)
        time.sleep(0.1)
        yield vt


def _hold_prompt(link: CarLink) -> str:
    return "hold the trigger forward (dead-man) and press Enter" if uses_receiver(link) else "press Enter"


def _mark(link: CarLink, bit: int) -> None:
    link.set("calibrated", float(int(link.get("calibrated")) | bit))
    link.save()


def _collect(link: CarLink, seconds: float) -> list[P.Telemetry]:
    out, end, seq = [], time.perf_counter() + seconds, None
    while time.perf_counter() < end:
        t = link.wait_telemetry(seq, timeout=0.3)
        if t is not None:
            out.append(t)
            seq = t.seq
    return out


def _rc_mean(link: CarLink, n: int = 8) -> list[float]:
    vals = []
    for _ in range(n):
        us, age = link.rc_raw()
        vals.append([u if a < 200 else np.nan for u, a in zip(us, age)])
        time.sleep(0.03)
    return list(np.nanmean(np.array(vals, dtype=float), axis=0)) if vals else [np.nan] * 3


# ------------------------------------------------------------------ transmitter
def calibrate_rc(link: CarLink, ask: Ask = input, say=print) -> dict:
    if not uses_receiver(link):
        raise CarError("this car has no receiver (use_rc 0): nothing to calibrate; the laptop is the transmitter")
    link.mode("manual")
    say("Receiver calibration. Turn the transmitter on; the car's wheels can stay on the floor (the motor follows the trigger).")
    ask("Leave the wheel and the trigger centred, then press Enter ")
    c = _rc_mean(link)
    ask("Turn the wheel fully LEFT and hold it, Enter ")
    left = _rc_mean(link)[0]
    ask("Turn the wheel fully RIGHT and hold it, Enter ")
    right = _rc_mean(link)[0]
    ask("Pull the trigger fully FORWARD - lift the car first! - and hold it, Enter ")
    fwd = _rc_mean(link)[1]
    ask("Push the trigger fully to BRAKE / reverse and hold it, Enter ")
    rev = _rc_mean(link)[1]
    vals = dict(rc_st_center=c[0], rc_st_left=left, rc_st_right=right, rc_th_neutral=c[1], rc_th_fwd=fwd, rc_th_rev=rev)
    if any(not np.isfinite(v) for v in vals.values()):
        raise CarError("no receiver pulses on the steering or throttle input: check the wiring (CH1 -> D2, CH2 -> D3)")
    for a, b in (("rc_st_left", "rc_st_center"), ("rc_st_right", "rc_st_center"), ("rc_th_fwd", "rc_th_neutral"),
                 ("rc_th_rev", "rc_th_neutral")):
        if abs(vals[a] - vals[b]) < 150:
            raise CarError(f"{a} ({vals[a]:.0f} us) is too close to {b} ({vals[b]:.0f} us): move the stick all the way")
    if ask("Is there an aux switch (CH3 -> D8) to enable autonomy? [y/N] ").strip().lower().startswith("y"):
        ask("Switch it ON, Enter ")
        on = _rc_mean(link)[2]
        ask("Switch it OFF, Enter ")
        off = _rc_mean(link)[2]
        if not (np.isfinite(on) and np.isfinite(off)) or abs(on - off) < 300:
            raise CarError("no clear aux switch signal on D8")
        vals.update(rc_aux_on=on, rc_aux_off=off, use_aux=1)
    else:
        vals["use_aux"] = 0
    # the ESC keeps seeing what the transmitter sent before (so manual driving feels the same)
    vals.update(esc_neutral=vals["rc_th_neutral"], esc_fwd=vals["rc_th_fwd"], esc_rev=vals["rc_th_rev"])
    for k, v in vals.items():
        link.set(k, round(float(v), 1))
    _mark(link, P.CAL_RC | P.CAL_ESC)
    say("saved: " + ", ".join(f"{k} {v:.0f}" for k, v in vals.items()))
    return vals


# ------------------------------------------------------------------ servo
def _trim(link: CarLink, name: str, prompt: str, ask: Ask, say) -> float:
    v = link.get(name)
    say(prompt)
    say("  type + / - (5 us), ++ / -- (25 us) or a pulse in us; Enter when it is right")
    while True:
        s = ask(f"  {name} = {v:.0f} us > ").strip()
        if not s:
            return v
        step = {"+": 5, "-": -5, "++": 25, "--": -25}.get(s)
        try:
            v = v + step if step is not None else float(s)
        except ValueError:
            say("  ?")
            continue
        v = link.set(name, min(max(v, 900.0), 2100.0))


def calibrate_steer(link: CarLink, steer_deg: float = 35.0, wheelbase: float = 0.257, ask: Ask = input, say=print) -> dict:
    link.mode("manual")
    say(f"Steering calibration: steer +1 / -1 must give the trained {steer_deg:.0f} deg road-wheel angle each side "
        f"(at that lock the car rolls slowly around a {wheelbase / math.tan(math.radians(steer_deg)):.2f} m radius, "
        "rear-axle centre). The servo follows the transmitter wheel now.")
    out = dict(servo_center=_trim(link, "servo_center", "Wheel centred: trim until the front wheels point straight ahead.",
                                  ask, say))
    out["servo_left"] = _trim(link, "servo_left", f"Hold the wheel fully LEFT: trim until the wheels turn LEFT by "
                              f"{steer_deg:.0f} deg (if they turn right, the servo is reversed: swap left and right).", ask, say)
    out["servo_right"] = _trim(link, "servo_right", f"Hold the wheel fully RIGHT: trim to {steer_deg:.0f} deg right.", ask, say)
    if (out["servo_left"] - out["servo_center"]) * (out["servo_right"] - out["servo_center"]) >= 0:
        raise CarError("servo_left and servo_right must lie on opposite sides of servo_center")
    _mark(link, P.CAL_STEER)
    return out


# ------------------------------------------------------------------ odometry (OTOS or dead wheels) and hall sensor
def _push(link: CarLink, ask: Ask, say, what: str, how: str = "push it straight (any pace)",
          skippable: bool = False) -> list[P.Telemetry]:
    """Record telemetry while the car is moved by hand; [] if skipped (``skippable``: the answer "s")."""
    reply = ask(f"{what}: put the car at the start, press Enter, then {how}"
                + (" (s + Enter: skip) " if skippable else " "))
    if skippable and (reply or "").strip().lower() == "s":
        return []
    say("  ... recording; press Enter at the end")
    import threading
    rows: list[P.Telemetry] = []
    done = threading.Event()

    def rec():
        seq = None
        while not done.is_set():
            t = link.wait_telemetry(seq, timeout=0.3)
            if t is not None:
                rows.append(t)
                seq = t.seq
    th = threading.Thread(target=rec, daemon=True)
    th.start()
    ask("")
    done.set()
    th.join(timeout=1)
    if len(rows) < 10:
        raise CarError("no telemetry while pushing")
    return rows


def _integrate(rows: list[P.Telemetry], f) -> float:
    total = 0.0
    for a, b in zip(rows, rows[1:]):
        dt = ((b.t_us - a.t_us) & 0xFFFFFFFF) * 1e-6
        if 0 < dt < 0.2:
            total += dt * f(b)
    return total


def calibrate_otos(link: CarLink, length: float | None = None, ask: Ask = input, say=print) -> dict:
    link.mode("manual")
    say("OTOS scale: lay a tape measure (2 m or more) on the floor you will drive on. Keep the car's nose along it.")
    link.text("otos_reset")
    rows = _push(link, ask, say, "Distance")
    d = math.hypot(rows[-1].pos_x - rows[0].pos_x, rows[-1].pos_y - rows[0].pos_y)
    if length is None:
        length = float(ask("  how far did the car move, by the tape (m)? ") or 2.0)
    if d < 0.3:
        raise CarError(f"the OTOS saw only {d:.2f} m: is it 10-27 mm above a floor with some texture?")
    old = link.get("otos_linear")
    new = old * length / d
    if not P.OTOS_SCALAR_RANGE[0] <= new <= P.OTOS_SCALAR_RANGE[1]:
        raise CarError(f"the OTOS read {d:.3f} m for {length:.3f} m (scalar {new:.3f} outside 0.872-1.127): "
                       "check its height above the floor")
    link.set("otos_linear", round(new, 4))
    _mark(link, P.CAL_OTOS)
    say(f"  OTOS read {d:.3f} m for {length:.3f} m: otos_linear {old:.4f} -> {new:.4f}")
    return dict(measured=d, length=length, otos_linear=new)


DW_RADIUS_RANGE = (0.005, 0.06)        # m: omni wheels 10-120 mm across
GYRO_SCALE_RANGE = (0.85, 1.15)


def _wheel_from_push(link: CarLink, name: str, rows: list[P.Telemetry], f, length: float | None, ask: Ask,
                     say) -> tuple[float, float, float]:
    """(measured m, new radius, new direction) for dead wheel ``name`` (a | b) from a push of ``length`` m."""
    d = _integrate(rows, f)
    if length is None:
        length = float(ask("  how far did the car move, by the tape (m)? ") or 1.5)
    if abs(d) < 0.25 * length or abs(d) < 0.1:
        raise CarError(f"dead wheel {name.upper()} measured only {abs(d):.2f} m of {length:.2f} m: does it touch the "
                       "floor and turn freely, is its magnet in place (driftsim-car enc)?")
    r_old, dir_old = link.get(f"dw_{name}_r"), link.get(f"dw_{name}_dir")
    r_new = r_old * length / abs(d)
    dir_new = -dir_old if d < 0 else dir_old
    if not DW_RADIUS_RANGE[0] <= r_new <= DW_RADIUS_RANGE[1]:
        raise CarError(f"dead wheel {name.upper()}: {abs(d):.3f} m measured for {length:.3f} m gives a radius of "
                       f"{r_new * 1000:.1f} mm: is the tape length right, does the wheel slip?")
    link.set(f"dw_{name}_r", round(r_new, 6))
    link.set(f"dw_{name}_dir", dir_new)
    say(f"  wheel {name.upper()} read {abs(d):.3f} m for {length:.3f} m: radius {r_old * 1000:.2f} -> {r_new * 1000:.2f} mm"
        + (f", counting direction reversed (dw_{name}_dir {dir_new:+.0f})" if dir_new != dir_old else ""))
    return d, r_new, dir_new


def calibrate_deadwheels(link: CarLink, length: float | None = None, side: float | None = None, turns: int | None = None,
                         ask: Ask = input, say=print) -> dict:
    """Two dead wheels + an IMU: each wheel's rolling radius and counting direction from a push along a tape
    measure (wheel A forward, wheel B sideways), the gyro's scale and sign from whole turns by hand. Where the
    wheels and the IMU sit is measured with a ruler: driftsim-car set dw_a_y / dw_b_x / imu_x / imu_y (m)."""
    link.mode("manual")
    out: dict = {}
    ask("Dead wheels: put the car on the floor and keep it still (the gyro's zero), Enter ")
    say("  " + link.text("imu_cal", timeout=4.0)[-1])
    ya, xb = link.get("dw_a_y"), link.get("dw_b_x")
    # wheel A: forward. Its own distance is the CG's minus what turning added (vx_cg = v_A + r * ya).
    say("Wheel A: lay a tape measure (1.5 m or more) on the floor; keep the car's nose along it.")
    link.text("odom_reset")
    rows = _push(link, ask, say, "Wheel A", "push it straight FORWARD along the tape")
    out["a_measured"], out["dw_a_r"], out["dw_a_dir"] = _wheel_from_push(
        link, "a", rows, lambda t: t.vel_x - t.gyro_z * ya, length, ask, say)
    # wheel B: sideways to the left (vy_cg = v_B - r * xb)
    say("Wheel B: now with the car ACROSS the tape, slide it sideways to its LEFT along the tape.")
    rows = _push(link, ask, say, "Wheel B", "slide it sideways to its LEFT along the tape", skippable=True)
    if rows:
        out["b_measured"], out["dw_b_r"], out["dw_b_dir"] = _wheel_from_push(
            link, "b", rows, lambda t: t.vel_y + t.gyro_z * xb, side, ask, say)
    else:
        say("  skipped: wheel B keeps dw_b_r and dw_b_dir (check its direction with driftsim-car check)")
    # gyro: whole turns on the spot
    say("Gyro: mark the floor at the car's nose, then turn the car on the spot by hand, COUNTER-CLOCKWISE "
        "(to the left), whole turns, back to the mark.")
    rows = _push(link, ask, say, "Gyro", "turn it counter-clockwise two or more whole turns")
    yaw = _integrate(rows, lambda t: t.gyro_z)
    if abs(yaw) < math.pi:
        raise CarError(f"the gyro saw only {math.degrees(abs(yaw)):.0f} degrees: is the IMU wired and found "
                       "(driftsim-car info)?")
    if turns is None:
        guess = max(1, round(abs(yaw) / (2 * math.pi)))
        turns = int(ask(f"  how many whole turns [{guess}]? ") or guess)
    want = 2 * math.pi * turns
    g_old, flip_old = link.get("gyro_scale"), link.get("imu_flip")
    g_new = g_old * want / abs(yaw)
    if not GYRO_SCALE_RANGE[0] <= g_new <= GYRO_SCALE_RANGE[1]:
        raise CarError(f"the gyro read {math.degrees(abs(yaw)):.0f} degrees for {turns} turns (scale {g_new:.3f}): "
                       "was the count right?")
    flip_new = (0.0 if flip_old > 0.5 else 1.0) if yaw < 0 else flip_old
    link.set("gyro_scale", round(g_new, 5))
    link.set("imu_flip", flip_new)
    say(f"  gyro read {math.degrees(abs(yaw)):.1f} degrees for {turns} turn(s): gyro_scale {g_old:.4f} -> {g_new:.4f}"
        + (f", sign reversed (imu_flip {flip_new:.0f})" if flip_new != flip_old else ""))
    out.update(yaw_measured=yaw, turns=turns, gyro_scale=g_new, imu_flip=flip_new)
    _mark(link, P.CAL_ODOM)
    return out


def calibrate_odom(link: CarLink, length: float | None = None, ask: Ask = input, say=print) -> dict:
    """Whichever odometry the car has (its "info" says): the OTOS or the dead wheels."""
    odom = link.info().get("odom", "otos")
    if odom == "deadwheel":
        return calibrate_deadwheels(link, length, ask=ask, say=say)
    if odom == "otos":
        return calibrate_otos(link, length, ask=ask, say=say)
    raise CarError(f"the car found no odometry sensor (odom={odom}): check the wiring and odom_src")


def calibrate_wheel(link: CarLink, ask: Ask = input, say=print) -> dict:
    link.mode("manual")
    if not int(link.get("calibrated")) & P.CAL_ODOM:
        say("note: calibrate odom first; the wheel distance is measured against the odometry")
    say("Hall sensor: push the car straight by hand for 2 m or more, rear wheels rolling on the floor.")
    rows = _push(link, ask, say, "Wheel distance")
    d_odom = _integrate(rows, lambda t: math.hypot(t.vel_x, t.vel_y))
    d_wheel = _integrate(rows, lambda t: abs(t.wheel_rear))
    if d_wheel < 0.05:
        raise CarError("no hall pulses: check the sensor (D9), the magnets and the gap")
    if d_odom < 0.3:
        raise CarError(f"the car moved only {d_odom:.2f} m (odometry)")
    old = link.get("wheel_mpp")
    new = old * d_odom / d_wheel
    link.set("wheel_mpp", round(new, 6))
    _mark(link, P.CAL_WHEEL)
    say(f"  {d_odom:.3f} m by the odometry, {d_wheel:.3f} m by the wheels: wheel_mpp {old:.5f} -> {new:.5f} m per pulse")
    return dict(d_otos=d_odom, d_odom=d_odom, d_wheel=d_wheel, wheel_mpp=new)


# ------------------------------------------------------------------ motor
def _hold(link: CarLink, steer: float, throttle: float, seconds: float, kind: int = P.CMD_DRIVE,
          say=print) -> list[P.Telemetry]:
    """Answer every telemetry frame with the same command for ``seconds``; returns the frames."""
    rows, end, seq, warned = [], time.perf_counter() + seconds, None, False
    while time.perf_counter() < end:
        t = link.wait_telemetry(seq, timeout=0.3)
        if t is None:
            continue
        seq = t.seq
        link.send_command(t.seq, steer, throttle, kind)
        rows.append(t)
        if t.reason not in (P.R_NONE, P.R_HOST_LOST) and not warned:
            say(f"  the car is not taking commands: {P.REASONS.get(t.reason)} (hold the trigger)")
            warned = True
    return rows


def motor_table_from(f: np.ndarray, w: np.ndarray, v0: float) -> list[float]:
    """ESC fraction per LUT knot so the rear wheels run at u x v0 without load (u = knot)."""
    w = np.maximum.accumulate(np.asarray(w, dtype=float))
    f = np.asarray(f, dtype=float)
    lut = [0.0]
    for u in P.LUT_KNOTS[1:]:
        target = u * v0
        if target <= w[-1] and w[-1] > w[0]:
            lut.append(float(np.interp(target, w, f)))
        else:                                   # beyond the sweep: extend the last slope
            slope = (f[-1] - f[-2]) / max(w[-1] - w[-2], 1e-6)
            lut.append(float(min(1.0, f[-1] + slope * (target - w[-1]))))
    return [round(min(max(x, 0.0), 1.0), 4) for x in np.maximum.accumulate(lut)]


def calibrate_motor(link: CarLink, v0: float = 9.3, ask: Ask = input, say=print, settle_s: float = 1.2) -> dict:
    say(f"Motor table: the policy's throttle u means 'rear wheels at u x {v0:.1f} m/s without load' (the trained motor).")
    ask(f"LIFT THE CAR so the rear wheels spin freely, then {_hold_prompt(link)} ")
    trig = _trigger(link, say)
    trig.__enter__()
    link.mode("bench")
    fs, ws = [], []
    try:
        for f in (0.03, 0.05, 0.07, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6):
            rows = _hold(link, 0.0, f, settle_s, P.CMD_RAW, say)
            tail = [abs(t.wheel_rear) for t in rows[len(rows) // 2:] if t.has(P.F_ENABLED)]
            if not tail:
                raise CarError("the car did not take the bench commands (hold the trigger, check the receiver)")
            fs.append(f)
            ws.append(float(np.mean(tail)))
            say(f"  ESC {f:.2f} -> rear wheels {ws[-1]:.2f} m/s")
            if ws[-1] > 0.85 * v0:
                break
    finally:
        _hold(link, 0.0, 0.0, 0.5, P.CMD_RAW, say)
        link.mode("manual")
        trig.__exit__(None, None, None)
    if max(ws) < 0.5:
        raise CarError("the wheels did not spin up: is the hall sensor working (calibrate wheel) and the ESC armed?")
    lut = motor_table_from(np.array(fs), np.array(ws), v0)
    for k, v in enumerate(lut):
        link.set(f"lut{k}", v)
    _mark(link, P.CAL_MOTOR)
    dead = next((f for f, w in zip(fs, ws) if w > 0.2), None)
    say(f"  motor table {lut} (deadband about ESC {dead})")
    return dict(esc=fs, wheel=ws, lut=lut)


# ------------------------------------------------------------------ steering on the floor
def sim_slow_turn(meta: dict | None, steer: float, throttle: float, seconds: float = 4.0) -> float:
    """Curvature (1/m) DriftSim's trained car drives at these commands from rest (second half mean)."""
    from .car_loop import SimCar
    from .rc_emulator import _default_meta
    car = SimCar(meta or _default_meta(), grip=1.0, seed=0)
    car.noise = {}                                   # the noise-free readings
    car.env.reset(seed=0)
    ks = []
    for k in range(int(seconds / 0.02)):
        car.write(steer, throttle)
        car.advance()
        s = car.read()
        v = math.hypot(s["vel_x"], s["vel_y"])
        if k > seconds / 0.04 and v > 0.2:
            ks.append(s["gyro_z"] / v)
    return float(np.mean(ks)) if ks else float("nan")


def _stop(link: CarLink, seconds: float = 4.0) -> None:
    end, seq = time.perf_counter() + seconds, None
    while time.perf_counter() < end:
        t = link.wait_telemetry(seq, timeout=0.3)
        if t is None:
            continue
        seq = t.seq
        link.send_command(t.seq, 0.0, 0.0)
        if math.hypot(t.vel_x, t.vel_y) < 0.05:
            return


def calibrate_steer_drive(link: CarLink, meta: dict | None = None, steer: float = 0.5, throttle: float = 0.1,
                          seconds: float = 4.0, apply: bool | None = None, ask: Ask = input, say=print) -> dict:
    """Drive slow circles at +-``steer``; find the command at which DriftSim's trained car turns as tightly
    (``gain`` = that command / ``steer``: 1 = the servo matches the training) and offer to scale the servo."""
    say(f"Steering on the floor: the car drives slow circles (steer {steer:+.1f} then {-steer:+.1f}, throttle "
        f"{throttle:.2f}) - about 2 m of free floor around it.")
    ask(("Hold the trigger forward (dead-man) and press Enter; release it to stop at once " if uses_receiver(link)
         else "Press Enter to start; Ctrl-C stops the car at once "))
    res = {}
    with _trigger(link, say):
        link.mode("auto")
        try:
            for s in (steer, -steer):
                _stop(link)
                rows = _hold(link, s, throttle, seconds, P.CMD_DRIVE, say)
                ks = [t.gyro_z / math.hypot(t.vel_x, t.vel_y) for t in rows[len(rows) // 2:]
                      if t.has(P.F_ENABLED) and math.hypot(t.vel_x, t.vel_y) > 0.2]
                res[s] = float(np.mean(ks)) if ks else float("nan")
            _stop(link)
        finally:
            link.mode("manual")
    k_car = 0.5 * (res[steer] - res[-steer])
    if not np.isfinite(k_car):
        raise CarError("the car did not drive the circles (calibrate motor first; hold the trigger)")
    grid = np.array([0.6, 0.8, 1.0, 1.2, 1.4, 1.6]) * steer
    k_sim = np.array([sim_slow_turn(meta, g, throttle, seconds) for g in grid])
    gain = float(np.interp(abs(k_car), k_sim, grid) / steer) if np.all(np.diff(k_sim) > 0) else float("nan")
    say(f"  curvature left {res[steer]:+.2f} / right {res[-steer]:+.2f} 1/m; DriftSim's car turns that tightly at "
        f"steer {gain * steer:.2f}: the servo gives {gain:.2f} x the trained angle")
    out = dict(k_left=res[steer], k_right=res[-steer], k_sim=k_sim.tolist(), gain=gain,
               asymmetry=res[steer] / -res[-steer] if res[-steer] else float("nan"))
    if k_car < 0:
        say("  the car turns the wrong way: swap servo_left and servo_right")
        return out
    if not np.isfinite(gain) or gain >= 1.6 or gain <= 0.6:
        say("  far outside the expected range: redo calibrate steer by eye first")
        return out
    if abs(gain - 1) > 0.04 and (apply if apply is not None else
                                ask("  scale the servo travel to match? [Y/n] ").strip().lower() != "n"):
        c = link.get("servo_center")
        for name in ("servo_left", "servo_right"):
            link.set(name, round(c + (link.get(name) - c) / gain, 1))
        link.save()
        out["scaled"] = True
        say("  servo travel scaled; run it again to confirm")
    return out


# ------------------------------------------------------------------ checks
CHECKS = [
    ("still", "Keep the car still on the floor", None),
    ("yaw", "Turn the car COUNTER-CLOCKWISE (to the left) on the spot by hand", ("gyro_z", 1.0)),
    ("forward", "Push the car FORWARD", ("vel_x", 0.3)),
    ("left", "Slide the car sideways to its LEFT", ("vel_y", 0.3)),
    ("wheels", "Roll the car forward so the rear wheels turn", ("wheel_rear", 0.3)),
    ("rc_steer", "Turn the transmitter wheel LEFT", ("rc_steer", 0.5)),
    ("rc_throttle", "Pull the trigger FORWARD (car lifted!)", ("rc_throttle", 0.5)),
]
FIXES = dict(yaw="flip the OTOS axes: driftsim-car set otos_mirror 1", forward="the OTOS points backwards: set otos_yaw 3.1416",
             left="set otos_mirror 1 (and check otos_yaw)", wheels="the hall sensor gives no pulses: wiring (D9), magnets, gap",
             rc_steer="reverse the steering channel on the transmitter or redo calibrate rc",
             rc_throttle="reverse the throttle channel on the transmitter or redo calibrate rc")
FIXES_DEADWHEEL = dict(FIXES, yaw="the IMU is upside down to the firmware: driftsim-car set imu_flip 1 (or redo calibrate odom)",
                       forward="dead wheel A counts backwards: driftsim-car set dw_a_dir -1 (driftsim-car enc: is it read?)",
                       left="dead wheel B counts backwards: driftsim-car set dw_b_dir -1 (driftsim-car enc: is it read?)")


def check(link: CarLink, ask: Ask = input, say=print, names: list[str] | None = None, timeout: float = 15.0,
          odom: str | None = None) -> dict:
    link.mode("manual")
    if odom is None:
        try:
            odom = link.info().get("odom", "otos")
        except CarError:
            odom = "otos"
    fixes = FIXES_DEADWHEEL if odom == "deadwheel" else FIXES
    if not uses_receiver(link):
        names = [n for n, _, _ in CHECKS if (names is None or n in names) and not n.startswith("rc_")]
    sensor = "dead wheels + IMU" if odom == "deadwheel" else "OTOS"
    results = {}
    for name, prompt, (key, thr) in [(n, p, c or (None, None)) for n, p, c in CHECKS if names is None or n in names]:
        ask(f"{prompt}, Enter ")
        if key is None:
            rows = _collect(link, 1.5)
            if not rows:
                raise CarError("no telemetry")
            g = abs(float(np.mean([t.gyro_z for t in rows])))      # means: a still car reads zero but for noise
            v = math.hypot(np.mean([t.vel_x for t in rows]), np.mean([t.vel_y for t in rows]))
            ok = all(t.has(P.F_SENSORS_OK) for t in rows) and g < 0.05 and v < 0.05
            rc = all(t.has(P.F_RC_OK) for t in rows)
            results[name] = dict(ok=ok, rc_ok=rc, gyro_max=round(g, 3), speed_max=round(v, 3))
            say(f"  {'ok' if ok else 'FAIL'}: mean gyro {g:.3f} rad/s, mean speed {v:.3f} m/s, {sensor} "
                f"{'ok' if rows[-1].has(P.F_SENSORS_OK) else 'NOT READING'}, receiver {'ok' if rc else 'NOT SEEN'}")
            continue
        end, seq, peak = time.perf_counter() + timeout, None, 0.0
        while time.perf_counter() < end:
            t = link.wait_telemetry(seq, timeout=0.3)
            if t is None:
                continue
            seq = t.seq
            x = getattr(t, key)
            if abs(x) > abs(peak):
                peak = x
            if abs(x) > thr:
                break
        ok = peak > thr
        results[name] = dict(ok=ok, peak=round(peak, 3))
        say(f"  {'ok' if ok else 'FAIL'}: {key} reached {peak:+.2f}" + ("" if ok else f"  -> {fixes.get(name, '')}"))
    return results


def latency(link: CarLink, seconds: float = 5.0) -> dict:
    """Round trip telemetry -> command (manual mode: the commands are ignored)."""
    link.mode("manual")
    rows = _hold(link, 0.0, 0.0, seconds, P.CMD_DRIVE, lambda *_: None)
    r = np.array([t.rtt_ms for t in rows if t.rtt_100us])
    gaps = np.diff([t.received for t in rows]) * 1000 if len(rows) > 1 else np.zeros(1)
    return dict(frames=len(rows), dropped=link.dropped, rtt_ms_mean=round(float(r.mean()), 2) if len(r) else None,
                rtt_ms_p99=round(float(np.percentile(r, 99)), 2) if len(r) else None,
                frame_gap_ms_p99=round(float(np.percentile(gaps, 99)), 1), frame_gap_ms_max=round(float(gaps.max()), 1))


def monitor(link: CarLink, seconds: float | None = None) -> None:
    end = None if seconds is None else time.perf_counter() + seconds
    seq, last = None, 0.0
    while end is None or time.perf_counter() < end:
        t = link.wait_telemetry(seq, timeout=0.5)
        if t is None:
            print("no telemetry")
            continue
        seq = t.seq
        if time.perf_counter() - last < 0.2:
            continue
        last = time.perf_counter()
        v = math.hypot(t.vel_x, t.vel_y)
        print(f"{['manual', 'auto', 'bench'][t.mode]:6s} {P.REASONS.get(t.reason, '?'):17s} v {v:4.2f} vx {t.vel_x:+5.2f} "
              f"vy {t.vel_y:+5.2f} r {t.gyro_z:+5.2f} ax {t.accel_x:+5.1f} ay {t.accel_y:+5.1f} wheel {t.wheel_rear:+5.2f} "
              f"rc {t.rc_steer:+.2f} {t.rc_throttle:+.2f} out {t.out_steer:+.2f} {t.out_throttle:+.2f} "
              f"rtt {t.rtt_ms:4.1f}ms bat {t.battery_v:4.1f}V", flush=True)


def _bridge(link: CarLink):
    t = link.transport
    if getattr(t, "kind", "") != "espnow":
        raise CarError(f"this needs the ESP-NOW bridge (--link espnow), not {link.describe()}")
    return t


def link_channel(link: CarLink, channel: int, say=print, timeout: float = 3.0) -> None:
    """Move the car and then the bridge to Wi-Fi channel ``channel``; checks that telemetry comes back."""
    if not 1 <= channel <= 13:
        raise CarError("channel 1..13")
    t = link.transport
    if getattr(t, "kind", "") != "espnow":
        say("  " + link.text(f"link espnow {channel}")[-1])
        return
    say("  car: " + link.text(f"link espnow {channel}")[-1])
    time.sleep(0.25)                          # the car changes channel 100 ms after its reply
    say("  bridge: " + t.command(f"channel {channel}"))
    seq = link.latest.seq if link.latest is not None else None
    if link.wait_telemetry(seq, timeout=timeout) is None:
        raise CarError(f"no telemetry on channel {channel}: the car may still be on the old one (power-cycle it, "
                       "or driftsim-car bridge channel <old>)")
    say(f"  car and bridge on channel {channel}")


FORWARD_MAX = 0.4


def forward(link: CarLink, throttle: float = 0.15, seconds: float = 2.0, steer: float = 0.0, ask: Ask = input,
            say=print) -> dict:
    """Wiring test: a raw ESC fraction (no motor table) and a steering command for ``seconds``, in bench mode
    (no odometry needed). The car obeys only while the transmitter is on and its trigger is held forward."""
    throttle = max(-FORWARD_MAX, min(FORWARD_MAX, throttle))
    steer = max(-1.0, min(1.0, steer))
    link.mode("manual")
    rx = uses_receiver(link)
    ask(f"Forward test: throttle {throttle:+.2f}, steering {steer:+.2f}, {seconds:.1f} s. LIFT THE CAR (wheels off the "
        "ground)" + ("; transmitter on; Enter, then hold the trigger forward " if rx else "; Enter starts it "))
    seen = []
    with _trigger(link, say):
        try:
            link.mode("bench")
            rows = _hold(link, steer, throttle, seconds, P.CMD_RAW, say)
            _hold(link, 0.0, 0.0, 0.3, P.CMD_RAW, lambda *a: None)   # neutral before letting go
        finally:
            link.mode("manual")
    if not rows:
        raise CarError("no telemetry during the test")
    on = [t for t in rows if t.has(P.F_ENABLED)]
    seen = sorted({P.REASONS.get(t.reason, "?") for t in rows if not t.has(P.F_ENABLED)})
    w = [t.wheel_rear for t in on[-10:]]
    out = dict(frames=len(rows), enabled=len(on), not_enabled_because=seen,
               out_throttle=round(on[-1].out_throttle, 3) if on else None,
               out_steer=round(on[-1].out_steer, 3) if on else None,
               wheel_rear=round(float(np.mean(w)), 2) if w else None,
               rtt_ms=round(float(np.mean([t.rtt_ms for t in on if t.rtt_100us])), 1) if on else None)
    if on:
        say(f"  the car took the command in {len(on)} of {len(rows)} frames: ESC {out['out_throttle']:+.2f}, servo "
            f"{out['out_steer']:+.2f}, rear wheels {out['wheel_rear']:+.2f} m/s by the hall sensor (0 if not fitted or "
            f"not calibrated), round trip {out['rtt_ms']} ms")
    else:
        say("  the car never took the command" + (f": {', '.join(seen)}" if seen else "")
            + (". Hold the trigger forward past 30 %; if it still says deadman, the throttle channel may be reversed: "
               "run driftsim-car calibrate rc" if rx else ": is the link up (driftsim-car link)?"))
    return out


def enc(link: CarLink, seconds: float = 0.0) -> None:
    end = time.perf_counter() + seconds
    while True:
        print(link.text("enc")[-1], flush=True)
        if time.perf_counter() >= end:
            return
        time.sleep(0.2)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["emulate"]:
        from .rc_emulator import main as emulate
        return emulate(argv[1:])
    ap = argparse.ArgumentParser(prog="driftsim-car", description="Set up and calibrate the real DriftCar.")
    ap.add_argument("command", choices=["info", "monitor", "check", "calibrate", "params", "set", "save", "latency", "mode",
                                        "enc", "link", "pair", "bridge", "reboot", "forward", "receiver"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--link", default=None, help="auto (default) | espnow[:SERIAL_PORT[@BAUD]] | udp[:HOST[:PORT]]")
    ap.add_argument("--host", default=None, help="the car's IP over Wi-Fi (implies --link udp)")
    ap.add_argument("--port", type=int, default=P.PORT)
    ap.add_argument("--model", default=None, help="exported policy (its steering lock, motor and car for the checks)")
    ap.add_argument("--save", action="store_true", help="set: also save to flash")
    a = ap.parse_args(argv)
    try:
        link = open_link(a.link, a.host, a.port)
    except (CarError, ValueError) as e:
        print(f"error: {e}")
        return 1
    try:
        if a.command == "bridge":                  # the bridge alone: no car needed
            t = _bridge(link)
            print(t.command(" ".join(a.args) or "info", timeout=2.0))
            if not a.args or a.args[0] == "info":
                time.sleep(0.6)
                if t.status:
                    print("status: " + " ".join(f"{k}={v}" for k, v in t.status.items()))
            return 0
        link.connect()
        meta = None
        if a.model:
            from .runtime import PolicyRuntime
            meta = PolicyRuntime(a.model).meta
        car = (meta or {}).get("car", {})
        if a.command == "info":
            print(f"link: {link.describe()}")
            if getattr(link.transport, "kind", "") == "espnow":
                print(link.transport.command("info"))
            print(link.text("info")[-1])
            cal = int(link.get("calibrated"))
            rx = uses_receiver(link)
            print("receiver: " + ("on the car (use_rc 1)" if rx else
                                  "none (use_rc 0): the laptop is the transmitter (driftsim-live's Drive panel)"))
            miss = P.missing_calibrations(cal, P.CAL_REQUIRED if rx else P.CAL_REQUIRED & ~P.CAL_RC)
            print("calibrated: " + (", ".join(n for b, n in P.CAL_NAMES.items() if cal & b) or "nothing")
                  + (f"; still to do: {', '.join(miss)}" if miss else "; ready to drive"))
        elif a.command == "monitor":
            monitor(link)
        elif a.command == "check":
            res = check(link)
            print("all checks passed" if all(r["ok"] for r in res.values()) else "some checks FAILED (see above)")
        elif a.command == "calibrate":
            what = a.args[0] if a.args else ""
            if what == "rc":
                calibrate_rc(link)
            elif what == "steer":
                calibrate_steer(link, car.get("steer_max_deg", 35.0), car.get("wheelbase", 0.257))
            elif what in ("odom", "otos", "deadwheels", "deadwheel"):
                length = float(a.args[1]) if len(a.args) > 1 else None
                if what == "otos":
                    calibrate_otos(link, length)
                elif what.startswith("deadwheel"):
                    calibrate_deadwheels(link, length)
                else:
                    calibrate_odom(link, length)
            elif what == "wheel":
                calibrate_wheel(link)
            elif what == "motor":
                calibrate_motor(link, car.get("motor_noload_speed", 9.3))
            elif what == "steer-drive":
                calibrate_steer_drive(link, meta)
            else:
                print("calibrate rc | steer | odom [length_m] | wheel | motor | steer-drive")
                return 2
        elif a.command == "params":
            link.mode("manual")
            for name, p in link.params().items():
                mark = "" if p["value"] == p["default"] else " *"
                print(f"{name:16s} {p['value']:>10.6g}{mark:2s}  {p['help']}")
        elif a.command == "set":
            if len(a.args) != 2:
                print("set NAME VALUE")
                return 2
            link.mode("manual")
            print(f"{a.args[0]} = {link.set(a.args[0], float(a.args[1]))}")
            if a.save:
                link.save()
        elif a.command == "save":
            link.save()
            print("saved")
        elif a.command == "mode":
            link.mode(a.args[0] if a.args else "manual")
        elif a.command == "latency":
            print(latency(link))
        elif a.command == "receiver":
            if a.args not in (["on"], ["off"]):
                print("receiver on | off   (off: no receiver on the car; the laptop's Drive panel is the transmitter)")
                return 2
            link.mode("manual")
            link.set("use_rc", 1.0 if a.args[0] == "on" else 0.0)
            link.save()
            print("receiver " + a.args[0] + " (saved)" + ("" if a.args[0] == "on" else
                  ": drive with driftsim-live (or DriftCar.app), hold Space as the dead-man"))
        elif a.command == "forward":
            v = [float(x) for x in a.args[:3]]
            forward(link, *v)
        elif a.command == "enc":
            enc(link, float(a.args[0]) if a.args else 0.0)
        elif a.command == "link":
            if not a.args:
                print(f"laptop: {link.describe()}")
                print("car: " + link.text("link")[-1])
                if getattr(link.transport, "kind", "") == "espnow":
                    print("bridge: " + link.transport.command("stats"))
            elif a.args[0] == "channel" and len(a.args) == 2:
                link_channel(link, int(a.args[1]))
            else:
                print(link.text("link " + " ".join(a.args))[-1])
        elif a.command == "pair":
            if len(a.args) != 1:
                print("pair <bridge mac>|any   (the bridge's MAC: driftsim-car bridge info)")
                return 2
            print(link.text(f"pair {a.args[0]}")[-1])
        elif a.command == "reboot":
            link.mode("manual")
            print(link.text("reboot")[-1])
    except CarError as e:
        print(f"error: {e}")
        return 1
    except KeyboardInterrupt:
        try:
            link.mode("manual")
        except CarError:
            pass
    finally:
        link.close()
    return 0


__all__ = ["calibrate_rc", "calibrate_steer", "calibrate_otos", "calibrate_deadwheels", "calibrate_odom",
           "calibrate_wheel", "calibrate_motor", "calibrate_steer_drive", "check", "latency", "monitor", "enc", "forward",
           "link_channel", "motor_table_from", "main"]
