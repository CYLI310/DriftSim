"""The real-car stack: firmware logic (compiled from firmware/driftcar on the host), the UDP protocol, the
car emulator, the calibration tools and live RL (actor, learner, dashboard)."""
from __future__ import annotations

import ctypes
import json
import queue
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from rc_drift_sim.deploy import rc_protocol as P
from rc_drift_sim.deploy import rc_supervisor as RS

FW = Path(__file__).resolve().parents[1] / "firmware" / "driftcar"


# ----------------------------------------------------------------------------- the firmware's C, on the host
class CParams(ctypes.Structure):
    _fields_ = [("enable_thr", ctypes.c_float), ("override_thr", ctypes.c_float), ("aux_thr", ctypes.c_float),
                ("use_aux", ctypes.c_int), ("link_timeout_ms", ctypes.c_uint32), ("rc_timeout_ms", ctypes.c_uint32),
                ("v_hard", ctypes.c_float), ("throttle_limit", ctypes.c_float)]


class CState(ctypes.Structure):
    _fields_ = [("mode", ctypes.c_int), ("override_latched", ctypes.c_int), ("have_cmd", ctypes.c_int),
                ("cmd_ms", ctypes.c_uint32), ("cmd_steer", ctypes.c_float), ("cmd_throttle", ctypes.c_float),
                ("cmd_kind", ctypes.c_int), ("cmd_ref", ctypes.c_uint32)]


class CInput(ctypes.Structure):
    _fields_ = [("now_ms", ctypes.c_uint32), ("rc_ok", ctypes.c_int), ("rc_steer", ctypes.c_float),
                ("rc_throttle", ctypes.c_float), ("rc_aux", ctypes.c_float), ("sensors_ok", ctypes.c_int),
                ("speed", ctypes.c_float), ("hold", ctypes.c_int)]


class COutput(ctypes.Structure):
    _fields_ = [("steer", ctypes.c_float), ("throttle", ctypes.c_float), ("raw", ctypes.c_int),
                ("flags", ctypes.c_uint16), ("reason", ctypes.c_uint8)]


HARNESS = r"""
#include "protocol.h"
#include "supervisor.h"
size_t h_pack(uint8_t *out, uint8_t type, uint32_t seq, const void *p, size_t n) { return dc_pack(out, type, seq, p, n); }
int h_unpack(const uint8_t *buf, size_t len) { dc_header_t h; const uint8_t *p; return dc_unpack(buf, len, &h, &p); }
size_t h_size(int which) { return which == 0 ? sizeof(dc_telemetry_t) : which == 1 ? sizeof(dc_command_t) : sizeof(dc_header_t); }
"""


@pytest.fixture(scope="module")
def clib(tmp_path_factory):
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no C compiler")
    d = tmp_path_factory.mktemp("fw")
    (d / "harness.c").write_text(HARNESS)
    lib = d / "libfw.so"
    subprocess.run([cc, "-shared", "-fPIC", "-O1", "-Wall", "-Werror", "-I", str(FW), str(FW / "supervisor.c"),
                    str(d / "harness.c"), "-o", str(lib), "-lm"], check=True)
    L = ctypes.CDLL(str(lib))
    L.sup_update.restype = COutput
    L.sup_update.argtypes = [ctypes.POINTER(CState), ctypes.POINTER(CParams), ctypes.POINTER(CInput)]
    L.sup_command.argtypes = [ctypes.POINTER(CState), ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float,
                              ctypes.c_int]
    L.sup_set_mode.argtypes = [ctypes.POINTER(CState), ctypes.c_int]
    for name, n in (("sup_motor_table", 2), ("sup_to_pulse", 4), ("sup_from_pulse", 5)):
        f = getattr(L, name)
        f.restype = ctypes.c_float
    L.sup_motor_table.argtypes = [ctypes.c_float, ctypes.POINTER(ctypes.c_float)]
    L.sup_to_pulse.argtypes = [ctypes.c_float] * 4
    L.sup_from_pulse.argtypes = [ctypes.c_float] * 5
    L.sup_body_frame.argtypes = [ctypes.c_float] * 8 + [ctypes.c_int, ctypes.c_float, ctypes.c_float,
                                                         ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    L.h_pack.restype = L.h_size.restype = ctypes.c_size_t
    L.h_pack.argtypes = [ctypes.c_char_p, ctypes.c_uint8, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
    L.h_unpack.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    return L


def test_protocol_matches_the_firmware_byte_for_byte(clib):
    assert clib.h_size(0) == P.TELEMETRY_FMT.size == 80
    assert clib.h_size(1) == P.COMMAND_FMT.size and clib.h_size(2) == P.HEADER.size
    t = P.Telemetry(77, 123456, *[0.1 * k for k in range(15)], 76, P.F_RC_OK | P.F_ENABLED, 1, 0, 812, 4, 31, 0)
    buf = ctypes.create_string_buffer(256)
    n = clib.h_pack(buf, P.TELEMETRY, 77, t.payload(), len(t.payload()))
    frame = P.pack(P.TELEMETRY, 77, t.payload())
    assert buf.raw[:n] == frame
    kind, seq, payload = P.unpack(frame)
    back = P.Telemetry.from_payload(seq, payload)
    assert kind == P.TELEMETRY and back.cmd_ref == 76 and back.vel_x == pytest.approx(0.3) and back.loop_us == 812
    bad = bytearray(frame)
    bad[12] ^= 1
    assert P.unpack(bytes(bad)) is None and clib.h_unpack(bytes(bad), len(bad)) == -1
    assert clib.h_unpack(frame, len(frame)) == P.TELEMETRY_FMT.size
    cmd = P.pack(P.COMMAND, 9, P.command_payload(9, 0.25, -0.5, P.CMD_RAW))
    assert clib.h_unpack(cmd, len(cmd)) == P.COMMAND_FMT.size
    assert P.decode_command(P.unpack(cmd)[2]) == (9, 0.25, -0.5, P.CMD_RAW)


def test_firmware_parameter_table_matches_the_host():
    src = (FW / "params.cpp").read_text()
    table = {m.group(1): float(m.group(3)) for m in re.finditer(r'\{"(\w+)",\s*([-\d.]+),\s*([-\d.]+),', src)}
    assert table == {k: float(v) for k, v in P.PARAM_DEFAULTS.items()}
    assert all(len(k) <= 15 for k in table)                         # ESP32 Preferences key limit


def _c_input(i: RS.SupInput) -> CInput:
    return CInput(i.now_ms, i.rc_ok, i.rc_steer, i.rc_throttle, i.rc_aux, i.sensors_ok, i.speed, i.hold)


def test_supervisor_c_and_python_agree_on_random_sequences(clib):
    rng = np.random.default_rng(3)
    for trial in range(40):
        p = RS.SupParams(use_aux=int(rng.random() < 0.3))
        cp = CParams(p.enable_thr, p.override_thr, p.aux_thr, p.use_aux, p.link_timeout_ms, p.rc_timeout_ms,
                     p.v_hard, p.throttle_limit)
        py, cs = RS.Supervisor(), CState()
        clib.sup_init(ctypes.byref(cs))
        now = 1000
        for k in range(150):
            r = rng.random()
            if r < 0.05:
                m = int(rng.integers(0, 3))
                py.set_mode(m)
                clib.sup_set_mode(ctypes.byref(cs), m)
            elif r < 0.6:
                st, th = [float(np.float32(x)) for x in rng.uniform(-1.3, 1.3, 2)]
                kind = int(rng.integers(0, 2))
                py.command(now, k, st, th, kind)
                clib.sup_command(ctypes.byref(cs), now, k, st, th, kind)
            now += int(rng.choice([5, 20, 20, 60, 150]))
            vals = [float(np.float32(x)) for x in (rng.choice([-1, 0, 0.2, 0.35, 0.6, 1]) * rng.uniform(0.5, 1),
                                                     rng.choice([-0.8, 0, 0.1, 0.5, 0.9]), rng.choice([-1.0, 1.0]),
                                                     rng.uniform(0, 3.5))]
            i = RS.SupInput(now, int(rng.random() > 0.05), vals[0], vals[1], vals[2], int(rng.random() > 0.05), vals[3],
                            int(rng.choice([-1, -1, 0, 1])) if trial % 2 else -1)   # a key dead-man in odd trials
            o1 = py.update(p, i)
            o2 = clib.sup_update(ctypes.byref(cs), ctypes.byref(cp), ctypes.byref(_c_input(i)))
            assert (o1.flags, o1.reason, o1.raw) == (o2.flags, o2.reason, o2.raw), (trial, k)
            assert o1.steer == pytest.approx(o2.steer, abs=1e-6) and o1.throttle == pytest.approx(o2.throttle, abs=1e-6)


def test_supervisor_rules():
    p, s = RS.SupParams(), RS.Supervisor()
    held = dict(rc_ok=1, rc_steer=0.0, rc_throttle=0.5, rc_aux=1.0, sensors_ok=1, speed=1.0)
    assert s.update(p, RS.SupInput(0, **held)).reason == P.R_MANUAL_MODE
    s.set_mode(P.MODE_AUTO)
    assert s.update(p, RS.SupInput(0, **held)).reason == P.R_HOST_LOST            # no command yet
    s.command(0, 1, 0.3, 0.9)
    o = s.update(p, RS.SupInput(10, **held))
    assert o.flags & P.F_ENABLED and o.steer == pytest.approx(0.3) and o.throttle == pytest.approx(0.7)   # limit
    assert s.update(p, RS.SupInput(111, **held)).reason == P.R_HOST_LOST          # 100 ms without a command
    s.command(200, 2, 0.3, 0.5)
    o = s.update(p, RS.SupInput(210, **dict(held, speed=2.6)))
    assert o.throttle == 0.0 and o.flags & P.F_SPEED_CAP
    o = s.update(p, RS.SupInput(215, **dict(held, rc_throttle=-0.6)))             # trigger to brake
    assert o.reason == P.R_DEADMAN and o.throttle == pytest.approx(-0.6)
    o = s.update(p, RS.SupInput(216, **dict(held, rc_steer=0.8)))                 # the driver steers
    assert o.reason == P.R_OVERRIDE and o.steer == pytest.approx(0.8)
    assert s.update(p, RS.SupInput(217, **held)).reason == P.R_OVERRIDE          # latched while the trigger is held
    s.update(p, RS.SupInput(218, **dict(held, rc_throttle=0.0)))
    s.command(219, 3, 0.1, 0.2)
    assert s.update(p, RS.SupInput(220, **held)).flags & P.F_ENABLED               # released and held again
    assert s.update(p, RS.SupInput(221, **dict(held, rc_ok=0))).reason == P.R_RC_LOST
    assert s.update(p, RS.SupInput(222, **dict(held, sensors_ok=0))).reason == P.R_SENSORS
    s.set_mode(P.MODE_BENCH)                                                     # bench: no sensors needed, raw ESC
    s.command(230, 4, 0.0, 0.3, P.CMD_RAW)
    o = s.update(p, RS.SupInput(231, **dict(held, sensors_ok=0, speed=9)))
    assert o.flags & P.F_ENABLED and o.raw and o.throttle == pytest.approx(0.3)


def test_pulse_maps_motor_table_and_body_frame_match_c(clib):
    lut = (ctypes.c_float * 8)(*[0.0, 0.08, 0.15, 0.21, 0.28, 0.45, 0.62, 0.8])
    for u in np.linspace(-0.5, 1.2, 35):
        assert RS.motor_table(u, list(lut)) == pytest.approx(clib.sup_motor_table(u, lut), abs=1e-6)
    for x in np.linspace(-1.2, 1.2, 25):
        us = RS.to_pulse(x, 1500, 1100, 1900)                    # reversed servo
        assert us == pytest.approx(clib.sup_to_pulse(x, 1500, 1100, 1900), abs=1e-3)
        assert RS.from_pulse(us, 1500, 1100, 1900, 0.0) == pytest.approx(np.clip(x, -1, 1), abs=1e-6)
        assert RS.from_pulse(us, 1500, 1100, 1900, 0.05) == pytest.approx(
            clib.sup_from_pulse(us, 1500, 1100, 1900, 0.05), abs=1e-5)
    rng = np.random.default_rng(0)
    for _ in range(50):
        args = list(rng.uniform(-2, 2, 7)) + [float(rng.uniform(-3, 3)), int(rng.integers(0, 2))] + list(rng.uniform(-0.1, 0.1, 2))
        v, a = (ctypes.c_float * 2)(), (ctypes.c_float * 2)()
        clib.sup_body_frame(*args[:8], args[8], args[9], args[10], v, a)
        (pv, pa) = RS.body_frame(*args)
        np.testing.assert_allclose([*v, *a], [*pv, *pa], atol=2e-5)
    # a car turning at r with the sensor ahead of the CG: the CG velocity has no sideways part
    r, ox = 2.0, 0.1
    (vx, vy), (ax, ay) = RS.body_frame(1.0, r * ox, 0.0, 0.0, 0.0, r, 0.0, 0.0, 0, ox, 0.0)
    assert (vx, vy) == pytest.approx((1.0, 0.0)) and ax == pytest.approx(r * r * ox)


# ----------------------------------------------------------------------------- a small trained policy
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    pytest.importorskip("torch")
    from rc_drift_sim.rl.catalog import build_configs
    from rc_drift_sim.rl.export import export_final
    from rc_drift_sim.rl.ppo import PPOConfig, train
    from rc_drift_sim.rl.presets import preset_body
    body = preset_body("safe-adaptive")
    body["env"]["episode_s"] = 0.6
    body["run"]["device"] = "cpu"
    body["ppo"].update(total_steps=2 * 32 * 16, num_envs=32, rollout=16, epochs=2, minibatches=2, eval_every=0)
    env_cfg, ppo, _, errors = build_configs(body)
    assert errors == []
    out = tmp_path_factory.mktemp("run")
    train(env_cfg, PPOConfig(**ppo), out=out, log=None)
    folder = export_final(out, out=out / "final", onnx=False)["folder"]
    return out, folder


@pytest.fixture
def emulator(trained):
    from rc_drift_sim.deploy.rc_car import CarLink
    from rc_drift_sim.deploy.rc_emulator import CarEmulator
    from rc_drift_sim.deploy.runtime import PolicyRuntime
    meta = PolicyRuntime(trained[1]).meta
    made = []

    def make(**kw):
        emu = CarEmulator(meta, port=0, **kw).start()
        link = CarLink("127.0.0.1", emu.port, keepalive_s=0.1)
        link.connect()
        made.append((emu, link))
        return emu, link
    yield make
    for emu, link in made:
        link.close()
        emu.stop()


def test_rc_car_over_udp_drives_like_the_simulator(trained, emulator):
    from rc_drift_sim.deploy.car_loop import SimCar, drive
    from rc_drift_sim.deploy.rc_car import RCCar
    from rc_drift_sim.deploy.runtime import PolicyRuntime
    folder = trained[1]
    emu, link = emulator(grip=0.6, seed=4, lockstep=True, otos_scale=1.0, true_mpp=0.01, motor_gain=1.0,
                         steer_gain=1.0, calibrated=True)
    emu.car.noise = {}                                    # noise off: the parked car does not change while waiting
    rt = PolicyRuntime(folder)
    log = []
    res = drive(rt, RCCar(link), 1.0, None, verbose=False, on_step=log.append)
    assert res["steps"] == 50 and res["car"]["link_dropped"] == 0 and res["car"]["stale_reads"] == 0
    rt2 = PolicyRuntime(folder)
    sim = SimCar(rt2.meta, grip=0.6, seed=4)
    sim.noise = {}
    ref = []
    drive(rt2, sim, 1.0, None, verbose=False, on_step=ref.append)
    # the same physics through the protocol, the supervisor and the calibration maps (float32 on the link)
    for a, b in zip(log, ref):
        assert a["steer"] == pytest.approx(b["steer"], abs=2e-3) and a["throttle"] == pytest.approx(b["throttle"], abs=2e-3)
        assert a["s_vel_x"] == pytest.approx(b["s_vel_x"], abs=2e-3) and a["s_gyro_z"] == pytest.approx(b["s_gyro_z"], abs=5e-3)


def test_rc_car_refuses_an_uncalibrated_car_and_reports_why(emulator):
    from rc_drift_sim.deploy.rc_car import CarError, RCCar
    _, link = emulator(lockstep=True)
    params = link.params()
    assert set(params) == set(P.PARAM_DEFAULTS) and params["v_hard"]["value"] == 2.5
    with pytest.raises(CarError, match="not calibrated"):
        RCCar(link).start()
    assert P.missing_calibrations(P.CAL_RC | P.CAL_OTOS) == ["steer", "wheel", "motor"]


def test_failsafe_neutral_without_host_and_without_trigger(emulator):
    emu, link = emulator(calibrated=True)                 # real time
    link.mode("auto")
    t = None
    for _ in range(15):                                   # drive forward
        t = link.wait_telemetry(t.seq if t else None, timeout=0.5)
        link.send_command(t.seq, 0.2, 0.3)
    t = link.wait_telemetry(t.seq, timeout=0.5)
    assert t.has(P.F_ENABLED) and t.out_throttle == pytest.approx(0.3, abs=1e-4)
    time.sleep(0.15)                                      # the host goes quiet
    t = link.wait_telemetry(timeout=0.5)
    assert t.reason == P.R_HOST_LOST and t.out_throttle == 0.0 and t.out_steer == 0.0
    link.text("emu deadman 0")                            # the driver lets go of the trigger
    for _ in range(5):
        t = link.wait_telemetry(t.seq, timeout=0.5)
        link.send_command(t.seq, 0.2, 0.3)
    t = link.wait_telemetry(t.seq, timeout=0.5)
    assert t.reason == P.R_DEADMAN and t.out_throttle == 0.0 and not t.has(P.F_ENABLED)
    with pytest.raises(Exception, match="manual first"):
        link.set("v_hard", 3.0)                           # parameters only change in manual mode
    link.mode("manual")


def test_calibrations_recover_the_hidden_car_parameters(trained, emulator):
    from rc_drift_sim.deploy import rc_tools as T
    emu, link = emulator(lockstep=False)                  # defaults; the car's true values are hidden
    say = lambda *a: None                                 # noqa: E731

    def scripted(*answers):
        it = iter(answers)

        def ask(prompt):
            a = next(it)
            return a(prompt) if callable(a) else a
        return ask
    # receiver: each prompt moves the emulated transmitter first
    rc = lambda st, th, aux=1.0: (lambda _: link.text(f"emu rc {st} {th} {aux}") and "")  # noqa: E731
    link.text("emu lift 1")                               # full trigger only with the car lifted, as the prompt says
    vals = T.calibrate_rc(link, scripted(rc(0, 0), rc(1, 0), rc(-1, 0), rc(0, 1), rc(0, -1), "n"), say)
    link.text("emu lift 0")
    assert vals["rc_st_left"] == pytest.approx(1960, abs=2) and vals["rc_th_rev"] == pytest.approx(1080, abs=2)
    link.text("emu rc 0 0 1")
    # OTOS: push 2 m along the tape
    push = lambda v, s: (lambda _: link.text(f"emu push {v} {s}") and time.sleep(s + 0.3) or "")  # noqa: E731
    res = T.calibrate_otos(link, 2.0, scripted("", push(1.0, 2.0)), say)
    assert res["otos_linear"] == pytest.approx(1 / 1.04, rel=0.02)
    res = T.calibrate_wheel(link, scripted("", push(0.8, 2.0)), say)
    assert res["wheel_mpp"] == pytest.approx(0.0123, rel=0.03)
    # motor: wheels up, the trigger held by the emulated driver
    link.text("emu lift 1")
    res = T.calibrate_motor(link, 9.3, scripted(""), say, settle_s=0.8)
    link.text("emu lift 0")
    assert res["lut"][2] == pytest.approx(0.2 / 1.25, rel=0.05)     # the motor is 1.25x the trained one
    cal = int(link.get("calibrated"))
    assert cal & P.CAL_RC and cal & P.CAL_OTOS and cal & P.CAL_WHEEL and cal & P.CAL_MOTOR
    # with the table the policy's throttle 0.2 now spins the wheels at 0.2 x 9.3 m/s
    link.text("emu lift 1")
    link.mode("bench")
    rows = T._hold(link, 0.0, 0.2, 1.0, P.CMD_DRIVE, say)
    link.mode("manual")
    link.text("emu lift 0")
    assert np.mean([t.wheel_rear for t in rows[-15:]]) == pytest.approx(0.2 * 9.3, rel=0.06)


def test_motor_table_from_a_sweep():
    from rc_drift_sim.deploy.rc_tools import motor_table_from
    f = np.array([0.03, 0.05, 0.1, 0.2, 0.3])
    w = np.array([0.0, 0.5, 2.0, 5.0, 8.0])                 # a deadband, then 30 m/s per unit ESC
    lut = motor_table_from(f, w, 9.3)
    assert lut[0] == 0.0
    assert lut[1] == pytest.approx(0.05 + 0.43 / 1.5 * 0.05, abs=1e-4)      # 0.93 m/s, interpolated
    assert lut[6] == pytest.approx(0.2 + 2.44 / 30, abs=1e-4)               # 7.44 m/s
    assert lut[7] == pytest.approx(0.3 + 1.3 / 30, abs=1e-4)                # 9.3 m/s: past the sweep, extended
    assert all(b >= a for a, b in zip(lut, lut[1:]))


def test_steer_drive_check_finds_the_servo_gain(trained, emulator):
    from rc_drift_sim.deploy import rc_tools as T
    from rc_drift_sim.deploy.runtime import PolicyRuntime
    emu, link = emulator(grip=1.0, calibrated=True, steer_gain=1.0, lockstep=False)
    emu.steer_gain = 1.2                                   # the servo now turns 20 % more than calibrated
    meta = PolicyRuntime(trained[1]).meta
    res = T.calibrate_steer_drive(link, meta, seconds=3.0, apply=True, ask=lambda _: "", say=lambda *a: None)
    assert res["gain"] == pytest.approx(1.2, rel=0.06) and res.get("scaled")
    assert link.get("servo_left") == pytest.approx(1500 + 400 / res["gain"], abs=1)


def test_check_detects_pushes_and_a_dead_sensor_sign(emulator):
    from rc_drift_sim.deploy import rc_tools as T
    emu, link = emulator(calibrated=True)
    push = lambda _: link.text("emu push 0.8 1.0") and ""  # noqa: E731
    res = T.check(link, ask=lambda p: push(p) if "FORWARD" in p or "rear wheels" in p else "", say=lambda *a: None,
                  names=["still", "forward", "wheels"], timeout=3.0)
    assert res["still"]["ok"] and res["forward"]["ok"] and res["wheels"]["ok"]
    res = T.check(link, ask=lambda p: "", say=lambda *a: None, names=["left"], timeout=1.0)
    assert not res["left"]["ok"]


# ----------------------------------------------------------------------------- live RL
def test_measured_reward_is_the_training_reward():
    from rc_drift_sim.live.reward import measured_reward
    from rc_drift_sim.rl.config import EnvConfig, RewardWeights
    from rc_drift_sim.rl.env import DriftBatchEnv
    from rc_drift_sim.sim import state as S
    cfg = EnvConfig(history=1)
    env = DriftBatchEnv(4, cfg, autoreset=False)
    env.reset(seed=0)
    s = np.array(env.state, dtype=float)
    s[:, S.VX], s[:, S.VY], s[:, S.R] = [1.2, 1.3, 0.2, 1.0], [-0.7, 0.5, 0.0, 0.1], [2.5, -2.0, 0.0, 3.0]
    a = np.array([[0.2, 0.3], [-0.1, 0.25], [0, 0], [0.5, 0.1]])
    env.prev_action = np.array([[0.1, 0.3], [0.0, 0.2], [0, 0], [0.4, 0.2]])
    ref, spun, terms = env._reward(s, a)
    w = RewardWeights()
    for k in range(4):
        sens = dict(vel_x=s[k, S.VX], vel_y=s[k, S.VY], gyro_z=s[k, S.R])
        r, sp, _ = measured_reward(sens, a[k], env.prev_action[k], a[k], env.target_beta[k], env.target_speed[k], w,
                                   cfg.spin_beta_deg)
        assert r == pytest.approx(float(ref[k]), abs=1e-9) and sp == bool(spun[k])
    r2, _, t2 = measured_reward(sens, a[3], env.prev_action[3], a[3] + 0.1, env.target_beta[3], env.target_speed[3], w, 80)
    assert r2 == pytest.approx(float(ref[3]) - w.intervention * 0.02, abs=1e-9)


def _fake_episode(model_n_obs: int, version: int, ret: float, n: int = 50, rng=None):
    rng = rng or np.random.default_rng(version)
    return dict(version=version, eval=False, ret=ret, obs=rng.normal(size=(n, model_n_obs)).astype(np.float32),
                act=rng.normal(scale=0.2, size=(n, 2)).astype(np.float32), logp=np.full(n, -1.0, np.float32),
                rew=np.full(n, ret / n, np.float32), terminated=False, final_obs=rng.normal(size=model_n_obs).astype(np.float32))


def test_learner_updates_judges_and_rolls_back(trained, tmp_path):
    from rc_drift_sim.live.config import LiveConfig
    from rc_drift_sim.live.learner import Learner, checkpoint_path, deploy_weights
    from rc_drift_sim.rl.ppo import load_checkpoint
    run, folder = trained
    cfg = LiveConfig(batch_steps=100, critic_warmup=1, critic_epochs=2, rollback_episodes=2, minibatch=50)
    L = Learner(checkpoint_path(run), cfg, tmp_path)
    n_obs = L.model.norm.mean.shape[0]
    assert L.warmup == 1 and L.model.n_priv == 0            # the privileged critic was replaced
    w = deploy_weights(L.model)
    with np.load(Path(folder) / "policy.npz") as z:          # same keys and values as the export
        assert set(w) == set(z.files)
        np.testing.assert_allclose(w["actor0_w"], z["actor0_w"])
    msgs = []
    for ret in (100.0, 104.0):                             # version 0 is judged: the baseline
        msgs += L.add(_fake_episode(n_obs, 0, ret))
    assert L.best[0] == 0 and any(m[0] == "update" and m[1]["critic_only"] for m in msgs)
    msgs = L.add(_fake_episode(n_obs, 0, 99.0)) + L.add(_fake_episode(n_obs, 0, 101.0))
    assert L.version == 1 and any(m[0] == "weights" and m[1] == 1 for m in msgs)
    assert (tmp_path / "policy.pt").is_file() and (tmp_path / "updates.jsonl").is_file()
    msgs = L.add(_fake_episode(n_obs, 1, 60.0)) + L.add(_fake_episode(n_obs, 1, 70.0))   # much worse: roll back
    back = [m for m in msgs if m[0] == "weights"]
    assert back and "rolled back" in back[0][4] and L.version == 2 and 1 in L.rejected and L.lr == cfg.lr / 2
    np.testing.assert_allclose(back[0][2]["actor0_w"], w["actor0_w"])
    assert L.add(_fake_episode(n_obs, 1, 50.0)) == []      # late episodes of the rejected version are dropped
    # the live checkpoints load as training checkpoints and export like any run
    model, _, _, ck = load_checkpoint(tmp_path / "best.pt")
    assert model.n_priv == 0 and ck["live"]["version"] == 0
    from rc_drift_sim.rl.export import export_final
    assert export_final(tmp_path, out=tmp_path / "final", onnx=False)["checks"]["ok"]


def test_live_actor_runs_episodes_on_the_simulator(trained, tmp_path):
    from rc_drift_sim.deploy.car_loop import SimCar
    from rc_drift_sim.deploy.runtime import PolicyRuntime
    from rc_drift_sim.live.actor import LiveActor
    from rc_drift_sim.live.config import LiveConfig
    from rc_drift_sim.live.learner import Learner, checkpoint_path
    from rc_drift_sim.rl.ppo import load_checkpoint
    run, folder = trained
    rt = PolicyRuntime(folder)
    _, env_cfg, _, _ = load_checkpoint(checkpoint_path(run))
    cfg = LiveConfig(episode_s=1.0, batch_steps=80, critic_warmup=0, rollback_episodes=1, settle_s=0.1)
    L = Learner(checkpoint_path(run), cfg, tmp_path)
    to_l, from_l = queue.Queue(), queue.Queue()
    actor = LiveActor(rt, SimCar(rt.meta, grip=0.8, seed=1), cfg, env_cfg, L.model.log_std.detach().numpy(), out=tmp_path,
                      to_learner=to_l, from_learner=from_l)

    def pump():                                           # the learner process, inline
        while not to_l.empty():
            for m in L.add(to_l.get()[1]):
                from_l.put(m)
        return False
    actor.run(episodes=4, stop=pump)
    pump()
    eps = actor.status.episodes
    assert len(eps) >= 4 and all(e["steps"] > 0 for e in eps)
    assert any(e["version"] > 0 for e in eps) or L.version > 0       # weights flowed back
    assert (tmp_path / "steps.csv").is_file() and (tmp_path / "episodes.jsonl").is_file()
    rows = list(actor.status.steps)
    assert {"settle", "run"} <= {r["phase"] for r in rows}


def test_live_cli_against_the_emulator_with_dashboard(trained, tmp_path):
    import threading
    from rc_drift_sim.live import cli
    run, _ = trained
    port = _free_port()
    out = tmp_path / "live"
    th = threading.Thread(target=cli.main, args=([
        "--model", str(run), "--car", "emu", "--fast", "--episodes", "3", "--episode-s", "1", "--batch-steps", "100",
        "--out", str(out), "--dashboard-port", str(port), "--grip", "0.8"],), daemon=True)
    th.start()
    state = None
    for _ in range(300):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=1) as r:
                state = json.loads(r.read())
            if state["episodes"]:
                break
        except OSError:
            pass
        time.sleep(0.2)
    assert state is not None and state["steps"]
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1) as r:
        assert b"DriftSim Live" in r.read()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/control", data=b'{"action": "evaluate", "value": true}',
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=1) as r:
        assert json.loads(r.read())["ok"]
    th.join(timeout=240)
    assert not th.is_alive()
    eps = [json.loads(x) for x in (out / "episodes.jsonl").read_text().splitlines()]
    assert len(eps) >= 3 and (out / "start" / "policy.json").is_file()


def test_drive_panel_replaces_the_receiver(trained, tmp_path):
    """A car without a receiver (use_rc 0): the live view's Drive panel is the transmitter. Nothing runs
    until Space (hold) is held; holding it runs episodes; steering while holding takes over; input that
    stops coming counts as let go; manual mode drives the car from the keys."""
    import threading
    from rc_drift_sim.live import cli
    run, _ = trained
    port = _free_port()
    out = tmp_path / "live"
    th = threading.Thread(target=cli.main, args=([
        "--model", str(run), "--car", "emu", "--no-receiver", "--no-learn", "--episodes", "2", "--episode-s", "1",
        "--out", str(out), "--dashboard-port", str(port), "--grip", "0.8"],), daemon=True)
    th.start()

    def post(path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=2) as r:
            return json.loads(r.read())

    def drive(seconds, steer=0.0, throttle=0.0, hold=False, until=None):
        end, d = time.perf_counter() + seconds, {}
        while time.perf_counter() < end:
            try:
                d = post("/api/rc", dict(steer=steer, throttle=throttle, hold=hold))
            except OSError:
                d = {}
            if until is not None and d.get("car") and until(d):
                break
            time.sleep(0.05)
        return d

    def state():
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=2) as r:
            return json.loads(r.read())
    d = drive(120, until=lambda d: d["fresh"])                     # wait for the car (the emulator starts)
    assert d["car"] and not d["receiver"] and d["mode"] == "auto"
    d = drive(1.0)                                                 # Space not held: nothing happens
    assert not d["deadman"] and not d["enabled"] and state()["episodes"] == []
    d = drive(5.0, hold=True, until=lambda d: d["enabled"])        # hold Space: the policy drives
    assert d["deadman"] and d["enabled"] and d["transmitter"]["hold"]
    d = drive(2.0, steer=1.0, hold=True, until=lambda d: d["override"])   # steer while holding: takeover
    assert d["override"] and d["reason"] == "driver took over"
    drive(0.3)
    time.sleep(0.5)                                                # the page goes quiet: let go
    d = drive(0.2, until=lambda d: True)
    assert not d["deadman"]
    d = post("/api/carmode", {"mode": "manual"})
    d = drive(1.0, steer=0.5, throttle=0.9, until=lambda d: d["mode"] == "manual" and d["out_throttle"] > 0.1)
    assert d["mode"] == "manual" and d["out_steer"] == pytest.approx(0.5, abs=0.05)
    assert d["out_throttle"] == pytest.approx(0.5, abs=0.02)      # capped at the transmitter's throttle_max
    post("/api/carmode", {"mode": "auto"})
    drive(90, hold=True, until=lambda d: len(state()["episodes"]) >= 2 or not th.is_alive())
    th.join(timeout=60)
    assert not th.is_alive()
    eps = [json.loads(x) for x in (out / "episodes.jsonl").read_text().splitlines()]
    assert len(eps) >= 2


def _free_port() -> int:
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p
