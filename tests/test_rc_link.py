"""The ESP-NOW link and the dead-wheel odometry: the bridge's COBS framing and the firmware's estimator
(compiled from firmware/ on the host) against their Python mirrors, the bridge path end to end
(BridgeTransport -> BridgeEmulator on a pseudo-terminal -> the car emulator) and the dead-wheel
calibration against an emulated car with hidden radii, encoder signs and gyro gain."""
from __future__ import annotations

import ctypes
import math
import os
import random
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from rc_drift_sim.deploy import rc_protocol as P
from rc_drift_sim.deploy import rc_supervisor as RS
from rc_drift_sim.deploy.rc_link import (B_CTRL, B_RX, B_STATUS, B_TX, CarError, UdpTransport, bridge_packet, cobs_decode,
                                         cobs_encode, open_transport, parse_kv)

FW = Path(__file__).resolve().parents[1] / "firmware"

HARNESS = r"""
#include <stddef.h>
#include "cobs.h"
size_t h_cobs_encode(const uint8_t *in, size_t n, uint8_t *out) { return cobs_encode(in, n, out); }
int h_cobs_decode(const uint8_t *in, size_t n, uint8_t *out, size_t cap) { return cobs_decode(in, n, out, cap); }
"""


@pytest.fixture(scope="module")
def clib(tmp_path_factory):
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no C compiler")
    d = tmp_path_factory.mktemp("fwlink")
    (d / "harness.c").write_text(HARNESS)
    lib = d / "liblink.so"
    subprocess.run([cc, "-shared", "-fPIC", "-O1", "-Wall", "-Werror", "-I", str(FW / "bridge"),
                    str(FW / "driftcar" / "estimator.c"), str(d / "harness.c"), "-o", str(lib), "-lm"], check=True)
    L = ctypes.CDLL(str(lib))
    L.h_cobs_encode.restype = ctypes.c_size_t
    L.h_cobs_encode.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
    L.h_cobs_decode.restype = ctypes.c_int
    L.h_cobs_decode.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    L.est_unwrap12.restype = ctypes.c_int32
    L.est_unwrap12.argtypes = [ctypes.c_uint16, ctypes.c_uint16]
    L.est_wheel_speed.restype = ctypes.c_float
    L.est_wheel_speed.argtypes = [ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_float]
    F2, F3 = ctypes.c_float * 2, ctypes.c_float * 3
    L.est_deadwheel_cg.argtypes = [ctypes.c_float] * 5 + [F2]
    L.est_pose_step.argtypes = [F3] + [ctypes.c_float] * 4
    return L


# ----------------------------------------------------------------------------- C <-> Python
def _payloads(rng: random.Random) -> list[bytes]:
    out = [b"", b"\x00", b"\x00\x00", b"\x01", bytes(range(1, 255)), bytes(range(1, 256)), bytes(254 * [7]) + b"\x00",
           bytes(253 * [9]), bytes(255 * [5]), bytes(600 * [0])]
    for _ in range(300):
        n = rng.randrange(0, 600)
        zeros = rng.random()
        out.append(bytes(0 if rng.random() < zeros * 0.3 else rng.randrange(1, 256) for _ in range(n)))
    return out


def test_cobs_matches_the_bridge_firmware_byte_for_byte(clib):
    rng = random.Random(3)
    for data in _payloads(rng):
        enc = cobs_encode(data)
        buf = ctypes.create_string_buffer(len(data) + len(data) // 254 + 2)
        n = clib.h_cobs_encode(data, len(data), buf)
        assert buf.raw[:n] == enc, data[:16]
        assert 0 not in enc and len(enc) <= len(data) + len(data) // 254 + 1
        assert cobs_decode(enc) == data
        out = ctypes.create_string_buffer(len(data) + 1)
        assert clib.h_cobs_decode(enc, len(enc), out, len(out)) == len(data)
        assert out.raw[:len(data)] == data
    # malformed: a code byte that runs past the end, an embedded 0; both sides refuse
    for bad in (b"\x05\x01\x02", b"\x02\x00\x01", b"\x00"):
        out = ctypes.create_string_buffer(16)
        assert clib.h_cobs_decode(bad, len(bad), out, 16) == -1
        with pytest.raises(ValueError):
            cobs_decode(bad)


def test_bridge_protocol_header_is_the_cars():
    assert (FW / "bridge" / "protocol.h").read_bytes() == (FW / "driftcar" / "protocol.h").read_bytes()
    assert P.FRAME_MAX == 250                      # an ESP-NOW payload
    assert P.HEADER.size + P.TEXT_MAX + 2 == P.FRAME_MAX


def test_estimator_c_and_python_mirror_agree(clib):
    rng = np.random.default_rng(5)
    for _ in range(2000):
        a, b = (int(x) for x in rng.integers(0, 4096, 2))
        assert clib.est_unwrap12(a, b) == RS.unwrap12(a, b)
        assert -2048 <= RS.unwrap12(a, b) <= 2047
    assert RS.unwrap12(4090, 5) == 11 and RS.unwrap12(5, 4090) == -11
    for _ in range(500):
        c, r, d, dt = int(rng.integers(-2048, 2048)), float(rng.uniform(0.01, 0.03)), float(rng.choice([-1, 1])), \
            float(rng.uniform(0.001, 0.01))
        assert clib.est_wheel_speed(c, r, d, dt) == pytest.approx(RS.wheel_speed(c, r, d, dt), rel=1e-5, abs=1e-6)
        va, vb, yr, ya, xb = (float(x) for x in rng.uniform(-3, 3, 5))
        vel = (ctypes.c_float * 2)()
        clib.est_deadwheel_cg(va, vb, yr, ya, xb, vel)
        assert list(vel) == pytest.approx(list(RS.deadwheel_cg(va, vb, yr, ya, xb)), rel=1e-5, abs=1e-5)
    pose_c = (ctypes.c_float * 3)(0.0, 0.0, 3.0)
    pose_py = [0.0, 0.0, 3.0]
    for _ in range(3000):
        vx, vy, yr = float(rng.uniform(-2, 3)), float(rng.uniform(-1, 1)), float(rng.uniform(-6, 6))
        clib.est_pose_step(pose_c, vx, vy, yr, 0.002)
        pose_py = RS.pose_step(pose_py, vx, vy, yr, 0.002)
        assert -math.pi < pose_py[2] <= math.pi
    assert list(pose_c) == pytest.approx(pose_py, abs=2e-3)       # float32 against float64 over 3000 steps


def test_deadwheels_recover_the_cg_velocity_of_a_rigid_body():
    ya, xb = 0.031, -0.047
    for vx, vy, r in ((1.0, 0.0, 0.0), (2.0, -0.6, 3.0), (0.0, 0.0, -5.0)):
        va, vb = vx - r * ya, vy + r * xb                  # what each contact point does
        assert RS.deadwheel_cg(va, vb, r, ya, xb) == pytest.approx((vx, vy))
    pose = [0.0, 0.0, 0.0]
    for _ in range(1000):                                  # a 1 m radius circle at 1 m/s: back where it started
        pose = RS.pose_step(pose, 1.0, 0.0, 1.0, 2 * math.pi / 1000)
    assert pose == pytest.approx([0.0, 0.0, 0.0], abs=1e-4)


def test_link_specs():
    t = open_transport("udp:127.0.0.1:4999")
    assert isinstance(t, UdpTransport) and t.addr == ("127.0.0.1", 4999)
    t.close()
    t = open_transport(None, host="127.0.0.1")                # --host alone: Wi-Fi
    assert isinstance(t, UdpTransport) and t.addr == ("127.0.0.1", P.PORT)
    t.close()
    with pytest.raises(ValueError):
        open_transport("bluetooth")
    with pytest.raises(CarError, match="cannot open"):
        open_transport("espnow:/dev/does-not-exist")
    assert parse_kv("car=none ch=6 rx=10 rssi=-50 x=1.5") == dict(car="none", ch=6, rx=10, rssi=-50, x=1.5)
    pkt = bridge_packet(B_TX, b"\x00\x01")
    assert pkt.endswith(b"\x00") and 0 not in pkt[:-1] and cobs_decode(pkt[:-1]) == bytes([B_TX, 0, 1])
    assert {B_TX, B_RX, B_CTRL, B_STATUS} == {1, 2, 3, 4}


# ----------------------------------------------------------------------------- the bridge path, end to end
posix_only = pytest.mark.skipif(os.name != "posix", reason="the bridge emulator needs a pseudo-terminal")


@pytest.fixture
def bridged():
    pytest.importorskip("serial")
    from rc_drift_sim.deploy.rc_car import open_link
    from rc_drift_sim.deploy.rc_emulator import CarEmulator
    from rc_drift_sim.deploy.rc_link import BridgeEmulator
    made = []

    def make(**kw):
        emu = CarEmulator(port=0, **kw).start()
        br = BridgeEmulator(emu.port).start()
        link = open_link(br.spec, keepalive_s=0.1)
        link.connect()
        made.append((emu, br, link))
        return emu, br, link
    yield make
    for emu, br, link in made:
        link.close()
        br.stop()
        emu.stop()


@posix_only
def test_car_over_the_bridge_answers_drives_and_reports(bridged):
    emu, br, link = bridged(calibrated=True, odom="deadwheel")
    assert link.transport.kind == "espnow" and "bridge" in link.describe()
    info = link.info()
    assert info["odom"] == "deadwheel" and info["link"] == "udp"
    assert link.transport.command("info").startswith("ok bridge")
    assert link.transport.command("channel 6") == "ok channel 6"
    with pytest.raises(CarError, match="err"):
        link.transport.command("channel 99")
    params = link.params()                                    # 54 "p ..." lines through the bridge
    assert set(params) == set(P.PARAM_DEFAULTS)
    link.set("v_hard", 3.0)
    assert link.get("v_hard") == 3.0
    link.mode("auto")
    t = None
    for _ in range(20):                                       # drive commands answer telemetry, as over UDP
        t = link.wait_telemetry(t.seq if t else None, timeout=0.5)
        link.send_command(t.seq, 0.1, 0.25)
    t = link.wait_telemetry(t.seq, timeout=0.5)
    link.mode("manual")
    assert t.has(P.F_ENABLED) and t.out_throttle == pytest.approx(0.25, abs=1e-4)
    assert t.rtt_100us > 0                                    # the car saw the commands' telemetry references
    time.sleep(0.6)
    d = link.transport.diagnostics()
    assert d["bridge_rssi"] == -45 and d["bridge_bad_packets"] == 0
    assert link.transport.status["ch"] == 6 and link.transport.status["car"] == br.CAR_MAC
    assert link.dropped < 5


@posix_only
def test_a_car_that_restarts_its_sequence_is_followed(bridged):
    from rc_drift_sim.deploy.rc_car import RESTART_GAP
    emu, br, link = bridged()
    t = link.wait_telemetry(timeout=1.0)
    while t.seq < RESTART_GAP + 30:
        t = link.wait_telemetry(t.seq, timeout=1.0)
    seen = []
    for _ in range(40):
        if not seen or seen[-1] > RESTART_GAP:
            emu.seq = 0                                       # the car rebooted (again, if its thread raced us)
        t = link.wait_telemetry(t.seq, timeout=0.5)
        assert t is not None, seen
        seen.append(t.seq)
        if len([q for q in seen if q < 20]) >= 3:
            break
    assert seen[-1] < 20 and seen[-3:] == sorted(seen[-3:])     # followed from 1 up, not stuck waiting for seq > 80


@posix_only
def test_driftsim_car_cli_through_the_bridge(bridged, capsys):
    from rc_drift_sim.deploy.rc_tools import main
    emu, br, link = bridged(odom="deadwheel")
    assert main(["bridge", "--link", br.spec]) == 1          # the port is the test's: a clear error, not a hang
    assert "in use by another program" in capsys.readouterr().out
    link.close()
    assert main(["bridge", "--link", br.spec]) == 0
    out = capsys.readouterr().out
    assert "ok bridge" in out and "status: car=" in out
    assert main(["info", "--link", br.spec]) == 0
    out = capsys.readouterr().out
    assert "ESP-NOW bridge" in out and "odom=deadwheel" in out and "still to do" in out
    assert main(["enc", "--link", br.spec]) == 0
    assert capsys.readouterr().out.startswith("ok enc a")
    assert main(["link", "channel", "11", "--link", br.spec]) == 0
    assert "car and bridge on channel 11" in capsys.readouterr().out and br.channel == 11


# ----------------------------------------------------------------------------- dead-wheel calibration
def _scripted(*answers):
    it = iter(answers)

    def ask(prompt):
        a = next(it)
        return a(prompt) if callable(a) else a
    return ask


@pytest.fixture
def udp_emulator():
    from rc_drift_sim.deploy.rc_car import CarLink
    from rc_drift_sim.deploy.rc_emulator import CarEmulator
    made = []

    def make(**kw):
        emu = CarEmulator(port=0, **kw).start()
        link = CarLink("127.0.0.1", emu.port, keepalive_s=0.1)
        link.connect()
        made.append((emu, link))
        return emu, link
    yield make
    for emu, link in made:
        link.close()
        emu.stop()


def test_deadwheel_calibration_recovers_radii_signs_and_gyro_gain(udp_emulator):
    from rc_drift_sim.deploy import rc_tools as T
    emu, link = udp_emulator(odom="deadwheel")                # defaults; radii, encoder B's sign, gyro gain hidden
    link.set("dw_a_y", 0.03)                                  # measured with a ruler
    link.set("dw_b_x", -0.05)

    def by_hand(cmd, seconds):
        return lambda _: link.text(f"emu {cmd}") and time.sleep(seconds + 0.3) or ""
    say = lambda *a: None                                     # noqa: E731
    res = T.calibrate_odom(link, 1.5, _scripted("", "", by_hand("push 1.0 1.5", 1.5),
                                                "", by_hand("push 0.6 1.0 90", 1.0), "0.6",
                                                "", by_hand(f"spin {math.pi} 4.0", 4.0), ""), say)
    assert res["dw_a_r"] == pytest.approx(0.0207, rel=0.03) and res["dw_a_dir"] == 1
    assert res["dw_b_r"] == pytest.approx(0.0193, rel=0.03) and res["dw_b_dir"] == -1     # B counted backwards
    assert res["turns"] == 2 and res["gyro_scale"] == pytest.approx(1 / 1.03, rel=0.02) and res["imu_flip"] == 0
    assert int(link.get("calibrated")) & P.CAL_ODOM
    # calibrated: a diagonal push and a turn now read true
    link.text("odom_reset")
    link.text("emu push 0.8 1.0 45")
    time.sleep(1.3)
    t = link.wait_telemetry(timeout=0.5)
    assert math.hypot(t.pos_x, t.pos_y) == pytest.approx(0.8, rel=0.05)
    assert math.atan2(t.pos_y, t.pos_x) == pytest.approx(math.radians(45), abs=0.05)
    link.text(f"emu spin {-math.pi / 2} 1.0")
    rows = T._collect(link, 1.3)
    yaw = T._integrate(rows, lambda t: t.gyro_z)
    assert yaw == pytest.approx(-math.pi / 2, rel=0.05)


def test_deadwheel_check_names_the_reversed_wheel(udp_emulator):
    from rc_drift_sim.deploy import rc_tools as T
    emu, link = udp_emulator(odom="deadwheel")                 # wheel B counts backwards until calibrated
    said = []
    push = lambda _: link.text("emu push 0.8 1.0 90") and ""  # noqa: E731
    res = T.check(link, ask=lambda p: push(p) if "LEFT" in p else "", say=said.append, names=["left"], timeout=2.0)
    assert not res["left"]["ok"] and res["left"]["peak"] < -0.3
    assert any("dw_b_dir -1" in s for s in said)


def test_otos_car_still_calibrates_through_calibrate_odom(udp_emulator):
    from rc_drift_sim.deploy import rc_tools as T
    emu, link = udp_emulator()
    assert link.info()["odom"] == "otos"
    push = lambda _: link.text("emu push 1.0 2.0") and time.sleep(2.3) or ""  # noqa: E731
    res = T.calibrate_odom(link, 2.0, _scripted("", push), lambda *a: None)
    assert res["otos_linear"] == pytest.approx(1 / 1.04, rel=0.02)


def test_forward_wiring_test_drives_the_lifted_car(udp_emulator):
    from rc_drift_sim.deploy import rc_tools as T
    emu, link = udp_emulator()                                # uncalibrated: the raw command needs no motor table
    link.text("emu lift 1")
    res = T.forward(link, 0.2, 1.5, 0.5, ask=lambda _: "", say=lambda *a: None)
    assert res["enabled"] > 40 and res["out_throttle"] == pytest.approx(0.2) and res["out_steer"] == pytest.approx(0.5)
    assert res["wheel_rear"] > 0.5
    t = link.wait_telemetry(link.latest.seq + 1, timeout=0.5)       # a frame from after the test
    assert t.mode == P.MODE_MANUAL
    link.text("emu deadman 0")                                # trigger not held: refused, and says why
    res = T.forward(link, 0.2, 0.5, ask=lambda _: "", say=lambda *a: None)
    assert res["enabled"] == 0 and res["not_enabled_because"]


def test_forward_and_info_without_a_receiver(udp_emulator, capsys):
    from rc_drift_sim.deploy import rc_tools as T
    from rc_drift_sim.deploy.rc_car import uses_receiver
    emu, link = udp_emulator(receiver=False)                  # use_rc 0: no trigger to hold; the laptop holds it
    assert not uses_receiver(link)
    link.text("emu lift 1")
    res = T.forward(link, 0.2, 1.0, ask=lambda _: "", say=lambda *a: None)
    assert res["enabled"] > 25 and res["out_throttle"] == pytest.approx(0.2)
    time.sleep(0.3)                                           # the transmitter stopped: the car sees no dead-man
    t = link.wait_telemetry(link.latest.seq, timeout=0.5)
    assert not t.has(P.F_DEADMAN) and t.mode == P.MODE_MANUAL
    with pytest.raises(CarError, match="no receiver"):
        T.calibrate_rc(link, ask=lambda _: "", say=lambda *a: None)
