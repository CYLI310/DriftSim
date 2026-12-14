"""The ACC traction-control add-on (rc_drift_sim.acc), without the game: structs, controller, guards,
learner, and closed loop on the stand-in car."""
from __future__ import annotations

import ctypes
import math

import numpy as np
import pytest

from rc_drift_sim.acc.agent import n_obs
from rc_drift_sim.acc.config import AccSettings, RLConfig, TCConfig
from rc_drift_sim.acc.devices import FakeOutput
from rc_drift_sim.acc.runner import Runner
from rc_drift_sim.acc.shm import (AxisDetector, Graphics, Physics, Static, Telemetry, decode, set_wstr, wstr,
                                  STATUS_LIVE)
from rc_drift_sim.acc.standin import StandIn, StandInPedal
from rc_drift_sim.acc.tc import GripMap, SlipController, SlipEstimator


def _pages(speed=30.0, gear_acc=4, status=STATUS_LIVE, online=0):
    ph, gr, st = Physics(), Graphics(), Static()
    ph.packetId, ph.speedKmh, ph.gear, ph.rpms = 7, speed * 3.6, gear_acc, 6500
    ph.localVelocity[0], ph.localVelocity[2] = 0.5, speed
    ph.accG[0], ph.accG[2] = -1.2, 0.3
    for k in range(4):
        ph.wheelAngularSpeed[k] = speed / 0.34
    ph.localAngularVel[1] = 0.2
    gr.status, gr.completedLaps, gr.normalizedCarPosition, gr.TC = status, 3, 0.25, 2
    set_wstr(st.carModel, "porsche_992_gt3_r")
    set_wstr(st.track, "spa")
    st.trackSPlineLength, st.maxRpm, st.isOnline = 7004.0, 9250, online
    return ph, gr, st


def test_struct_layout_and_decode():
    # wchar_t strings as UTF-16 units: the same layout on every platform (c_wchar is 4 bytes off Windows)
    assert ctypes.sizeof(Static) % 4 == 0 and Static.carModel.size == 66
    assert Physics.localVelocity.offset > Physics.wheelAngularSpeed.offset
    ph, gr, st = _pages()
    t = decode(ph, gr, st, AxisDetector())
    assert wstr(st.carModel) == "porsche_992_gt3_r" and t.car == "porsche_992_gt3_r" and t.track == "spa"
    assert t.status == "live" and t.gear == 3 and t.lap == 3 and t.track_len == 7004.0
    assert t.vx == pytest.approx(30.0) and t.vy == pytest.approx(0.5) and t.ay_g == pytest.approx(1.2)
    assert t.acc_tc_level == 2 and not t.online
    # bytes in, bytes out: what the stand-in writes is what the reader would read from the mapping
    raw = bytes(ph)
    assert decode(Physics.from_buffer_copy(raw), gr, st, AxisDetector()).vx == pytest.approx(30.0)


def test_axis_detector_finds_a_flipped_forward_axis():
    det = AxisDetector(need=10)
    ph, gr, st = _pages()
    ph.localVelocity[0], ph.localVelocity[2] = -30.0, 0.4      # forward on -x instead of +z
    for _ in range(12):
        t = decode(ph, gr, st, det)
    assert det.locked and det.fwd == (0, -1)
    assert t.vx == pytest.approx(30.0) and abs(t.vy) == pytest.approx(0.4)


def test_controller_only_ever_lowers_the_throttle_and_cuts_wheelspin():
    c = SlipController(TCConfig())
    outs = []
    for k in range(300):
        slip = 0.04 if k < 100 else 0.35                     # wheelspin from step 100
        outs.append(c.step(1.0, slip, 0.2, 30.0, 0.003))
        assert outs[-1] <= 1.0
    assert outs[99] == pytest.approx(1.0) and outs[-1] < 0.5
    assert c.step(0.3, 0.0, 0.0, 30.0, 0.003) <= 0.3          # never above the pedal
    assert c.step(0.8, 1.0, 0.0, 2.0, 0.003) == 0.8           # below v_active: the pedal passes through
    # less slip is allowed in a corner (friction circle)
    assert c.target(1.5) < c.target(0.0)


def test_slip_estimator_learns_the_rolling_radii():
    est = SlipEstimator()
    t = Telemetry(vx=40.0, speed=40.0, gas=0.2, wheel_w=(40 / 0.33, 40 / 0.33, 40 / 0.345, 40 / 0.345))
    for _ in range(400):
        est.learn(t, 0.0)
    assert est.calibrated
    assert est.radii[0] == pytest.approx(0.33, abs=1e-3) and est.radii[3] == pytest.approx(0.345, abs=1e-3)
    spin = Telemetry(vx=20.0, wheel_w=(0, 0, 22 / 0.345, 20 / 0.345))
    assert est.slip(spin) == pytest.approx(0.1, abs=0.005)


def test_grip_map_preview_and_save(tmp_path):
    gm = GripMap(1000.0)
    for pos, mu_ax in ((0.10, 0.9), (0.20, 0.4)):              # dry-ish at 100 m, slippery at 200 m
        t = Telemetry(vx=20.0, pos=pos, ay_g=0.0)
        for _ in range(20):
            gm.update(t, mu_ax, 0.2, 0.1)
    assert gm.preview_ratio(0.10, 100.0) < 0.7                 # grip drops 100 m ahead
    assert gm.preview_ratio(0.50, 50.0) == 1.0                 # unknown: no change
    gm.save(tmp_path / "m.npz")
    assert GripMap.load(tmp_path / "m.npz").preview_ratio(0.10, 100.0) == pytest.approx(gm.preview_ratio(0.10, 100.0))


class _Src:
    def __init__(self):
        self.tel = Telemetry(packet=1, status="live", vx=30.0, speed=30.0, gear=3, gas=0.3, wheel_w=(91, 91, 110, 110),
                             track_len=3000.0, car="c", track="t")
        self.t = 0.0

    def read(self):
        return self.tel

    def clock(self):
        return self.t


class _Pedal:
    def __init__(self, v):
        self.v = v

    def read(self):
        return self.v, False


def test_runner_guards_pass_the_pedal_through():
    src, out = _Src(), FakeOutput()
    r = Runner(src, _Pedal(0.9), out, mode="pi", quiet=True)
    for k in range(50):                                        # heavy wheelspin: the controller cuts
        src.t += 0.003
        src.tel.packet += 1
        r.tick()
    assert out.value < 0.9
    src.tel.status = "pause"
    r.tick()
    assert out.value == 0.9 and "pause" in r.passthrough_reason
    src.tel.status = "live"
    src.t += 1.0                                               # packets stop coming: frozen telemetry
    r.tick()
    assert out.value == 0.9 and "frozen" in r.passthrough_reason
    src.tel.online = True
    src.tel.packet += 1
    r.tick()
    assert out.value == 0.9 and "online" in r.passthrough_reason
    src.tel.online = False
    src.tel.packet += 1
    src.tel.vy = float("nan")
    r.tick()
    assert out.value == 0.9
    r.close()
    assert out.value == 0.0                                    # on exit the throttle drops to 0


def _laps(mode, laps=2, **kw):
    g = StandIn(seed=3)
    r = Runner(g, StandInPedal(g), g, mode=mode, quiet=True, log_steps=False, **kw)
    while g.lap < laps + 1:
        g.advance()
        r.tick()
    return r


def test_standin_traction_control_prevents_spins():
    off, pi = _laps("off"), _laps("pi")
    inc = lambda r: sum(l["incidents"] for l in r.laps[1:])      # noqa: E731
    assert inc(off) > 0 and inc(pi) == 0
    assert np.mean([l["time_s"] for l in pi.laps[1:]]) < np.mean([l["time_s"] for l in off.laps[1:]])
    assert max(l["max_slip"] for l in pi.laps[1:]) < 0.3
    assert pi.est.calibrated and pi.est.radii[2] == pytest.approx(0.345, abs=0.005)


def test_learner_updates_and_rolls_back(tmp_path):
    pytest.importorskip("torch")
    from rc_drift_sim.acc.learner import InlineLearner
    cfg = RLConfig(batch_steps=200, rollback_episodes=4, minibatch=64)
    n = n_obs(cfg)
    L = InlineLearner(n, cfg, tmp_path)
    assert L.poll()[0][0] == "weights"
    rng = np.random.default_rng(0)

    def ep(version, ret):
        k = 60
        return dict(obs=rng.standard_normal((k, n)).astype(np.float32), act=rng.standard_normal((k, 2)).astype(np.float32),
                    logp=np.full(k, -2.0, np.float32), rew=np.full(k, ret / k, np.float32),
                    final_obs=np.zeros(n, np.float32), terminated=False, version=version, ret=ret, explore=True)
    for _ in range(4):
        L.send(("episode", ep(0, 10.0)))
    msgs = L.poll()
    assert any(m[0] == "weights" and m[1] == 1 for m in msgs)    # judged, then updated -> version 1
    assert (tmp_path / "best.pt").is_file() and (tmp_path / "policy.pt").is_file()
    for _ in range(4):
        L.send(("episode", ep(1, 2.0)))                         # much worse: thrown away
    msgs = L.poll()
    assert any(m[0] == "update" and m[1].get("rollback") for m in msgs)
    assert L.learner.lr == pytest.approx(cfg.lr / 2)


def test_rl_mode_closed_loop_on_the_standin(tmp_path):
    pytest.importorskip("torch")
    from rc_drift_sim.acc.learner import InlineLearner
    cfg = RLConfig(batch_steps=300, rollback_episodes=5)
    r = _laps("rl", laps=3, rl=cfg, out=tmp_path, learner=InlineLearner(n_obs(cfg), cfg, tmp_path))
    r.close()
    assert sum(l["incidents"] for l in r.laps[1:]) == 0
    assert (tmp_path / "laps.csv").is_file() and (tmp_path / "episodes.jsonl").is_file()
    assert r.updates, "the learner never updated"
    assert all(abs(a) <= 1.0 for a in r.action)


def test_settings_roundtrip(tmp_path):
    s = AccSettings(pedal_device=1, pedal_axis=2, radii={"car": [0.33, 0.33, 0.34, 0.34]})
    s.save(tmp_path / "acc.json")
    t = AccSettings.load(tmp_path / "acc.json")
    assert t.pedal_axis == 2 and t.radii["car"][2] == 0.34
    assert math.isclose(AccSettings.load(tmp_path / "missing.json").pedal_pressed, -1.0)


def test_cli_standin_compare(capsys):
    from rc_drift_sim.acc.cli import main
    assert main(["standin", "--compare", "--laps", "1", "--dry"]) == 0
    text = capsys.readouterr().out
    assert "pi-preview" in text and "off" in text
