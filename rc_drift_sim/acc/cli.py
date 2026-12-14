"""``driftsim-acc``: RL traction control in Assetto Corsa Competizione (offline sessions only).

Setup on the Windows PC with ACC (docs/ACC.md has the details):

    driftsim-acc pedals                       # find your throttle pedal, calibrate it, pick a mode button
    driftsim-acc bind                         # wiggles the vJoy throttle so ACC's controls screen can bind it
    driftsim-acc probe                        # check the telemetry reads right (speed, gear, rpm, lap)

Driving (you drive; the add-on only ever lowers your throttle):

    driftsim-acc run --mode pi                # classical slip control
    driftsim-acc run --mode pi-preview        # ... looking ahead on the grip map it builds lap by lap
    driftsim-acc run --mode rl                # the residual RL policy on top, learning while you drive
    driftsim-acc run --mode rl --ab pi        # alternate laps: rl, pi, rl, pi ... (a fair comparison)
    driftsim-acc run --mode rl --model acc_runs/<earlier run> --no-learn --no-explore   # drive a trained policy

Without the game (anywhere, faster than real time):

    driftsim-acc standin --compare --laps 10  # off vs pi vs pi-preview on the stand-in car
    driftsim-acc standin --mode rl --laps 60  # train the residual policy on the stand-in

Every run writes ``acc_runs/<time>/``: laps.csv (per lap: mode, time, cut time, spins, slip), steps.csv
(50 Hz), episodes.jsonl, updates.jsonl, best.pt / policy.pt, gripmap.npz.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import time
from pathlib import Path

from .config import AccSettings, RLConfig, TCConfig, to_dict
from .runner import MODES, Runner, run_realtime


def _resume_path(model: str | None) -> str | None:
    if not model:
        return None
    p = Path(model)
    if p.is_dir():
        for name in ("best.pt", "policy.pt"):
            if (p / name).is_file():
                return str(p / name)
        raise SystemExit(f"{p} has no best.pt or policy.pt")
    if not p.is_file():
        raise SystemExit(f"{p} does not exist")
    return str(p)


def _out_dir(a) -> Path:
    if a.out:
        return Path(a.out)
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path("acc_runs") / f"{stamp}_{a.mode}{'_ab-' + a.ab if a.ab else ''}{'_standin' if a.cmd == 'standin' else ''}"


def _make_learner(a, n_in: int, rl: RLConfig, out: Path, inline: bool):
    if a.mode != "rl" and a.ab != "rl":
        return None
    from .learner import InlineLearner, ProcessLearner
    cls = InlineLearner if inline else ProcessLearner
    return cls(n_in, rl, out, _resume_path(a.model))


def _write_meta(out: Path, a, tc: TCConfig, rl: RLConfig) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps(dict(args={k: v for k, v in vars(a).items() if k != "func"},
                                                  tc=to_dict(tc), rl=to_dict(rl)), indent=2, default=str))


# ---------------------------------------------------------------------------------------------- commands
def cmd_probe(a) -> int:
    from .shm import RAIN, AccSource
    src = AccSource()
    print("Drive a few hundred metres and compare with the game. Ctrl+C to stop.")
    try:
        while True:
            t = src.read()
            ph = src.shm.physics()
            print(f"{t.status:6s} {t.car or '-':22s} {t.track or '-':16s} online={int(t.online)} lap {t.lap} "
                  f"pos {t.pos:.3f} | {t.speed * 3.6:5.1f} km/h vx {t.vx:6.2f} vy {t.vy:+5.2f} gear {t.gear} "
                  f"rpm {t.rpm} gas {t.gas:.2f} brake {t.brake:.2f} steer {t.steer:+.2f} | "
                  f"wheels {' '.join(f'{w:5.1f}' for w in t.wheel_w)} rad/s | lat {t.ay_g:.2f} g "
                  f"yaw {t.yaw_rate:+.2f} | ACC TC {t.acc_tc_level} {'*' if t.acc_tc_active else ' '} "
                  f"rain {RAIN.get(t.rain, t.rain)} | fwd axis {src.axes.fwd}{' (locked)' if src.axes.locked else ''}",
                  flush=True)
            if a.raw:
                print("   localVelocity", [round(x, 2) for x in ph.localVelocity], "accG", [round(x, 2) for x in ph.accG],
                      "localAngularVel", [round(x, 2) for x in ph.localAngularVel], "slipRatio",
                      [round(x, 3) for x in ph.slipRatio])
            time.sleep(0.2)
    except KeyboardInterrupt:
        return 0


def cmd_pedals(a) -> int:
    from .devices import list_controllers
    s = AccSettings.load()
    if a.device is None:
        ctrls = list_controllers()
        if not ctrls:
            print("No game controllers found. Is the pedal set plugged in?")
            return 1
        print("Press and release the throttle pedal while this runs; the axis that swings is yours. Ctrl+C to stop.")
        try:
            while True:
                for c in list_controllers():
                    print(f"  [{c['index']}] {c['name'][:30]:30s} axes {c['axes']}")
                print()
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nThen: driftsim-acc pedals --device N --axis K [--button B]")
            return 0
    from .devices import PedalInput
    p = PedalInput(a.device, a.axis, 0.0, 1.0)
    input(f"{p.name}: release the throttle fully and press Enter ")
    p.pg.event.pump()
    released = p.js.get_axis(a.axis)
    input("now hold the throttle fully down and press Enter ")
    p.pg.event.pump()
    pressed = p.js.get_axis(a.axis)
    if abs(pressed - released) < 0.2:
        print(f"axis {a.axis} barely moved ({released:.2f} -> {pressed:.2f}): wrong axis?")
        return 1
    s.pedal_device, s.pedal_name, s.pedal_axis = a.device, p.name, a.axis
    s.pedal_released, s.pedal_pressed = released, pressed
    if a.button is not None:
        s.toggle_button = a.button
    path = s.save()
    print(f"saved to {path}: released {released:.3f}, pressed {pressed:.3f}"
          + (f", mode button {s.toggle_button}" if s.toggle_button is not None else ""))
    return 0


def cmd_bind(a) -> int:
    from .devices import VJoyOutput
    s = AccSettings.load()
    out = VJoyOutput(s.vjoy_device, a.axis or s.vjoy_axis)
    if a.axis:
        s.vjoy_axis = a.axis.upper()
        s.save()
    print(f"In ACC: Options > Controls > Throttle > bind, then let this sweep vJoy {s.vjoy_device} axis "
          f"{s.vjoy_axis}. Unbind the throttle from your real pedal. Ctrl+C to stop.")
    try:
        k = 0
        while True:
            out.set(0.5 + 0.5 * ((k // 20) % 2) if k % 40 < 20 else 0.0)
            k += 1
            time.sleep(0.05)
    except KeyboardInterrupt:
        out.close()
        return 0


def cmd_run(a) -> int:
    from .agent import n_obs
    from .devices import PedalInput, VJoyOutput
    from .shm import AccSource
    s = AccSettings.load()
    if s.pedal_device is None:
        raise SystemExit("no throttle pedal set up yet: run `driftsim-acc pedals` first")
    src = AccSource()
    st = src.shm.static()
    if st.isOnline:
        raise SystemExit("ACC reports an online session. This add-on is for offline / single-player testing only.")
    tc, rl = TCConfig(), RLConfig(seed=a.seed)
    out = _out_dir(a)
    _write_meta(out, a, tc, rl)
    pedal = PedalInput(s.pedal_device, s.pedal_axis, s.pedal_released, s.pedal_pressed, s.toggle_button)
    output = VJoyOutput(s.vjoy_device, s.vjoy_axis)
    learner = _make_learner(a, n_obs(rl), rl, out, inline=False)
    runner = Runner(src, pedal, output, mode=a.mode, tc=tc, rl=rl, out=out, learner=learner, learn=not a.no_learn,
                    explore=not a.no_explore, ab=a.ab, settings=s, map_dir=AccSettings.path().parent / "acc_maps")
    print(f"{a.mode}{' / ' + a.ab + ' on alternate laps' if a.ab else ''}: drive. Ctrl+C stops "
          f"(the throttle drops to 0 when it does). Writing {out}")
    run_realtime(runner, a.minutes)
    print(f"done: {len(runner.laps)} laps in {out}")
    return 0


def cmd_standin(a) -> int:
    import numpy as np
    from .agent import n_obs
    from .standin import StandIn, StandInPedal

    def one(mode: str, ab: str | None, out: Path | None) -> Runner:
        a.mode, a.ab = mode, ab
        tc, rl = TCConfig(), RLConfig(seed=a.seed)
        if out is not None:
            _write_meta(out, a, tc, rl)
        game = StandIn(seed=a.seed, wet=not a.dry)
        learner = _make_learner(a, n_obs(rl), rl, out, inline=True) if out is not None or mode == "rl" else None
        r = Runner(game, StandInPedal(game), game, mode=mode, tc=tc, rl=rl, out=out, learner=learner,
                   learn=not a.no_learn, explore=not a.no_explore, ab=ab, quiet=a.compare, log_steps=a.steps)
        while game.lap < a.laps + 1:          # lap 0 starts at speed mid-straight: dropped from the summary
            game.advance()
            r.tick()
        r.close()
        return r

    def summary(name: str, r: Runner) -> str:
        laps = r.laps[1:]
        return (f"{name:12s} {np.mean([l['time_s'] for l in laps]):8.2f} s  incidents {sum(l.get('incidents', 0) for l in laps):3d}"
                f"  TC cutting {np.mean([l['cut_s'] for l in laps]):5.1f} s/lap  max slip {np.mean([l['max_slip'] for l in laps]):.2f}")

    if a.compare:
        print(f"stand-in, {a.laps} laps each ({'dry' if a.dry else 'wet patches at two corner exits'}):")
        for mode in ("off", "pi", "pi-preview"):
            print(summary(mode, one(mode, None, None)), flush=True)
        if a.model:
            a.no_learn, a.no_explore = True, True
            print(summary("rl (frozen)", one("rl", None, None)), flush=True)
        return 0
    out = _out_dir(a)
    r = one(a.mode, a.ab, out)
    print(summary(a.mode, r))
    print(f"written to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="driftsim-acc", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe", help="print the decoded telemetry (check the shared-memory layout)")
    p.add_argument("--raw", action="store_true", help="also the raw car-frame vectors")
    p.set_defaults(func=cmd_probe)
    p = sub.add_parser("pedals", help="find and calibrate the throttle pedal")
    p.add_argument("--device", type=int, default=None)
    p.add_argument("--axis", type=int, default=0)
    p.add_argument("--button", type=int, default=None, help="a button on the same device that cycles the TC mode")
    p.set_defaults(func=cmd_pedals)
    p = sub.add_parser("bind", help="sweep the vJoy throttle so ACC can bind it")
    p.add_argument("--axis", default=None, help="vJoy axis (default Z)")
    p.set_defaults(func=cmd_bind)
    for name, fn in (("run", cmd_run), ("standin", cmd_standin)):
        p = sub.add_parser(name, help="drive ACC with traction control" if name == "run" else "the same on the stand-in car")
        p.add_argument("--mode", default="pi", choices=MODES)
        p.add_argument("--ab", default=None, choices=MODES, help="alternate laps between --mode and this mode")
        p.add_argument("--model", default=None, help="start the RL policy from an earlier run folder (best.pt) or .pt")
        p.add_argument("--no-learn", action="store_true", help="drive the policy without updating it")
        p.add_argument("--no-explore", action="store_true", help="drive the policy's mean action (no exploration)")
        p.add_argument("--out", default=None)
        p.add_argument("--seed", type=int, default=0)
        if name == "run":
            p.add_argument("--minutes", type=float, default=None)
        else:
            p.add_argument("--laps", type=int, default=10)
            p.add_argument("--dry", action="store_true", help="no wet patches")
            p.add_argument("--compare", action="store_true", help="off vs pi vs pi-preview (and --model frozen)")
            p.add_argument("--steps", action="store_true", help="also write steps.csv")
        p.set_defaults(func=fn)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
