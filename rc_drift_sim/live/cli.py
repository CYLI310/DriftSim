"""``driftsim-live``: drive the car with the trained policy and keep training it on the car, in real time.

    driftsim-live --model rl_runs/<run> --car rc                       # the real car (firmware/driftcar)
    driftsim-live --model rl_runs/<run> --car emu                      # the same against the car emulator
    driftsim-live --model rl_runs/<run> --car sim --minutes 5          # DriftSim directly, faster than real time
    driftsim-live --model live_runs/<previous> --car rc                # carry on where a live run stopped
    driftsim-live --model rl_runs/<run> --car rc --no-learn            # drive and log only

Open http://127.0.0.1:8770 for the live view (the policy's drift, the episodes, the updates) and its
buttons: pause learning, drive without exploration, revert to the best version, stop. Everything is
written to ``live_runs/<time>/``: steps.csv (every control step), episodes.jsonl, updates.jsonl,
policy.pt / best.pt (the trainer's format: ``driftsim-export live_runs/<time>`` exports the car-tuned
policy for driftsim-drive and BeamNG), start/ (the policy it started from, exported).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import multiprocessing as mp
import signal
import threading
import time
from pathlib import Path

from .config import LiveConfig


def build_car(a: argparse.Namespace, meta: dict):
    if a.car == "sim":
        from ..deploy.car_loop import SimCar
        return SimCar(meta, grip=a.grip, seed=a.seed), None
    if a.car == "emu":
        from ..deploy.rc_car import CarLink, RCCar
        from ..deploy.rc_emulator import start_process
        emu, port = start_process(meta, grip=a.grip, seed=a.seed, lockstep=a.fast, calibrated=True,
                                  receiver=not a.no_receiver)
        car = RCCar(CarLink("127.0.0.1", port))
        car.has_deadman = a.no_receiver          # the emulated driver never lets go of the trigger; you hold Space
        return car, emu
    if a.car == "rc":
        from ..deploy.rc_car import RCCar, open_link
        return RCCar(open_link(a.link, a.host, a.port), require_calibrated=not a.uncalibrated), None
    raise ValueError("--car must be rc, emu or sim")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="driftsim-live", description="Live RL on the car: drive and keep learning.")
    ap.add_argument("--model", required=True, help="training run folder (best.pt / policy.pt), a .pt, or a live run folder")
    ap.add_argument("--car", default="rc", choices=["rc", "emu", "sim"], help="rc: the real car; emu: the emulator; sim: DriftSim")
    ap.add_argument("--link", default=None, help="how to reach the car: auto (default: the ESP-NOW bridge on USB, "
                    "else the car's Wi-Fi) | espnow[:SERIAL_PORT] | udp[:HOST[:PORT]]")
    ap.add_argument("--host", default=None, help="the car's IP over Wi-Fi (implies --link udp)")
    ap.add_argument("--port", type=int, default=4210)
    ap.add_argument("--uncalibrated", action="store_true", help="drive although calibrations are missing")
    ap.add_argument("--out", default=None, help="run folder (default live_runs/<time>)")
    ap.add_argument("--minutes", type=float, default=None, help="stop after this much car time")
    ap.add_argument("--episodes", type=int, default=None, help="stop after this many episodes")
    ap.add_argument("--no-learn", action="store_true", help="drive the policy and log only")
    ap.add_argument("--explore", type=float, default=None, help="exploration std as a share of the trained one (0.5)")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-steps", type=int, default=None, help="control steps per update (1500 = 30 s)")
    ap.add_argument("--beta", type=float, default=None, help="fixed target |sideslip| (deg; default random as trained)")
    ap.add_argument("--speed", type=float, default=None, help="fixed target speed (m/s)")
    ap.add_argument("--v-max", type=float, default=None, help="safety-filter speed limit (default 2.2 m/s)")
    ap.add_argument("--geofence", type=float, default=None, help="m from the episode's start (0 = off; default 5)")
    ap.add_argument("--episode-s", type=float, default=None)
    ap.add_argument("--no-auto-continue", action="store_true", help="re-press the trigger before every episode")
    ap.add_argument("--grip", type=float, default=None, help="sim / emu: surface grip multiplier")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast", action="store_true", help="emu: lockstep, faster than real time")
    ap.add_argument("--dashboard-port", type=int, default=8770, help="0 = no dashboard")
    ap.add_argument("--no-receiver", action="store_true", help="emu: a car without a receiver (use_rc 0), driven "
                    "from the dashboard's Drive panel (hold Space); the real car's own use_rc decides for --car rc")
    a = ap.parse_args(argv)

    import numpy as np
    from ..deploy.runtime import PolicyRuntime
    from ..rl.export import export_final
    from ..rl.ppo import load_checkpoint
    from .actor import LiveActor, LiveStatus
    from .learner import checkpoint_path, learner_main

    cfg = LiveConfig(seed=a.seed)
    for key, val in (("explore", a.explore), ("lr", a.lr), ("batch_steps", a.batch_steps), ("target_beta_deg", a.beta),
                     ("target_speed", a.speed), ("geofence_m", a.geofence), ("episode_s", a.episode_s)):
        if val is not None:
            cfg = cfg.replace(**{key: val})
    if a.v_max is not None:
        cfg = cfg.replace(v_max=a.v_max)
    cfg = cfg.replace(learn=not a.no_learn, auto_continue=not a.no_auto_continue)
    ckpt = checkpoint_path(a.model)
    out = Path(a.out or Path("live_runs") / _dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "live_config.json").write_text(json.dumps(dict(cfg.to_dict(), model=str(ckpt), car=a.car), indent=1))
    start = export_final(ckpt, out=out / "start", onnx=False)
    print(f"start policy: {ckpt} (exported to {start['folder']})", flush=True)
    rt = PolicyRuntime(out / "start", safety={"v_max": cfg.v_max} if cfg.v_max else None)
    _, env_cfg, _, ck = load_checkpoint(ckpt)
    live = ck.get("live") or {}
    log_std = np.asarray(live["behaviour_log_std"]) if live.get("behaviour_log_std") else \
        ck["state_dict"]["log_std"].numpy() + math.log(max(cfg.explore, 1e-3))
    car, emu = build_car(a, rt.meta)
    status = LiveStatus()
    status.set(model=str(ckpt), car=a.car, out=str(out), version=int(live.get("version", 0)))

    to_l = from_l = proc = None
    if cfg.learn:
        ctx = mp.get_context("spawn")
        to_l, from_l = ctx.Queue(), ctx.Queue()
        proc = ctx.Process(target=learner_main, args=(str(ckpt), cfg.to_dict(), str(out), to_l, from_l), daemon=True)
        proc.start()
        print("learner starting ...", flush=True)
        msg = from_l.get(timeout=120)              # the first message: the learner's starting weights
        if msg[0] != "weights":
            raise RuntimeError(f"learner failed to start: {msg}")
        rt.w = {k: np.asarray(v) for k, v in msg[2].items()}
        log_std = np.asarray(msg[3])
    actor = LiveActor(rt, car, cfg, env_cfg, log_std, out=out, to_learner=to_l, from_learner=from_l, status=status)
    actor.version = status.state["version"]

    server = None
    if a.dashboard_port:
        from .dashboard import serve
        server = serve(status, a.dashboard_port, car=car)
        print(f"live view: http://127.0.0.1:{server.server_address[1]}", flush=True)
    stop_flag = threading.Event()
    try:
        signal.signal(signal.SIGINT, lambda *_: stop_flag.set())
    except ValueError:                           # not the main thread (tests): Ctrl-C is not ours to catch
        pass

    def stopping() -> bool:
        return stop_flag.is_set() or status.state.get("stop_requested", False)

    def show() -> None:
        last = 0
        while not stop_flag.is_set():
            time.sleep(1.0)
            with status.lock:
                eps = status.episodes[last:]
                last = len(status.episodes)
                st = dict(status.state)
            for e in eps:
                print(f"episode {e['index']:4d}  v{e['version']:<3d} {'eval ' if e['eval'] else ''}return {e['ret']:7.1f}  "
                      f"beta {e['beta_deg']} (target {e['target_beta_deg']})  speed {e['speed']} ({e['target_speed']})  "
                      f"end {e['end']}", flush=True)
            if st.get("note"):
                print(f"  note: {st['note']}", flush=True)
                status.set(note="")
    threading.Thread(target=show, daemon=True).start()
    print(f"driving ({'learning' if cfg.learn else 'no learning'}); hold the trigger (or Space in the live view's "
          "Drive panel, for a car without a receiver) to run episodes, Ctrl-C stops", flush=True)
    try:
        actor.run(seconds=a.minutes * 60 if a.minutes else None, episodes=a.episodes, stop=stopping)
    finally:
        stop_flag.set()
        if proc is not None:
            to_l.put(("stop",))
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
        if emu is not None:
            emu.terminate()
        if server is not None:
            server.shutdown()
    eps = status.episodes
    print(json.dumps(dict(out=str(out), episodes=len(eps), updates=len(status.updates), final_version=actor.version,
                          best=status.state.get("best_version")), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
