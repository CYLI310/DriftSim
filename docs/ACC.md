# RL traction control in Assetto Corsa Competizione

`driftsim-acc` lets you drive ACC yourself while a traction controller outside the game decides how much of
your throttle reaches the car. ACC has no API for writing to the car's physics, so this is an external tool
rather than a mod inside the game:

```
your throttle pedal ──► driftsim-acc ──► vJoy virtual axis ──► ACC throttle
                           ▲
ACC shared memory ─────────┘   (wheel speeds, velocity, g, lap position: read-only)
```

Steering, brake and clutch stay bound to your own wheel and pedals. The add-on can only lower your
throttle (`out = min(pedal, controller)`), never raise it.

**Offline only.** Use it in single-player, hotlap or private sessions. It refuses to start in an online
session and passes your pedal straight through if one is detected mid-run. Driver aids that ACC itself
does not provide have no place in public lobbies or leagues.

## Modes

| mode | what decides the throttle |
|---|---|
| `off` | your pedal (logging only: your baseline) |
| `pi` | PI control on rear slip. The target slip falls with lateral g, like a GT3 ECU's slip map |
| `pi-preview` | `pi`, plus the target slip drops *before* a point where the grip map found less grip on earlier laps |
| `rl` | `pi-preview` with a residual RL policy on top. Every 20 ms it moves the slip target (±0.04) and scales the controller's gains (×e^±0.7). It learns online, one episode per throttle application (in practice, per corner exit) |

The RL policy starts as exactly the PI controller (its output layer is zero). The learner runs in its own
process. Every policy version drives 25 corner exits before it is judged, and a version that does worse
than the best is thrown away (the same guard as `driftsim-live`). Reward = forward acceleration − sideslip
beyond 4° − gross wheelspin − a spin − jittery actions.

**The grip map is this project's stand-in for surface prediction.** Wherever the rear tyres reach their
limit, it records the friction found (rear force over rear load, from the g readings) at that point of
the lap. A wet patch or a dirty line therefore shows up after one pass, and the controller sees it coming
on the next lap. A camera would give the same preview without the first pass. Maps are kept per track and
car in `%USERPROFILE%\.driftsim\acc_maps\`.

## Setup (Windows PC with ACC)

1. **vJoy.** Install the driver (BrunnerInnovation's or jshafer817's build) and enable device 1 with at
   least the Z axis.
2. **Python packages**, in the DriftSim environment:
   `pip install --no-cache-dir -e .[acc]` (pygame + pyvjoy). Add `torch` for the `rl` mode
   (`scripts/windows/setup_windows.ps1` already installs it).
3. **Your pedal.** `driftsim-acc pedals` lists the controllers and their axes live. Press the throttle and
   note which axis swings, then run
   `driftsim-acc pedals --device N --axis K [--button B]`. That saves the released and pressed values to
   `%USERPROFILE%\.driftsim\acc.json`. `--button` picks a wheel button that cycles off → pi → pi-preview → rl
   while you drive.
4. **Bind the throttle in ACC.** Start ACC, go to Options › Controls, choose Throttle › bind, and run
   `driftsim-acc bind` so the vJoy axis moves. Make sure your real pedal is no longer bound to the throttle.
5. **Turn off ACC's own TC** (or set it to its lowest level) so the two controllers don't fight. With
   ACC's TC on, the `off` mode is your baseline with ACC's TC instead.
6. **Check the telemetry.** Drive out of the pits and run `driftsim-acc probe`. Speed, gear, rpm and lap
   should match the game's display, `online=0`, and after a few seconds at speed `fwd axis ... (locked)`
   should appear. *The struct layout was written from Kunos' shared-memory documentation and has not been
   checked against a running game here*, so this step is the check. If something reads wrong, run
   `probe --raw` and send the output.

## Driving

```
driftsim-acc run --mode pi                      # first: let it learn the rolling radii (a lap of cruising) and the grip map
driftsim-acc run --mode rl --ab pi              # rl and pi on alternate laps: the fair comparison
driftsim-acc run --mode rl --model acc_runs/<run> --no-learn --no-explore   # the best policy, frozen
```

The console prints a status line every second (mode, speed, pedal → output, slip against its target,
policy version) and a line per lap. Ctrl+C stops the add-on and drops the vJoy throttle to 0. If the
program ever dies without that, vJoy keeps its last value, so pause the game (Esc) first.

The pedal passes through unchanged in menus, replays and pause, when the telemetry freezes, and if a
reading is not a number. Until the rolling radii are learnt (cruise on a light throttle for a while), the
slip uses a generic 0.34 m radius.

Each run writes `acc_runs/<time>/`:

- `laps.csv`: per lap: mode, time, how long the TC was cutting, spins, peak slip, mean exit acceleration
- `steps.csv`: 50 Hz
- `episodes.jsonl`, `updates.jsonl`
- `best.pt` / `policy.pt`
- `gripmap.npz`
- `run.json`: every setting

## Trying it without the game

`driftsim-acc standin` runs the same loop against a built-in GT3-like car. It is rear-wheel drive with
about 490 hp and six gears, aero, combined-slip magic-formula tyres and engine inertia on the rear axle,
on a 2.6 km circuit with wet patches at two corner exits and a scripted driver who goes flat out as soon
as each corner opens. It writes ACC's structs byte for byte, so the decoder is exercised too. It is not
ACC's physics, so tune on the game, not here.

```
driftsim-acc standin --compare --laps 10        # off vs pi vs pi-preview
driftsim-acc standin --mode rl --laps 60        # train the residual policy (about a minute)
driftsim-acc standin --compare --laps 6 --model acc_runs/<that run>
```

Results on the stand-in (2026-12-11, 6–10 laps each, 6 s penalty per spin or off):

| | lap | spins/offs | TC cutting | peak slip |
|---|---|---|---|---|
| off | 82.5 s | 12 in 6 laps | – | 3.4 |
| pi | 68.2 s | 0 | 11.9 s/lap | 0.12 |
| pi-preview | 68.2 s | 0 | 12.1 s/lap | 0.12 |
| rl after 60 laps, frozen | 68.2 s | 0 | 11.7 s/lap | 0.15 |

So on the stand-in the classical controller already does almost everything. PI reacts within tens of
milliseconds, and the scripted driver is the same every lap. The preview and the RL policy have room to
matter where reacting is too late or a fixed map is wrong: sudden grip changes at high speed, a drying
line, tyre wear, cold tyres, kerbs, and a human driver. ACC has all of those, and that's what `--ab` is
for.

## Files

`rc_drift_sim/acc/`:

- `shm.py`: structs, decoder, forward-axis detection
- `devices.py`: pedal and vJoy
- `tc.py`: slip estimate, PI controller, grip map
- `agent.py`: observation, policy, reward, episodes
- `learner.py`: PPO with rollback
- `runner.py`: the loop and its guards
- `standin.py`
- `cli.py`

Tests are in `tests/test_acc.py`.
