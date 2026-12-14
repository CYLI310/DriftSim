# The real car: build, calibrate, drive and learn live

This is the path from a trained policy to a 1/10 RC drift car that drifts by itself **and keeps
learning while it drives**:

```
 the car                                    bridge            the laptop / PC
 ┌──────────────────────────────────┐  ESP-NOW  ┌─────────┐ USB ┌──────────────────────────────────────────┐
 │ ESP32-C3 (firmware/driftcar)      │  50 Hz    │ ESP32-S3│     │ driftsim-live                            │
 │  odometry: OTOS, or two dead      │ telemetry │ ESP32-S3│     │  actor (50 Hz): policy + exploration +   │
 │   wheels + an IMU: velocity, yaw  │ ────────▶ │ (firm-  │ ──▶ │   safety filter + the on-car reward      │
 │  hall sensor: rear wheel speed    │           │ ware/   │     │  learner (own process): PPO fine-tuning, │
 │  receiver: dead-man, takeover     │ ◀──────── │ bridge) │ ◀── │   rollback to the best version           │
 │  supervisor: neutral within       │  command  └─────────┘     │  dashboard: http://127.0.0.1:8770        │
 │   100 ms if anything is wrong     │  (answers each telemetry) └──────────────────────────────────────────┘
 │  servo + ESC                      │
 └──────────────────────────────────┘
```

A laptop's Wi-Fi card cannot do ESP-NOW, so a second ESP32 (an S3) on the laptop's USB carries the frames (the
**bridge**: nothing is wired to it). ESP-NOW needs no access point and no network to join, and its
round trip is shorter and steadier than Wi-Fi UDP. The car can still run Wi-Fi instead (its access point
`driftcar`, or your network): `driftsim-car link ap`, then `--link udp`. The frames are the same.

The car never runs the network. It measures, sends, and executes whatever its **supervisor**
(`firmware/driftcar/supervisor.c`) allows. The laptop runs the exact runtime of `deploy.runtime` (the
same history, scaling, network and safety filter as in training), answers every telemetry frame at
once, and learns from the episodes in a separate process so an update never delays a command.

* `driftsim-car`: connect, check every sensor's sign, calibrate (receiver, steering, odometry, wheel,
  motor), monitor, the radio link (channel, pairing), the bridge, emulate.
* `driftsim-drive --car rc`: drive the exported policy, no learning (the first runs).
* `driftsim-live --car rc`: drive and learn live.
* Everything also runs against **the car emulator** (`--car emu`, `driftsim-car emulate`): the firmware's
  protocol, console and supervisor on DriftSim physics, with hidden sensor and actuator errors to
  calibrate away. Try the whole procedure there first.

## 1. Parts

| part | notes |
|---|---|
| 1/10 RWD drift car, e.g. MST RMX 2.5 brushed RTR | matches DriftSim's `vehicle.yaml` geometry (257 mm wheelbase, 190 mm track). **Switch off the receiver's or the car's steering gyro**: it fights the policy. The receiver and ESC must be separate units (servo-lead signals) |
| ESP32-C3 SuperMini (or a Seeed XIAO ESP32-S3) | the car's computer; USB-C to flash |
| an ESP32-S3 board (XIAO ESP32-S3, DevKitC, S3 SuperMini, ...) | the bridge, on the laptop's USB; nothing wired |
| odometry, either: | |
| - SparkFun Optical Tracking Odometry Sensor (OTOS, PAA5160E1) | Qwiic / I2C; 10-27 mm above the floor, facing down; reads up to 2.5 m/s |
| - or two dead wheels + an IMU | two small omni wheels (30-50 mm) on spring-loaded arms, each turning an AS5600 magnetic encoder (diametric magnet on the axle, 0.5-3 mm from the chip); one AS5600**L** (address 0x40) for wheel B, or two plain AS5600 on two buses. IMU: LSM6DS3 / LSM6DSL / LSM6DSO / LSM6DSR, ICM-42688-P or MPU-6050 / 6500 breakout (found automatically) |
| hall sensor (A3144 / DRV5032, open collector) + 2-4 small magnets on the spur gear | rear wheel speed |
| 5 V supply for the ESP32 | a 5 V BEC / buck from the drive battery (most RC BECs give 6 V: too much for the board's 5 V pin) |
| optional: a 3-channel transmitter (CH3 switch) | `use_aux 1`: autonomy also needs the switch |
| optional: battery divider (e.g. 30k / 10k) | battery voltage in the telemetry (`battery_div`) |

## 2. Wiring

The ESP32 sits between the receiver and the actuators; all grounds common. Only the **signal** and
**ground** wires of the servo, ESC and receiver go to the ESP32: never a servo lead's red wire (the ESC's
BEC is about 6 V). The receiver and the servo stay powered from the BEC as before.

**ESP32-C3 SuperMini** (pin numbers as printed on the board; `-e c3_supermini`):

| C3 pin | connect to |
|---|---|
| 5 | steering servo signal |
| 6 | ESC signal |
| 0 | receiver CH1 (steering) signal |
| 1 | receiver CH2 (throttle) signal |
| 20 | receiver CH3 (optional aux switch) |
| 7 / 10 | I2C SDA / SCL: the OTOS, or dead wheel A (AS5600, 0x36), dead wheel B (**must be an AS5600L**, 0x40: the C3 has one I2C bus), the IMU |
| 4 | hall sensor output (pulled up internally) |
| 3 | battery divider (optional) |
| 5V / GND | a 5 V supply (USB-C while testing) |
| 2, 8, 9, 21 | leave free: 2, 8 and 9 decide how the chip boots (8 is the blue LED, 9 the BOOT button), 21 carries boot messages |

**Seeed XIAO ESP32-S3** (`-e xiao_esp32s3`):

| XIAO pin | connect to |
|---|---|
| D0 | steering servo signal |
| D1 | ESC signal |
| D2 | receiver CH1 (steering) signal |
| D3 | receiver CH2 (throttle) signal |
| D4 / D5 | I2C SDA / SCL: the OTOS (Qwiic: also 3V3 and GND), or encoder A (AS5600, 0x36), the IMU and encoder B if it is an AS5600L (0x40) |
| D6 / D7 | second I2C bus SDA / SCL: encoder B if it is a plain AS5600 (0x36) |
| D8 | receiver CH3 (optional aux switch) |
| D9 | hall sensor output (pulled up internally) |
| D10 | battery divider (optional) |
| 5V / GND | the 5 V supply |

Receiver outputs must be 3.3 V logic (most 2.4 GHz receivers are). With a 5 V receiver, put a divider on
D2, D3 and D8. Keep the receiver powered from the ESC's BEC as before, and the servo too.

**ESC settings.** Set its drag brake high. DriftSim's trained motor is a stiff wheel-speed servo that
brakes the rear wheels as soon as the throttle drops, and the policy relies on that. A coasting ESC
is a different car. Set its signal-loss failsafe to neutral as well.

**Mounting the OTOS.** It goes facing the floor at 10-27 mm (the closer to the middle of that range, the
better), as near the car's centre of mass as you can. Measure its position from the CG (forward and
left, metres): `otos_x`, `otos_y`. The firmware corrects velocity and acceleration for that lever arm,
so an offset sensor still reports the CG's motion (which is what the policy was trained on). If the
sensor is turned on the chassis, `otos_yaw` is the angle of its x axis from the car's nose.

**Mounting the dead wheels.** Wheel **A** rolls along the car (it gives the forward speed), wheel **B**
across it (the sideways speed); springs keep both on the floor without lifting the car. Measure with a
ruler, from the CG, in metres: wheel A's position to the left (`dw_a_y`, negative on the right), wheel
B's position ahead (`dw_b_x`, negative behind), and the IMU's (`imu_x`, `imu_y`; `imu_yaw` if its x axis
does not point at the nose, `imu_flip 1` if the board is upside down). The firmware turns the wheel
speeds and the gyro into the CG's velocity with those (`firmware/driftcar/estimator.c`), the same
lever-arm correction as the OTOS's. The encoders' **DIR pin must be tied to GND** (floating, it flips the
count direction at random), and the AS5600 boards' 3.3 V jumper set for 3.3 V. Breakout boards usually
carry I2C pull-ups; without any on D6 / D7, add 4.7 kΩ to 3V3. `driftsim-car enc` shows both encoders' raw
angle and magnet status (`ok`, `weak`, `strong`, `no-magnet`): turn each wheel by hand and watch it move.
The firmware reads the encoders and the IMU at 500 Hz; `odom_src` picks the sensor (0: the OTOS if it
answers, else the dead wheels).

## 3. Flash the firmware

Two programs, one per board. PlatformIO (verified builds, Arduino core 2.0.17):

```bash
pip install platformio
pio run -d firmware -e c3_supermini -t upload     # the car: ESP32-C3 SuperMini on USB-C (-e xiao_esp32s3 for a XIAO)
pio run -d firmware -e bridge_s3 -t upload        # then the bridge: any ESP32-S3 on its native USB port
                                                  #   (-e bridge for a XIAO ESP32-S3: its LED shows the link)
pio device monitor -d firmware                    # the car's serial console (115200): "info", "list", ...
pip install -e '.[car]'                           # pyserial, for the bridge
```

Arduino IDE: open `firmware/driftcar/driftcar.ino` (library "SparkFun Qwiic OTOS Arduino Library") and
`firmware/bridge/bridge.ino`, board "XIAO_ESP32S3", USB CDC On Boot enabled. The builds are verified on
the ESP32 core 2.0.17. The core 3.x branches (LEDC, watchdog and ESP-NOW callback signatures) are written
for it but have not been compiled here: prefer core 2.0.17 or PlatformIO.

At power-up the car must stand still for a second (the gyro's zero). Both boards start on ESP-NOW,
**channel 1**, and find each other: the bridge talks to whichever car answers, the car to whichever
bridge talks to it, and each learns the other's address from its first valid frame. Plug the bridge in
and every command finds it on USB by itself (`--link auto`). Each board's LED is steady while frames
arrive and blinks while none do.

```bash
driftsim-car info            # link, bridge, firmware, odometry sensors found, calibrations still to do
driftsim-car link            # both ends' counters: frames, send failures, signal strength
driftsim-car monitor         # live readings
driftsim-car latency         # telemetry -> command round trip (should be a few ms)
```

**The link.** Every command takes `--link`: `auto` (the default: the bridge if one is plugged in, else
Wi-Fi to `192.168.4.1`), `espnow` or `espnow:/dev/cu.usbmodemXXXX` (that serial port), `udp` or
`udp:HOST[:PORT]` (or `--host <ip>`). Useful when the floor's Wi-Fi is busy or there are two cars:

| command | what it does |
|---|---|
| `driftsim-car link channel 6` | move the car, then the bridge, to Wi-Fi channel 6 (1-13; pick a quiet one), and check that telemetry comes back. Saved on both |
| `driftsim-car bridge info` | the bridge alone (no car needed): its MAC, channel, the car it talks to. Also `bridge stats`, `bridge channel N`, `bridge peer <car mac>` (talk only to that car; `any` undoes it), `bridge rssi on` (signal strength on core 2.x) |
| `driftsim-car pair <bridge mac>` | the car answers only that bridge (`any` undoes it) |
| `driftsim-car link ap [ssid password]` / `link sta <ssid> <password>` / `link espnow` | the car's link from the next boot (`driftsim-car reboot`): its own access point, your network (`--host <its ip>`), or back to ESP-NOW. On Wi-Fi the laptop joins the car's network and uses `--link udp` |

If the car and the bridge end up on different channels (or the car is on Wi-Fi), the car's USB console
fixes it: `link espnow 1`, or `link` to see where it is.

## 4. Check and calibrate (in this order)

Each step is guided in the terminal; results are saved in the car's flash.

| command | what it does |
|---|---|
| `driftsim-car check` | each sensor and stick, sign by sign: still car, turn it left by hand (gyro +), push it forward (vx +) and left (vy +), roll the wheels, wheel left (+), trigger forward. Failures print the fix (e.g. `otos_mirror 1`, `dw_b_dir -1`, `imu_flip 1`) |
| `driftsim-car calibrate rc` | transmitter centre and end points (and aux switch). The ESC keeps getting what the transmitter used to send |
| `driftsim-car calibrate steer --model <final>` | servo centre, then trim each side until the road wheels sit at the trained lock (35° by default; the policy's `+1` means exactly that angle) |
| `driftsim-car calibrate odom 2.0` | the odometry, on the floor you will drive on. OTOS: push the car 2 m along a tape measure (its distance scale). Dead wheels: keep it still (gyro zero), push it forward along the tape (wheel A's radius and direction), slide it sideways to its left along the tape (wheel B's; `s` skips), then turn it on the spot, counter-clockwise, two or more whole turns back to a mark (the gyro's scale and sign) |
| `driftsim-car calibrate wheel` | push the car straight: hall-sensor metres per pulse, against the odometry |
| `driftsim-car calibrate motor --model <final>` | **wheels off the ground**, trigger held: sweeps the ESC and builds the motor table, so the policy's throttle `u` spins the rear wheels at `u` × the trained no-load speed (9.3 m/s), as the stiff DriftSim motor does |
| `driftsim-car calibrate steer-drive --model <final>` | on the floor, 2 m free: slow circles each way; the steering gain against DriftSim's trained car in the same circles, and an offer to scale the servo |
| `driftsim-car params` | every parameter (changed ones marked `*`); `driftsim-car set NAME VALUE --save` |

`driftsim-drive --car rc` and `driftsim-live --car rc` refuse an uncalibrated car (`--uncalibrated`
overrides it for a shake-down).

## 5. No receiver: DriftCar.app

The car does not need a receiver: the laptop can be its transmitter. Wire only the servo (pin 5) and the
ESC (pin 6) and ground, then once:

```bash
driftsim-car receiver off          # use_rc 0, saved on the car
scripts/mac/make_app.sh            # builds DriftCar.app (and DriftSim.app) in the repository folder
```

Double-click **DriftCar.app**, pick the policy, *Real car* (or *Emulator* to practise), *Learn* or *Drive
only*. It starts `driftsim-live` in the background and opens its live view, whose **Drive** panel is the
transmitter (sent 50 times a second over the same link):

| key | does |
|---|---|
| hold **Space** | the dead-man: in *Auto drift* the policy drives episodes while you hold it; let go and the car stops at once |
| **A** / **D** (or arrows) while holding Space | take over: then **W** / **S** drive it, until you let go of Space |
| **W A S D** in *Manual driving* | drive the car yourself (throttle capped by the *max throttle* slider, at most 0.5) |
| **Esc** | stop: everything let go, manual mode |
| gamepad | left stick steers, right trigger throttle, left trigger brakes, hold A or RB as the dead-man |

What stops the car without a receiver: letting go of Space; the page losing focus, being hidden or
freezing (input not refreshed within 0.25 s counts as let go); the laptop program or the link dying (the
car hears nothing for 100 ms and goes to neutral). What it no longer has: a stop that works when the
laptop software itself is wrong, so keep the ESC's switch in reach. Double-click DriftCar.app again to
open the view or stop the run. Logs: `~/Library/Logs/DriftSim/driftcar.log`. Without a receiver,
`driftsim-car forward`, `calibrate motor` and `calibrate steer-drive` hold the dead-man themselves for
their bounded tests (Ctrl-C stops the car), `calibrate rc` is not needed, and `check` skips the
transmitter. `driftsim-car receiver on` brings the receiver back.

## 5b. Who drives: the dead-man and the supervisor

The trigger is the dead-man switch. In mode auto (set by the host while it drives) the car follows the
host **only while you hold the trigger forward past 30 %**. In every other case the supervisor decides
on the car itself, within one 20 ms tick:

| situation | the car does |
|---|---|
| trigger released | your steering, throttle only for braking (pull back to brake) |
| you turn the wheel past 50 % | manual takeover (wheel and trigger), until you release the trigger |
| no command from the laptop for 100 ms (the radio, a crash, the bridge unplugged) | neutral |
| receiver lost for 100 ms | neutral |
| odometry read failed (OTOS, or an encoder / the IMU silent for 10 ms) | neutral |
| over `v_hard` (2.5 m/s, the OTOS limit; raise it for dead wheels once they are checked) | no forward throttle |
| aux switch off (`use_aux 1`) | manual |
| mode manual (the default after boot and after every host run) | the transmitter drives, as without the ESP32 |

The host adds the trained safety filter (counter-steer and throttle cut beyond 50-70° sideslip or a
too-fast rotation, rate limits, a 2.2 m/s speed limit on the car) and the geofence (below). Before the
first run, set your ESC's own failsafe to neutral: if the ESP32 resets, the ESC sees no pulses.

## 6. First drives: the policy without learning

```bash
driftsim-drive --model rl_runs/<run>/final --car rc --beta 30 --speed 1.5 --seconds 15 \
    --safety '{"v_max": 1.8}'
```

Start the car standing, hold the trigger, and let go at once if anything looks wrong. The log
(`final/drive_rc.csv`) and the summary give the sideslip and speed held, the smoothness, the safety
filter's share and the link (`rtt_ms_mean`, `link_dropped`).

## 7. Live RL

```bash
driftsim-live --model rl_runs/<run> --car rc           # the training run folder (best.pt): not the export
```

Open **http://127.0.0.1:8770**. Hold the trigger: when the car stands still it starts an episode (10 s
towards a drift at a random target in the trained range, as in training), then brakes to a stop and
starts the next one, as long as you hold the trigger. Each episode is learning data. The page shows the
live sideslip and speed against the targets, the commands, the grip estimate and the safety filter, every
episode's return by policy version, and the updates.

How it learns:

* **Reward**: the training reward computed from the car's own measurements (sideslip and speed from the
  OTOS, rotation from the gyro, the action-rate and safety-filter penalties, the spin-out penalty).
* **Critic**: the trained critic sees the simulator's state, which the car does not have, so a new critic
  on the sensor observation takes over. The first 2 updates train only that critic.
* **Policy**: PPO with a small learning rate (3e-5), clipped steps, early stop at a KL of 0.015, the
  training's smoothness terms, and an anchor that keeps the actions near the sim policy's. The grip
  estimator, observation scaling and exploration noise (half the trained std) stay fixed.
* **Guard**: every new version drives 3 episodes before it is judged, and before the next update. A
  version whose mean return is 15 % below the best version's is thrown out: the best one comes back
  and the learning rate halves. The buttons: *Pause learning*, *Drive without exploration* (episodes
  not used for learning), *Revert to best*, *Stop*.
* **Episodes end** at 10 s, on a spin-out (penalized), at the geofence (`--geofence`, default 5 m from
  the start: set your floor's free radius), on an OTOS warning, or when you release the trigger or take
  over. After a cut, a spin streak (3) or a car that does not come to rest, release the trigger and
  hold it again.

An update takes well under a second (1,500 steps = 30 s of driving per update); the 50 Hz loop never
waits for it. Results go to `live_runs/<time>/`: `steps.csv` (every step), `episodes.jsonl`,
`updates.jsonl`, `policy.pt` / `best.pt` (the trainer's format) and `start/` (the policy it started
from). Then:

```bash
driftsim-export live_runs/<time>                       # the car-tuned policy as a final model
driftsim-live --model live_runs/<time> --car rc        # carry on from it later (critic included)
driftsim-live --model rl_runs/<run> --car rc --no-learn   # drive and log only
```

Useful options: `--beta 30 --speed 1.5` (fixed targets), `--explore 0.3`, `--lr`, `--batch-steps`,
`--v-max`, `--episode-s`, `--no-auto-continue` (re-press the trigger for every episode).

## 8. Without the car

```bash
driftsim-car emulate --uncalibrated            # terminal 1: the car, to practise the calibration
driftsim-car --host 127.0.0.1 calibrate rc     # terminal 2 (the emulator's "emu ..." console commands
                                                #   move its transmitter, lift it, push it, turn it)
driftsim-car emulate --odom deadwheel --bridge # dead wheels + IMU, behind an emulated USB bridge:
driftsim-car --link espnow:/dev/ttysNNN@115200 info   #   it prints the --link to use
driftsim-live --model rl_runs/<run> --car emu  # the whole live system in real time on DriftSim physics
driftsim-live --model rl_runs/<run> --car sim --minutes 10   # DriftSim directly, faster than real time
```

The emulator is Python: on a busy laptop its 50 Hz tick sometimes slips by tens of milliseconds, and
a rare episode then ends as "link lost". The firmware's loop does not do that. On the real car,
`driftsim-car latency` and each episode's `max_step_gap_ms` (in episodes.jsonl) show the link's
quality.

The emulator has deliberately wrong "true" values (OTOS 4 % long, a 1.25× stronger motor, 10 % more
servo travel, a different hall-sensor distance per pulse; with `--odom deadwheel`, dead-wheel radii of
20.7 and 19.3 mm instead of 20, wheel B counting backwards and a gyro 3 % strong). The calibrations find
them. The test suite (`tests/test_rc_car.py`, `tests/test_rc_link.py`) runs every calibration against it,
compiles the firmware's supervisor, protocol, dead-wheel estimator and the bridge's COBS framing on the
host and checks them against the Python side, drives the car emulator through the emulated bridge on a
pseudo-terminal, and runs live learning end to end.

## 9. What is verified and what is not

Verified here: the car program compiles for the ESP32-C3 SuperMini and the XIAO ESP32-S3, the bridge for the XIAO and for any ESP32-S3 (Arduino core 2.0.17, `-Wall`, no warnings).
The car's supervisor, frame format and dead-wheel math, and the bridge's COBS framing, agree with the
host's code on random inputs. The host stack drives DriftSim through the protocol and the supervisor
exactly as directly, over UDP and through the (emulated) bridge's serial packets. The calibrations,
dead wheels included, recover the emulator's hidden errors. Live learning updates, judges and rolls back.

Not verified (no hardware here): either program on a real ESP32 (the radio, the ESP-NOW round trip and
range, the USB serial timing), the core 3.x code paths, the AS5600 and IMU drivers on real chips, the
OTOS's axis conventions on your mount (`driftsim-car check` finds and fixes them), the receiver's pulse
levels, the real round trip (`driftsim-car latency`; training covered 20-60 ms of latency), and how many
real episodes PPO needs to improve on the floor. DriftSim's car parameters are still placeholders: the motor table and steering
calibration bring the car close to the trained plant, and `steps.csv` is the data for a proper system
identification of the real car.
