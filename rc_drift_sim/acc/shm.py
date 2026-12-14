"""Reading Assetto Corsa Competizione's shared memory (read-only telemetry, the interface ACC offers to apps).

ACC publishes three memory-mapped pages on Windows while it runs: ``Local\\acpmf_physics``,
``Local\\acpmf_graphics`` and ``Local\\acpmf_static``. The structs below follow Kunos' ACC Shared Memory
documentation (SPageFilePhysics / SPageFileGraphic / SPageFileStatic). ``wchar_t`` strings are declared
as UTF-16 code units (``c_uint16``) so the layout is the same on every platform (``c_wchar`` is 4 bytes
outside Windows), which lets the stand-in and the tests write the very bytes ACC would.

The layout was written from the documentation and has NOT been checked against a running ACC here:
``driftsim-acc probe`` prints the decoded values next to what the game shows (speed, gear, rpm, lap) so a
shifted field shows up at once. ``Telemetry`` decodes what the controller uses and works out the
forward axis of the car-frame vectors by itself (``AxisDetector``).
"""
from __future__ import annotations

import ctypes
import math
import sys
import time
from ctypes import c_float, c_int32, c_uint16
from dataclasses import dataclass, field

F3 = c_float * 3
F4 = c_float * 4


def W(n: int):
    return c_uint16 * n


class Physics(ctypes.Structure):
    _fields_ = [
        ("packetId", c_int32), ("gas", c_float), ("brake", c_float), ("fuel", c_float),
        ("gear", c_int32), ("rpms", c_int32), ("steerAngle", c_float), ("speedKmh", c_float),
        ("velocity", F3), ("accG", F3), ("wheelSlip", F4), ("wheelLoad", F4), ("wheelsPressure", F4),
        ("wheelAngularSpeed", F4), ("tyreWear", F4), ("tyreDirtyLevel", F4), ("tyreCoreTemperature", F4),
        ("camberRAD", F4), ("suspensionTravel", F4), ("drs", c_float), ("tc", c_float), ("heading", c_float),
        ("pitch", c_float), ("roll", c_float), ("cgHeight", c_float), ("carDamage", c_float * 5),
        ("numberOfTyresOut", c_int32), ("pitLimiterOn", c_int32), ("abs", c_float), ("kersCharge", c_float),
        ("kersInput", c_float), ("autoShifterOn", c_int32), ("rideHeight", c_float * 2), ("turboBoost", c_float),
        ("ballast", c_float), ("airDensity", c_float), ("airTemp", c_float), ("roadTemp", c_float),
        ("localAngularVel", F3), ("finalFF", c_float), ("performanceMeter", c_float), ("engineBrake", c_int32),
        ("ersRecoveryLevel", c_int32), ("ersPowerLevel", c_int32), ("ersHeatCharging", c_int32),
        ("ersIsCharging", c_int32), ("kersCurrentKJ", c_float), ("drsAvailable", c_int32), ("drsEnabled", c_int32),
        ("brakeTemp", F4), ("clutch", c_float), ("tyreTempI", F4), ("tyreTempM", F4), ("tyreTempO", F4),
        ("isAIControlled", c_int32), ("tyreContactPoint", F3 * 4), ("tyreContactNormal", F3 * 4),
        ("tyreContactHeading", F3 * 4), ("brakeBias", c_float), ("localVelocity", F3), ("P2PActivations", c_int32),
        ("P2PStatus", c_int32), ("currentMaxRpm", c_int32), ("mz", F4), ("fx", F4), ("fy", F4),
        ("slipRatio", F4), ("slipAngle", F4), ("tcinAction", c_int32), ("absInAction", c_int32),
        ("suspensionDamage", F4), ("tyreTemp", F4), ("waterTemp", c_float), ("brakePressure", F4),
        ("frontBrakeCompound", c_int32), ("rearBrakeCompound", c_int32), ("padLife", F4), ("discLife", F4),
        ("ignitionOn", c_int32), ("starterEngineOn", c_int32), ("isEngineRunning", c_int32),
        ("kerbVibration", c_float), ("slipVibrations", c_float), ("gVibrations", c_float), ("absVibrations", c_float),
    ]


class Graphics(ctypes.Structure):
    _fields_ = [
        ("packetId", c_int32), ("status", c_int32), ("session", c_int32),
        ("currentTime", W(15)), ("lastTime", W(15)), ("bestTime", W(15)), ("split", W(15)),
        ("completedLaps", c_int32), ("position", c_int32), ("iCurrentTime", c_int32), ("iLastTime", c_int32),
        ("iBestTime", c_int32), ("sessionTimeLeft", c_float), ("distanceTraveled", c_float), ("isInPit", c_int32),
        ("currentSectorIndex", c_int32), ("lastSectorTime", c_int32), ("numberOfLaps", c_int32),
        ("tyreCompound", W(33)), ("replayTimeMultiplier", c_float), ("normalizedCarPosition", c_float),
        ("activeCars", c_int32), ("carCoordinates", F3 * 60), ("carID", c_int32 * 60), ("playerCarID", c_int32),
        ("penaltyTime", c_float), ("flag", c_int32), ("penalty", c_int32), ("idealLineOn", c_int32),
        ("isInPitLane", c_int32), ("surfaceGrip", c_float), ("mandatoryPitDone", c_int32), ("windSpeed", c_float),
        ("windDirection", c_float), ("isSetupMenuVisible", c_int32), ("mainDisplayIndex", c_int32),
        ("secondaryDisplayIndex", c_int32), ("TC", c_int32), ("TCCut", c_int32), ("EngineMap", c_int32),
        ("ABS", c_int32), ("fuelXLap", c_float), ("rainLights", c_int32), ("flashingLights", c_int32),
        ("lightsStage", c_int32), ("exhaustTemperature", c_float), ("wiperLV", c_int32),
        ("DriverStintTotalTimeLeft", c_int32), ("DriverStintTimeLeft", c_int32), ("rainTyres", c_int32),
        ("sessionIndex", c_int32), ("usedFuel", c_float), ("deltaLapTime", W(15)), ("iDeltaLapTime", c_int32),
        ("estimatedLapTime", W(15)), ("iEstimatedLapTime", c_int32), ("isDeltaPositive", c_int32),
        ("iSplit", c_int32), ("isValidLap", c_int32), ("fuelEstimatedLaps", c_float), ("trackStatus", W(33)),
        ("missingMandatoryPits", c_int32), ("Clock", c_float), ("directionLightsLeft", c_int32),
        ("directionLightsRight", c_int32), ("GlobalYellow", c_int32), ("GlobalYellow1", c_int32),
        ("GlobalYellow2", c_int32), ("GlobalYellow3", c_int32), ("GlobalWhite", c_int32), ("GlobalGreen", c_int32),
        ("GlobalChequered", c_int32), ("GlobalRed", c_int32), ("mfdTyreSet", c_int32), ("mfdFuelToAdd", c_float),
        ("mfdTyrePressureLF", c_float), ("mfdTyrePressureRF", c_float), ("mfdTyrePressureLR", c_float),
        ("mfdTyrePressureRR", c_float), ("trackGripStatus", c_int32), ("rainIntensity", c_int32),
        ("rainIntensityIn10min", c_int32), ("rainIntensityIn30min", c_int32), ("currentTyreSet", c_int32),
        ("strategyTyreSet", c_int32), ("gapAhead", c_int32), ("gapBehind", c_int32),
    ]


class Static(ctypes.Structure):
    _fields_ = [
        ("smVersion", W(15)), ("acVersion", W(15)), ("numberOfSessions", c_int32), ("numCars", c_int32),
        ("carModel", W(33)), ("track", W(33)), ("playerName", W(33)), ("playerSurname", W(33)), ("playerNick", W(33)),
        ("sectorCount", c_int32), ("maxTorque", c_float), ("maxPower", c_float), ("maxRpm", c_int32),
        ("maxFuel", c_float), ("suspensionMaxTravel", F4), ("tyreRadius", F4), ("maxTurboBoost", c_float),
        ("deprecated_1", c_float), ("deprecated_2", c_float), ("penaltiesEnabled", c_int32),
        ("aidFuelRate", c_float), ("aidTireRate", c_float), ("aidMechanicalDamage", c_float),
        ("AllowTyreBlankets", c_float), ("aidStability", c_float), ("aidAutoclutch", c_int32),
        ("aidAutoBlip", c_int32), ("hasDRS", c_int32), ("hasERS", c_int32), ("hasKERS", c_int32),
        ("kersMaxJ", c_float), ("engineBrakeSettingsCount", c_int32), ("ersPowerControllerCount", c_int32),
        ("trackSPlineLength", c_float), ("trackConfiguration", W(33)), ("ersMaxJ", c_float),
        ("isTimedRace", c_int32), ("hasExtraLap", c_int32), ("carSkin", W(33)), ("reversedGridPositions", c_int32),
        ("PitWindowStart", c_int32), ("PitWindowEnd", c_int32), ("isOnline", c_int32),
        ("dryTyresName", W(33)), ("wetTyresName", W(33)),
    ]


TAGS = {"physics": ("Local\\acpmf_physics", Physics), "graphics": ("Local\\acpmf_graphics", Graphics),
        "static": ("Local\\acpmf_static", Static)}

STATUS = {0: "off", 1: "replay", 2: "live", 3: "pause"}
STATUS_LIVE = 2
RAIN = {0: "none", 1: "drizzle", 2: "light", 3: "medium", 4: "heavy", 5: "thunderstorm"}


def wstr(arr) -> str:
    """A UTF-16 code-unit array as a Python string (up to the first NUL)."""
    units = list(arr)
    if 0 in units:
        units = units[:units.index(0)]
    return bytes(b for u in units for b in (u & 0xFF, u >> 8)).decode("utf-16-le", errors="replace")


def set_wstr(arr, text: str) -> None:
    data = text.encode("utf-16-le")[: 2 * (len(arr) - 1)]
    for k in range(len(arr)):
        arr[k] = data[2 * k] | (data[2 * k + 1] << 8) if 2 * k + 1 < len(data) else 0


class SharedMemory:
    """ACC's three pages (Windows only). Reading copies each page, so a snapshot never changes under you.

    If ACC is not running, Windows creates empty pages of the same names: everything reads zero and
    ``Telemetry.status`` is ``off``."""

    def __init__(self):
        if sys.platform != "win32":
            raise RuntimeError("ACC's shared memory exists only on Windows (run driftsim-acc on the PC with ACC, "
                               "or use `driftsim-acc standin` to try it anywhere)")
        import mmap
        self._maps = {k: (mmap.mmap(-1, ctypes.sizeof(cls), tagname=tag), cls)
                      for k, (tag, cls) in TAGS.items()}

    def _read(self, key: str):
        mm, cls = self._maps[key]
        mm.seek(0)
        return cls.from_buffer_copy(mm.read(ctypes.sizeof(cls)))

    def physics(self) -> Physics:
        return self._read("physics")

    def graphics(self) -> Graphics:
        return self._read("graphics")

    def static(self) -> Static:
        return self._read("static")

    def close(self) -> None:
        for mm, _ in self._maps.values():
            mm.close()


class AxisDetector:
    """Which component of ``localVelocity`` points forward, and with which sign.

    The documentation does not pin the car frame down, so instead of trusting it the detector watches
    the car drive forward (gear >= 1st, above 5 m/s) and picks the horizontal component that matches
    ``speedKmh``. Until it has decided it assumes ACC's usual frame (x lateral, y up, z forward)."""

    def __init__(self, need: int = 60):
        self.need = need
        self.votes: dict[tuple[int, int], int] = {}
        self.fwd = (2, 1)            # (index, sign)
        self.locked = False

    def update(self, local_v, speed: float, gear_acc: int) -> None:
        if self.locked or speed < 5.0 or gear_acc < 2:
            return
        best, err = None, 0.25 * speed
        for i in (0, 2):
            for s in (1, -1):
                e = abs(s * local_v[i] - speed)
                if e < err:
                    best, err = (i, s), e
        if best is not None:
            self.votes[best] = self.votes.get(best, 0) + 1
            if self.votes[best] >= self.need:
                self.fwd, self.locked = best, True


@dataclass
class Telemetry:
    """What the controller uses, in SI units and the car frame (x forward, y left)."""
    packet: int = 0
    status: str = "off"
    t_ms: int = 0                  # current lap time (ms)
    lap: int = 0                   # completed laps
    last_lap_ms: int = 0
    lap_valid: bool = True
    pos: float = 0.0               # normalized position along the track, 0..1
    track_len: float = 0.0         # m
    speed: float = 0.0             # m/s (speedKmh)
    vx: float = 0.0                # forward velocity (m/s)
    vy: float = 0.0                # lateral velocity (m/s, sign as ACC gives it)
    yaw_rate: float = 0.0          # rad/s
    ay_g: float = 0.0              # |lateral acceleration| in g
    gas: float = 0.0               # the throttle the game applies (= what we sent)
    brake: float = 0.0
    steer: float = 0.0             # -1..1 of the steering lock
    gear: int = 0                  # driving gear: -1 R, 0 N, 1.. forward (ACC itself counts 0 R, 1 N, 2 = 1st)
    rpm: int = 0
    max_rpm: int = 0
    wheel_w: tuple = (0.0, 0.0, 0.0, 0.0)     # |angular speed| FL FR RL RR (rad/s)
    acc_slip_ratio: tuple = (0.0, 0.0, 0.0, 0.0)
    acc_tc_active: bool = False
    acc_tc_level: int = 0
    surface_grip: float = 1.0
    rain: int = 0
    in_pit: bool = False
    car: str = ""
    track: str = ""
    online: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def beta(self) -> float:
        """Sideslip angle (rad, magnitude)."""
        return math.atan2(abs(self.vy), max(self.vx, 1.0))


def decode(ph: Physics, gr: Graphics, st: Static, axes: AxisDetector) -> Telemetry:
    lv = tuple(ph.localVelocity)
    speed = ph.speedKmh / 3.6
    axes.update(lv, speed, ph.gear)
    i, s = axes.fwd
    lat = 2 - i                     # the other horizontal component
    acc = tuple(ph.accG)
    return Telemetry(
        packet=ph.packetId, status=STATUS.get(gr.status, str(gr.status)), t_ms=gr.iCurrentTime,
        lap=gr.completedLaps, last_lap_ms=gr.iLastTime, lap_valid=bool(gr.isValidLap),
        pos=float(gr.normalizedCarPosition), track_len=float(st.trackSPlineLength), speed=speed,
        vx=s * lv[i], vy=lv[lat], yaw_rate=float(ph.localAngularVel[1]), ay_g=abs(acc[lat]),
        gas=float(ph.gas), brake=float(ph.brake), steer=float(ph.steerAngle), gear=ph.gear - 1, rpm=ph.rpms,
        max_rpm=st.maxRpm, wheel_w=tuple(abs(w) for w in ph.wheelAngularSpeed),
        acc_slip_ratio=tuple(ph.slipRatio), acc_tc_active=bool(ph.tcinAction), acc_tc_level=gr.TC,
        surface_grip=float(gr.surfaceGrip), rain=gr.rainIntensity, in_pit=bool(gr.isInPitLane or gr.isInPit),
        car=wstr(st.carModel), track=wstr(st.track), online=bool(st.isOnline))


class AccSource:
    """Telemetry from the running game, one snapshot per call."""

    def __init__(self, shm: SharedMemory | None = None):
        self.shm = shm or SharedMemory()
        self.axes = AxisDetector()
        self._static: Static | None = None
        self._static_t = 0.0

    def read(self) -> Telemetry:
        now = time.monotonic()
        if self._static is None or now - self._static_t > 2.0:     # changes only between sessions
            self._static, self._static_t = self.shm.static(), now
        return decode(self.shm.physics(), self.shm.graphics(), self._static, self.axes)


__all__ = ["Physics", "Graphics", "Static", "SharedMemory", "AccSource", "AxisDetector", "Telemetry", "decode",
           "wstr", "set_wstr", "STATUS", "STATUS_LIVE", "RAIN"]
