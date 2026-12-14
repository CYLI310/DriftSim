"""The DriftCar link protocol (``firmware/driftcar/protocol.h``) in Python: frames, flags and the car's
parameter table. A test packs frames in C and in Python and compares the bytes.

    frame = header (magic, version, type, seq) | payload | crc16-CCITT-FALSE, little-endian, as one ESP-NOW
            packet (through the USB bridge) or one UDP datagram (rc_link)
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass

MAGIC, VERSION, PORT = 0xD51F, 1, 4210
TELEMETRY, COMMAND, TEXT, VRC = 1, 2, 3, 4      # VRC: the laptop as the transmitter (use_rc 0)
TEXT_MAX = 240
FRAME_MAX = 8 + TEXT_MAX + 2                  # 250: ESP-NOW's payload limit

F_RC_OK, F_HOST_OK, F_SENSORS_OK, F_ENABLED, F_DEADMAN, F_OVERRIDE, F_SPEED_CAP, F_AUX_ON, F_OTOS_WARN = \
    (1 << k for k in range(9))
F_ODOM_WARN = F_OTOS_WARN                     # OTOS tracking / tilt warning, or a dead wheel's magnet out of range
MODE_MANUAL, MODE_AUTO, MODE_BENCH = 0, 1, 2
MODES = {"manual": MODE_MANUAL, "auto": MODE_AUTO, "bench": MODE_BENCH}
MODE_NAMES = {v: k for k, v in MODES.items()}
R_NONE, R_MANUAL_MODE, R_RC_LOST, R_DEADMAN, R_HOST_LOST, R_SENSORS, R_OVERRIDE, R_AUX_OFF = range(8)
REASONS = {R_NONE: "driving", R_MANUAL_MODE: "manual mode", R_RC_LOST: "receiver lost", R_DEADMAN: "trigger released",
           R_HOST_LOST: "no host command", R_SENSORS: "sensor fault", R_OVERRIDE: "driver took over",
           R_AUX_OFF: "aux switch off"}
CMD_DRIVE, CMD_RAW = 0, 1

HEADER = struct.Struct("<HBBI")
TELEMETRY_FMT = struct.Struct("<I15fIHBBHHHH")
COMMAND_FMT = struct.Struct("<IffB3x")
VRC_FMT = struct.Struct("<fffB3x")             # steer, throttle, aux, hold
TELEMETRY_FIELDS = ("t_us", "gyro_z", "accel_x", "accel_y", "vel_x", "vel_y", "wheel_rear", "pos_x", "pos_y", "heading",
                    "rc_steer", "rc_throttle", "rc_aux", "out_steer", "out_throttle", "battery_v", "cmd_ref", "flags",
                    "mode", "reason", "loop_us", "cmd_age_ms", "rtt_100us", "reserved")
SENSOR_KEYS = ("gyro_z", "accel_x", "accel_y", "vel_x", "vel_y", "wheel_rear")

# name -> default; the firmware's table (params.cpp) must match (tests/test_rc_car.py checks)
PARAM_DEFAULTS = dict(
    servo_center=1500, servo_left=1900, servo_right=1100, servo_hz=50, esc_neutral=1500, esc_fwd=2000, esc_rev=1000,
    esc_hz=50, rc_st_center=1500, rc_st_left=2000, rc_st_right=1000, rc_th_neutral=1500, rc_th_fwd=2000, rc_th_rev=1000,
    rc_aux_on=2000, rc_aux_off=1000, rc_deadband=0.05, rc_timeout_ms=100, use_aux=0, enable_thr=0.3, override_thr=0.5,
    link_timeout_ms=100, v_hard=2.5, throttle_limit=0.7, wheel_mpp=0.01, hall_timeout_ms=150, otos_x=0, otos_y=0,
    otos_yaw=0, otos_mirror=0, otos_linear=1, otos_angular=1, odom_src=0, dw_a_y=0, dw_a_r=0.02, dw_a_dir=1, dw_b_x=0,
    dw_b_r=0.02, dw_b_dir=1, imu_x=0, imu_y=0, imu_yaw=0, imu_flip=0, gyro_scale=1, use_rc=1, battery_div=0, lut0=0.0,
    lut1=0.1, lut2=0.2, lut3=0.3, lut4=0.4, lut5=0.6, lut6=0.8, lut7=1.0, calibrated=0)
LUT_KNOTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0)
OTOS_SCALAR_RANGE = (0.872, 1.127)        # the OTOS accepts linear / angular scalars in this range
CAL_RC, CAL_STEER, CAL_ESC, CAL_OTOS, CAL_WHEEL, CAL_MOTOR = 1, 2, 4, 8, 16, 32
CAL_ODOM = CAL_OTOS                            # the odometry's scale: the OTOS, or the dead wheels and the gyro
CAL_NAMES = {CAL_RC: "rc", CAL_STEER: "steer", CAL_ESC: "esc", CAL_OTOS: "odom", CAL_WHEEL: "wheel", CAL_MOTOR: "motor"}
CAL_REQUIRED = CAL_RC | CAL_STEER | CAL_OTOS | CAL_WHEEL | CAL_MOTOR


def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def pack(kind: int, seq: int, payload: bytes) -> bytes:
    body = HEADER.pack(MAGIC, VERSION, kind, seq & 0xFFFFFFFF) + payload
    return body + struct.pack("<H", crc16(body))


def unpack(frame: bytes) -> tuple[int, int, bytes] | None:
    """(type, seq, payload) of a valid frame, else None."""
    if len(frame) < HEADER.size + 2:
        return None
    magic, ver, kind, seq = HEADER.unpack_from(frame)
    if magic != MAGIC or ver != VERSION:
        return None
    if struct.unpack_from("<H", frame, len(frame) - 2)[0] != crc16(frame[:-2]):
        return None
    return kind, seq, frame[HEADER.size:-2]


@dataclass
class Telemetry:
    seq: int
    t_us: int
    gyro_z: float
    accel_x: float
    accel_y: float
    vel_x: float
    vel_y: float
    wheel_rear: float
    pos_x: float
    pos_y: float
    heading: float
    rc_steer: float
    rc_throttle: float
    rc_aux: float
    out_steer: float
    out_throttle: float
    battery_v: float
    cmd_ref: int
    flags: int
    mode: int
    reason: int
    loop_us: int
    cmd_age_ms: int
    rtt_100us: int
    reserved: int = 0
    received: float = 0.0          # host clock (time.perf_counter) at arrival

    @classmethod
    def from_payload(cls, seq: int, payload: bytes, received: float = 0.0) -> "Telemetry":
        return cls(seq, *TELEMETRY_FMT.unpack(payload), received=received)

    def payload(self) -> bytes:
        return TELEMETRY_FMT.pack(*(getattr(self, k) for k in TELEMETRY_FIELDS))

    def sensors(self) -> dict:
        return {k: getattr(self, k) for k in SENSOR_KEYS}

    def has(self, flag: int) -> bool:
        return bool(self.flags & flag)

    @property
    def can_drive(self) -> bool:
        """The car would follow the host's commands (only the command itself may be missing)."""
        return self.mode == MODE_AUTO and self.reason in (R_NONE, R_HOST_LOST)

    @property
    def rtt_ms(self) -> float:
        return self.rtt_100us / 10.0


def command_payload(ref: int, steer: float, throttle: float, kind: int = CMD_DRIVE) -> bytes:
    return COMMAND_FMT.pack(ref & 0xFFFFFFFF, float(steer), float(throttle), kind)


def decode_command(payload: bytes) -> tuple[int, float, float, int]:
    return COMMAND_FMT.unpack(payload)


def vrc_payload(steer: float, throttle: float, aux: float = 1.0, hold: bool = False) -> bytes:
    """The virtual transmitter's state (``use_rc 0``): wheel, trigger, CH3 switch and the dead-man key."""
    c = lambda v: max(-1.0, min(1.0, float(v))) if math.isfinite(v) else 0.0   # noqa: E731
    return VRC_FMT.pack(c(steer), c(throttle), c(aux), 1 if hold else 0)


def decode_vrc(payload: bytes) -> tuple[float, float, float, int]:
    return VRC_FMT.unpack(payload)


def missing_calibrations(mask: int, required: int = CAL_REQUIRED) -> list[str]:
    return [name for bit, name in CAL_NAMES.items() if required & bit and not int(mask) & bit]


__all__ = ["MAGIC", "VERSION", "PORT", "TELEMETRY", "COMMAND", "TEXT", "Telemetry", "pack", "unpack", "crc16",
           "command_payload", "decode_command", "PARAM_DEFAULTS", "REASONS", "MODES", "missing_calibrations"]
