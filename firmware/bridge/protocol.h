/* DriftCar link protocol: car (ESP32-S3) <-> host (laptop / PC running driftsim-live or driftsim-drive).
 *
 * Portable C: included by the car firmware, by the bridge firmware (firmware/bridge keeps an identical
 * copy) and by the host tests (tests/test_rc_car.py compiles it), and mirrored in
 * rc_drift_sim/deploy/rc_protocol.py. Every frame, little-endian, as one ESP-NOW packet (through the
 * USB bridge) or one UDP datagram (Wi-Fi):
 *
 *     header (8 bytes) | payload | crc16 (CCITT-FALSE over header + payload)
 *
 * TELEMETRY (car -> host, every control tick, 50 Hz): sensors in SI units in the car's body frame at
 * the CG (x forward, y left, counter-clockwise +), the receiver, the applied outputs and the link state.
 * COMMAND (host -> car): the answer to one telemetry frame (ref = its seq). It is also the heartbeat:
 * without a fresh command the car goes neutral (supervisor.h).
 * TEXT (both ways): console commands ("get", "set name value", "mode auto", ...) and their replies.
 */
#ifndef DRIFTCAR_PROTOCOL_H
#define DRIFTCAR_PROTOCOL_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DC_MAGIC 0xD51Fu
#define DC_VERSION 1
#define DC_PORT 4210

enum { DC_TELEMETRY = 1, DC_COMMAND = 2, DC_TEXT = 3, DC_VRC = 4 };

/* telemetry flags */
enum {
    DC_F_RC_OK = 1 << 0,       /* receiver pulses fresh */
    DC_F_HOST_OK = 1 << 1,     /* a fresh host command is held */
    DC_F_SENSORS_OK = 1 << 2,  /* OTOS read fine this tick */
    DC_F_ENABLED = 1 << 3,     /* the host's commands drive the car right now */
    DC_F_DEADMAN = 1 << 4,     /* throttle trigger held forward past enable_thr */
    DC_F_OVERRIDE = 1 << 5,    /* the driver turned the wheel: manual takeover (until the trigger is released) */
    DC_F_SPEED_CAP = 1 << 6,   /* throttle cut by the hard speed limit v_hard */
    DC_F_AUX_ON = 1 << 7,      /* aux channel (CH3) switch on */
    DC_F_OTOS_WARN = 1 << 8,   /* odometry warning: OTOS tracking / tilt, or a dead wheel's magnet too weak / strong */
};
#define DC_F_ODOM_WARN DC_F_OTOS_WARN

/* modes (set by the host: "mode manual|auto|bench") */
enum { DC_MODE_MANUAL = 0, DC_MODE_AUTO = 1, DC_MODE_BENCH = 2 };

/* why the host is not driving (0 = it is) */
enum {
    DC_R_NONE = 0, DC_R_MANUAL_MODE = 1, DC_R_RC_LOST = 2, DC_R_DEADMAN = 3, DC_R_HOST_LOST = 4,
    DC_R_SENSORS = 5, DC_R_OVERRIDE = 6, DC_R_AUX_OFF = 7,
};

/* command kinds */
enum { DC_CMD_DRIVE = 0, DC_CMD_RAW = 1 };   /* RAW (bench mode): ESC fraction without the motor table */

#pragma pack(push, 1)
typedef struct {
    uint16_t magic;
    uint8_t version;
    uint8_t type;
    uint32_t seq;
} dc_header_t;

typedef struct {
    uint32_t t_us;             /* car clock */
    float gyro_z;              /* rad/s */
    float accel_x, accel_y;    /* m/s^2 at the CG, body frame */
    float vel_x, vel_y;        /* m/s at the CG, body frame */
    float wheel_rear;          /* m/s at the driven tire surface (hall sensor on the spur gear) */
    float pos_x, pos_y, heading;   /* odometry pose in its field frame (m, rad), for logs and the geofence */
    float rc_steer, rc_throttle, rc_aux;   /* receiver, normalized [-1, 1] */
    float out_steer, out_throttle;          /* what the servo and ESC get now, normalized */
    float battery_v;           /* V (0 if not wired) */
    uint32_t cmd_ref;          /* telemetry seq answered by the command in use */
    uint16_t flags;
    uint8_t mode;
    uint8_t reason;
    uint16_t loop_us;          /* duration of the last control tick */
    uint16_t cmd_age_ms;       /* age of the command in use (65535 = none) */
    uint16_t rtt_100us;        /* telemetry -> command round trip of the command in use, 0.1 ms */
    uint16_t reserved;
} dc_telemetry_t;

typedef struct {
    uint32_t ref;              /* seq of the telemetry frame this answers */
    float steer;               /* [-1, 1], +1 = full left lock */
    float throttle;            /* [-1, 1], + forward */
    uint8_t kind;              /* DC_CMD_DRIVE / DC_CMD_RAW */
    uint8_t pad[3];
} dc_command_t;

/* host -> car, 50 Hz, only used with use_rc = 0: the laptop is the transmitter (driftsim-live's Drive
 * panel, keyboard or gamepad). The car treats it exactly as receiver input, except that the dead-man is
 * its own key (hold) instead of the trigger's position; stale for rc_timeout_ms = receiver lost. */
typedef struct {
    float steer;               /* [-1, 1], +1 = left: the wheel */
    float throttle;            /* [-1, 1]: the trigger (forward / brake) */
    float aux;                 /* [-1, 1]: the CH3 switch */
    uint8_t hold;              /* 1: the dead-man key is held */
    uint8_t pad[3];
} dc_vrc_t;
#pragma pack(pop)

#define DC_TEXT_MAX 240
/* the longest frame (a full TEXT frame): exactly ESP-NOW's 250-byte payload limit */
#define DC_FRAME_MAX (sizeof(dc_header_t) + DC_TEXT_MAX + 2)
typedef char dc_frame_fits_espnow[(DC_FRAME_MAX <= 250 && sizeof(dc_telemetry_t) == 80) ? 1 : -1];

static inline uint16_t dc_crc16(const uint8_t *data, size_t n) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < n; i++) {
        crc ^= (uint16_t)data[i] << 8;
        for (int b = 0; b < 8; b++) crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
    }
    return crc;
}

/* Write header + payload + crc into out (room for 8 + n + 2 bytes); returns the frame length. */
static inline size_t dc_pack(uint8_t *out, uint8_t type, uint32_t seq, const void *payload, size_t n) {
    dc_header_t h;
    h.magic = DC_MAGIC; h.version = DC_VERSION; h.type = type; h.seq = seq;
    const uint8_t *hp = (const uint8_t *)&h, *pp = (const uint8_t *)payload;
    for (size_t i = 0; i < sizeof h; i++) out[i] = hp[i];
    for (size_t i = 0; i < n; i++) out[sizeof h + i] = pp[i];
    uint16_t crc = dc_crc16(out, sizeof h + n);
    out[sizeof h + n] = (uint8_t)(crc & 0xFF);
    out[sizeof h + n + 1] = (uint8_t)(crc >> 8);
    return sizeof h + n + 2;
}

/* Check a received frame; on success copy the header and return the payload length (else -1). */
static inline int dc_unpack(const uint8_t *buf, size_t len, dc_header_t *h, const uint8_t **payload) {
    if (len < sizeof(dc_header_t) + 2) return -1;
    const uint8_t *hp = buf;
    uint8_t *dst = (uint8_t *)h;
    for (size_t i = 0; i < sizeof *h; i++) dst[i] = hp[i];
    if (h->magic != DC_MAGIC || h->version != DC_VERSION) return -1;
    uint16_t crc = (uint16_t)(buf[len - 2] | (buf[len - 1] << 8));
    if (crc != dc_crc16(buf, len - 2)) return -1;
    *payload = buf + sizeof *h;
    return (int)(len - sizeof *h - 2);
}

#ifdef __cplusplus
}
#endif
#endif
