/* The car's last line of defence: who drives (driver, host or nobody) and the hard limits.
 *
 * Portable C, no Arduino code: the firmware calls it every tick and on every host command, the host
 * tests compile it (tests/test_rc_car.py) and rc_drift_sim/deploy/rc_supervisor.py mirrors it for the
 * emulator (a test checks both give the same outputs). Rules, in order, in mode AUTO:
 *
 *   receiver lost (no pulses for rc_timeout_ms)       -> neutral (steer 0, throttle 0)
 *   driver turns the wheel past override_thr          -> manual takeover, latched until the trigger is released
 *   aux switch off (use_aux = 1)                      -> manual (receiver passes through)
 *   trigger not held forward past enable_thr (dead-man) -> driver's steering, throttle only to brake
 *   no fresh host command (link_timeout_ms)           -> neutral
 *   sensors failed this tick                          -> neutral
 *   otherwise the host's command, throttle clamped to throttle_limit and cut above v_hard.
 *
 * MANUAL: the receiver passes through. BENCH (wheels off the ground, calibration): as AUTO without the
 * sensor check and the speed cap, and DC_CMD_RAW commands drive the ESC without the motor table.
 */
#ifndef DRIFTCAR_SUPERVISOR_H
#define DRIFTCAR_SUPERVISOR_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float enable_thr;          /* trigger position that counts as "held" (dead-man) */
    float override_thr;        /* |wheel| that takes over from the host */
    float aux_thr;             /* aux channel above this = switch on */
    int use_aux;               /* 1: autonomy also needs the aux switch on */
    uint32_t link_timeout_ms;
    uint32_t rc_timeout_ms;    /* used by the caller to decide rc_ok */
    float v_hard;              /* m/s: no forward throttle above this */
    float throttle_limit;      /* max forward throttle the host may command */
} sup_params_t;

typedef struct {
    int mode;
    int override_latched;
    int have_cmd;
    uint32_t cmd_ms;           /* car time the command arrived */
    float cmd_steer, cmd_throttle;
    int cmd_kind;
    uint32_t cmd_ref;
} sup_state_t;

typedef struct {
    uint32_t now_ms;
    int rc_ok;
    float rc_steer, rc_throttle, rc_aux;   /* normalized [-1, 1] */
    int sensors_ok;
    float speed;               /* m/s, |body velocity| */
    int hold;                  /* the dead-man: -1 = the trigger past enable_thr (a receiver), 0 / 1 = a key */
} sup_input_t;

typedef struct {
    float steer, throttle;     /* normalized outputs */
    int raw;                   /* 1: throttle is a raw ESC fraction (no motor table) */
    uint16_t flags;            /* DC_F_* (supervisor part) */
    uint8_t reason;            /* DC_R_* */
} sup_output_t;

void sup_default_params(sup_params_t *p);
void sup_init(sup_state_t *s);
void sup_set_mode(sup_state_t *s, int mode);
void sup_command(sup_state_t *s, uint32_t now_ms, uint32_t ref, float steer, float throttle, int kind);
sup_output_t sup_update(sup_state_t *s, const sup_params_t *p, const sup_input_t *in);

/* Body-frame readings at the CG from the OTOS (field-frame velocity / acceleration of the sensor,
 * heading h, yaw rate r, yaw acceleration alpha). mount_yaw: angle of the sensor's x axis from the
 * car's forward axis (rad, ccw +); mirror: 1 if the sensor's y axis points right; (ox, oy): sensor
 * position from the CG (m, body frame). Writes vel[2], acc[2]. */
void sup_body_frame(float vfx, float vfy, float afx, float afy, float h, float r, float alpha,
                    float mount_yaw, int mirror, float ox, float oy, float vel[2], float acc[2]);

/* Motor table: policy throttle u (0..1, the share of the trained no-load wheel speed) -> ESC fraction,
 * piecewise linear through lut[0..7] at u = 0, .1, .2, .3, .4, .6, .8, 1; negative u passes through. */
float sup_motor_table(float u, const float lut[8]);

/* Normalized [-1, 1] -> pulse (us) with separate end points each side of the centre. */
float sup_to_pulse(float x, float center_us, float pos_us, float neg_us);
/* Pulse (us) -> normalized [-1, 1] with a deadband around the centre. */
float sup_from_pulse(float us, float center_us, float pos_us, float neg_us, float deadband);

#ifdef __cplusplus
}
#endif
#endif
