/* See supervisor.h. Mirrored line by line in rc_drift_sim/deploy/rc_supervisor.py. */
#include "supervisor.h"
#include "protocol.h"
#include <math.h>

static float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

void sup_default_params(sup_params_t *p) {
    p->enable_thr = 0.3f;
    p->override_thr = 0.5f;
    p->aux_thr = 0.5f;
    p->use_aux = 0;
    p->link_timeout_ms = 100;
    p->rc_timeout_ms = 100;
    p->v_hard = 2.5f;
    p->throttle_limit = 0.7f;
}

void sup_init(sup_state_t *s) {
    s->mode = DC_MODE_MANUAL;
    s->override_latched = 0;
    s->have_cmd = 0;
    s->cmd_ms = 0;
    s->cmd_steer = s->cmd_throttle = 0.0f;
    s->cmd_kind = DC_CMD_DRIVE;
    s->cmd_ref = 0;
}

void sup_set_mode(sup_state_t *s, int mode) {
    if (mode != s->mode) {
        s->mode = mode;
        s->have_cmd = 0;               /* a command from before the switch never drives */
        s->override_latched = 0;
    }
}

void sup_command(sup_state_t *s, uint32_t now_ms, uint32_t ref, float steer, float throttle, int kind) {
    if (!isfinite(steer) || !isfinite(throttle)) return;
    s->have_cmd = 1;
    s->cmd_ms = now_ms;
    s->cmd_ref = ref;
    s->cmd_steer = clampf(steer, -1.0f, 1.0f);
    s->cmd_throttle = clampf(throttle, -1.0f, 1.0f);
    s->cmd_kind = kind;
}

sup_output_t sup_update(sup_state_t *s, const sup_params_t *p, const sup_input_t *in) {
    sup_output_t o;
    o.steer = 0.0f; o.throttle = 0.0f; o.raw = 0; o.flags = 0; o.reason = DC_R_NONE;
    int deadman = in->rc_ok && (in->hold >= 0 ? in->hold > 0 : in->rc_throttle > p->enable_thr);
    int aux_on = in->rc_aux > p->aux_thr;
    int host_ok = s->have_cmd && (uint32_t)(in->now_ms - s->cmd_ms) <= p->link_timeout_ms;
    if (in->rc_ok) o.flags |= DC_F_RC_OK;
    if (deadman) o.flags |= DC_F_DEADMAN;
    if (aux_on) o.flags |= DC_F_AUX_ON;
    if (host_ok) o.flags |= DC_F_HOST_OK;
    if (in->sensors_ok) o.flags |= DC_F_SENSORS_OK;

    if (s->mode == DC_MODE_MANUAL) {
        o.reason = DC_R_MANUAL_MODE;
        if (in->rc_ok) { o.steer = in->rc_steer; o.throttle = in->rc_throttle; }
        return o;
    }
    if (!in->rc_ok) { o.reason = DC_R_RC_LOST; s->override_latched = 0; return o; }
    if (fabsf(in->rc_steer) > p->override_thr) s->override_latched = 1;
    if (!deadman) s->override_latched = 0;
    if (s->override_latched) {
        o.flags |= DC_F_OVERRIDE; o.reason = DC_R_OVERRIDE;
        o.steer = in->rc_steer; o.throttle = in->rc_throttle;
        return o;
    }
    if (p->use_aux && !aux_on) {
        o.reason = DC_R_AUX_OFF;
        o.steer = in->rc_steer; o.throttle = in->rc_throttle;
        return o;
    }
    if (!deadman) {
        o.reason = DC_R_DEADMAN;
        o.steer = in->rc_steer; o.throttle = in->rc_throttle < 0.0f ? in->rc_throttle : 0.0f;
        return o;
    }
    if (!host_ok) { o.reason = DC_R_HOST_LOST; return o; }
    int bench = s->mode == DC_MODE_BENCH;
    if (!bench && !in->sensors_ok) { o.reason = DC_R_SENSORS; return o; }
    o.flags |= DC_F_ENABLED;
    o.steer = s->cmd_steer;
    o.throttle = clampf(s->cmd_throttle, -1.0f, p->throttle_limit);
    o.raw = bench && s->cmd_kind == DC_CMD_RAW;
    if (!bench && in->speed > p->v_hard && o.throttle > 0.0f) { o.throttle = 0.0f; o.flags |= DC_F_SPEED_CAP; }
    return o;
}

void sup_body_frame(float vfx, float vfy, float afx, float afy, float h, float r, float alpha,
                    float mount_yaw, int mirror, float ox, float oy, float vel[2], float acc[2]) {
    /* field frame -> sensor frame (rotate by -h), then sensor frame -> car frame (rotate by mount_yaw) */
    float c = cosf(h), sn = sinf(h);
    float vsx = c * vfx + sn * vfy, vsy = -sn * vfx + c * vfy;
    float asx = c * afx + sn * afy, asy = -sn * afx + c * afy;
    if (mirror) { vsy = -vsy; asy = -asy; }
    float cm = cosf(mount_yaw), sm = sinf(mount_yaw);
    float vbx = cm * vsx - sm * vsy, vby = sm * vsx + cm * vsy;
    float abx = cm * asx - sm * asy, aby = sm * asx + cm * asy;
    /* the sensor sits at (ox, oy) from the CG: v_s = v_cg + r x o, a_s = a_cg + alpha x o - r^2 o */
    vel[0] = vbx + r * oy;
    vel[1] = vby - r * ox;
    acc[0] = abx + alpha * oy + r * r * ox;
    acc[1] = aby - alpha * ox + r * r * oy;
}

float sup_motor_table(float u, const float lut[8]) {
    static const float knots[8] = {0.0f, 0.1f, 0.2f, 0.3f, 0.4f, 0.6f, 0.8f, 1.0f};
    if (u <= 0.0f) return u;
    if (u >= 1.0f) return lut[7];
    int k = 0;
    while (k < 6 && u > knots[k + 1]) k++;
    float f = (u - knots[k]) / (knots[k + 1] - knots[k]);
    return lut[k] + f * (lut[k + 1] - lut[k]);
}

float sup_to_pulse(float x, float center_us, float pos_us, float neg_us) {
    x = clampf(x, -1.0f, 1.0f);
    return x >= 0.0f ? center_us + x * (pos_us - center_us) : center_us - x * (neg_us - center_us);
}

float sup_from_pulse(float us, float center_us, float pos_us, float neg_us, float deadband) {
    float span_p = pos_us - center_us, span_n = neg_us - center_us, x;
    if ((us - center_us) * span_p >= 0.0f) x = span_p != 0.0f ? (us - center_us) / span_p : 0.0f;
    else x = span_n != 0.0f ? -(us - center_us) / span_n : 0.0f;
    x = clampf(x, -1.0f, 1.0f);
    if (fabsf(x) < deadband) return 0.0f;
    return x > 0.0f ? (x - deadband) / (1.0f - deadband) : (x + deadband) / (1.0f - deadband);
}
