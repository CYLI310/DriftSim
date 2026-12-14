/* See estimator.h. Mirrored line by line in rc_drift_sim/deploy/rc_supervisor.py. */
#include "estimator.h"
#include <math.h>

#define EST_PI 3.14159265358979f

int32_t est_unwrap12(uint16_t prev, uint16_t now) {
    int32_t d = ((int32_t)(now & 0x0FFF) - (int32_t)(prev & 0x0FFF)) & 0x0FFF;   /* 0 .. 4095 */
    return d >= 2048 ? d - 4096 : d;
}

float est_wheel_speed(int32_t counts, float r_m, float dir, float dt) {
    if (dt <= 0.0f) return 0.0f;
    return dir * (float)counts * (2.0f * EST_PI / (float)EST_COUNTS) * r_m / dt;
}

void est_deadwheel_cg(float va, float vb, float r, float ya, float xb, float vel[2]) {
    vel[0] = va + r * ya;
    vel[1] = vb - r * xb;
}

void est_pose_step(float pose[3], float vx, float vy, float r, float dt) {
    float hm = pose[2] + 0.5f * r * dt;
    float c = cosf(hm), s = sinf(hm);
    pose[0] += (c * vx - s * vy) * dt;
    pose[1] += (s * vx + c * vy) * dt;
    float h = pose[2] + r * dt;
    while (h > EST_PI) h -= 2.0f * EST_PI;
    while (h <= -EST_PI) h += 2.0f * EST_PI;
    pose[2] = h;
}
