/* Dead-wheel odometry math: encoder unwrapping, the CG's velocity from two omni "dead wheels" and the
 * gyro, and the pose. Portable C (no Arduino code): the firmware's odometry.cpp calls it, the host tests
 * compile it (tests/test_rc_link.py) and rc_drift_sim/deploy/rc_supervisor.py mirrors it for the emulator.
 *
 *   wheel A rolls along the car (measures x velocity at its contact point), at lateral offset ya from the CG
 *   wheel B rolls across the car (measures y velocity at its contact point), at longitudinal offset xb
 *   a point p of a rigid body moves at v_cg + r x p:  v_A = vx - r ya,  v_B = vy + r xb
 */
#ifndef DRIFTCAR_ESTIMATOR_H
#define DRIFTCAR_ESTIMATOR_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EST_COUNTS 4096        /* AS5600: 12-bit angle per turn */

/* Signed counts from one 12-bit absolute angle reading to the next, assuming less than half a turn
 * in between (the shortest way round): -2048 .. 2047. */
int32_t est_unwrap12(uint16_t prev, uint16_t now);

/* Tire-surface speed (m/s) of a wheel of radius r_m that turned `counts` in dt seconds; dir = +-1. */
float est_wheel_speed(int32_t counts, float r_m, float dir, float dt);

/* The CG's body-frame velocity from the two wheels' surface speeds va, vb and the yaw rate r. */
void est_deadwheel_cg(float va, float vb, float r, float ya, float xb, float vel[2]);

/* One integration step of the field-frame pose (x, y, heading) with body velocity (vx, vy) and yaw rate
 * r over dt (midpoint heading); the heading stays in (-pi, pi]. */
void est_pose_step(float pose[3], float vx, float vy, float r, float dt);

#ifdef __cplusplus
}
#endif
#endif
