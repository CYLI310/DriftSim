/* Named float parameters of the car, kept in flash (ESP32 Preferences). The host's calibration tools
 * (driftsim-car calibrate ...) set them over the link; "list" shows all with their defaults. */
#pragma once
#include <Arduino.h>

struct Param {
    const char *name;
    float value;
    float def;
    const char *help;
};

extern Param PARAMS[];
extern const int N_PARAMS;

float P(const char *name);               /* value by name (0 and a log line if unknown) */
Param *find_param(const char *name);
void params_load();
bool params_save();
void params_defaults();

/* cached copies the control loop uses every tick (refreshed by params_apply after any change) */
struct Cached {
    float servo_center, servo_left, servo_right, esc_neutral, esc_fwd, esc_rev;
    float rc_st_center, rc_st_left, rc_st_right, rc_th_neutral, rc_th_fwd, rc_th_rev, rc_aux_on, rc_aux_off;
    float rc_deadband, wheel_m_per_pulse, hall_timeout_ms, otos_x, otos_y, otos_yaw, battery_div;
    int otos_mirror;
    float dw_a_y, dw_a_r, dw_a_dir, dw_b_x, dw_b_r, dw_b_dir, imu_x, imu_y, imu_yaw, gyro_scale;
    int imu_flip;
    int use_rc;                /* 0: the host's virtual transmitter (DC_VRC frames) instead of the receiver */
    float lut[8];
};
extern Cached C;
void params_apply();
