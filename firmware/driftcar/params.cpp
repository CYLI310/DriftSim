#include "params.h"
#include <Preferences.h>

/* Names are at most 15 characters (the Preferences key limit). Keep in sync with PARAM_DEFAULTS in
 * rc_drift_sim/deploy/rc_protocol.py (a test checks). */
Param PARAMS[] = {
    {"servo_center", 1500, 1500, "servo pulse (us) for straight wheels"},
    {"servo_left", 1900, 1900, "servo pulse (us) for steer +1: LEFT lock at the trained steer_max_deg"},
    {"servo_right", 1100, 1100, "servo pulse (us) for steer -1: right lock at the trained steer_max_deg"},
    {"servo_hz", 50, 50, "servo frame rate (50 analog, up to 333 for digital servos: less latency)"},
    {"esc_neutral", 1500, 1500, "ESC pulse (us) at neutral"},
    {"esc_fwd", 2000, 2000, "ESC pulse (us) at full forward"},
    {"esc_rev", 1000, 1000, "ESC pulse (us) at full brake / reverse"},
    {"esc_hz", 50, 50, "ESC frame rate"},
    {"rc_st_center", 1500, 1500, "receiver steering pulse at centre (calibrate rc)"},
    {"rc_st_left", 2000, 2000, "receiver steering pulse at full left"},
    {"rc_st_right", 1000, 1000, "receiver steering pulse at full right"},
    {"rc_th_neutral", 1500, 1500, "receiver throttle pulse at neutral"},
    {"rc_th_fwd", 2000, 2000, "receiver throttle pulse at full forward"},
    {"rc_th_rev", 1000, 1000, "receiver throttle pulse at full brake"},
    {"rc_aux_on", 2000, 2000, "receiver aux pulse with the switch on"},
    {"rc_aux_off", 1000, 1000, "receiver aux pulse with the switch off"},
    {"rc_deadband", 0.05, 0.05, "receiver deadband (normalized)"},
    {"rc_timeout_ms", 100, 100, "no receiver pulses for this long = receiver lost"},
    {"use_aux", 0, 0, "1: autonomy also needs the aux switch (CH3) on"},
    {"enable_thr", 0.3, 0.3, "trigger forward past this = dead-man held"},
    {"override_thr", 0.5, 0.5, "|wheel| past this = manual takeover"},
    {"link_timeout_ms", 100, 100, "no host command for this long = neutral"},
    {"v_hard", 2.5, 2.5, "m/s: forward throttle cut above this (the OTOS reads up to 2.5 m/s)"},
    {"throttle_limit", 0.7, 0.7, "max forward throttle the host may command"},
    {"wheel_mpp", 0.01, 0.01, "driven tire travel per hall pulse (m) (calibrate wheel)"},
    {"hall_timeout_ms", 150, 150, "no hall pulse for this long = wheels stopped"},
    {"otos_x", 0, 0, "OTOS position ahead of the CG (m)"},
    {"otos_y", 0, 0, "OTOS position left of the CG (m)"},
    {"otos_yaw", 0, 0, "angle of the OTOS x axis from the car's forward axis (rad, ccw +)"},
    {"otos_mirror", 0, 0, "1: the OTOS y axis points right (flip y and yaw)"},
    {"otos_linear", 1, 1, "OTOS linear scalar 0.872..1.127 (calibrate otos)"},
    {"otos_angular", 1, 1, "OTOS angular scalar 0.872..1.127 (calibrate otos)"},
    {"odom_src", 0, 0, "odometry: 0 auto (the OTOS if it answers, else dead wheels + IMU), 1 OTOS, 2 dead wheels"},
    {"dw_a_y", 0, 0, "dead wheel A (rolls forward, gives vx): position left of the CG (m)"},
    {"dw_a_r", 0.02, 0.02, "dead wheel A rolling radius (m) (calibrate odom)"},
    {"dw_a_dir", 1, 1, "dead wheel A direction: -1 if pushing the car forward reads backwards"},
    {"dw_b_x", 0, 0, "dead wheel B (rolls sideways, gives vy): position ahead of the CG (m)"},
    {"dw_b_r", 0.02, 0.02, "dead wheel B rolling radius (m) (calibrate odom)"},
    {"dw_b_dir", 1, 1, "dead wheel B direction: -1 if sliding the car left reads right"},
    {"imu_x", 0, 0, "IMU position ahead of the CG (m)"},
    {"imu_y", 0, 0, "IMU position left of the CG (m)"},
    {"imu_yaw", 0, 0, "angle of the IMU x axis from the car's forward axis (rad, ccw +)"},
    {"imu_flip", 0, 0, "1: the IMU board is mounted upside down"},
    {"gyro_scale", 1, 1, "gyro scale factor (calibrate odom: turning the car by hand)"},
    {"use_rc", 1, 1, "1: a receiver on the car; 0: none, the laptop is the transmitter (driftsim-live Drive panel)"},
    {"battery_div", 0, 0, "battery volts per ADC volt (0 = not wired)"},
    {"lut0", 0.0, 0.0, "motor table: ESC fraction for policy throttle 0 (calibrate motor)"},
    {"lut1", 0.1, 0.1, "... for throttle 0.1"},
    {"lut2", 0.2, 0.2, "... for throttle 0.2"},
    {"lut3", 0.3, 0.3, "... for throttle 0.3"},
    {"lut4", 0.4, 0.4, "... for throttle 0.4"},
    {"lut5", 0.6, 0.6, "... for throttle 0.6"},
    {"lut6", 0.8, 0.8, "... for throttle 0.8"},
    {"lut7", 1.0, 1.0, "... for throttle 1.0"},
    {"calibrated", 0, 0, "bit mask of finished calibrations: 1 rc, 2 steer, 4 esc, 8 odom, 16 wheel, 32 motor"},
};
const int N_PARAMS = sizeof(PARAMS) / sizeof(PARAMS[0]);
Cached C;

Param *find_param(const char *name) {
    for (int i = 0; i < N_PARAMS; i++)
        if (strcmp(PARAMS[i].name, name) == 0) return &PARAMS[i];
    return nullptr;
}

float P(const char *name) {
    Param *p = find_param(name);
    if (!p) { Serial.printf("unknown param %s\n", name); return 0.0f; }
    return p->value;
}

void params_load() {
    Preferences pr;
    pr.begin("driftcar", true);
    for (int i = 0; i < N_PARAMS; i++) PARAMS[i].value = pr.getFloat(PARAMS[i].name, PARAMS[i].def);
    pr.end();
    params_apply();
}

bool params_save() {
    Preferences pr;
    if (!pr.begin("driftcar", false)) return false;
    bool ok = true;
    for (int i = 0; i < N_PARAMS; i++) ok &= pr.putFloat(PARAMS[i].name, PARAMS[i].value) == sizeof(float);
    pr.end();
    return ok;
}

void params_defaults() {
    for (int i = 0; i < N_PARAMS; i++) PARAMS[i].value = PARAMS[i].def;
    params_apply();
}

void params_apply() {
    C.servo_center = P("servo_center"); C.servo_left = P("servo_left"); C.servo_right = P("servo_right");
    C.esc_neutral = P("esc_neutral"); C.esc_fwd = P("esc_fwd"); C.esc_rev = P("esc_rev");
    C.rc_st_center = P("rc_st_center"); C.rc_st_left = P("rc_st_left"); C.rc_st_right = P("rc_st_right");
    C.rc_th_neutral = P("rc_th_neutral"); C.rc_th_fwd = P("rc_th_fwd"); C.rc_th_rev = P("rc_th_rev");
    C.rc_aux_on = P("rc_aux_on"); C.rc_aux_off = P("rc_aux_off"); C.rc_deadband = P("rc_deadband");
    C.wheel_m_per_pulse = P("wheel_mpp"); C.hall_timeout_ms = P("hall_timeout_ms");
    C.otos_x = P("otos_x"); C.otos_y = P("otos_y"); C.otos_yaw = P("otos_yaw");
    C.otos_mirror = P("otos_mirror") > 0.5f; C.battery_div = P("battery_div");
    C.dw_a_y = P("dw_a_y"); C.dw_a_r = P("dw_a_r"); C.dw_a_dir = P("dw_a_dir") < 0 ? -1.0f : 1.0f;
    C.dw_b_x = P("dw_b_x"); C.dw_b_r = P("dw_b_r"); C.dw_b_dir = P("dw_b_dir") < 0 ? -1.0f : 1.0f;
    C.imu_x = P("imu_x"); C.imu_y = P("imu_y"); C.imu_yaw = P("imu_yaw"); C.imu_flip = P("imu_flip") > 0.5f;
    C.gyro_scale = P("gyro_scale");
    C.use_rc = P("use_rc") > 0.5f;
    char key[8];
    for (int k = 0; k < 8; k++) { snprintf(key, sizeof key, "lut%d", k); C.lut[k] = P(key); }
}
