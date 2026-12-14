/* Odometry: the car's body velocity, yaw rate and acceleration at the CG (body frame: x forward, y left,
 * counter-clockwise +) and a pose for the geofence, from either
 *
 *   OTOS        SparkFun Optical Tracking Odometry Sensor (optical flow + its own IMU), I2C 0x17
 *   dead wheels two omni wheels on spring arms, A rolling along the car (vx) and B across it (vy), each
 *               turning a diametric magnet over an AS5600 angle sensor, plus a 6-axis IMU for the yaw
 *               rate and acceleration: LSM6DS3 / DSL / DSO / DSR / ISM330 (0x6A/0x6B), ICM-42688-P or
 *               MPU-6050 / 6500 (0x68/0x69). Wheel A: AS5600 at 0x36 on the main bus. Wheel B: an AS5600L
 *               (0x40) on the main bus, or an AS5600 on the second bus (D6 SDA / D7 SCL).
 *
 * odom_begin picks one (param odom_src: 0 auto = the OTOS if it answers, else the dead wheels). */
#pragma once
#include <Arduino.h>

enum { ODOM_NONE = 0, ODOM_OTOS = 1, ODOM_DEADWHEEL = 2 };

struct OdoReading {
    float vel_x, vel_y;        /* m/s at the CG, body frame */
    float gyro_z;              /* rad/s */
    float acc_x, acc_y;        /* m/s^2 at the CG, body frame */
    float pos_x, pos_y, heading;   /* field frame (m, rad), from the last reset */
    bool warn;                 /* OTOS tracking / tilt warning, or a magnet too weak / strong */
};

int odom_begin(int source);    /* source: 0 auto, 1 OTOS, 2 dead wheels; returns ODOM_* (the car must stand still) */
int odom_kind();
const char *odom_name();

/* Once per control tick: fills out; false if the readings are not trustworthy this tick (the supervisor
 * then puts the car in neutral). dt: the tick period (s). */
bool odom_read(float dt, OdoReading *out);

void odom_reset_pose();
bool odom_calibrate_imu();     /* gyro (and accelerometer) offsets; the car must stand still for ~0.6 s */
void odom_param_changed(const char *name);
void odom_describe(char *out, size_t n);   /* "odom=deadwheel imu=lsm6dso enc_a=0x36 enc_b=0x40" */
void odom_raw(char *out, size_t n);        /* raw encoder angles, magnet status, sample counts ("enc") */
