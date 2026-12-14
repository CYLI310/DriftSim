/* See odometry.h.
 *
 * Dead wheels: a task on the loop's core samples both AS5600 and the IMU at SENSOR_HZ (it owns the I2C
 * buses then; the loop never touches them). An AS5600 reports an absolute 12-bit angle, so it has to be
 * read before its wheel turns half a revolution (a 40 mm wheel at 500 Hz: up to 31 m/s); the task unwraps
 * the angles into counts and sums them, and sums the IMU. Each control tick takes the sums: the counts
 * over the exact time between the last good readings give the average surface speed of each wheel, the
 * IMU mean (no aliasing at 50 Hz) gives the yaw rate and acceleration, and the lever arms move all of it
 * to the CG (estimator.c, supervisor.c). */
#include "odometry.h"
#include <Wire.h>
#include <esp_task_wdt.h>
#include <SparkFun_Qwiic_OTOS_Arduino_Library.h>
#include "config.h"
#include "estimator.h"
#include "params.h"
#include "supervisor.h"

static int g_kind = ODOM_NONE;
static float last_r = 0.0f, alpha_f = 0.0f;   /* last tick's yaw rate, low-passed yaw acceleration */

static void wait_ms(uint32_t ms) {            /* a delay that keeps the watchdog fed */
    uint32_t t0 = millis();
    while (millis() - t0 < ms) {
        delay(5);
        esp_task_wdt_reset();
    }
}

static void update_alpha(float r, float dt) {
    if (dt > 0.0f) alpha_f += 0.3f * ((r - last_r) / dt - alpha_f);
    last_r = r;
}

/* ================================================================ OTOS */
static QwiicOTOS otos;

static void otos_cal() {
    otos.calibrateImu(255, false);            /* ~0.6 s; the car must stand still */
    uint8_t left = 255;
    uint32_t t0 = millis();
    while (millis() - t0 < 1500 && otos.getImuCalibrationProgress(left) == ksfTkErrOk && left > 0) wait_ms(10);
    otos.resetTracking();
}

static bool otos_start() {
    if (!otos.begin()) return false;
    otos.setLinearUnit(kSfeOtosLinearUnitMeters);
    otos.setAngularUnit(kSfeOtosAngularUnitRadians);
    sfe_otos_pose2d_t zero = {0, 0, 0};
    otos.setOffset(zero);                     /* lever arm and mounting are handled in sup_body_frame */
    otos.setLinearScalar(P("otos_linear"));
    otos.setAngularScalar(P("otos_angular"));
    otos_cal();
    return true;
}

static bool otos_read(float dt, OdoReading *o) {
    sfe_otos_pose2d_t pos = {0, 0, 0}, vel = {0, 0, 0}, acc = {0, 0, 0};
    sfe_otos_status_t st;
    st.value = 0;
    bool ok = otos.getPosVelAcc(pos, vel, acc) == ksfTkErrOk && otos.getStatus(st) == ksfTkErrOk
              && !st.errorPaa && !st.errorLsm;
    float r = C.otos_mirror ? -vel.h : vel.h;
    update_alpha(r, dt);
    float vb[2], ab[2];
    sup_body_frame(vel.x, vel.y, acc.x, acc.y, pos.h, r, alpha_f, C.otos_yaw, C.otos_mirror, C.otos_x, C.otos_y, vb, ab);
    o->vel_x = vb[0]; o->vel_y = vb[1]; o->gyro_z = r; o->acc_x = ab[0]; o->acc_y = ab[1];
    o->pos_x = pos.x; o->pos_y = pos.y; o->heading = C.otos_mirror ? -pos.h : pos.h;
    o->warn = st.warnTiltAngle || st.warnOpticalTracking;
    return ok;
}

/* ================================================================ dead wheels + IMU */
#define AS5600_ADDR 0x36
#define AS5600L_ADDR 0x40
#define AS_STATUS 0x0B          /* STATUS, then RAW ANGLE high / low: one 3-byte read */
#define AS_MD 0x20              /* magnet detected */
#define AS_ML 0x10              /* magnet too weak */
#define AS_MH 0x08              /* magnet too strong */

struct Enc {
    TwoWire *bus;
    uint8_t addr;
    bool found;
};
static Enc enc[2] = {{&Wire, AS5600_ADDR, false}, {&Wire, AS5600L_ADDR, false}};   /* A (vx), B (vy) */

enum { IMU_NONE = 0, IMU_LSM6, IMU_ICM42688, IMU_MPU6 };
static int imu_kind = IMU_NONE;
static uint8_t imu_addr = 0;
static const char *imu_name = "none";
static float gyro_lsb = 0.0f, acc_lsb = 0.0f;   /* rad/s and m/s^2 per LSB */

/* written by the sensor task, taken (and cleared) by the control tick */
struct Shared {
    int32_t cnt[2];            /* unwrapped counts since the last take */
    uint16_t raw[2];
    uint8_t status[2];
    bool have[2];
    uint32_t t_ok[2];          /* micros() of the last good reading */
    uint32_t fails[2];
    int32_t gz, ax, ay;        /* IMU sums since the last take (raw LSB, chip frame) */
    uint16_t n_imu;
    uint32_t imu_fails, samples;
};
static Shared S;
static portMUX_TYPE mux = portMUX_INITIALIZER_UNLOCKED;
static TaskHandle_t sensor_task_h = nullptr;

/* control-tick side */
static uint32_t prev_t_ok[2] = {0, 0}, last_read_us = 0;
static float gyro_bias = 0.0f, acc_off[2] = {0.0f, 0.0f};   /* chip frame, rad/s and m/s^2 */
static float pose[3] = {0.0f, 0.0f, 0.0f};
static int still_ticks = 0;

static bool i2c_read(TwoWire *w, uint8_t addr, uint8_t reg, uint8_t *buf, uint8_t n) {
    w->beginTransmission(addr);
    w->write(reg);
    if (w->endTransmission(false) != 0) return false;
    if (w->requestFrom(addr, n) != n) return false;
    for (uint8_t i = 0; i < n; i++) buf[i] = (uint8_t)w->read();
    return true;
}

static bool i2c_write(TwoWire *w, uint8_t addr, uint8_t reg, uint8_t v) {
    w->beginTransmission(addr);
    w->write(reg);
    w->write(v);
    return w->endTransmission() == 0;
}

static bool i2c_probe(TwoWire *w, uint8_t addr) {
    w->beginTransmission(addr);
    return w->endTransmission() == 0;
}

static bool as5600_setup(const Enc &e) {
    /* CONF (0x07-0x08), volatile (never burned): slow filter 2x (0.29 ms settling instead of 2.2 ms),
     * no fast filter, no hysteresis */
    e.bus->beginTransmission(e.addr);
    e.bus->write(0x07);
    e.bus->write(0x03);
    e.bus->write(0x00);
    return e.bus->endTransmission() == 0;
}

static bool imu_setup() {
    uint8_t who = 0;
    static const uint8_t lsm_addr[2] = {0x6A, 0x6B}, icm_addr[2] = {0x68, 0x69};
    for (uint8_t a : lsm_addr) {
        if (!i2c_read(&Wire, a, 0x0F, &who, 1) || who < 0x69 || who > 0x6C) continue;
        imu_addr = a;
        imu_kind = IMU_LSM6;
        imu_name = who == 0x69 ? "lsm6ds3" : who == 0x6A ? "lsm6dsl" : who == 0x6B ? "lsm6dsr" : "lsm6dso";
        i2c_write(&Wire, a, 0x12, 0x01);                     /* CTRL3_C: software reset */
        delay(20);
        bool ok = i2c_write(&Wire, a, 0x12, 0x44)            /* block data update, address auto-increment */
                  && i2c_write(&Wire, a, 0x10, 0x7C)         /* CTRL1_XL: 833 Hz, +-8 g */
                  && i2c_write(&Wire, a, 0x11, 0x78);        /* CTRL2_G: 833 Hz, +-1000 dps */
        gyro_lsb = 35e-3f * DEG_TO_RAD;
        acc_lsb = 0.244e-3f * 9.80665f;
        delay(100);                                          /* gyro start-up */
        return ok;
    }
    for (uint8_t a : icm_addr) {
        if (!i2c_read(&Wire, a, 0x75, &who, 1)) continue;
        if (who == 0x47) {
            imu_addr = a;
            imu_kind = IMU_ICM42688;
            imu_name = "icm42688";
            i2c_write(&Wire, a, 0x11, 0x01);                 /* DEVICE_CONFIG: soft reset */
            delay(5);
            bool ok = i2c_write(&Wire, a, 0x4F, 0x26)        /* GYRO_CONFIG0: +-1000 dps, 1 kHz */
                      && i2c_write(&Wire, a, 0x50, 0x26)     /* ACCEL_CONFIG0: +-8 g, 1 kHz */
                      && i2c_write(&Wire, a, 0x4E, 0x0F);    /* PWR_MGMT0: gyro + accel low-noise mode */
            gyro_lsb = DEG_TO_RAD / 32.8f;
            acc_lsb = 9.80665f / 4096.0f;
            delay(100);
            return ok;
        }
        if (who == 0x68 || who == 0x70 || who == 0x71 || who == 0x73) {
            imu_addr = a;
            imu_kind = IMU_MPU6;
            imu_name = who == 0x68 ? "mpu6050" : "mpu6500";
            i2c_write(&Wire, a, 0x6B, 0x80);                 /* PWR_MGMT_1: reset */
            delay(100);
            bool ok = i2c_write(&Wire, a, 0x6B, 0x01)        /* awake, gyro PLL clock */
                      && i2c_write(&Wire, a, 0x1A, 0x02)     /* CONFIG: low-pass ~95 Hz */
                      && i2c_write(&Wire, a, 0x19, 0x00)     /* SMPLRT_DIV: 1 kHz */
                      && i2c_write(&Wire, a, 0x1B, 0x10)     /* GYRO_CONFIG: +-1000 dps */
                      && i2c_write(&Wire, a, 0x1C, 0x10);    /* ACCEL_CONFIG: +-8 g */
            gyro_lsb = DEG_TO_RAD / 32.8f;
            acc_lsb = 9.80665f / 4096.0f;
            delay(100);
            return ok;
        }
    }
    return false;
}

static bool imu_sample(int16_t *gz, int16_t *ax, int16_t *ay) {
    uint8_t b[14];
    switch (imu_kind) {
    case IMU_LSM6:            /* OUTX_L_G ..: gx gy gz ax ay az, little-endian */
        if (!i2c_read(&Wire, imu_addr, 0x22, b, 12)) return false;
        *gz = (int16_t)(b[4] | (b[5] << 8));
        *ax = (int16_t)(b[6] | (b[7] << 8));
        *ay = (int16_t)(b[8] | (b[9] << 8));
        return true;
    case IMU_ICM42688:        /* ACCEL_DATA_X1 ..: ax ay az gx gy gz, big-endian */
        if (!i2c_read(&Wire, imu_addr, 0x1F, b, 12)) return false;
        *ax = (int16_t)((b[0] << 8) | b[1]);
        *ay = (int16_t)((b[2] << 8) | b[3]);
        *gz = (int16_t)((b[10] << 8) | b[11]);
        return true;
    case IMU_MPU6:            /* ACCEL_XOUT_H ..: ax ay az temp gx gy gz, big-endian */
        if (!i2c_read(&Wire, imu_addr, 0x3B, b, 14)) return false;
        *ax = (int16_t)((b[0] << 8) | b[1]);
        *ay = (int16_t)((b[2] << 8) | b[3]);
        *gz = (int16_t)((b[12] << 8) | b[13]);
        return true;
    }
    return false;
}

static void sensor_task(void *) {
    TickType_t wake = xTaskGetTickCount();
    TickType_t period = pdMS_TO_TICKS(1000 / SENSOR_HZ);
    if (period < 1) period = 1;
    for (;;) {
        vTaskDelayUntil(&wake, period);
        uint8_t b[3], st[2] = {0, 0};
        uint16_t raw[2] = {0, 0};
        bool ok[2];
        for (int k = 0; k < 2; k++) {
            ok[k] = enc[k].found && i2c_read(enc[k].bus, enc[k].addr, AS_STATUS, b, 3);
            if (ok[k]) {
                st[k] = b[0];
                raw[k] = (uint16_t)(((b[1] & 0x0F) << 8) | b[2]);
            }
        }
        int16_t gz = 0, ax = 0, ay = 0;
        bool oki = imu_sample(&gz, &ax, &ay);
        uint32_t t = micros();
        portENTER_CRITICAL(&mux);
        for (int k = 0; k < 2; k++) {
            if (!ok[k]) { S.fails[k]++; continue; }
            if (S.have[k]) S.cnt[k] += est_unwrap12(S.raw[k], raw[k]);
            S.raw[k] = raw[k];
            S.status[k] = st[k];
            S.have[k] = true;
            S.t_ok[k] = t;
        }
        if (oki) { S.gz += gz; S.ax += ax; S.ay += ay; S.n_imu++; }
        else S.imu_fails++;
        S.samples++;
        portEXIT_CRITICAL(&mux);
    }
}

static Shared take() {
    portENTER_CRITICAL(&mux);
    Shared s = S;
    S.cnt[0] = S.cnt[1] = 0;
    S.gz = S.ax = S.ay = 0;
    S.n_imu = 0;
    portEXIT_CRITICAL(&mux);
    return s;
}

/* mean IMU reading of a snapshot, chip frame: yaw rate (rad/s), acceleration (m/s^2) */
static void imu_mean(const Shared &s, float *gz, float *ax, float *ay) {
    float n = s.n_imu ? (float)s.n_imu : 1.0f;
    *gz = (float)s.gz / n * gyro_lsb;
    *ax = (float)s.ax / n * acc_lsb;
    *ay = (float)s.ay / n * acc_lsb;
}

static bool dw_calibrate() {
    if (imu_kind == IMU_NONE) return false;
    take();                                   /* drop what was summed so far */
    wait_ms(600);
    Shared s = take();
    if (s.n_imu < 50) return false;
    float gz, ax, ay;
    imu_mean(s, &gz, &ax, &ay);
    gyro_bias = gz;
    acc_off[0] = ax;                          /* a level floor: the horizontal axes read zero at rest */
    acc_off[1] = ay;
    prev_t_ok[0] = s.t_ok[0];
    prev_t_ok[1] = s.t_ok[1];
    last_read_us = micros();
    still_ticks = 0;
    alpha_f = last_r = 0.0f;
    pose[0] = pose[1] = pose[2] = 0.0f;
    return true;
}

static bool dw_start() {
    enc[0] = Enc{&Wire, AS5600_ADDR, i2c_probe(&Wire, AS5600_ADDR)};
    enc[1] = Enc{&Wire, AS5600L_ADDR, i2c_probe(&Wire, AS5600L_ADDR)};
#if defined(PIN_I2C2_SDA) && SOC_I2C_NUM > 1      /* a second bus: the S3, not the C3 */
    if (!enc[1].found) {
        Wire1.begin(PIN_I2C2_SDA, PIN_I2C2_SCL, I2C_HZ);
        Wire1.setTimeOut(10);
        enc[1] = Enc{&Wire1, AS5600_ADDR, i2c_probe(&Wire1, AS5600_ADDR)};
    }
#endif
    for (int k = 0; k < 2; k++)
        if (enc[k].found) as5600_setup(enc[k]);
    bool imu = imu_setup();
    if (!enc[0].found && !enc[1].found && !imu) return false;
    /* the S3's second core (away from Wi-Fi); the single-core C3's only one */
    xTaskCreatePinnedToCore(sensor_task, "odom", 4096, nullptr, 3, &sensor_task_h, portNUM_PROCESSORS - 1);
    delay(20);
    dw_calibrate();
    return true;
}

static bool dw_read(float dt, OdoReading *o) {
    Shared s = take();
    uint32_t now = micros();
    float dt_tick = last_read_us ? (float)(now - last_read_us) * 1e-6f : dt;
    last_read_us = now;
    /* each wheel: the counts between its last good readings of the previous and of this tick */
    const float rad[2] = {C.dw_a_r, C.dw_b_r}, dir[2] = {C.dw_a_dir, C.dw_b_dir};
    float v[2];
    bool ok = imu_kind != IMU_NONE && s.n_imu > 0;
    for (int k = 0; k < 2; k++) {
        float w = prev_t_ok[k] ? (float)(s.t_ok[k] - prev_t_ok[k]) * 1e-6f : 0.0f;
        v[k] = est_wheel_speed(s.cnt[k], rad[k], dir[k], w);
        prev_t_ok[k] = s.t_ok[k];
        ok = ok && enc[k].found && s.have[k] && now - s.t_ok[k] < 10000 && (s.status[k] & AS_MD);
    }
    float gz, ax, ay;
    imu_mean(s, &gz, &ax, &ay);
    /* standing still for a second (both wheels and the gyro quiet): follow the gyro's slow bias drift */
    float gzc = gz - gyro_bias;
    bool still = fabsf(v[0]) < 0.003f && fabsf(v[1]) < 0.003f && fabsf(gzc) < 0.02f;
    still_ticks = still ? still_ticks + 1 : 0;
    if (ok && still_ticks > CONTROL_HZ) {
        gyro_bias += 0.005f * (gz - gyro_bias);
        gzc = gz - gyro_bias;
    }
    float r = (C.imu_flip ? -gzc : gzc) * C.gyro_scale;   /* upside down: half a turn about x */
    float vel[2], unused[2], ab[2];
    est_deadwheel_cg(v[0], v[1], r, C.dw_a_y, C.dw_b_x, vel);
    update_alpha(r, dt_tick);
    sup_body_frame(0.0f, 0.0f, ax - acc_off[0], ay - acc_off[1], 0.0f, r, alpha_f, C.imu_yaw, C.imu_flip, C.imu_x,
                   C.imu_y, unused, ab);
    est_pose_step(pose, vel[0], vel[1], r, dt_tick);
    o->vel_x = vel[0]; o->vel_y = vel[1]; o->gyro_z = r; o->acc_x = ab[0]; o->acc_y = ab[1];
    o->pos_x = pose[0]; o->pos_y = pose[1]; o->heading = pose[2];
    o->warn = ((s.status[0] | s.status[1]) & (AS_ML | AS_MH)) != 0;
    return ok;
}

static const char *magnet(int k, uint8_t st) {
    if (!enc[k].found) return "missing";
    if (!(st & AS_MD)) return "no-magnet";
    return (st & AS_ML) ? "weak" : (st & AS_MH) ? "strong" : "ok";
}

/* ================================================================ interface */
int odom_begin(int source) {
    Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL, I2C_HZ);
    Wire.setTimeOut(10);
    if (source != ODOM_DEADWHEEL && otos_start()) return g_kind = ODOM_OTOS;
    if (source == ODOM_OTOS) return g_kind = ODOM_NONE;
    return g_kind = dw_start() ? ODOM_DEADWHEEL : ODOM_NONE;
}

int odom_kind() { return g_kind; }
const char *odom_name() { return g_kind == ODOM_OTOS ? "otos" : g_kind == ODOM_DEADWHEEL ? "deadwheel" : "none"; }

bool odom_read(float dt, OdoReading *o) {
    memset(o, 0, sizeof *o);
    if (g_kind == ODOM_OTOS) return otos_read(dt, o);
    if (g_kind == ODOM_DEADWHEEL) return dw_read(dt, o);
    return false;
}

void odom_reset_pose() {
    if (g_kind == ODOM_OTOS) otos.resetTracking();
    pose[0] = pose[1] = pose[2] = 0.0f;
}

bool odom_calibrate_imu() {
    if (g_kind == ODOM_OTOS) { otos_cal(); return true; }
    if (g_kind == ODOM_DEADWHEEL) return dw_calibrate();
    return false;
}

void odom_param_changed(const char *name) {
    if (g_kind != ODOM_OTOS) return;
    if (!strcmp(name, "otos_linear")) otos.setLinearScalar(P("otos_linear"));
    if (!strcmp(name, "otos_angular")) otos.setAngularScalar(P("otos_angular"));
}

void odom_describe(char *out, size_t n) {
    if (g_kind != ODOM_DEADWHEEL) { snprintf(out, n, "odom=%s", odom_name()); return; }
    snprintf(out, n, "odom=deadwheel imu=%s enc_a=%s enc_b=%s", imu_name, enc[0].found ? "0x36" : "missing",
             !enc[1].found ? "missing" : enc[1].addr == AS5600L_ADDR ? "0x40" : "0x36@D6D7");
}

void odom_raw(char *out, size_t n) {
    if (g_kind != ODOM_DEADWHEEL) { snprintf(out, n, "err raw readings are for the dead wheels (odom=%s)", odom_name()); return; }
    portENTER_CRITICAL(&mux);
    Shared s = S;
    portEXIT_CRITICAL(&mux);
    snprintf(out, n, "ok enc a %u %s b %u %s fails %lu %lu imu %s fails %lu samples %lu bias %.5f",
             s.raw[0], magnet(0, s.status[0]), s.raw[1], magnet(1, s.status[1]), (unsigned long)s.fails[0],
             (unsigned long)s.fails[1], imu_name, (unsigned long)s.imu_fails, (unsigned long)s.samples, gyro_bias);
}
