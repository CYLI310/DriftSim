/* DriftCar firmware for a 1/10 RC drift car with a Seeed XIAO ESP32-S3.
 *
 * The ESP32 sits between the receiver and the servo / ESC. Every 20 ms it reads the odometry (the
 * SparkFun OTOS, or two dead wheels + an IMU: body velocity, yaw rate, acceleration), the hall sensor on
 * the spur gear (driven wheel speed) and the receiver, sends one TELEMETRY frame to the host (the laptop
 * running the policy and the live learner) and drives the servo and ESC with whatever the supervisor
 * allows: the host's latest COMMAND while the driver holds the trigger (dead-man), the driver otherwise.
 * A missing host command (100 ms), a lost receiver or a failed sensor read puts the car in neutral within
 * one tick. The link is ESP-NOW to a bridge ESP32 on the laptop's USB (firmware/bridge) by default, or
 * Wi-Fi UDP (link.h). See docs/REAL_CAR.md for the wiring, the set-up and the calibration.
 *
 * Build: PlatformIO (pio run -d firmware -e xiao_esp32s3) or the Arduino IDE (board "XIAO_ESP32S3",
 * library "SparkFun Qwiic OTOS Arduino Library").
 */
#include <Arduino.h>
#include <esp_task_wdt.h>

#include "config.h"
#include "io.h"
#include "link.h"
#include "odometry.h"
#include "params.h"
#include "protocol.h"
#include "supervisor.h"

static sup_params_t g_lim;
static sup_state_t g_sup;
static sup_input_t last_in = {0, 0, 0.0f, 0.0f, 0.0f, 0, 0.0f, -1};
static sup_output_t last_out;

static uint32_t tele_seq = 0, next_tick_us = 0, last_tick_us = 0;
static uint32_t sent_us[32];                 /* send time of the last 32 telemetry frames (RTT) */
static uint32_t last_rtt_100us = 0;
static dc_telemetry_t T;
static dc_vrc_t vrc;                         /* the host's virtual transmitter (use_rc 0) */
static uint32_t vrc_ms = 0;
static bool have_vrc = false;

/* ---------------------------------------------------------------- parameters -> modules */
static void apply_params() {
    params_apply();
    sup_default_params(&g_lim);
    g_lim.enable_thr = P("enable_thr");
    g_lim.override_thr = P("override_thr");
    g_lim.use_aux = P("use_aux") > 0.5f;
    g_lim.link_timeout_ms = (uint32_t)P("link_timeout_ms");
    g_lim.rc_timeout_ms = (uint32_t)P("rc_timeout_ms");
    g_lim.v_hard = P("v_hard");
    g_lim.throttle_limit = P("throttle_limit");
}

/* ---------------------------------------------------------------- outputs */
static void write_outputs(const sup_output_t &o) {
    out_servo_us(sup_to_pulse(o.steer, C.servo_center, C.servo_left, C.servo_right));
    float esc = o.raw ? o.throttle : (o.flags & DC_F_ENABLED ? sup_motor_table(o.throttle, C.lut) : o.throttle);
    out_esc_us(sup_to_pulse(esc, C.esc_neutral, C.esc_fwd, C.esc_rev));
    last_out = o;
}

static void neutral_outputs() {
    out_servo_us(C.servo_center);
    out_esc_us(C.esc_neutral);
}

/* ---------------------------------------------------------------- link */
static void send_frame(uint8_t type, uint32_t seq, const void *payload, size_t n) {
    uint8_t buf[DC_FRAME_MAX];
    if (n > DC_TEXT_MAX) n = DC_TEXT_MAX;
    link_send(buf, dc_pack(buf, type, seq, payload, n));
}

static bool from_link = false;               /* the command being handled came over the radio */
static void reply(const char *fmt, ...) {
    char line[DC_TEXT_MAX];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if (n >= (int)sizeof line) n = sizeof line - 1;
    if (from_link) send_frame(DC_TEXT, 0, line, n);
    else Serial.println(line);
}

static void handle_text(char *line) {
    char *cmd = strtok(line, " \t\r\n");
    if (!cmd) return;
    char *a1 = strtok(nullptr, " \t\r\n"), *a2 = strtok(nullptr, " \t\r\n"), *a3 = strtok(nullptr, " \t\r\n");
    char msg[DC_TEXT_MAX];
    if (!strcmp(cmd, "ping")) {
        reply("ok pong");
    } else if (!strcmp(cmd, "info")) {
        char od[96];
        odom_describe(od, sizeof od);
        reply("ok driftcar %s %s link=%s ch=%d mode=%d seq=%lu hall=%lu", DRIFTCAR_FW_VERSION, od, link_name(),
              link_channel(), g_sup.mode, (unsigned long)tele_seq, (unsigned long)hall_count());
    } else if (!strcmp(cmd, "rc")) {             /* raw receiver pulses (us) and their age (ms), for calibrate rc */
        float us[3];
        uint32_t age[3];
        for (int ch = 0; ch < 3; ch++) rc_pulse(ch, &us[ch], &age[ch]);
        reply("ok rc %.0f %.0f %.0f %lu %lu %lu", us[0], us[1], us[2], (unsigned long)age[0], (unsigned long)age[1],
              (unsigned long)age[2]);
    } else if (!strcmp(cmd, "enc")) {            /* dead wheels: raw angles and magnet status */
        odom_raw(msg, sizeof msg);
        reply("%s", msg);
    } else if (!strcmp(cmd, "list")) {
        /* one frame per parameter, paced so the radio keeps up; it holds the loop for ~100 ms, so only
         * while the transmitter drives */
        if (g_sup.mode != DC_MODE_MANUAL) { reply("err switch to mode manual first"); return; }
        for (int i = 0; i < N_PARAMS; i++) {
            reply("p %s %.6g %.6g %s", PARAMS[i].name, PARAMS[i].value, PARAMS[i].def, PARAMS[i].help);
            if (from_link) { delay(2); esp_task_wdt_reset(); }
        }
        reply("ok %d", N_PARAMS);
    } else if (!strcmp(cmd, "get") && a1) {
        Param *p = find_param(a1);
        if (p) reply("ok %s %.6g", p->name, p->value); else reply("err unknown param %s", a1);
    } else if (!strcmp(cmd, "set") && a1 && a2) {
        Param *p = find_param(a1);
        if (!p) { reply("err unknown param %s", a1); return; }
        if (g_sup.mode != DC_MODE_MANUAL) { reply("err switch to mode manual first"); return; }
        p->value = strtof(a2, nullptr);
        apply_params();
        if (!strcmp(a1, "servo_hz") || !strcmp(a1, "esc_hz")) io_set_rates(P("servo_hz"), P("esc_hz"));
        odom_param_changed(a1);
        reply("ok %s %.6g", p->name, p->value);
    } else if (!strcmp(cmd, "save")) {
        reply(params_save() ? "ok saved" : "err save failed");
    } else if (!strcmp(cmd, "defaults")) {
        if (g_sup.mode != DC_MODE_MANUAL) { reply("err switch to mode manual first"); return; }
        params_defaults(); apply_params(); io_set_rates(P("servo_hz"), P("esc_hz"));
        reply("ok defaults (not saved)");
    } else if (!strcmp(cmd, "mode") && a1) {
        int m = !strcmp(a1, "manual") ? DC_MODE_MANUAL : !strcmp(a1, "auto") ? DC_MODE_AUTO
              : !strcmp(a1, "bench") ? DC_MODE_BENCH : -1;
        if (m < 0) { reply("err mode manual|auto|bench"); return; }
        sup_set_mode(&g_sup, m);
        reply("ok mode %s", a1);
    } else if (!strcmp(cmd, "imu_cal") || !strcmp(cmd, "otos_cal")) {
        if (g_sup.mode != DC_MODE_MANUAL) { reply("err switch to mode manual first"); return; }
        neutral_outputs();                       /* the loop pauses ~0.6 s: the car must stand still */
        bool ok = odom_calibrate_imu();
        odom_reset_pose();
        if (ok) reply("ok imu calibrated");
        else reply("err no IMU (odom=%s)", odom_name());
    } else if (!strcmp(cmd, "odom_reset") || !strcmp(cmd, "otos_reset")) {
        odom_reset_pose();
        reply("ok tracking reset");
    } else if (!strcmp(cmd, "link") || !strcmp(cmd, "pair")) {
        link_command(cmd, a1, a2, a3, msg, sizeof msg);
        reply("%s", msg);
    } else if (!strcmp(cmd, "wifi") && a1) {     /* the old spelling of "link ap|sta ..." */
        link_command("link", a1, a2, a3, msg, sizeof msg);
        reply("%s", msg);
    } else if (!strcmp(cmd, "reboot")) {
        reply("ok rebooting");
        delay(100);
        ESP.restart();
    } else {
        reply("err unknown command %s (ping info rc enc list get set save defaults mode imu_cal odom_reset link pair "
              "reboot)", cmd);
    }
}

static void on_frame(const uint8_t *buf, size_t len) {
    dc_header_t h;
    const uint8_t *pl;
    int pn = dc_unpack(buf, len, &h, &pl);
    if (pn < 0) return;
    if (h.type == DC_COMMAND && pn == (int)sizeof(dc_command_t)) {
        dc_command_t c;
        memcpy(&c, pl, sizeof c);
        if (tele_seq - c.ref < 32) last_rtt_100us = (micros() - sent_us[c.ref & 31]) / 100;
        sup_command(&g_sup, millis(), c.ref, c.steer, c.throttle, c.kind);
        last_in.now_ms = millis();
        write_outputs(sup_update(&g_sup, &g_lim, &last_in));   /* apply now, not at the next tick */
    } else if (h.type == DC_VRC && pn == (int)sizeof(dc_vrc_t)) {
        dc_vrc_t v;
        memcpy(&v, pl, sizeof v);
        if (!isfinite(v.steer) || !isfinite(v.throttle) || !isfinite(v.aux)) return;
        vrc = v;
        vrc_ms = millis();
        have_vrc = true;
    } else if (h.type == DC_TEXT && pn > 0) {
        char line[DC_TEXT_MAX + 1];
        int k = pn < DC_TEXT_MAX ? pn : DC_TEXT_MAX;
        memcpy(line, pl, k);
        line[k] = 0;
        from_link = true;
        handle_text(line);
        from_link = false;
    }
}

static void poll_serial() {                      /* the USB console: one command per line */
    static char line[DC_TEXT_MAX + 1];
    static int n = 0;
    static bool junk = false;
    while (Serial.available()) {
        char ch = (char)Serial.read();
        if (ch == '\n' || ch == '\r') {
            if (n && !junk) { line[n] = 0; handle_text(line); }
            n = 0;
            junk = false;
        } else if (ch == 0 || (uint8_t)ch < 0x09 || (uint8_t)ch >= 0x7F) {
            junk = true;                         /* binary (e.g. the host probing for a bridge): ignore the line */
        } else if (n < DC_TEXT_MAX) {
            line[n++] = ch;
        }
    }
}

/* ---------------------------------------------------------------- the 50 Hz tick */
static void tick() {
    uint32_t t0 = micros();
    float dt = last_tick_us ? (t0 - last_tick_us) * 1e-6f : 1.0f / CONTROL_HZ;
    last_tick_us = t0;
    /* receiver */
    float us[3];
    uint32_t age[3];
    bool have[3];
    for (int ch = 0; ch < 3; ch++) have[ch] = rc_pulse(ch, &us[ch], &age[ch]);
    sup_input_t in;
    in.now_ms = millis();
    in.rc_ok = have[0] && have[1] && age[0] <= g_lim.rc_timeout_ms && age[1] <= g_lim.rc_timeout_ms;
    in.rc_steer = have[0] ? sup_from_pulse(us[0], C.rc_st_center, C.rc_st_left, C.rc_st_right, C.rc_deadband) : 0.0f;
    in.rc_throttle = have[1] ? sup_from_pulse(us[1], C.rc_th_neutral, C.rc_th_fwd, C.rc_th_rev, C.rc_deadband) : 0.0f;
    float mid = 0.5f * (C.rc_aux_on + C.rc_aux_off);
    in.rc_aux = (have[2] && age[2] <= g_lim.rc_timeout_ms) ? sup_from_pulse(us[2], mid, C.rc_aux_on, C.rc_aux_off, 0.0f) : -1.0f;
    in.hold = -1;
    if (!C.use_rc) {                             /* no receiver: the laptop's virtual transmitter */
        in.rc_ok = have_vrc && (uint32_t)(millis() - vrc_ms) <= g_lim.rc_timeout_ms;
        in.rc_steer = in.rc_ok ? constrain(vrc.steer, -1.0f, 1.0f) : 0.0f;
        in.rc_throttle = in.rc_ok ? constrain(vrc.throttle, -1.0f, 1.0f) : 0.0f;
        in.rc_aux = in.rc_ok ? constrain(vrc.aux, -1.0f, 1.0f) : -1.0f;
        in.hold = in.rc_ok && vrc.hold ? 1 : 0;
    }
    /* odometry */
    OdoReading od;
    in.sensors_ok = odom_read(dt, &od);
    in.speed = sqrtf(od.vel_x * od.vel_x + od.vel_y * od.vel_y);
    /* driven wheels: the hall sensor has no direction; take the car's (or the throttle's) */
    float w = hall_speed(C.wheel_m_per_pulse, C.hall_timeout_ms);
    bool backwards = fabsf(od.vel_x) > 0.3f ? od.vel_x < 0.0f : last_out.throttle < -0.05f;
    if (backwards) w = -w;
    /* decide and drive */
    last_in = in;
    sup_output_t o = sup_update(&g_sup, &g_lim, &in);
    write_outputs(o);
    /* telemetry */
    T.t_us = t0;
    T.gyro_z = od.gyro_z; T.accel_x = od.acc_x; T.accel_y = od.acc_y; T.vel_x = od.vel_x; T.vel_y = od.vel_y;
    T.wheel_rear = w;
    T.pos_x = od.pos_x; T.pos_y = od.pos_y; T.heading = od.heading;
    T.rc_steer = in.rc_steer; T.rc_throttle = in.rc_throttle; T.rc_aux = in.rc_aux;
    T.out_steer = o.steer; T.out_throttle = o.throttle;
    T.battery_v = battery_volts(C.battery_div);
    T.cmd_ref = g_sup.cmd_ref;
    T.flags = o.flags | (od.warn ? DC_F_ODOM_WARN : 0);
    T.mode = (uint8_t)g_sup.mode;
    T.reason = o.reason;
    uint32_t cmd_age = millis() - g_sup.cmd_ms;
    T.cmd_age_ms = g_sup.have_cmd ? (uint16_t)(cmd_age > 65534 ? 65534 : cmd_age) : 65535;
    T.rtt_100us = (uint16_t)(last_rtt_100us > 65535 ? 65535 : last_rtt_100us);
    T.reserved = 0;
    tele_seq++;
    sent_us[tele_seq & 31] = micros();
    T.loop_us = (uint16_t)min<uint32_t>(micros() - t0, 65535);
    send_frame(DC_TELEMETRY, tele_seq, &T, sizeof T);
}

void setup() {
    Serial.begin(115200);
    params_load();
    apply_params();
    sup_init(&g_sup);
    io_begin(P("servo_hz"), P("esc_hz"));
    neutral_outputs();                           /* most ESCs arm on a neutral signal at power-up */
    int od = odom_begin((int)P("odom_src"));     /* the car must stand still: the IMU calibrates */
    char desc[96];
    odom_describe(desc, sizeof desc);
    Serial.printf("driftcar %s: %s%s\n", DRIFTCAR_FW_VERSION, desc, od == ODOM_NONE ? " (NO ODOMETRY: manual only)" : "");
    link_begin();
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    esp_task_wdt_config_t wdt = {.timeout_ms = 1000, .idle_core_mask = 0, .trigger_panic = true};
    esp_task_wdt_reconfigure(&wdt);
#else
    esp_task_wdt_init(1, true);
#endif
    esp_task_wdt_add(NULL);                      /* a hung loop reboots the car; the ESC sees no pulses meanwhile */
    next_tick_us = micros();
}

void loop() {
    link_poll(on_frame);
    poll_serial();
    link_service();
    if ((int32_t)(micros() - next_tick_us) >= 0) {
        next_tick_us += 1000000UL / CONTROL_HZ;
        if ((int32_t)(micros() - next_tick_us) > 0) next_tick_us = micros();   /* fell behind: no burst */
        tick();
        esp_task_wdt_reset();
    }
}
