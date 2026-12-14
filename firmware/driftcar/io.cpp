#include "io.h"
#include "config.h"

/* ---------------------------------------------------------------- receiver (interrupt pulse capture) */
static const int RC_PINS[3] = {PIN_RC_STEER, PIN_RC_THROTTLE, PIN_RC_AUX};
static volatile uint32_t rc_rise[3], rc_width[3], rc_stamp[3];
static portMUX_TYPE rc_mux = portMUX_INITIALIZER_UNLOCKED;

static void IRAM_ATTR rc_edge(int ch) {
    uint32_t t = micros();
    if (digitalRead(RC_PINS[ch])) {
        rc_rise[ch] = t;
    } else {
        uint32_t w = t - rc_rise[ch];
        if (w > 800 && w < 2300) {     /* only plausible servo pulses */
            portENTER_CRITICAL_ISR(&rc_mux);
            rc_width[ch] = w;
            rc_stamp[ch] = t;
            portEXIT_CRITICAL_ISR(&rc_mux);
        }
    }
}
static void IRAM_ATTR rc_isr0() { rc_edge(0); }
static void IRAM_ATTR rc_isr1() { rc_edge(1); }
static void IRAM_ATTR rc_isr2() { rc_edge(2); }

bool rc_pulse(int ch, float *us, uint32_t *age_ms) {
    portENTER_CRITICAL(&rc_mux);
    uint32_t w = rc_width[ch], st = rc_stamp[ch];
    portEXIT_CRITICAL(&rc_mux);
    if (w == 0) { *us = 0; *age_ms = 0xFFFFFFFF; return false; }
    *us = (float)w;
    *age_ms = (micros() - st) / 1000;
    return true;
}

/* ---------------------------------------------------------------- servo / ESC (LEDC PWM) */
static const int PWM_BITS = 14;        /* the LEDC timer width (ESP32-S3 and -C3) */
static float servo_period_us = 20000, esc_period_us = 20000;

#if ESP_ARDUINO_VERSION_MAJOR >= 3
static void pwm_attach(int pin, int ch, float hz) { (void)ch; ledcAttach(pin, (uint32_t)hz, PWM_BITS); }
static void pwm_write(int pin, int ch, uint32_t duty) { (void)ch; ledcWrite(pin, duty); }
static void pwm_freq(int pin, int ch, float hz) { (void)ch; ledcChangeFrequency(pin, (uint32_t)hz, PWM_BITS); }
#else
static void pwm_attach(int pin, int ch, float hz) { ledcSetup(ch, hz, PWM_BITS); ledcAttachPin(pin, ch); }
static void pwm_write(int pin, int ch, uint32_t duty) { (void)pin; ledcWrite(ch, duty); }
static void pwm_freq(int pin, int ch, float hz) { (void)pin; ledcChangeFrequency(ch, hz, PWM_BITS); }
#endif

static uint32_t duty_of(float us, float period_us) {
    float d = us / period_us * (float)((1 << PWM_BITS) - 1);
    return d < 0 ? 0 : (uint32_t)d;
}

void out_servo_us(float us) { pwm_write(PIN_SERVO_OUT, 0, duty_of(constrain(us, 800.0f, 2200.0f), servo_period_us)); }
void out_esc_us(float us) { pwm_write(PIN_ESC_OUT, 2, duty_of(constrain(us, 800.0f, 2200.0f), esc_period_us)); }

/* channels 0 and 2: different LEDC timers, so servo and ESC can run at different frame rates */
void io_set_rates(float servo_hz, float esc_hz) {
    servo_hz = constrain(servo_hz, 40.0f, 333.0f);
    esc_hz = constrain(esc_hz, 40.0f, 400.0f);
    servo_period_us = 1e6f / servo_hz;
    esc_period_us = 1e6f / esc_hz;
    pwm_freq(PIN_SERVO_OUT, 0, servo_hz);
    pwm_freq(PIN_ESC_OUT, 2, esc_hz);
}

/* ---------------------------------------------------------------- hall sensor */
static volatile uint32_t hall_last_us = 0, hall_period_us = 0, hall_n = 0;

static void IRAM_ATTR hall_isr() {
    uint32_t t = micros();
    uint32_t dt = t - hall_last_us;
    if (dt < 200) return;              /* debounce: > 5 kHz is noise */
    if (hall_last_us != 0) hall_period_us = dt;
    hall_last_us = t;
    hall_n++;
}

float hall_speed(float m_per_pulse, float timeout_ms) {
    noInterrupts();
    uint32_t last = hall_last_us, per = hall_period_us;
    interrupts();
    if (last == 0 || per == 0) return 0.0f;
    uint32_t since = micros() - last;
    if (since > timeout_ms * 1000.0f) return 0.0f;
    uint32_t p = since > per ? since : per;   /* slowing down: the open period bounds the speed */
    return m_per_pulse / (p * 1e-6f);
}

uint32_t hall_count() { return hall_n; }

/* ---------------------------------------------------------------- battery */
float battery_volts(float divider) {
    if (divider <= 0) return 0.0f;
    return analogReadMilliVolts(PIN_BATTERY) * 1e-3f * divider;
}

void io_begin(float servo_hz, float esc_hz) {
    for (int ch = 0; ch < 3; ch++) pinMode(RC_PINS[ch], INPUT_PULLDOWN);   /* no receiver: quiet */
    attachInterrupt(digitalPinToInterrupt(PIN_RC_STEER), rc_isr0, CHANGE);
    attachInterrupt(digitalPinToInterrupt(PIN_RC_THROTTLE), rc_isr1, CHANGE);
    attachInterrupt(digitalPinToInterrupt(PIN_RC_AUX), rc_isr2, CHANGE);
    pinMode(PIN_HALL, INPUT_PULLUP);
    attachInterrupt(digitalPinToInterrupt(PIN_HALL), hall_isr, FALLING);
    pwm_attach(PIN_SERVO_OUT, 0, servo_hz);
    pwm_attach(PIN_ESC_OUT, 2, esc_hz);
    io_set_rates(servo_hz, esc_hz);
}
