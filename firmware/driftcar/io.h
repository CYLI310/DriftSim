/* Hardware I/O: receiver pulse capture, servo / ESC pulses, the hall wheel sensor and the battery. */
#pragma once
#include <Arduino.h>

void io_begin(float servo_hz, float esc_hz);
void io_set_rates(float servo_hz, float esc_hz);

/* receiver: last pulse widths (us) and their age; ch 0 steer, 1 throttle, 2 aux */
bool rc_pulse(int ch, float *us, uint32_t *age_ms);

void out_servo_us(float us);
void out_esc_us(float us);

/* rear tire speed magnitude (m/s) from the hall sensor: m_per_pulse / pulse period, decaying to 0
 * when the pulses stop (timeout_ms) */
float hall_speed(float m_per_pulse, float timeout_ms);
uint32_t hall_count();

float battery_volts(float divider);
