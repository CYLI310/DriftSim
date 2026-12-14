/* Build-time settings of the DriftCar firmware: pins and link defaults. Everything that needs
 * calibrating per car is a runtime parameter (params.cpp; "list" / "set" / "save" on the console). */
#pragma once
#include <sdkconfig.h>            /* CONFIG_IDF_TARGET_*: which chip this is built for */

#define DRIFTCAR_FW_VERSION "1.1.0"

/* Receiver signals must be 3.3 V (most 2.4 GHz receivers are; with a 5 V receiver put a 10k / 20k divider
 * on each input). */
#if CONFIG_IDF_TARGET_ESP32C3
/* ESP32-C3 SuperMini (GPIO numbers as printed on the board). Kept off the strapping pins 2, 8 (LED) and 9
 * (BOOT) and off 21 (the boot ROM's serial output), so nothing the car drives can stop it booting or
 * twitch the servo at power-up. The C3 has ONE I2C controller: dead wheel B must be an AS5600L (0x40). */
#define PIN_SERVO_OUT   5      /* steering servo signal */
#define PIN_ESC_OUT     6      /* ESC signal */
#define PIN_RC_STEER    0      /* receiver CH1 */
#define PIN_RC_THROTTLE 1      /* receiver CH2 */
#define PIN_I2C_SDA     7      /* I2C: OTOS, or dead wheel A (AS5600 0x36), wheel B (AS5600L 0x40), the IMU */
#define PIN_I2C_SCL     10
#define PIN_RC_AUX      20     /* receiver CH3 (optional switch, use_aux = 1) */
#define PIN_HALL        4      /* hall sensor on the spur gear, open collector, active low */
#define PIN_BATTERY     3      /* battery through a divider (battery_div), optional (ADC1) */
#define PIN_LED         8      /* on-board blue LED (active low): on while the host's frames arrive */
#else
/* Seeed XIAO ESP32-S3 pins (silk-screen names). */
#define PIN_SERVO_OUT   D0     /* steering servo signal */
#define PIN_ESC_OUT     D1     /* ESC signal */
#define PIN_RC_STEER    D2     /* receiver CH1 */
#define PIN_RC_THROTTLE D3     /* receiver CH2 */
#define PIN_I2C_SDA     D4     /* main I2C bus: OTOS (Qwiic), or dead wheel A's AS5600 + the IMU */
#define PIN_I2C_SCL     D5
#define PIN_I2C2_SDA    D6     /* second I2C bus: dead wheel B's AS5600 (both AS5600 answer at 0x36); */
#define PIN_I2C2_SCL    D7     /*   not needed with an AS5600L (0x40) on the main bus */
#define PIN_RC_AUX      D8     /* receiver CH3 (optional switch, use_aux = 1) */
#define PIN_HALL        D9     /* hall sensor on the spur gear, open collector, active low */
#define PIN_BATTERY     D10    /* battery through a divider (battery_div), optional */
#define PIN_LED         LED_BUILTIN   /* on-board LED (active low): on while the host's frames arrive */
#endif

/* Link. Default: ESP-NOW on channel ESPNOW_CHANNEL, to a bridge ESP32 on the laptop's USB
 * (firmware/bridge). "link ap|sta <ssid> <password>" on the console switches to Wi-Fi UDP (saved;
 * reboot), "link espnow <channel>" back. */
#define ESPNOW_CHANNEL   1
#define WIFI_AP_SSID     "driftcar"
#define WIFI_AP_PASSWORD "driftcar123"

#define CONTROL_HZ 50          /* telemetry / control tick, as the policy was trained (20 ms) */
#define SENSOR_HZ 500          /* dead wheels + IMU sampling (an AS5600 must be read every < 1/2 turn) */
#define I2C_HZ 400000
