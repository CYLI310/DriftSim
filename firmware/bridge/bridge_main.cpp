/* The bridge's program (bridge.ino is only the Arduino IDE's entry point): see bridge.ino. */
#include <Arduino.h>
#include <Preferences.h>
#include <WiFi.h>
#include <esp_idf_version.h>
#include <esp_now.h>
#include <esp_wifi.h>

#include "cobs.h"
#include "protocol.h"

#define BRIDGE_FW_VERSION "1.0.0"
#define DEFAULT_CHANNEL 1
#define STATUS_MS 500
#define CAR_SILENT_MS 2000
#define USB_BAUD 921600          /* only matters for UART bridges (CP210x / CH340 boards); USB CDC ignores it */
#if defined(LED_BUILTIN) && !defined(BRIDGE_NO_LED)   /* other S3 boards: an RGB LED, or none */
#define PIN_LED LED_BUILTIN      /* XIAO ESP32-S3: GPIO21, active low */
#endif

enum { BP_TX = 1, BP_RX = 2, BP_CTRL = 3, BP_STATUS = 4 };

static const uint8_t BROADCAST[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
static uint8_t car_mac[6], pin_mac[6];
static bool have_car = false, pinned = false, rssi_on = false;
static uint32_t car_seen_ms = 0;
static int channel = DEFAULT_CHANNEL;

static volatile uint32_t ack_ok = 0, ack_fail = 0, rx_overflow = 0;
static volatile int8_t sniff_rssi = 0;
static int8_t last_rssi = 0;
static uint32_t n_rx = 0, n_rx_bad = 0, n_rx_other = 0, n_tx = 0, n_tx_err = 0, n_host_bad = 0, n_usb_drop = 0, n_usb_bad = 0;

struct RxItem {
    uint8_t mac[6];
    int8_t rssi;
    uint8_t len;
    uint8_t data[DC_FRAME_MAX];
};
static QueueHandle_t rxq;

/* ---------------------------------------------------------------- helpers */
static void fmt_mac(const uint8_t *m, char *out, size_t n) {
    snprintf(out, n, "%02X:%02X:%02X:%02X:%02X:%02X", m[0], m[1], m[2], m[3], m[4], m[5]);
}

static bool parse_mac(const char *s, uint8_t mac[6]) {
    unsigned v[6];
    if (!s || sscanf(s, "%x:%x:%x:%x:%x:%x", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) != 6) return false;
    for (int i = 0; i < 6; i++) {
        if (v[i] > 255) return false;
        mac[i] = (uint8_t)v[i];
    }
    return true;
}

static bool car_alive() { return have_car && millis() - car_seen_ms < CAR_SILENT_MS; }

/* ---------------------------------------------------------------- USB side */
static void usb_send(uint8_t kind, const uint8_t *a, size_t na, const uint8_t *b = nullptr, size_t nb = 0) {
    uint8_t raw[2 + DC_FRAME_MAX + 8];
    size_t n = 0;
    raw[n++] = kind;
    if (na + nb > sizeof raw - 1) return;
    memcpy(raw + n, a, na);
    n += na;
    if (nb) { memcpy(raw + n, b, nb); n += nb; }
    uint8_t enc[COBS_MAX(sizeof raw) + 1];
    size_t m = cobs_encode(raw, n, enc);
    enc[m++] = 0;
    if (Serial.availableForWrite() < (int)m) { n_usb_drop++; return; }   /* never block the radio */
    Serial.write(enc, m);
}

static void usb_text(uint8_t kind, const char *fmt, ...) {
    char line[DC_TEXT_MAX];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if (n >= (int)sizeof line) n = sizeof line - 1;
    usb_send(kind, (const uint8_t *)line, n);
}

/* ---------------------------------------------------------------- radio side */
static void rx_common(const uint8_t *mac, const uint8_t *data, int len, int8_t rssi) {
    if (len <= 0 || len > (int)DC_FRAME_MAX) return;
    RxItem it;
    memcpy(it.mac, mac, 6);
    it.rssi = rssi;
    it.len = (uint8_t)len;
    memcpy(it.data, data, len);
    if (xQueueSend(rxq, &it, 0) != pdTRUE) rx_overflow++;
}

#if ESP_ARDUINO_VERSION_MAJOR >= 3
static void on_recv(const esp_now_recv_info_t *info, const uint8_t *data, int len) {
    rx_common(info->src_addr, data, len, info->rx_ctrl ? (int8_t)info->rx_ctrl->rssi : 0);
}
#else
static void on_recv(const uint8_t *mac, const uint8_t *data, int len) { rx_common(mac, data, len, sniff_rssi); }
#endif

#if ESP_ARDUINO_VERSION_MAJOR >= 3 && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 5, 0)
static void on_sent(const esp_now_send_info_t *info, esp_now_send_status_t st) {
    (void)info;
#else
static void on_sent(const uint8_t *mac, esp_now_send_status_t st) {
    (void)mac;
#endif
    if (st == ESP_NOW_SEND_SUCCESS) ack_ok++;
    else ack_fail++;
}

/* RSSI on core 2.x: ESP-NOW's receive callback has no signal strength there, so (rssi on) the radio also
 * passes management frames up and this picks the car's ESP-NOW action frames out of them. */
static void on_sniff(void *buf, wifi_promiscuous_pkt_type_t type) {
    if (type != WIFI_PKT_MGMT) return;
    const wifi_promiscuous_pkt_t *p = (const wifi_promiscuous_pkt_t *)buf;
    const uint8_t *f = p->payload;
    if (p->rx_ctrl.sig_len < 28 || (f[0] & 0xFC) != 0xD0) return;            /* action frame */
    if (f[24] != 127 || f[25] != 0x18 || f[26] != 0xFE || f[27] != 0x34) return;   /* Espressif vendor (ESP-NOW) */
    if (have_car && memcmp(f + 10, car_mac, 6) != 0) return;                 /* transmitter address */
    sniff_rssi = (int8_t)p->rx_ctrl.rssi;
}

static void set_radio(int ch, bool sniff) {
    esp_wifi_set_promiscuous(true);
    esp_wifi_set_channel((uint8_t)ch, WIFI_SECOND_CHAN_NONE);
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    sniff = false;                               /* the receive callback has the RSSI */
#endif
    if (sniff) {
        wifi_promiscuous_filter_t filt;
        filt.filter_mask = WIFI_PROMIS_FILTER_MASK_MGMT;
        esp_wifi_set_promiscuous_filter(&filt);
        esp_wifi_set_promiscuous_rx_cb(on_sniff);
    } else {
        esp_wifi_set_promiscuous(false);
    }
}

static bool add_peer(const uint8_t *mac) {
    if (esp_now_is_peer_exist(mac)) return true;
    esp_now_peer_info_t p;
    memset(&p, 0, sizeof p);
    memcpy(p.peer_addr, mac, 6);
    p.channel = 0;
    p.ifidx = WIFI_IF_STA;
    p.encrypt = false;
    return esp_now_add_peer(&p) == ESP_OK;
}

static void learn_car(const uint8_t *mac) {
    if (have_car && memcmp(mac, car_mac, 6) == 0) return;
    if (have_car) esp_now_del_peer(car_mac);
    have_car = add_peer(mac);
    if (have_car) memcpy(car_mac, mac, 6);
}

static void radio_send(const uint8_t *frame, size_t n) {
    dc_header_t h;
    const uint8_t *pl;
    if (n == 0 || n > DC_FRAME_MAX || dc_unpack(frame, n, &h, &pl) < 0) { n_host_bad++; return; }
    const uint8_t *dst = pinned ? pin_mac : (car_alive() ? car_mac : BROADCAST);
    if (pinned && !have_car) learn_car(pin_mac);
    for (int k = 0; k < 5; k++) {
        esp_err_t e = esp_now_send(dst, frame, n);
        if (e == ESP_OK) { n_tx++; return; }
        if (e != ESP_ERR_ESPNOW_NO_MEM) break;
        delayMicroseconds(400);
    }
    n_tx_err++;
}

static void poll_radio() {
    RxItem it;
    while (xQueueReceive(rxq, &it, 0) == pdTRUE) {
        dc_header_t h;
        const uint8_t *pl;
        if (dc_unpack(it.data, it.len, &h, &pl) < 0) { n_rx_bad++; continue; }   /* not a DriftCar frame */
        if (pinned ? memcmp(it.mac, pin_mac, 6) != 0
                   : (car_alive() && memcmp(it.mac, car_mac, 6) != 0)) { n_rx_other++; continue; }
        learn_car(it.mac);
        car_seen_ms = millis();
        n_rx++;
        if (it.rssi) last_rssi = it.rssi;
        uint8_t r = (uint8_t)it.rssi;
        usb_send(BP_RX, &r, 1, it.data, it.len);
    }
}

/* ---------------------------------------------------------------- console (CTRL packets) */
static void save_settings() {
    Preferences pr;
    pr.begin("bridge", false);
    pr.putInt("channel", channel);
    pr.putBool("rssi", rssi_on);
    if (pinned) pr.putBytes("pin", pin_mac, 6);
    else pr.remove("pin");
    pr.end();
}

static void handle_ctrl(char *line) {
    char *cmd = strtok(line, " \t\r\n");
    if (!cmd) return;
    char *a1 = strtok(nullptr, " \t\r\n");
    char car[18] = "none", me[18];
    if (have_car) fmt_mac(car_mac, car, sizeof car);
    uint8_t own[6];
    WiFi.macAddress(own);
    fmt_mac(own, me, sizeof me);
    if (!strcmp(cmd, "ping")) {
        usb_text(BP_CTRL, "ok pong");
    } else if (!strcmp(cmd, "info")) {
        usb_text(BP_CTRL, "ok bridge %s mac=%s ch=%d car=%s pinned=%d rssi=%s", BRIDGE_FW_VERSION, me, channel, car,
                 pinned, rssi_on ? "on" : "off");
    } else if (!strcmp(cmd, "stats")) {
        usb_text(BP_CTRL, "ok stats car=%s ch=%d rx=%lu rx_bad=%lu rx_other=%lu tx=%lu tx_err=%lu ack_ok=%lu ack_fail=%lu "
                 "overflow=%lu usb_drop=%lu usb_bad=%lu host_bad=%lu rssi=%d car_age_ms=%ld", car, channel,
                 (unsigned long)n_rx, (unsigned long)n_rx_bad, (unsigned long)n_rx_other, (unsigned long)n_tx,
                 (unsigned long)n_tx_err, (unsigned long)ack_ok, (unsigned long)ack_fail, (unsigned long)rx_overflow,
                 (unsigned long)n_usb_drop, (unsigned long)n_usb_bad, (unsigned long)n_host_bad, last_rssi,
                 have_car ? (long)(millis() - car_seen_ms) : -1L);
    } else if (!strcmp(cmd, "reset")) {
        n_rx = n_rx_bad = n_rx_other = n_tx = n_tx_err = n_host_bad = n_usb_drop = n_usb_bad = 0;
        ack_ok = ack_fail = rx_overflow = 0;
        usb_text(BP_CTRL, "ok counters reset");
    } else if (!strcmp(cmd, "channel") && a1) {
        int ch = atoi(a1);
        if (ch < 1 || ch > 13) { usb_text(BP_CTRL, "err channel 1..13"); return; }
        channel = ch;
        set_radio(channel, rssi_on);
        save_settings();
        usb_text(BP_CTRL, "ok channel %d", channel);
    } else if (!strcmp(cmd, "peer") && a1) {
        if (!strcmp(a1, "any")) {
            pinned = false;
        } else if (parse_mac(a1, pin_mac)) {
            pinned = true;
            learn_car(pin_mac);
        } else {
            usb_text(BP_CTRL, "err peer <car mac>|any");
            return;
        }
        save_settings();
        usb_text(BP_CTRL, "ok peer %s", pinned ? a1 : "any");
    } else if (!strcmp(cmd, "rssi") && a1) {
        rssi_on = !strcmp(a1, "on");
        set_radio(channel, rssi_on);
        save_settings();
        usb_text(BP_CTRL, "ok rssi %s", rssi_on ? "on" : "off");
    } else if (!strcmp(cmd, "reboot")) {
        usb_text(BP_CTRL, "ok rebooting");
        delay(100);
        ESP.restart();
    } else {
        usb_text(BP_CTRL, "err unknown command %s (ping info stats reset channel peer rssi reboot)", cmd);
    }
}

static void handle_packet(const uint8_t *p, size_t n) {
    if (n == 0) return;
    if (p[0] == BP_TX) {
        radio_send(p + 1, n - 1);
    } else if (p[0] == BP_CTRL) {
        char line[DC_TEXT_MAX + 1];
        size_t k = n - 1 < DC_TEXT_MAX ? n - 1 : DC_TEXT_MAX;
        memcpy(line, p + 1, k);
        line[k] = 0;
        handle_ctrl(line);
    } else {
        n_usb_bad++;
    }
}

static void poll_usb() {
    static uint8_t enc[COBS_MAX(DC_FRAME_MAX + 2) + 8];
    static size_t n = 0;
    static bool overflow = false;
    while (Serial.available()) {
        uint8_t b = (uint8_t)Serial.read();
        if (b == 0) {                              /* end of a packet */
            if (n && !overflow) {
                uint8_t pkt[DC_FRAME_MAX + 4];
                int m = cobs_decode(enc, n, pkt, sizeof pkt);
                if (m > 0) handle_packet(pkt, (size_t)m);
                else n_usb_bad++;
            } else if (overflow) {
                n_usb_bad++;
            }
            n = 0;
            overflow = false;
        } else if (n < sizeof enc) {
            enc[n++] = b;
        } else {
            overflow = true;                       /* too long: drop it at its end */
        }
    }
}

/* ---------------------------------------------------------------- main */
void setup() {
    Serial.setRxBufferSize(4096);
    Serial.setTxBufferSize(2048);                 /* small: less stale data for a laptop that opens the port late */
    Serial.begin(USB_BAUD);
#if ARDUINO_USB_MODE || ARDUINO_USB_CDC_ON_BOOT
    Serial.setTxTimeoutMs(0);                      /* no laptop reading: drop, never stall */
#endif
#ifdef PIN_LED
    pinMode(PIN_LED, OUTPUT);
    digitalWrite(PIN_LED, HIGH);
#endif
    Preferences pr;
    pr.begin("bridge", true);
    channel = pr.getInt("channel", DEFAULT_CHANNEL);
    rssi_on = pr.getBool("rssi", false);
    pinned = pr.getBytes("pin", pin_mac, 6) == 6;
    pr.end();
    rxq = xQueueCreate(16, sizeof(RxItem));
    WiFi.persistent(false);
    WiFi.mode(WIFI_STA);
    WiFi.disconnect();
    esp_wifi_set_ps(WIFI_PS_NONE);
    set_radio(channel, rssi_on);
    if (esp_now_init() != ESP_OK) {
        for (;;) { usb_text(BP_CTRL, "err ESP-NOW failed to start"); delay(1000); }
    }
    esp_now_register_recv_cb(on_recv);
    esp_now_register_send_cb(on_sent);
    add_peer(BROADCAST);
    if (pinned) learn_car(pin_mac);
}

void loop() {
    poll_usb();
    poll_radio();
    uint32_t now = millis();
    static uint32_t last_status = 0;
    if (now - last_status >= STATUS_MS) {
        last_status = now;
        char car[18] = "none";
        if (have_car) fmt_mac(car_mac, car, sizeof car);
        usb_text(BP_STATUS, "car=%s ch=%d rx=%lu tx=%lu tx_err=%lu ack_fail=%lu rx_other=%lu usb_drop=%lu rssi=%d "
                 "car_age_ms=%ld", car, channel, (unsigned long)n_rx, (unsigned long)n_tx, (unsigned long)n_tx_err,
                 (unsigned long)ack_fail, (unsigned long)n_rx_other, (unsigned long)n_usb_drop, last_rssi,
                 have_car ? (long)(now - car_seen_ms) : -1L);
    }
#ifdef PIN_LED
    static int led = -1;
    int on = car_alive() && now - car_seen_ms < 300 ? 1 : (now / 250) % 2;
    if (on != led) { digitalWrite(PIN_LED, on ? LOW : HIGH); led = on; }
#endif
}
