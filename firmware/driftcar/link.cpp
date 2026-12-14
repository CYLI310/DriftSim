#include "link.h"
#include <Preferences.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <esp_idf_version.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include "config.h"
#include "protocol.h"

static int kind = LINK_ESPNOW, channel = ESPNOW_CHANNEL;
static bool have_host = false;
static uint32_t host_seen_ms = 0;
static uint32_t n_rx = 0, n_tx = 0, n_tx_err = 0, n_bad = 0, n_other = 0;
static int pending_channel = 0;
static uint32_t pending_at_ms = 0;

/* ---------------------------------------------------------------- ESP-NOW */
static uint8_t host_mac[6], pin_mac[6];
static bool pinned = false;
static volatile uint32_t ack_ok = 0, ack_fail = 0, rx_overflow = 0;

struct RxItem {
    uint8_t mac[6];
    uint8_t len;
    uint8_t data[DC_FRAME_MAX];
};
static QueueHandle_t rxq = nullptr;      /* the radio task's callback -> the loop */

static void rx_common(const uint8_t *mac, const uint8_t *data, int len) {
    if (!rxq || len <= 0 || len > (int)DC_FRAME_MAX) return;
    RxItem it;
    memcpy(it.mac, mac, 6);
    it.len = (uint8_t)len;
    memcpy(it.data, data, len);
    if (xQueueSend(rxq, &it, 0) != pdTRUE) rx_overflow++;
}

#if ESP_ARDUINO_VERSION_MAJOR >= 3
static void on_recv(const esp_now_recv_info_t *info, const uint8_t *data, int len) { rx_common(info->src_addr, data, len); }
#else
static void on_recv(const uint8_t *mac, const uint8_t *data, int len) { rx_common(mac, data, len); }
#endif

#if ESP_ARDUINO_VERSION_MAJOR >= 3 && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 5, 0)
static void on_sent(const esp_now_send_info_t *info, esp_now_send_status_t st) {
    (void)info;
#else
static void on_sent(const uint8_t *mac, esp_now_send_status_t st) {
    (void)mac;
#endif
    if (st == ESP_NOW_SEND_SUCCESS) ack_ok++;
    else ack_fail++;                     /* no ACK after the radio's retries */
}

static void set_channel(int ch) {
    esp_wifi_set_promiscuous(true);      /* lets the channel change while not associated */
    esp_wifi_set_channel((uint8_t)ch, WIFI_SECOND_CHAN_NONE);
    esp_wifi_set_promiscuous(false);
}

static bool add_peer(const uint8_t *mac) {
    if (esp_now_is_peer_exist(mac)) return true;
    esp_now_peer_info_t p;
    memset(&p, 0, sizeof p);
    memcpy(p.peer_addr, mac, 6);
    p.channel = 0;                       /* whatever channel the radio is on */
    p.ifidx = WIFI_IF_STA;
    p.encrypt = false;
    return esp_now_add_peer(&p) == ESP_OK;
}

/* Is a valid frame from this MAC the host's? Learns the host (unicast peer: the radio ACKs and retries). */
static bool accept_from(const uint8_t *mac) {
    if (pinned && memcmp(mac, pin_mac, 6) != 0) return false;
    if (have_host && memcmp(mac, host_mac, 6) == 0) return true;
    if (have_host && millis() - host_seen_ms < 2000) return false;     /* another host while this one talks */
    if (have_host) esp_now_del_peer(host_mac);
    have_host = add_peer(mac);
    if (have_host) memcpy(host_mac, mac, 6);
    return have_host;
}

static void espnow_start() {
    WiFi.mode(WIFI_STA);
    WiFi.disconnect();
    esp_wifi_set_ps(WIFI_PS_NONE);       /* modem sleep would hold frames back */
    set_channel(channel);
    rxq = xQueueCreate(8, sizeof(RxItem));
    if (esp_now_init() != ESP_OK) {
        Serial.println("link: ESP-NOW failed to start");
        return;
    }
    esp_now_register_recv_cb(on_recv);
    esp_now_register_send_cb(on_sent);
    Serial.printf("link: ESP-NOW on channel %d; this car is %s%s\n", channel, WiFi.macAddress().c_str(),
                  pinned ? " (host pinned)" : "");
}

/* ---------------------------------------------------------------- Wi-Fi UDP */
static WiFiUDP udp;
static IPAddress host_ip;
static uint16_t host_port = 0;

static void wifi_start(String ssid, String pass) {
    if (kind == LINK_WIFI_STA) {
        WiFi.mode(WIFI_STA);
        WiFi.begin(ssid.c_str(), pass.c_str());
        for (int i = 0; i < 100 && WiFi.status() != WL_CONNECTED; i++) delay(100);
        if (WiFi.status() == WL_CONNECTED) {
            WiFi.setSleep(false);        /* power save adds 100 ms of latency */
            channel = WiFi.channel();
            udp.begin(DC_PORT);
            Serial.printf("link: Wi-Fi, joined %s, car at %s:%d\n", ssid.c_str(), WiFi.localIP().toString().c_str(), DC_PORT);
            return;
        }
        Serial.println("link: could not join, falling back to the access point");
        kind = LINK_WIFI_AP;
        ssid = WIFI_AP_SSID;
        pass = WIFI_AP_PASSWORD;
    }
    WiFi.mode(WIFI_AP);
    WiFi.softAP(ssid.c_str(), pass.c_str(), channel);
    WiFi.setSleep(false);
    udp.begin(DC_PORT);
    Serial.printf("link: Wi-Fi access point %s (channel %d), car at %s:%d\n", ssid.c_str(), channel,
                  WiFi.softAPIP().toString().c_str(), DC_PORT);
}

/* ---------------------------------------------------------------- common */
void link_begin() {
    Preferences pr;
    pr.begin("link", true);
    kind = pr.getInt("kind", LINK_ESPNOW);
    channel = pr.getInt("channel", ESPNOW_CHANNEL);
    String ssid = pr.getString("ssid", WIFI_AP_SSID), pass = pr.getString("pass", WIFI_AP_PASSWORD);
    pinned = pr.getBytes("pin", pin_mac, 6) == 6;
    pr.end();
#ifdef PIN_LED
    pinMode(PIN_LED, OUTPUT);
    digitalWrite(PIN_LED, HIGH);
#endif
    WiFi.persistent(false);              /* our settings live in "link"; never auto-join a stored network */
    if (kind == LINK_ESPNOW) espnow_start();
    else wifi_start(ssid, pass);
}

void link_poll(link_frame_fn on_frame) {
    dc_header_t h;
    const uint8_t *pl;
    if (kind == LINK_ESPNOW) {
        RxItem it;
        while (rxq && xQueueReceive(rxq, &it, 0) == pdTRUE) {
            if (dc_unpack(it.data, it.len, &h, &pl) < 0) { n_bad++; continue; }    /* not ours (or damaged) */
            if (!accept_from(it.mac)) { n_other++; continue; }
            host_seen_ms = millis();
            n_rx++;
            on_frame(it.data, it.len);
        }
        return;
    }
    while (udp.parsePacket() > 0) {
        uint8_t buf[DC_FRAME_MAX];
        int len = udp.read(buf, sizeof buf);
        if (len <= 0 || dc_unpack(buf, (size_t)len, &h, &pl) < 0) { n_bad++; continue; }
        host_ip = udp.remoteIP();
        host_port = udp.remotePort();
        have_host = true;
        host_seen_ms = millis();
        n_rx++;
        on_frame(buf, (size_t)len);
    }
}

bool link_host_alive(uint32_t within_ms) { return have_host && millis() - host_seen_ms <= within_ms; }

bool link_send(const uint8_t *frame, size_t len) {
    if (!link_host_alive(2000)) return false;
    if (kind == LINK_ESPNOW) {
        for (int k = 0; k < 5; k++) {
            esp_err_t e = esp_now_send(host_mac, frame, len);
            if (e == ESP_OK) { n_tx++; return true; }
            if (e != ESP_ERR_ESPNOW_NO_MEM) break;
            delayMicroseconds(400);      /* the radio's queue is full: give it a frame time */
        }
        n_tx_err++;
        return false;
    }
    udp.beginPacket(host_ip, host_port);
    udp.write(frame, len);
    if (udp.endPacket()) { n_tx++; return true; }
    n_tx_err++;
    return false;
}

void link_service() {
    uint32_t now = millis();
    if (pending_channel && now - pending_at_ms > 100) {      /* after the reply has gone out */
        channel = pending_channel;
        pending_channel = 0;
        set_channel(channel);
    }
#ifdef PIN_LED
    static int led = -1;
    int on = link_host_alive(300) || (now / 500) % 2 == 0;  /* steady: the host talks; blinking: no host */
    if (on != led) { digitalWrite(PIN_LED, on ? LOW : HIGH); led = on; }
#endif
}

int link_kind() { return kind; }
int link_channel() { return channel; }
const char *link_name() { return kind == LINK_ESPNOW ? "espnow" : kind == LINK_WIFI_AP ? "wifi-ap" : "wifi-sta"; }

static bool parse_mac(const char *s, uint8_t mac[6]) {
    unsigned v[6];
    if (!s || sscanf(s, "%x:%x:%x:%x:%x:%x", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) != 6) return false;
    for (int i = 0; i < 6; i++) {
        if (v[i] > 255) return false;
        mac[i] = (uint8_t)v[i];
    }
    return true;
}

static void fmt_mac(const uint8_t *m, char *out, size_t n) {
    snprintf(out, n, "%02X:%02X:%02X:%02X:%02X:%02X", m[0], m[1], m[2], m[3], m[4], m[5]);
}

void link_command(const char *cmd, const char *a1, const char *a2, const char *a3, char *out, size_t n) {
    if (!strcmp(cmd, "pair")) {
        uint8_t mac[6];
        Preferences pr;
        pr.begin("link", false);
        if (a1 && !strcmp(a1, "any")) {
            pinned = false;
            pr.remove("pin");
            snprintf(out, n, "ok pair any (the first bridge that talks)");
        } else if (parse_mac(a1, mac)) {
            memcpy(pin_mac, mac, 6);
            pinned = true;
            pr.putBytes("pin", pin_mac, 6);
            char s[18];
            fmt_mac(pin_mac, s, sizeof s);
            snprintf(out, n, "ok pair %s", s);
        } else {
            snprintf(out, n, "err pair <bridge mac>|any");
        }
        pr.end();
        return;
    }
    if (!a1) {                                          /* "link": the state */
        char hm[24] = "none";
        if (have_host) {
            if (kind == LINK_ESPNOW) fmt_mac(host_mac, hm, sizeof hm);
            else snprintf(hm, sizeof hm, "%s:%u", host_ip.toString().c_str(), host_port);
        }
        snprintf(out, n, "ok link %s ch=%d mac=%s host=%s alive=%d rx=%lu tx=%lu tx_err=%lu ack_ok=%lu ack_fail=%lu "
                 "bad=%lu other=%lu overflow=%lu pinned=%d", link_name(), channel, WiFi.macAddress().c_str(), hm,
                 link_host_alive(500), (unsigned long)n_rx, (unsigned long)n_tx, (unsigned long)n_tx_err,
                 (unsigned long)ack_ok, (unsigned long)ack_fail, (unsigned long)n_bad, (unsigned long)n_other,
                 (unsigned long)rx_overflow, pinned);
        return;
    }
    int k = !strcmp(a1, "espnow") ? LINK_ESPNOW : !strcmp(a1, "ap") ? LINK_WIFI_AP : !strcmp(a1, "sta") ? LINK_WIFI_STA : -1;
    if (k < 0) { snprintf(out, n, "err link espnow [channel] | ap [ssid password] | sta <ssid> <password>"); return; }
    if (k == LINK_WIFI_STA && (!a2 || !a3)) { snprintf(out, n, "err link sta <ssid> <password>"); return; }
    if (k == LINK_WIFI_AP && a2 && (!a3 || strlen(a3) < 8)) { snprintf(out, n, "err the access point password needs 8+ characters"); return; }
    int ch = (k == LINK_ESPNOW && a2) ? atoi(a2) : channel;
    if (ch < 1 || ch > 13) { snprintf(out, n, "err channel 1..13"); return; }
    Preferences pr;
    pr.begin("link", false);
    pr.putInt("kind", k);
    pr.putInt("channel", ch);
    if (k != LINK_ESPNOW) {
        if (a2) { pr.putString("ssid", a2); pr.putString("pass", a3); }
        else { pr.remove("ssid"); pr.remove("pass"); }   /* "link ap": the default access point */
    }
    pr.end();
    if (k == LINK_ESPNOW && kind == LINK_ESPNOW) {
        if (ch != channel) { pending_channel = ch; pending_at_ms = millis(); }
        snprintf(out, n, "ok link espnow ch=%d (now)", ch);
    } else if (k == LINK_ESPNOW) {
        snprintf(out, n, "ok link espnow ch=%d saved, reboot to use it", ch);
    } else {
        snprintf(out, n, "ok link %s %s saved, reboot to use it", a1, a2 ? a2 : WIFI_AP_SSID);
    }
}
