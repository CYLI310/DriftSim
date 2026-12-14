/* The car's radio link to the host. Frames (protocol.h) travel either
 *
 *   ESP-NOW (default): to a bridge ESP32 on the laptop's USB (firmware/bridge), no router, no access
 *                      point: about 1 ms over the air, no Wi-Fi power-save stalls on the laptop
 *   Wi-Fi UDP:         the car's access point "driftcar" (ap) or your network (sta), port DC_PORT
 *
 * Either way the host is whoever last sent a valid frame (an ESP-NOW host can be pinned: "pair <mac>"),
 * and the car only sends to a host it heard from in the last 2 s. Settings are saved in flash.
 */
#pragma once
#include <Arduino.h>

enum { LINK_ESPNOW = 0, LINK_WIFI_AP = 1, LINK_WIFI_STA = 2 };

typedef void (*link_frame_fn)(const uint8_t *frame, size_t len);

void link_begin();                                   /* from the saved settings */
void link_poll(link_frame_fn on_frame);              /* hands over every valid frame from the host */
bool link_send(const uint8_t *frame, size_t len);    /* to the host (false: none, or the radio refused) */
bool link_host_alive(uint32_t within_ms);
void link_service();                                 /* LED, deferred channel change: call every loop */
int link_kind();
const char *link_name();
int link_channel();                                  /* ESP-NOW / Wi-Fi channel */

/* console: "link", "link espnow [ch]", "link ap [ssid pass]", "link sta <ssid> <pass>", "pair <mac>|any".
 * Writes the one-line reply ("ok ..." / "err ...") into out. */
void link_command(const char *cmd, const char *a1, const char *a2, const char *a3, char *out, size_t n);
