/* DriftCar bridge: a second ESP32 (a XIAO ESP32-S3, nothing wired to it) on the laptop's USB that carries
 * the car's frames over ESP-NOW, because a laptop's Wi-Fi card can neither send nor receive ESP-NOW.
 *
 *   laptop (driftsim-car / -drive / -live --link espnow) <-- USB serial --> bridge <-- ESP-NOW --> the car
 *
 * It forwards frames both ways at once and looks inside them only to check them (magic + CRC,
 * protocol.h, an identical copy of the car's): only valid DriftCar frames reach the laptop, and the car's
 * MAC is learned from its first valid frame (or pinned: "peer <mac>"). Until it knows a car - or when the
 * car it knew has been silent for 2 s - it broadcasts, and the car answers whoever reached it.
 *
 * USB serial packets: COBS-encoded (cobs.h), each ended by a 0 byte; the first byte is the kind:
 *   1 TX      laptop -> bridge  a frame for the car
 *   2 RX      bridge -> laptop  rssi (int8, dBm; 0 = unknown) + a frame from the car
 *   3 CTRL    both ways         a bridge console command and its one-line reply ("ok ..." / "err ..."):
 *                               info, stats, reset, channel <1-13>, peer <mac>|any, rssi on|off, ping, reboot
 *   4 STATUS  bridge -> laptop  twice a second: "car=<mac>|none ch=<n> rx=<n> tx=<n> ack_fail=<n> ..."
 * The LED is on while frames from the car arrive and blinks while there are none.
 *
 * Build: pio run -d firmware -e bridge -t upload, or the Arduino IDE (open this folder's bridge.ino,
 * board "XIAO_ESP32S3", USB CDC On Boot enabled). Channel, pinned car and RSSI setting live in flash.
 */
/* Everything is in bridge_main.cpp (an .ino would get Arduino's automatic prototypes, which ignore
 * the #if around the core 2.x / 3.x ESP-NOW callbacks). */
