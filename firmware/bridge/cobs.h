/* COBS (consistent overhead byte stuffing): the bridge's USB serial packets contain no 0 byte, so a 0
 * ends each packet and a lost byte only costs the packet it was in. Portable C, header only: the bridge
 * firmware includes it and the host tests compile it against rc_drift_sim/deploy/rc_link.py's codec. */
#ifndef DRIFTCAR_COBS_H
#define DRIFTCAR_COBS_H

#include <stddef.h>
#include <stdint.h>

/* the longest encoding of n bytes */
#define COBS_MAX(n) ((n) + (n) / 254 + 1)

/* Encode n bytes into out (room for COBS_MAX(n)); returns the encoded length (no 0 terminator added). */
static inline size_t cobs_encode(const uint8_t *in, size_t n, uint8_t *out) {
    size_t w = 1, code_at = 0;
    uint8_t code = 1;
    for (size_t i = 0; i < n; i++) {
        if (in[i] != 0) {
            out[w++] = in[i];
            code++;
        }
        if (in[i] == 0 || code == 0xFF) {
            out[code_at] = code;
            code = 1;
            code_at = w;
            if (in[i] == 0 || i + 1 < n) w++;
        }
    }
    out[code_at] = code;
    return w;
}

/* Decode n bytes (without the 0 terminator) into out (room for cap); returns the decoded length, or -1
 * for a malformed packet. */
static inline int cobs_decode(const uint8_t *in, size_t n, uint8_t *out, size_t cap) {
    size_t r = 0, w = 0;
    while (r < n) {
        uint8_t code = in[r++];
        if (code == 0 || r + code - 1 > n) return -1;
        for (uint8_t k = 1; k < code; k++) {
            if (w >= cap || in[r] == 0) return -1;     /* a 0 inside a packet: never sent, so corrupt */
            out[w++] = in[r++];
        }
        if (code != 0xFF && r < n) {
            if (w >= cap) return -1;
            out[w++] = 0;
        }
    }
    return (int)w;
}

#endif
