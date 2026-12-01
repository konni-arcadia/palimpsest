/* SPDX-License-Identifier: AGPL-3.0-only */
/*
 * The in-game indicator's states drawn by its own code (indicator.h), for the player's cheat
 * sheet: export_icons.py compiles this file, runs it and turns its output into
 * palimpsest/indicator.json, so the page shows the icons the core draws, never a copy by hand.
 *
 * Each state is drawn frame after frame on a black 128 by 32 screen (XRGB8888), the icon at its
 * usual corner (top right). Output, to stdout: per state, a line "<id> <frames>\n", then each
 * frame's pixels, 128 * 32 * 3 bytes of RGB; a pixel the indicator left alone is 1, 2, 3.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "frost.h"

#define MAX_BOXES 32
static int pixel_format = FROST_XRGB8888;
static struct { uint32_t visible, boxes; } ov;  /* no translation shown: the top right corner */
static uint32_t box[MAX_BOXES][4];
/* The gamepad's names as pad.h has them; no button chosen, so no button's name is drawn. */
enum { PAD_B, PAD_Y, PAD_SELECT, PAD_START, PAD_UP, PAD_DOWN, PAD_LEFT, PAD_RIGHT, PAD_A, PAD_X, PAD_L, PAD_R,
       PAD_L2, PAD_R2, PAD_L3, PAD_R3 };
#define BIT(id) (1u << (id))
static uint32_t pad_button;
static unsigned pad_shown_age = ~0u;

#include "indicator.h"

#define W 128
#define H 32
static uint32_t screen[W * H];

static void reset(void) {
    memset(&ind, 0, sizeof ind);
    ind.toggle_age = 1000; ind.event_age = 1000; ind.voice_age = 1000;
    ind.auto_known = ind.seq_known = ind.beat_known = true;
}

static void state(const char *id, unsigned frames) {
    printf("%s %u\n", id, frames);
    for (unsigned f = 0; f < frames; f++) {
        for (size_t i = 0; i < W * H; i++) screen[i] = 0x010203;
        indicator_draw((uint8_t *)screen, W, H, W * 4);
        for (size_t i = 0; i < W * H; i++) {
            uint8_t rgb[3] = {(uint8_t)(screen[i] >> 16), (uint8_t)(screen[i] >> 8), (uint8_t)screen[i]};
            fwrite(rgb, 1, 3, stdout);
        }
    }
}

/* An event, for as long as it plays (the frame after, the scroll is back as it was). */
static void event(const char *id, unsigned e, unsigned frames) {
    reset();
    ind.auto_on = true;
    ind.event = e; ind.event_age = 0;
    state(id, frames - 1);
}

int main(void) {
    (void)indicator_read;  /* the core reads the server's word; here the states are set directly */
    reset(); ind.auto_on = true; ind.toggle_age = 0; state("auto_on", 15);
    reset(); ind.auto_on = false; ind.toggle_age = 0; state("auto_off", 19);
    reset(); ind.auto_on = true; state("auto", 1);
    reset(); ind.auto_on = true; ind.watch = true; state("watch", 60);
    reset(); ind.auto_on = true; ind.busy = true; state("writing", 63);
    reset(); ind.auto_on = true; ind.busy = true; ind.flight = 1; state("flight_1", 63);
    reset(); ind.auto_on = true; ind.busy = true; ind.flight = 3; state("flight_3", 63);
    reset(); ind.auto_on = true; ind.busy = true; ind.flight = 10; state("flight_10", 63);
    event("seal_memory", IND_SEAL_MEMORY, IND_SEAL);
    event("seal_local", IND_SEAL_LOCAL, IND_SEAL);
    event("seal_api", IND_SEAL_API, IND_SEAL);
    event("seal_offline", IND_SEAL_OFFLINE, IND_SEAL);
    event("nothing", IND_NOTHING, 44);
    event("warn_wait", IND_WARN_WAIT, IND_SEAL);
    event("warn_budget", IND_WARN_BUDGET, IND_SEAL);
    event("err_key", IND_ERR_KEY, 20);
    event("err_net", IND_ERR_NET, 20);
    event("err_slow", IND_ERR_SLOW, 20);
    event("err_busy", IND_ERR_BUSY, 20);
    event("err_fail", IND_ERR_FAIL, 20);
    event("err_voice", IND_ERR_VOICE, 20);
    event("retranslate", IND_RETRANSLATE, 20);
    event("bad", IND_BAD, 32);
    reset(); ind.auto_on = true; ind.paused = true; state("paused", 1);
    reset(); ind.beat_moved = true; ind.beat_still = IND_LOST; state("gone", 1);
    reset(); ind.voice = true; ind.voice_age = 0; state("voice_on", 9);
    reset(); ind.voice = true; state("voice", 1);
    reset(); ind.auto_on = true; ind.voice = true; state("voice_auto", 1);
    reset(); ind.voice = false; ind.voice_age = 0; state("voice_off", 1);
    return 0;
}
