/* SPDX-License-Identifier: AGPL-3.0-only */
/* Tests of voice.h, the spoken translation mixed into the game's sound, with no RetroArch:
 *     cc -O1 -Wall -Wextra -o /tmp/test_voice test_voice.c && /tmp/test_voice */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static double pad_rate = 32000.0;
static char path[512];
static const char *overlay_path(void) { return path; }
#include "voice.h"

static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

static void put(uint32_t id, uint32_t rate, uint32_t frames, uint32_t flags, const int16_t *pcm, uint32_t n) {
    char p[600];
    snprintf(p, sizeof p, "%s-voice", path);
    FILE *f = fopen(p, "wb");
    struct voice_header h = {{'P', 'L', 'M', 'P', 'V', 'O', 'X', '1'}, id, rate, frames, flags, 1.0f, 0.5f, 0};
    fwrite(&h, sizeof h, 1, f);
    if (n) fwrite(pcm, sizeof *pcm, n, f);
    fclose(f);
}

static void poll(void) { for (int i = 0; i < VOICE_POLL; i++) voice_refresh(); }

int main(void) {
    snprintf(path, sizeof path, "%s/palimpsest-test-%d", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (int)getpid());
    int16_t game[2 * 4000], voice[1000];
    for (int i = 0; i < 2 * 4000; i++) game[i] = 1000;
    for (int i = 0; i < 1000; i++) voice[i] = 2000;

    /* Nothing to say: the game's sound untouched, the same buffer. */
    CHECK(voice_mix(game, 4000) == game);

    /* 1000 samples at 16 kHz into 32 kHz: about 2000 frames of voice, the game ducked under it. */
    put(7, 16000, 1000, 1, voice, 1000);
    poll();
    CHECK(voice_pcm && voice_n == 1000);
    const int16_t *out = voice_mix(game, 4000);
    CHECK(out[2 * 1500] > 2000 && out[2 * 1500] < 3000);  /* 2000 + 1000 * 0.5 */
    CHECK(!voice_pcm);                                     /* ended within the 4000 frames */
    out = voice_mix(game, 4000);
    CHECK(out[2 * 3999] == 1000);                          /* the duck ramped back out */

    /* Tied: the overlay leaving the screen stops it. */
    put(8, 16000, 1000, 1, voice, 1000);
    poll();
    CHECK(voice_pcm);
    voice_frame(true);
    CHECK(voice_pcm);
    voice_frame(false);
    CHECK(!voice_pcm);

    /* Streamed: 100 samples, more coming (flag 2): it waits for them rather than ending. */
    put(9, 16000, 100, 3, voice, 100);
    poll();
    voice_mix(game, 1000);
    CHECK(voice_pcm && voice_n == 100);
    put(9, 16000, 600, 3, voice, 600);  /* the same id, more frames */
    poll();
    CHECK(voice_n == 600);
    put(9, 16000, 600, 1, voice, 600);  /* the stream ended */
    poll();
    CHECK(voice_flags == 1);
    voice_mix(game, 4000);
    CHECK(!voice_pcm);

    /* A cut: a new id with no samples. */
    put(10, 16000, 1000, 1, voice, 1000);
    poll();
    put(11, 16000, 0, 0, NULL, 0);
    poll();
    CHECK(!voice_pcm);

    char p[600];
    snprintf(p, sizeof p, "%s-voice", path);
    remove(p);
    printf(fails ? "%d failed\n" : "ok\n", fails);
    return fails != 0;
}
