/* SPDX-License-Identifier: AGPL-3.0-only */
/*
 * The paused game's sound (freeze.h), heard without a game: a made-up chiptune tune plays,
 * the game pauses (its sound faded out as pad.h does, the cloud coming in), stays paused, then
 * resumes. Writes a WAV to listen to, and fails on a sample out of range or a cloud that never
 * dies once the game runs again.
 *
 *     cc -O2 -o test_freeze test_freeze.c -lm && ./test_freeze out.wav [in.wav [pause_s]]
 *
 * in.wav: 16-bit stereo PCM to play instead of the tune (a recording of a game's sound), "-" for
 * the tune; pause_s: how long the game stays paused, 5 s by default.
 */

#include <stdio.h>
#include "freeze.h"

#define RATE 48000
#define RUN_S 3.0
#define AFTER_S 4.0
#define FADE_MS 80.0     /* as pad.h: the game's sound out ... */
#define RESUME_MS 400.0  /* ... and back in */

static int16_t *source; static size_t source_n;

static void tune(size_t frames) {
    static const float NOTES[] = {261.6f, 329.6f, 392.0f, 523.3f, 392.0f, 329.6f, 293.7f, 349.2f};
    source = malloc(sizeof *source * 2 * frames); source_n = frames;
    uint32_t r = 1;
    for (size_t i = 0; i < frames; i++) {
        double t = (double)i / RATE;
        int step = (int)(t * 8);
        float f = NOTES[step % 8], bass = NOTES[(step / 8) % 8] / 4;
        float lead = fmodf((float)(t * f), 1.0f) < 0.5f ? 0.18f : -0.18f;   /* a square */
        float low = (fmodf((float)(t * bass), 1.0f) * 2 - 1) * 0.2f;        /* a saw */
        r = r * 1664525u + 1013904223u;
        float hat = fmodf((float)t * 4, 1.0f) < 0.03f ? ((float)(r >> 8) / 8388608.0f - 1) * 0.15f : 0;
        float env = 1 - fmodf((float)t * 8, 1.0f) * 0.6f;
        source[2 * i] = (int16_t)((lead * env + low + hat) * 32767);
        source[2 * i + 1] = (int16_t)((lead * env * 0.8f + low + hat) * 32767);
    }
}

static int load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    uint8_t h[44];
    if (fread(h, 1, 44, f) != 44) { fclose(f); return 0; }
    fseek(f, 0, SEEK_END); long n = (ftell(f) - 44) / 4; fseek(f, 44, SEEK_SET);
    source = malloc(sizeof *source * 2 * (size_t)n);
    source_n = fread(source, 4, (size_t)n, f);
    fclose(f);
    return source_n > 0;
}

static void put32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_freeze out.wav [in.wav [pause_s]]\n"); return 2; }
    double PAUSE_S = argc > 3 ? atof(argv[3]) : 5.0;
    size_t total = (size_t)((RUN_S + PAUSE_S + AFTER_S) * RATE), at = 0;
    if (argc > 2 && strcmp(argv[2], "-") ? !load(argv[2]) : (tune(total), 0)) { fprintf(stderr, "cannot read %s\n", argv[2]); return 2; }
    int16_t *out = calloc(total * 2, sizeof *out);
    freeze_setup(RATE);
    size_t chunk = RATE / 60, fade = (size_t)(FADE_MS * RATE / 1000);
    size_t pause_at = (size_t)(RUN_S * RATE), resume_at = (size_t)((RUN_S + PAUSE_S) * RATE);
    float g = 1;
    for (size_t i = 0; i < total; i += chunk) {
        size_t n = i + chunk > total ? total - i : chunk;
        if (i >= pause_at && i < resume_at) freeze_pause(1); else freeze_pause(0);
        int16_t *o = out + 2 * i;
        int running = i < pause_at + fade || i >= resume_at;  /* the game runs a fade's worth more */
        if (running) {
            const int16_t *in = source + 2 * (at % source_n);
            if ((at % source_n) + n > source_n) n = source_n - at % source_n;
            freeze_feed(in, n);
            for (size_t k = 0; k < n; k++) {
                int up = i + k < pause_at || i + k >= resume_at;
                g += up ? 1.0f / (float)(RESUME_MS * RATE / 1000) : -1.0f / (float)fade;
                g = g < 0 ? 0 : g > 1 ? 1 : g;
                float e = g * g * (3 - 2 * g);
                o[2 * k] = (int16_t)(in[2 * k] * e); o[2 * k + 1] = (int16_t)(in[2 * k + 1] * e);
            }
            at += n;
        }
        freeze_mix(o, n);
        if (n < chunk && i + n < total) i -= chunk - n;  /* a source wrapping round: the rest next turn */
    }
    int16_t most = 0;
    for (size_t i = 0; i < total * 2; i++) most = abs(out[i]) > most ? (int16_t)abs(out[i]) : most;
    FILE *f = fopen(argv[1], "wb");
    if (!f) return 2;
    fwrite("RIFF", 1, 4, f); put32(f, 36 + (uint32_t)total * 4); fwrite("WAVEfmt ", 1, 8, f);
    put32(f, 16); put32(f, 1 | 2 << 16); put32(f, RATE); put32(f, RATE * 4); put32(f, 4 | 16 << 16);
    fwrite("data", 1, 4, f); put32(f, (uint32_t)total * 4); fwrite(out, 4, total, f);
    fclose(f);
    printf("peak %d of 32767, cloud still sounding at the end: %s\n", most, freeze_sounding() ? "yes" : "no");
    return freeze_sounding() ? 1 : 0;
}
