/* SPDX-License-Identifier: AGPL-3.0-only */
/*
 * The sound of a paused game, included by pad.h: instead of silence, the game's last seconds
 * played backwards as a granular cloud. Long, soft grains of the game's sound, each played
 * backwards (a smooth window, a little apart in place, pitch and side), overlap a dozen at a time,
 * so they blend into one moving texture rather than being heard one by one. Their read head starts
 * at the moment the game paused and runs back in time, at the game's pace at first, slowing down
 * over FREEZE_REWIND_S to a crawl; it turns round at the ends of what was kept. The cloud goes
 * through a low-pass filter made like a synthesizer's ladder (four poles, no resonance)
 * whose cut closes quickly once the pause starts, as a hand turns the cutoff knob down, and sways
 * a little after; a high-pass at FREEZE_HP Hz only stops what is below hearing. Then through a
 * reverberation that grows as the filter's sweep goes on. The reverberation shimmers downwards: what rings in it is
 * fed back an octave lower, then two, and so on, so a low pad grows under the cloud.
 *
 * In and out are crossfades with the game's own sound (pad.h fades it): the cloud's loudness
 * comes in on an equal-power curve over FREEZE_IN_S, little longer than the game's fade, so the
 * sound does not drop at the pause; the filter sweeps over FREEZE_SWEEP_S; left alone, the cloud then
 * comes down to FREEZE_FLOOR of its loudness over FREEZE_FADE_S and stays there, for as long as
 * the pause lasts. Two slow oscillators, on periods that never line up and that drift a little,
 * keep it from repeating: one stretches the grains and the low-pass filter, the other spreads the
 * grains in pitch and side, sets the read head's pace and how much the reverberation shimmers.
 * Both come in with the filter's sweep, so the pause starts on the game's own sound. When the game resumes the cloud goes out over FREEZE_OUT_S and
 * the reverberation rings on under the game coming back.
 *
 * PALIMPSEST_PAUSE_SOUND: "freeze" (the default) or "silence" (the pause before this).
 * It is plain arithmetic on the samples, the same on every system; no allocation once started.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FREEZE_HISTORY_S 4.0    /* the game's sound kept, the grains' source */
#define FREEZE_IN_S 0.2         /* the cloud's loudness comes in ... */
#define FREEZE_SWEEP_S 2.5      /* ... its filter sweeps up ... */
#define FREEZE_FADE_S 30.0      /* ... it comes down if the pause lasts ... */
#define FREEZE_FLOOR 0.6f       /* ... to this of its loudness ... */
#define FREEZE_OUT_S 0.9        /* ... and it goes out when the game resumes */
#define FREEZE_REWIND_S 1.5     /* the read head's slowing down, from the game's pace ... */
#define FREEZE_CRAWL 0.12f      /* ... to this pace */
#define FREEZE_LEVEL 0.55f      /* its loudness once swept, against the game's ... */
#define FREEZE_LIFT 4.8f        /* ... times this as it comes in, near the game's own */
#define FREEZE_HP 30.0f         /* the high-pass filter's cut, Hz */
#define FREEZE_LP_FROM 9000.0f  /* the ladder filter's cut, Hz, as the pause starts ... */
#define FREEZE_LP_TO 650.0f     /* ... and once closed ... */
#define FREEZE_LP_CLOSE_S 0.3f  /* ... most of the way in about three times this */
#define FREEZE_LP_RES 0.0f      /* its resonance, 0..4 (4 sings on its own): none */
#define FREEZE_GRAIN_S 0.12f    /* a grain lasts this, up to twice it */
#define FREEZE_GAP_S 0.018f     /* between two grains' starts, up to 1.5 times it */
#define FREEZE_GRAINS 24
#define FREEZE_LFO_A_S 17.0f    /* the two slow oscillators' periods, seconds */
#define FREEZE_LFO_B_S 29.3f
#define FREEZE_COMBS 4
#define FREEZE_PASSES 2
#define FREEZE_SHIFT_S 0.1f     /* the octave-down shifter's window */
#define FREEZE_SHIMMER 0.45f    /* how much of the reverberation comes back an octave lower */

struct grain { float at, step, left, length, pan; };
struct comb { float *buf; int len, i; float store; };
struct pass { float *buf; int len, i; };
struct shift { float *buf; int len, i; float phase, hp_x, hp_y, lp, lp_out; };

static struct {
    int on;                     /* 1 unless PALIMPSEST_PAUSE_SOUND=silence */
    float rate;
    float *hist; int hist_len, hist_at, hist_filled;  /* stereo frames, mixed to mono for grains */
    int frozen;                 /* the game paused: the cloud comes in, else goes out */
    float level;                /* 0..1: the cloud's loudness, along its curve */
    float sweep;                /* 0..1: the filter's sweep */
    struct grain g[FREEZE_GRAINS];
    float next_grain;           /* samples until the next grain */
    float back, back_step;      /* the read head, seconds before the pause, and its way */
    float held;                 /* seconds since the pause */
    float drift, drift_to;      /* slow random walk: the filter's sway and the head's pace */
    float lfo[2];               /* the two slow oscillators' phases, 0..1 ... */
    float la, lb;               /* ... and their values, -1..1, scaled by the sweep */
    float hp_x[2], hp_y[2];     /* the high-pass filter, per channel */
    float lp[2][4];             /* the ladder filter, four poles, per channel */
    struct comb c[2][FREEZE_COMBS];
    struct pass a[2][FREEZE_PASSES];
    struct shift sh[2];         /* the reverberation an octave lower, fed back into it */
    float tail;                 /* the reverberation's level lately: mixing stops once it died */
    uint32_t seed;
} fz = { .on = 1 };

static float fz_random(void) {  /* 0..1 */
    fz.seed = fz.seed * 1664525u + 1013904223u;
    return (float)(fz.seed >> 8) / 16777216.0f;
}

/* Made for the game's sample rate (again when it changes). */
static void freeze_setup(double rate) {
    const char *s = getenv("PALIMPSEST_PAUSE_SOUND");
    fz.on = !(s && !strcmp(s, "silence"));
    if (!fz.on || (fz.hist && fz.rate == (float)rate)) return;
    fz.rate = (float)rate;
    fz.hist_len = (int)(rate * FREEZE_HISTORY_S);
    fz.hist = realloc(fz.hist, sizeof *fz.hist * (size_t)fz.hist_len);
    memset(fz.hist, 0, sizeof *fz.hist * (size_t)fz.hist_len);
    fz.hist_at = fz.hist_filled = 0;
    /* Freeverb's lengths, for 44.1 kHz, the right channel a little longer. */
    static const int COMB[FREEZE_COMBS] = {1116, 1277, 1422, 1557}, PASS[FREEZE_PASSES] = {556, 341};
    for (int ch = 0; ch < 2; ch++) {
        for (int k = 0; k < FREEZE_COMBS; k++) {
            struct comb *c = &fz.c[ch][k];
            c->len = (int)((COMB[k] + 23 * ch) * rate / 44100.0);
            c->buf = realloc(c->buf, sizeof *c->buf * (size_t)c->len);
            memset(c->buf, 0, sizeof *c->buf * (size_t)c->len);
            c->i = 0; c->store = 0;
        }
        for (int k = 0; k < FREEZE_PASSES; k++) {
            struct pass *a = &fz.a[ch][k];
            a->len = (int)((PASS[k] + 23 * ch) * rate / 44100.0);
            a->buf = realloc(a->buf, sizeof *a->buf * (size_t)a->len);
            memset(a->buf, 0, sizeof *a->buf * (size_t)a->len);
            a->i = 0;
        }
    }
    for (int ch = 0; ch < 2; ch++) {
        struct shift *h = &fz.sh[ch];
        h->len = (int)(FREEZE_SHIFT_S * rate);
        h->buf = realloc(h->buf, sizeof *h->buf * (size_t)h->len);
        memset(h->buf, 0, sizeof *h->buf * (size_t)h->len);
        h->i = 0; h->phase = ch * 0.25f; h->hp_x = h->hp_y = h->lp = h->lp_out = 0;
    }
    fz.seed = 0x5eed1234u;
    fz.drift = fz.drift_to = 0.5f;
}

/* The game's sound as it plays (before any fade), kept for the grains. */
static void freeze_feed(const int16_t *in, size_t frames) {
    if (!fz.on || !fz.hist) return;
    for (size_t i = 0; i < frames; i++) {
        fz.hist[fz.hist_at] = (in[2 * i] + in[2 * i + 1]) * (0.5f / 32768.0f);
        if (++fz.hist_at == fz.hist_len) fz.hist_at = 0;
    }
    fz.hist_filled = fz.hist_filled + (int)frames > fz.hist_len ? fz.hist_len : fz.hist_filled + (int)frames;
}

static void freeze_pause(int frozen) {
    if (frozen && !fz.frozen) { fz.back = 0; fz.back_step = 1; fz.held = 0; }
    fz.frozen = frozen;
}

/* Whether the cloud or its reverberation still sounds (above a 16-bit sample's step). */
static int freeze_sounding(void) { return fz.on && fz.hist && (fz.level > 1e-4f || fz.tail > 3e-5f); }

/* How far back the read head may go, seconds: what was kept, less room for a grain and for the
 * game's sound coming back over the oldest of it while the cloud goes out. */
static float fz_reach(void) {
    float r = (float)fz.hist_filled / fz.rate - 2 * FREEZE_GRAIN_S - 0.1f;
    float most = FREEZE_HISTORY_S - 2 * FREEZE_GRAIN_S - FREEZE_OUT_S - 0.1f;
    return r < most ? r : most;
}

static void fz_grain(struct grain *g) {
    g->length = fz.rate * FREEZE_GRAIN_S * (1 + fz_random()) * (1 + 0.4f * fz.la);
    if (fz_reach() < 0.1f) { g->left = 0; return; }
    /* At the read head, up to 60 ms further back; played backwards from there. */
    float place = (fz.back + 0.06f * fz_random()) * fz.rate;
    g->at = (float)fz.hist_at - 1 - place;
    float spread = 0.008f + 0.008f * (fz.lb > 0 ? fz.lb : 0);
    g->step = -(1.0f + spread * (fz_random() - 0.5f));  /* a shade off, for a chorus, never a jump */
    g->left = g->length;
    g->pan = 0.5f + (0.5f + 0.25f * fz.lb) * (fz_random() - 0.5f);
}

static float fz_reverb(int ch, float x) {
    float out = 0;
    for (int k = 0; k < FREEZE_COMBS; k++) {
        struct comb *c = &fz.c[ch][k];
        float y = c->buf[c->i];
        c->store = y * 0.4f + c->store * 0.6f;  /* damping: highs die sooner */
        c->buf[c->i] = x + c->store * 0.88f;
        if (++c->i == c->len) c->i = 0;
        out += y;
    }
    for (int k = 0; k < FREEZE_PASSES; k++) {
        struct pass *a = &fz.a[ch][k];
        float b = a->buf[a->i];
        a->buf[a->i] = out + b * 0.5f;
        if (++a->i == a->len) a->i = 0;
        out = b - out;
    }
    return out * 0.25f;
}

/* The reverberation's output an octave lower, for its input: two read heads go through a short
 * delay at half speed, each faded in and out on a sine so the pair stays level; a low-pass keeps
 * the octaves soft and a high-pass at 45 Hz stops them below hearing. */
static float fz_shift(int ch, float x) {
    struct shift *h = &fz.sh[ch];
    h->buf[h->i] = x;
    float out = 0;
    for (int k = 0; k < 2; k++) {
        float ph = h->phase + 0.5f * (float)k;
        ph -= floorf(ph);
        float d = ph * (float)(h->len - 2) + 1;   /* the delay grows: reading at half speed */
        float at = (float)h->i - d;
        if (at < 0) at += (float)h->len;
        int i0 = (int)at, i1 = i0 + 1 == h->len ? 0 : i0 + 1;
        float f = at - (float)i0, w = sinf(3.1415927f * ph);
        out += (h->buf[i0] * (1 - f) + h->buf[i1] * f) * w * w;
    }
    if (++h->i == h->len) h->i = 0;
    h->phase += 0.5f / (float)(h->len - 2);
    if (h->phase >= 1) h->phase -= 1;
    float b = 1.0f - expf(-6.2831853f * 1200.0f / fz.rate);
    h->lp += b * (out - h->lp);
    float a = 1.0f / (1.0f + 6.2831853f * 45.0f / fz.rate);
    float y = a * (h->hp_y + h->lp - h->hp_x);
    h->hp_x = h->lp; h->hp_y = y;
    return tanhf(y);   /* never runs away */
}

/* The cloud added into `out` (stereo, `frames` frames). */
static void freeze_mix(int16_t *out, size_t frames) {
    if (!freeze_sounding() && !(fz.on && fz.hist && fz.frozen)) return;
    float in_step = 1.0f / (FREEZE_IN_S * fz.rate), out_step = 1.0f / (FREEZE_OUT_S * fz.rate);
    float sweep_step = 1.0f / (FREEZE_SWEEP_S * fz.rate);
    float norm = 1.0f / sqrtf(FREEZE_GRAIN_S * 1.5f / (FREEZE_GAP_S * 1.25f));  /* grains overlapping */
    float tail = 0;
    for (size_t i = 0; i < frames; i++) {
        fz.level += fz.frozen ? in_step : -out_step;
        fz.level = fz.level < 0 ? 0 : fz.level > 1 ? 1 : fz.level;
        if (fz.frozen) fz.sweep = fz.sweep + sweep_step > 1 ? 1 : fz.sweep + sweep_step;
        else if (fz.level <= 0) fz.sweep = 0;
        /* Equal power: in on a sine's quarter, out on the same curve back. */
        float gain = sinf(1.5707963f * fz.level);
        float sweep = fz.sweep * fz.sweep * (3 - 2 * fz.sweep);
        float dry = 0, dryr = 0;
        if (fz.level > 0) {
            fz.drift += (fz.drift_to - fz.drift) * (0.8f / fz.rate);
            if (fz_random() < 0.5f / fz.rate) fz.drift_to = fz_random();  /* a new aim every 2 s or so */
            for (int k = 0; k < 2; k++) {
                fz.lfo[k] += (0.8f + 0.4f * fz.drift) / ((k ? FREEZE_LFO_B_S : FREEZE_LFO_A_S) * fz.rate);
                if (fz.lfo[k] >= 1) fz.lfo[k] -= 1;
            }
            fz.la = sweep * sinf(6.2831853f * fz.lfo[0]);
            fz.lb = sweep * sinf(6.2831853f * fz.lfo[1]);
            float pace = FREEZE_CRAWL * (0.6f + 0.8f * fz.drift) * (1 + 0.6f * fz.lb)
                + (1 - FREEZE_CRAWL) * expf(-fz.held / FREEZE_REWIND_S);
            fz.back += fz.back_step * pace / fz.rate;
            float reach = fz_reach();
            if (fz.back > reach) { fz.back = reach; fz.back_step = -1; }
            else if (fz.back < 0) { fz.back = 0; fz.back_step = 1; }
            if (fz.frozen) fz.held += 1.0f / fz.rate;
        }
        /* Left alone, the cloud comes down to its floor, quicker at first. */
        float u = fz.held / FREEZE_FADE_S, away = FREEZE_FLOOR + (1 - FREEZE_FLOOR) * (u >= 1 ? 0 : (1 - u) * (1 - u));
        gain *= away * (1 + (FREEZE_LIFT - 1) * (1 - sweep));
        if (fz.level > 0 && away > 0) {
            if ((fz.next_grain -= 1) <= 0) {
                for (int k = 0; k < FREEZE_GRAINS; k++)
                    if (fz.g[k].left <= 0) { fz_grain(&fz.g[k]); break; }
                fz.next_grain = fz.rate * FREEZE_GAP_S * (1 + 0.5f * fz_random())
                    * (1 + 0.4f * fz.la) * (1 - 0.25f * fz.lb);
            }
            for (int k = 0; k < FREEZE_GRAINS; k++) {
                struct grain *g = &fz.g[k];
                if (g->left <= 0) continue;
                float phase = 1 - g->left / g->length;
                float w = 0.5f - 0.5f * cosf(6.2831853f * phase);  /* Hann window */
                int at = (int)floorf(g->at);
                float f = g->at - (float)at;
                int i0 = ((at % fz.hist_len) + fz.hist_len) % fz.hist_len, i1 = i0 + 1 == fz.hist_len ? 0 : i0 + 1;
                float v = (fz.hist[i0] * (1 - f) + fz.hist[i1] * f) * w;
                dry += v * sqrtf(1 - g->pan);
                dryr += v * sqrtf(g->pan);
                g->at += g->step;
                g->left -= 1;
            }
        }
        float a = 1.0f / (1.0f + 6.2831853f * FREEZE_HP / fz.rate);
        /* The cut closes on a log scale, as a knob turns; then sways half an octave either way. */
        float open = expf(-fz.held / FREEZE_LP_CLOSE_S);
        float lc = FREEZE_LP_TO * powf(FREEZE_LP_FROM / FREEZE_LP_TO, open)
            * exp2f(0.5f * fz.la + 0.3f * (fz.drift - 0.5f) * sweep);
        lc = lc > 0.4f * fz.rate ? 0.4f * fz.rate : lc;
        float b = 1.0f - expf(-6.2831853f * lc / fz.rate);
        float in[2] = {dry, dryr};
        for (int ch = 0; ch < 2; ch++) {
            float x = in[ch] * norm * gain;
            float y = a * (fz.hp_y[ch] + x - fz.hp_x[ch]);
            fz.hp_x[ch] = x; fz.hp_y[ch] = y;
            /* The ladder: four poles, the last fed back (softly clipped) against the input; the
             * input lifted so the lows keep their level whatever the resonance. */
            float *l = fz.lp[ch];
            float u = y * (1 + FREEZE_LP_RES) - FREEZE_LP_RES * tanhf(l[3]);
            l[0] += b * (u - l[0]);
            l[1] += b * (l[0] - l[1]);
            l[2] += b * (l[1] - l[2]);
            l[3] += b * (l[2] - l[3]);
            for (int k = 0; k < 4; k++) if (fabsf(l[k]) < 1e-20f) l[k] = 0;  /* no denormals */
            y = l[3];
            float wet = fz_reverb(ch, y + FREEZE_SHIMMER * (sweep + 0.4f * fz.lb) * fz.level * fz.sh[ch].lp_out);
            fz.sh[ch].lp_out = fz_shift(ch, wet);
            float s = ((0.85f - 0.3f * sweep) * y + (0.5f + 0.3f * sweep) * wet) * FREEZE_LEVEL;
            tail = fmaxf(tail, fabsf(wet));
            float o = out[2 * i + ch] + s * 32767.0f;
            out[2 * i + ch] = (int16_t)(o > 32767.0f ? 32767.0f : o < -32768.0f ? -32768.0f : o);
        }
    }
    fz.tail = tail;
}
