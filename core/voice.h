/* SPDX-License-Identifier: AGPL-3.0-only */
/* The spoken translation, mixed into the game's own sound.
 *
 * The server writes a small file next to the overlay (PALIMPSEST_OVERLAY with "-voice" after it):
 *
 *     magic "PLMPVOX1", uint32 id, uint32 rate, uint32 frames, uint32 flags,
 *     float gain, float duck, uint32 reserved; then `frames` int16 mono samples at `rate`
 *
 * A new id starts that voice from its first sample and cuts the one playing; frames 0 is a cut
 * alone. The same id with more frames is the same voice streamed on: the server appends samples,
 * then raises `frames` in the header, and the core reads the new ones (playback starts with the
 * first chunk the TTS service sends, not after the whole line). Flag 2 says more is coming: a
 * voice that runs out of samples waits for them instead of ending. With flag 1 (tied) the voice stops
 * when the overlay it was spoken for leaves the screen: the core takes the overlay down itself
 * when the game moves on (the guard), and the voice goes with it. While a voice plays, the game's
 * sound is lowered to `duck` (0..1), in and out over 80 ms.
 *
 * It goes through the game's audio callbacks, so RetroArch's volume, mute and audio driver apply
 * to it as to the game, and the core's pause (pad.h) pauses it: a frozen frame sends silence and
 * the voice does not move on. The file is looked at every VOICE_POLL frames (about 100 ms), only
 * its header unless its id changed. Resampled to the game's rate linearly (speech, 16-48 kHz). */

#define VOICE_POLL 6
#define VOICE_RAMP 0.08f  /* seconds: the duck fades in and out */

struct voice_header { char magic[8]; uint32_t id, rate, frames, flags; float gain, duck; uint32_t reserved; };

static int16_t *voice_pcm;      /* the voice playing, mono */
static uint32_t voice_n, voice_id, voice_rate, voice_flags;
static float voice_gain = 1.0f, voice_duck = 1.0f, voice_level = 1.0f;  /* level: the game's, ducked */
static double voice_pos;        /* in the voice's samples */
static unsigned voice_tick;
static int16_t *voice_buf;
static size_t voice_cap;

static const char *voice_path(void) {
    static char buf[1040];
    if (!*buf) snprintf(buf, sizeof buf, "%s-voice", overlay_path());
    return buf;
}

static void voice_stop(void) { free(voice_pcm); voice_pcm = NULL; voice_n = 0; voice_pos = 0; }

/* Every VOICE_POLL frames: a new id in the file starts its voice (or cuts, with no samples). */
static void voice_refresh(void) {
    if (voice_tick++ % VOICE_POLL) return;
    FILE *f = fopen(voice_path(), "rb");
    if (!f) return;
    struct voice_header h;
    bool ok = fread(&h, sizeof h, 1, f) == 1 && !memcmp(h.magic, "PLMPVOX1", 8) && h.frames < 60u * 48000u;
    if (ok && h.id == voice_id && voice_pcm) voice_flags = h.flags;  /* flag 2 dropped: the stream ended */
    if (ok && h.id == voice_id && voice_pcm && h.frames > voice_n) {  /* streamed on */
        int16_t *pcm = realloc(voice_pcm, (size_t)h.frames * sizeof *pcm);
        if (pcm) {
            voice_pcm = pcm;
            fseek(f, (long)(sizeof h + (size_t)voice_n * sizeof *pcm), SEEK_SET);
            voice_n += (uint32_t)fread(pcm + voice_n, sizeof *pcm, h.frames - voice_n, f);
        }
    } else if (ok && h.id != voice_id) {
        voice_id = h.id;
        voice_stop();
        if (h.frames && h.rate >= 8000) {
            int16_t *pcm = malloc((size_t)h.frames * sizeof *pcm);
            size_t got = pcm ? fread(pcm, sizeof *pcm, h.frames, f) : 0;
            if (got) {
                voice_pcm = pcm; voice_n = (uint32_t)got; voice_rate = h.rate; voice_flags = h.flags;
                voice_gain = h.gain > 0 && h.gain <= 4 ? h.gain : 1.0f;
                voice_duck = h.duck >= 0 && h.duck <= 1 ? h.duck : 1.0f;
            } else free(pcm);
        }
    }
    fclose(f);
}

/* After a frame: a tied voice whose overlay has left the screen stops. */
static void voice_frame(bool overlay_shown) {
    if (voice_pcm && (voice_flags & 1) && !overlay_shown) voice_stop();
}

static int16_t clip16(float v) { return (int16_t)(v > 32767.0f ? 32767.0f : v < -32768.0f ? -32768.0f : v); }

/* The game's stereo frames with the voice mixed in (the game lowered under it). */
static const int16_t *voice_mix(const int16_t *data, size_t frames) {
    if (!voice_pcm && voice_level >= 1.0f) return data;
    if (frames * 2 > voice_cap) { voice_cap = frames * 2; voice_buf = realloc(voice_buf, voice_cap * sizeof *voice_buf); }
    if (!voice_buf) return data;
    double rate = pad_rate > 1 ? pad_rate : 44100.0, step = voice_pcm ? voice_rate / rate : 0;
    float ramp = (float)(1.0 / (VOICE_RAMP * rate));
    for (size_t i = 0; i < frames; i++) {
        float v = 0.0f;
        if (voice_pcm) {
            size_t k = (size_t)voice_pos;
            if (k + 1 >= voice_n) { if (!(voice_flags & 2)) voice_stop(); }  /* streaming: wait for more */
            else {
                float t = (float)(voice_pos - (double)k);
                v = (voice_pcm[k] * (1.0f - t) + voice_pcm[k + 1] * t) * voice_gain;
                voice_pos += step;
            }
        }
        float want = voice_pcm ? voice_duck : 1.0f;
        if (voice_level > want) voice_level = voice_level - ramp < want ? want : voice_level - ramp;
        else if (voice_level < want) voice_level = voice_level + ramp > want ? want : voice_level + ramp;
        voice_buf[2 * i] = clip16(data[2 * i] * voice_level + v);
        voice_buf[2 * i + 1] = clip16(data[2 * i + 1] * voice_level + v);
    }
    return voice_buf;
}
