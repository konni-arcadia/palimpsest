/* SPDX-License-Identifier: AGPL-3.0-only */
/*
 * The gamepad and the pause, included by palimpsest_core.c.
 *
 * One button drives Palimpsest, one the game does not use: R3 by default, else L3, R2 or L2,
 * else Select+R3 held together (`PALIMPSEST_PAD_BUTTON` forces one: "r3", "l3", "r2", "l2", "l1",
 * "r1", "select+r3" or "none"). The game's own buttons are read from the input descriptors the
 * wrapped core gives RetroArch (RETRO_ENVIRONMENT_SET_INPUT_DESCRIPTORS); a core that declares all
 * sixteen RetroPad buttons describes its pad, not the game (mednafen_psx declares a DualShock's
 * stick clicks for every PlayStation game), so the clicks L3 and R3 count as free there. Ours is
 * added to the descriptors,
 * named "Palimpsest", so RetroArch's controls menu shows it. Home/Guide is never used: it is
 * RetroArch's menu, and not a RetroPad button anyway. The button never reaches the game; nor does
 * any button pressed while it is held, until that button is released (the chords below); a
 * button already held when ours went down (walking right) goes on reaching it.
 *
 * Gestures on the button (and on the keyboard's gesture key, F12 by default,
 * `PALIMPSEST_KEY_GESTURE`):
 * - tap (released within PAD_HOLD_MS): translate now; if a translation is shown, hide it. The
 *   hide shows at once (the core stops drawing it); both are sent to the server once no second
 *   press came within PAD_DOUBLE_MS;
 * - hold: the original is shown while the button is held (the translation is not drawn);
 * - double tap: automatic mode on or off;
 * - hold plus another button (a chord): Up or X, translate again, differently; Down or B, mark the
 *   translation shown bad; L or R, pause or resume the game; Select, the cheat sheet (sheet.h),
 *   its next page, closed after the last (a tap closes it too); Left, Right, Y and A are counted for
 *   later actions. D-pad and face buttons mean the same, so either thumb can press them whichever
 *   stick clicks.
 * Each is counted in the key file (keys_header.more), which the server reads.
 *
 * The pause is ours, not RetroArch's (RetroArch's stops this core too, and with it the drawing):
 * the wrapped core's retro_run is not called, the last frame is shown again with the overlay drawn
 * on it, and the audio is silent. The frozen frame still goes into the ring, frame after frame, so
 * the server goes on working on a still screen (automatic mode, the indicator). The sound fades out over PALIMPSEST_PAUSE_FADE_MS (the game runs
 * those few frames more) and back in over PALIMPSEST_RESUME_FADE_MS when the game resumes; meanwhile the last moment of its sound
 * is held as a cloud (freeze.h), or silence, as RetroArch's option or the server's setting says. What pauses it: the chord (in every
 * mode), and the server through a small control file next to the overlay (the overlay's path
 * with "-control"), in the mode chosen on its settings page: when new dialogue appears, until
 * the translation has been read (a tap resumes at once), or while a translation is being made
 * (here the core pauses at once on a tap that translates, and the server says when it is done).
 * A pause the server asked for lasts PALIMPSEST_PAUSE_MAX_S at most, should the server stop. Any
 * game button pressed anew ends the chord's pause, the reading pause and the cheat sheet (pad_wake).
 */

enum { PAD_B, PAD_Y, PAD_SELECT, PAD_START, PAD_UP, PAD_DOWN, PAD_LEFT, PAD_RIGHT, PAD_A, PAD_X, PAD_L, PAD_R,
       PAD_L2, PAD_R2, PAD_L3, PAD_R3, PAD_IDS };
#define RETRO_DEVICE_JOYPAD 1
#define RETRO_DEVICE_ID_JOYPAD_MASK 256
#define RETRO_ENVIRONMENT_SET_INPUT_DESCRIPTORS 11
#define RETRO_ENVIRONMENT_SET_SYSTEM_AV_INFO 32
#define RETRO_ENVIRONMENT_GET_INPUT_BITMASKS (51 | 0x10000)
#define BIT(id) (1u << (id))

struct retro_input_descriptor { unsigned port, device, index, id; const char *description; };
static struct key parse_key(const char *s, const char *fallback);  /* palimpsest_core.c */

/* What the server reads in the key file's `more` counts, after the content's path. */
enum { MORE_TAP, MORE_HIDE, MORE_RETRANSLATE, MORE_BAD, MORE_PAUSE, MORE_RESUME, MORE_LEFT, MORE_RIGHT, MORES = 8 };

/* What the server writes in the control file. */
struct control {
    char magic[8];       /* "PLMPCTL1" */
    uint32_t mode;       /* CONTROL_* : how the server pauses the game */
    uint32_t pause_id;   /* bumped at each pause the server asks for */
    uint32_t pause;      /* 1: the game is paused (pause_id), 0: it runs */
    uint32_t taps_done;  /* the last tap (its MORE_TAP count) whose translation is over */
    uint32_t silent;     /* 1: a paused game is silent, 0: its sound is held as a cloud (freeze.h) */
    uint32_t spare;
};
enum { CONTROL_OFF, CONTROL_MANUAL, CONTROL_TEXT, CONTROL_WAIT };

#define PAD_HOLD_MS 300.0     /* pressed longer: a hold (the original shown), not a tap */
#define PAD_DOUBLE_MS 200.0   /* a second press this soon after a tap's release: a double tap */
#define TAP_HIDE_MS 1500.0    /* a tap's hide holds this long at most for the server's to come */
#define CHORD_FLASH 30        /* frames the chord's mark shows */

typedef int16_t (*input_state_t)(unsigned, unsigned, unsigned, unsigned);
typedef void (*input_poll_t)(void);
static input_state_t fe_input_state;
static input_poll_t fe_input_poll;
static bool pad_masks;         /* RetroArch answers RETRO_DEVICE_ID_JOYPAD_MASK */
static uint32_t pad_used;      /* the game's buttons on port 0, from its descriptors */
static bool pad_described;     /* it gave descriptors */
static uint32_t pad_button;    /* our button's bits: one, or Select and R3 */
static bool pad_chosen;
static unsigned pad_shown_age = ~0u;  /* frames since the button was chosen: the indicator names it a while */
static uint32_t pad_now, pad_last;  /* buttons down at the last read, and at the frame before */
static uint32_t pad_kept;      /* buttons that were down when ours went down: they reach the game */
static uint32_t pad_woke;      /* a game's button that ended a pause: hidden from the game until released */
static uint32_t pad_wake_last; /* the buttons down at the read before, for pad_wake */
static uint32_t pad_chord;     /* buttons pressed while ours was held, hidden until released */
static bool pad_polled;        /* read this frame (the wrapped core polled) */
static bool kb_down;           /* the keyboard's gesture key */
static struct key gesture_key;
static double pad_hold_ms = PAD_HOLD_MS, pad_double_ms = PAD_DOUBLE_MS;

enum { G_IDLE, G_DOWN, G_WAIT, G_SECOND, G_CHORDED };
static int g_state;
static double g_press, g_release;
static bool tap_hide;          /* a tap hid the translation: not drawn until the server's hide comes */
static double tap_hide_at;
static uint32_t tap_hide_version;
static unsigned chord_flash, chord_colour;

static struct control *control_map;
enum { P_RUN, P_FADE, P_FROZEN };
static int p_state;
static unsigned p_fade_left;
static double p_fade_ms = 80.0;
static double p_resume_ms = 400.0;  /* the game's sound back in, under the cloud going out */
static bool p_manual;          /* paused by the chord */
static int sheet_page;         /* the cheat sheet's page shown (sheet.h), 0 when closed; the game waits */
static uint32_t p_resumed_id;  /* the server's pause the player resumed with a tap */
static uint32_t p_seen_id;
static bool p_asked;           /* the server's pause holds (not resumed by a tap) */
static double p_since;         /* when the server's pause began */
static uint32_t p_wait_tap;    /* hide-the-wait: the tap whose translation we wait for, or 0 */
static double p_wait_since;
static double p_max_s = 30.0;
static double pad_fps = 60.0, pad_rate = 48000.0;
static float fade_g = 1.0f, fade_step;
static int16_t audio_last[2];
static int16_t *audio_buf;
static size_t audio_cap;
static FILE *pad_log;
static uint32_t pad_logged_version = (uint32_t)-1;
static double pad_us, pad_us_most;
static uint64_t pad_frames;

static void pad_note(const char *what, long a) {
    if (pad_log) fprintf(pad_log, "%.6f %s %ld\n", now(), what, a);
}

static void count_more(int which) {
    if (keys_map) {
        uint32_t n = __atomic_add_fetch(&keys_map->more[which], 1, __ATOMIC_RELEASE);
        if (which == MORE_TAP && control_map && control_map->mode == CONTROL_WAIT) { p_wait_tap = n; p_wait_since = now(); }
    }
    static const char *const NAME[MORES] = {"tap", "hide", "retranslate", "bad", "pause", "resume", "left", "right"};
    pad_note(NAME[which], keys_map ? (long)keys_map->more[which] : -1);
}

static void count_auto(void) {
    if (keys_map) __atomic_add_fetch(&keys_map->presses[KEY_AUTO], 1, __ATOMIC_RELEASE);
    pad_note("double", keys_map ? (long)keys_map->presses[KEY_AUTO] : -1);
}

/* The button as PALIMPSEST_PAD_BUTTON names it, 0 for "none", or ~0u for "auto". */
static uint32_t named_button(const char *s) {
    static const struct { const char *name; uint32_t bits; } NAMES[] = {
        {"r3", BIT(PAD_R3)}, {"l3", BIT(PAD_L3)}, {"r2", BIT(PAD_R2)}, {"l2", BIT(PAD_L2)}, {"r1", BIT(PAD_R)},
        {"l1", BIT(PAD_L)}, {"select+r3", BIT(PAD_SELECT) | BIT(PAD_R3)}, {"none", 0}};
    if (!s || !*s || !strcasecmp(s, "auto")) return ~0u;
    for (size_t i = 0; i < sizeof NAMES / sizeof *NAMES; i++)
        if (!strcasecmp(s, NAMES[i].name)) return NAMES[i].bits;
    return ~0u;
}

/* Our button: the one set, else the first the game does not use. */
static void pad_choose(void) {
    uint32_t b = named_button(getenv("PALIMPSEST_PAD_BUTTON"));
    if (b == ~0u) {
        static const int ORDER[] = {PAD_R3, PAD_L3, PAD_R2, PAD_L2};
        b = BIT(PAD_SELECT) | BIT(PAD_R3);
        for (size_t i = 0; i < sizeof ORDER / sizeof *ORDER; i++)
            if (!(pad_used & BIT(ORDER[i]))) { b = BIT(ORDER[i]); break; }
    }
    if (b != pad_button || !pad_chosen) { pad_note("button", (long)b); pad_shown_age = 0; }
    pad_button = b;
    pad_chosen = true;
    if (keys_map) keys_map->button = b | 0x80000000u;  /* for the server's pages */
}

/* The wrapped core's descriptors: its buttons noted, ours added for RetroArch's menu. Returns
 * the list to hand on (ours, or the core's when there is no room). */
static const void *pad_descriptors(const void *data) {
    static struct retro_input_descriptor list[512];
    const struct retro_input_descriptor *d = data;
    size_t n = 0;
    pad_used = 0;
    for (; d && d[n].description && n < 510; n++)
        if (d[n].port == 0 && (d[n].device & 0xff) == RETRO_DEVICE_JOYPAD && d[n].id < PAD_IDS) pad_used |= BIT(d[n].id);
    if (pad_used == BIT(PAD_IDS) - 1) pad_used &= ~(BIT(PAD_L3) | BIT(PAD_R3));  /* the whole pad: the clicks are free */
    pad_described = true;
    pad_choose();
    if (!d || d[n].description || !pad_button) return data;
    memcpy(list, d, n * sizeof *d);
    unsigned id = pad_button & BIT(PAD_R3) ? PAD_R3 : (unsigned)__builtin_ctz(pad_button);
    list[n] = (struct retro_input_descriptor){0, RETRO_DEVICE_JOYPAD, 0, id, "Palimpsest"};
    memset(&list[n + 1], 0, sizeof list[n + 1]);
    return list;
}

#include "freeze.h"

static void pad_av(const struct retro_system_av_info *i) {
    if (i && i->timing.fps > 1) pad_fps = i->timing.fps;
    if (i && i->timing.sample_rate > 1) pad_rate = i->timing.sample_rate;
    freeze_setup(pad_rate);
}

/* A new press of one of the game's buttons (not ours, not a chord's) ends the pause it may: the
 * cheat sheet closes, the player's own pause (the chord) and the reading pause (--pause text)
 * resume; the pause that waits for a translation (--pause wait) holds. The press itself is the
 * pause's, not the game's: hidden from it until released. A button already down when the pause
 * began does nothing. */
static void pad_wake(uint32_t v, bool held) {
    uint32_t pressed = v & ~pad_wake_last & ~pad_button;
    pad_wake_last = v;
    if (!pressed || held) return;
    bool reading = p_asked && !p_wait_tap && control_map && control_map->mode == CONTROL_TEXT;
    if (!sheet_page && !p_manual && !reading) return;
    if (sheet_page) sheet_page = 0;
    else if (p_manual) p_manual = false;
    else { p_resumed_id = p_seen_id; count_more(MORE_RESUME); }  /* as a tap: the server learns the pace */
    pad_woke |= pressed;
}

/* The buttons of port 0 now. */
static void pad_read(void) {
    if (!fe_input_state) return;
    uint32_t v = 0;
    if (pad_masks) v = (uint16_t)fe_input_state(0, RETRO_DEVICE_JOYPAD, 0, RETRO_DEVICE_ID_JOYPAD_MASK);
    else
        for (unsigned id = 0; id < PAD_IDS; id++)
            if (fe_input_state(0, RETRO_DEVICE_JOYPAD, 0, id)) v |= BIT(id);
    bool was = pad_button && (pad_now & pad_button) == pad_button;
    pad_now = v;
    bool held = pad_button && (v & pad_button) == pad_button;
    if (held && !was) pad_kept = v & ~pad_button;
    if (held) pad_chord |= v & ~pad_button & ~pad_kept;
    pad_chord &= v;
    pad_kept &= v;
    pad_woke &= v;
    pad_wake(v, held);
    pad_polled = true;
}

/* What the game does not see: our button (in the Select+R3 chord, Select only while R3 is held
 * too), and the buttons pressed while it was held. */
static uint32_t pad_hidden(void) {
    uint32_t h = pad_chord | pad_woke;
    if (pad_button == (BIT(PAD_SELECT) | BIT(PAD_R3))) h |= BIT(PAD_R3) | ((pad_now & BIT(PAD_R3)) ? BIT(PAD_SELECT) : 0);
    else h |= pad_button;
    return h;
}

static int16_t pad_input_state(unsigned port, unsigned device, unsigned index, unsigned id) {
    int16_t v = fe_input_state(port, device, index, id);
    if (port || (device & 0xff) != RETRO_DEVICE_JOYPAD) return v;
    uint32_t h = pad_hidden();
    if (id == RETRO_DEVICE_ID_JOYPAD_MASK) return (int16_t)((uint16_t)v & ~h);
    return id < PAD_IDS && (h & BIT(id)) ? 0 : v;
}

static void pad_input_poll(void) {
    if (fe_input_poll) fe_input_poll();
    pad_read();
}

static void pad_key(bool down, unsigned code, uint16_t mods) {
    if (!gesture_key.code || code != gesture_key.code) return;
    if (!down) { kb_down = false; return; }
    if (mods == gesture_key.mod) kb_down = true;
}

static void open_control(void) {
    char name[1040];
    snprintf(name, sizeof name, "%s-control", overlay_path());
    bool kept;
    control_map = (struct control *)map_channel(CH_CONTROL, name, sizeof(struct control), &kept);
}

static void pad_start(void) {
    pad_chosen = false;  /* a new game: its button is chosen again, and written for the server */
    const char *s;
    if ((s = getenv("PALIMPSEST_PAD_HOLD_MS")) && *s) pad_hold_ms = atof(s);
    if ((s = getenv("PALIMPSEST_PAD_DOUBLE_MS")) && *s) pad_double_ms = atof(s);
    if ((s = getenv("PALIMPSEST_PAUSE_MAX_S")) && *s) p_max_s = atof(s);
    if ((s = getenv("PALIMPSEST_PAUSE_FADE_MS")) && *s) p_fade_ms = atof(s);
    if ((s = getenv("PALIMPSEST_RESUME_FADE_MS")) && *s) p_resume_ms = atof(s);
    if ((s = getenv("PALIMPSEST_PAD_LOG")) && *s && !pad_log && (pad_log = fopen(s, "a"))) setvbuf(pad_log, NULL, _IOLBF, BUFSIZ);
    gesture_key = parse_key(getenv("PALIMPSEST_KEY_GESTURE"), "f12");
    if (!control_map) open_control();
    pad_masks = frontend_env(RETRO_ENVIRONMENT_GET_INPUT_BITMASKS, NULL);
    pad_choose();
}

static bool shown_now(void) { return ov.visible && !leaving; }

/* A chord: the button held and another pressed. */
static void pad_chord_fired(uint32_t pressed) {
    static const struct { uint32_t bits; int what; uint8_t colour; } CHORDS[] = {
        {BIT(PAD_UP) | BIT(PAD_X), MORE_RETRANSLATE, 1}, {BIT(PAD_DOWN) | BIT(PAD_B), MORE_BAD, 2},
        {BIT(PAD_L) | BIT(PAD_R), MORE_PAUSE, 3}, {BIT(PAD_LEFT) | BIT(PAD_Y), MORE_LEFT, 4},
        {BIT(PAD_RIGHT) | BIT(PAD_A), MORE_RIGHT, 4}};
    if ((pressed & BIT(PAD_SELECT)) && !(pad_button & BIT(PAD_SELECT))) sheet_page++;  /* the cheat sheet, its next page */
    for (size_t i = 0; i < sizeof CHORDS / sizeof *CHORDS; i++) {
        if (!(pressed & CHORDS[i].bits)) continue;
        if (CHORDS[i].what == MORE_PAUSE) {
            p_manual = !(p_manual || p_state != P_RUN);
            if (!p_manual) { p_resumed_id = control_map ? control_map->pause_id : 0; p_wait_tap = 0; }
        }
        count_more(CHORDS[i].what);
        chord_flash = CHORD_FLASH; chord_colour = CHORDS[i].colour;
    }
}

/* Whether a pause asked for by the server, or by a tap waiting for its translation, holds now. */
static bool server_pause(double t) {
    struct control c;
    if (control_map && !memcmp(control_map->magic, "PLMPCTL1", 8)) memcpy(&c, control_map, sizeof c);
    else memset(&c, 0, sizeof c);
    if (c.pause_id != p_seen_id) { p_seen_id = c.pause_id; p_since = t; }
    bool asked = p_asked = c.pause && c.pause_id != p_resumed_id && t - p_since < p_max_s;
    if (p_wait_tap && ((int32_t)(c.taps_done - p_wait_tap) >= 0 || t - p_wait_since >= p_max_s
                       || c.mode != CONTROL_WAIT)) p_wait_tap = 0;
    return asked || p_wait_tap;
}

/* The gestures, once a frame. */
static void pad_gestures(double t) {
    bool down = (pad_button && (pad_now & pad_button) == pad_button) || kb_down;
    uint32_t pressed = pad_now & ~pad_last & pad_chord;
    if (down && pressed && (g_state == G_DOWN || g_state == G_SECOND || g_state == G_CHORDED)) {
        pad_chord_fired(pressed);
        g_state = G_CHORDED;
    }
    switch (g_state) {
    case G_IDLE:
        if (down) { g_state = G_DOWN; g_press = t; pad_note("press", 0); }
        break;
    case G_DOWN:
        if (down) break;
        if ((t - g_press) * 1000 >= pad_hold_ms) { g_state = G_IDLE; pad_note("hold", (long)((t - g_press) * 1000)); break; }
        if (sheet_page) { sheet_page = 0; g_state = G_IDLE; break; }  /* a tap closes the cheat sheet, nothing else */
        if (p_asked && !p_manual && !p_wait_tap) {  /* read: the game goes on */
            p_resumed_id = p_seen_id;
            count_more(MORE_RESUME);
            g_state = G_IDLE;
            break;
        }
        g_release = t;
        g_state = G_WAIT;
        if (shown_now()) { tap_hide = true; tap_hide_at = t; tap_hide_version = overlay_version; }
        break;
    case G_WAIT:
        if (down) { g_state = G_SECOND; break; }
        if ((t - g_release) * 1000 < pad_double_ms) break;
        g_state = G_IDLE;
        count_more(tap_hide ? MORE_HIDE : MORE_TAP);
        break;
    case G_SECOND:
        if (down) break;
        g_state = G_IDLE;
        tap_hide = false;
        count_auto();
        break;
    case G_CHORDED:
        if (!down) g_state = G_IDLE;
        break;
    }
    if (tap_hide && (overlay_version != tap_hide_version || (t - tap_hide_at) * 1000 > TAP_HIDE_MS)) tap_hide = false;
    pad_last = pad_now;
}

/* Whether the translation is left out of this frame: the original shown while the button is
 * held, or a tap's hide before the server's. */
static bool pad_peek(void) {
    return g_state == G_DOWN || g_state == G_SECOND || g_state == G_CHORDED || tap_hide;
}

/* The wrapper's option in RetroArch's menu for the paused game's sound. */
static void pad_declare_option(void) {
    static const char *const values[] = {"cloud", "silence", NULL};
    wrapper_option_add("palimpsest_pause_sound", "Palimpsest: sound while paused",
                       "cloud: the game's last second held as a muffled granular cloud; silence: muted. "
                       "The server's settings page can choose silence too; either one silences it.",
                       "cloud", values);
}

/* Whether this pause is silent: RetroArch's option, the server's setting or
 * PALIMPSEST_PAUSE_SOUND=silence says so; else the cloud (freeze.h). */
static bool pad_pause_silent(void) {
    const char *o = wrapper_option("palimpsest_pause_sound");
    return !fz.on || (o && !strcmp(o, "silence"))
        || (control_map && !memcmp(control_map->magic, "PLMPCTL1", 8) && control_map->silent);
}

/* The pause, once a frame, before the wrapped core would run. Returns whether it runs. */
static bool pad_pause_step(double t) {
    bool want = server_pause(t) || p_manual || sheet_page;
    unsigned frames = (unsigned)(p_fade_ms * pad_fps / 1000.0 + 0.5);
    if (want && p_state == P_RUN) {
        p_state = frames ? P_FADE : P_FROZEN;
        p_fade_left = frames;
        fade_step = -1.0f / (float)((frames ? frames : 1) * pad_rate / pad_fps);
        freeze_pause(!pad_pause_silent());
        pad_note("pause", (long)p_seen_id);
    } else if (!want && p_state != P_RUN) {
        p_state = P_RUN;
        unsigned back = (unsigned)(p_resume_ms * pad_fps / 1000.0 + 0.5);
        fade_step = 1.0f / (float)((back ? back : 1) * pad_rate / pad_fps);
        freeze_pause(0);
        pad_note("resume", (long)p_seen_id);
    }
    if (p_state == P_FADE && p_fade_left-- == 0) p_state = P_FROZEN;
    return p_state != P_FROZEN;
}

/* The game's sound, faded as the pause asks, with the paused game's cloud (freeze.h) mixed in. */
static const int16_t *pad_audio(const int16_t *data, size_t frames) {
    freeze_feed(data, frames);
    if (fade_g >= 1.0f && fade_step >= 0.0f && !freeze_sounding()) {
        if (frames) memcpy(audio_last, data + 2 * (frames - 1), sizeof audio_last);
        return data;
    }
    if (frames * 2 > audio_cap) { audio_cap = frames * 2; audio_buf = realloc(audio_buf, audio_cap * sizeof *audio_buf); }
    for (size_t i = 0; i < frames; i++) {
        float g = fade_g < 0 ? 0 : fade_g > 1 ? 1 : fade_g;
        g = g * g * (3 - 2 * g);  /* eased both ways */
        audio_buf[2 * i] = (int16_t)(data[2 * i] * g);
        audio_buf[2 * i + 1] = (int16_t)(data[2 * i + 1] * g);
        fade_g += fade_step;
        if (fade_g >= 1.0f && fade_step > 0) { fade_g = 1.0f; fade_step = 0; }
        if (fade_g <= 0.0f && fade_step < 0) fade_g = 0.0f;
    }
    freeze_mix(audio_buf, frames);
    if (frames) memcpy(audio_last, audio_buf + 2 * (frames - 1), sizeof audio_last);
    return audio_buf;
}

/* A frame's worth of silence while the game is frozen, from the last sample down to 0 over its
 * first 64 samples (no click when the fade was off). */
static void pad_silence(size_t (*batch)(const int16_t *, size_t)) {
    size_t n = (size_t)(pad_rate / pad_fps + 0.5);
    if (!batch || !n) return;
    if (n * 2 > audio_cap) { audio_cap = n * 2; audio_buf = realloc(audio_buf, audio_cap * sizeof *audio_buf); }
    for (size_t i = 0; i < n; i++) {
        float g = i < 64 ? 1.0f - (float)(i + 1) / 64.0f : 0.0f;
        audio_buf[2 * i] = (int16_t)(audio_last[0] * g);
        audio_buf[2 * i + 1] = (int16_t)(audio_last[1] * g);
    }
    audio_last[0] = audio_last[1] = 0;
    fade_g = 0.0f;
    freeze_mix(audio_buf, n);
    batch(audio_buf, n);
}

/* A small square at the top left for a moment after a chord (the pause shows as the indicator's
 * ribbon, indicator.h). */
static void pad_draw(uint8_t *buf, unsigned w, unsigned h, size_t pitch) {
    if (w < 32 || h < 16) return;
    static const uint8_t black[3] = {0, 0, 0};
    static const uint8_t COLOUR[5][3] = {{255, 255, 255}, {80, 160, 255}, {255, 64, 64}, {255, 255, 255}, {160, 160, 160}};
    if (chord_flash) {
        chord_flash--;
        for (unsigned y = 4; y < 12; y++)
            for (unsigned x = 15; x < 23; x++)
                frost_pack(pixel_format, buf + y * pitch, x, x == 15 || x == 22 || y == 4 || y == 11 ? black : COLOUR[chord_colour]);
    }
}

/* Once a frame, after the wrapped core ran (or in its place, paused): the buttons read if it did
 * not poll, the gestures, the log of the overlay's arrivals (for the latency). */
static void pad_frame(double t) {
    if (!pad_polled) pad_read();
    pad_polled = false;
    pad_gestures(t);
    if (pad_log && overlay_version != pad_logged_version) {
        pad_logged_version = overlay_version;
        pad_note(ov.visible ? "overlay shown" : "overlay hidden", (long)overlay_version);
    }
}

/* For a host measuring the core: the pad's mean and longest time per
 * frame, in microseconds, and frames counted. */
__attribute__((visibility("default"))) void palimpsest_pad_stats(double out[3]) {
    out[0] = pad_frames ? pad_us / pad_frames : 0;
    out[1] = pad_us_most;
    out[2] = (double)pad_frames;
}
