/* SPDX-License-Identifier: AGPL-3.0-only */
/*
 * A libretro core that wraps another core and draws an overlay into its frames.
 *
 * RetroArch loads this core; it loads the real core named by PALIMPSEST_CORE and forwards every
 * call. Each video frame is copied and the current overlay is drawn into it before RetroArch
 * gets it, so the overlay goes through RetroArch's shaders like the rest of the game.
 *
 * The overlay is a file (PALIMPSEST_OVERLAY, default /tmp/palimpsest-overlay, or
 * %TEMP%\palimpsest-overlay on Windows) holding a header,
 * the boxes of frosted glass, RGBA pixels and a byte of roles per pixel, at the core's native
 * resolution. Its writer bumps `version` after the rest is in place; the core re-reads the
 * overlay only when the version changes.
 *
 * Frosted glass is recomputed from every frame (core/frost.h), so what moves
 * behind a translucent box stays visible through it; the RGBA pixels (a flat fill, LaMa's
 * erase, the translated text) are blended on top. The glass reaches `feather` pixels beyond
 * each box and fades out there, so it has no hard edge. The overlay can appear with a short
 * animation: the glass's blur radius grows from 0 and the text fades in over its last frames,
 * or, with morph planes, the original text's shape melts into the translation's.
 *
 * The roles mark the original text's own pixels: they are left out of the glass, and the core
 * remembers the colours of its ink when the overlay arrives. The translation then follows what
 * the game does to that ink (a fade, a tint), goes when the ink can no longer be seen, and goes
 * (melting, with the morph) when other text takes its place: the player moved on.
 *
 * An overlay of scrolling text (bit 8 of `morph`) follows its text: each frame the core finds
 * how far the original's ink has moved since the frame the translation was made from (or since
 * the last frame), and draws the glass, the pixels and the guard moved by as much, so the
 * translation scrolls with the text between two answers; it goes when the ink is lost. With a
 * plane of line numbers (bit 16), each line of it is shown only while its original is wholly on
 * the screen: it comes in when the line has, morphing from the original's shape when there are
 * morph planes, and goes (melting) as soon as the line starts to leave.
 *
 * The core also keeps its last RING frames, untouched, in a second file (PALIMPSEST_FRAMES,
 * default palimpsest-frames in the same folder): a header, then RING slots of a slot header and the frame as
 * the core gave it. The server reads the frames from a moment before the one RetroArch sends on
 * the hotkey, to tell the text from a background moving behind it. A slot's `seq` is set to 0
 * while it is written and to the frame's number after, so a half-written slot is never taken.
 *
 * Three keys are caught here, for the server (it does what they mean): one switches automatic
 * mode on and off, one has the screen translated now, one switches the voice subtitles on and
 * off (PALIMPSEST_KEY_VOICE, default Shift+F10, counted after the gamepad's button). The core counts their presses in a third
 * file, next to the overlay (PALIMPSEST_OVERLAY with "-keys" after it): a header, then a count per
 * key and the game's name. Each key is set by an environment variable (PALIMPSEST_KEY_AUTO,
 * default none since F12 became the gamepad's gesture key, pad.h; PALIMPSEST_KEY_TRANSLATE,
 * default Shift+F12) as "f12", "shift+f12", "c", "none".
 * Every key event still reaches the wrapped core's own keyboard callback, if it has one. When
 * the overlay's automatic mode changes, the core says so on screen for a moment.
 *
 * The gamepad drives Palimpsest too, from one button the game does not use, and the core can
 * pause the game while the translation shows (pad.h).
 *
 * The game's sound goes to a fourth file, a ring of its samples marked with the frames' numbers,
 * for the server to hear voices the screen does not show (audio_ring.h).
 *
 * Software-rendered cores only: hardware frames are passed through untouched.
 *
 * The same file builds on macOS, Linux and Windows: on Windows the overlay file is
 * read by a thread of its own rather than mapped (see overlay_reader).
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE   /* dladdr */
#endif
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#endif

#include "frost.h"

/* The parts of libretro.h this file needs. */
#define RETRO_ENVIRONMENT_SET_PIXEL_FORMAT 10
#define RETRO_ENVIRONMENT_SET_KEYBOARD_CALLBACK 12
#define RETROK_F1 282
enum { RETROKMOD_SHIFT = 1, RETROKMOD_CTRL = 2, RETROKMOD_ALT = 4, RETROKMOD_META = 8 };
#define RETRO_HW_FRAME_BUFFER_VALID ((void *)-1)
enum { PIXEL_0RGB1555 = FROST_0RGB1555, PIXEL_XRGB8888 = FROST_XRGB8888, PIXEL_RGB565 = FROST_RGB565 };

struct retro_game_info { const char *path; const void *data; size_t size; const char *meta; };
struct retro_system_info { const char *library_name, *library_version, *valid_extensions; bool need_fullpath, block_extract; };
struct retro_system_av_info { struct { unsigned base_width, base_height, max_width, max_height; float aspect_ratio; } geometry;
                              struct { double fps, sample_rate; } timing; };

typedef bool (*env_t)(unsigned, void *);
typedef void (*video_t)(const void *, unsigned, unsigned, size_t);
typedef void (*keyfn_t)(bool down, unsigned keycode, uint32_t character, uint16_t mod);
struct retro_keyboard_callback { keyfn_t callback; };

struct overlay_header {
    char magic[8];      /* "PLMPSST2" */
    uint32_t version;   /* bumped by the writer once the rest is written */
    uint32_t width, height;
    uint32_t visible;   /* 0: draw nothing (after fading out over `fade_out` frames) */
    uint32_t boxes;     /* frosted-glass boxes after the header, x0 y0 x1 y1 each */
    uint32_t fade_in;   /* frames for the overlay to appear; 0: at once */
    uint32_t fade_out;  /* frames for it to go when the writer hides it */
    uint32_t text_in;   /* the text fades in over the last `text_in` frames of `fade_in` */
    float sigma;        /* blur radius of the glass */
    uint32_t feather;   /* pixels around each box over which the glass fades out */
    uint32_t morph;     /* bit 1: morph planes follow the roles, the text morphs in from the original;
                         * bit 2: then an RGB plane of the frame the translation was made from;
                         * bit 4, bits 64 and up (in every header, shown or hidden): the in-game
                         *   indicator's state (indicator.h), which the writer flips in place,
                         *   without a new version;
                         * bit 8: scrolling text, the overlay moves with its ink;
                         * bit 16: then a uint16 plane of line numbers, each line shown on its own;
                         * bit 32: with bit 16, a revision: the overlay replaces the translation
                         *   shown on the same text (lines were added to it), each numbered line
                         *   morphing from the first morph shape there (what was shown, or the
                         *   original of a line added) wherever it is on the screen */
};

struct frames_header {
    char magic[8];      /* "PLMPFRM1" */
    uint32_t ring;      /* slots after the header */
    uint32_t slot;      /* bytes of a slot, its header included */
};

struct slot_header {
    uint64_t seq;       /* the frame's number from 1, or 0 while the slot is written */
    uint32_t width, height, pitch, format;  /* format: 0 0RGB1555, 1 XRGB8888, 2 RGB565 */
};

struct keys_header {
    char magic[8];      /* "PLMPKEY1" */
    uint32_t presses[2]; /* presses of each key since the file was made: KEY_AUTO, KEY_TRANSLATE */
    char game[64];      /* the content's file name without its extension */
    char path[1024];    /* the content's full path as RetroArch gave it (`archive.zip#inner` in an
                           archive), for the server to identify the game; after the fields above,
                           so a server reading only those still reads them */
    uint32_t more[8];   /* the gamepad's gestures and chords (pad.h, MORE_*), after the rest */
    uint32_t button;    /* the gamepad's Palimpsest button (pad.h, bits of RetroPad ids), with bit 31 once chosen */
    uint32_t voice;     /* presses of KEY_VOICE (the voice subtitles on or off), after the rest */
};

#define RING 32         /* about 0.5 s at 60 fps: the 0.2 s the server wants, before RetroArch's
                           frame, and the time RetroArch takes to send that frame */

enum { ROLE_HOLE = 1, ROLE_GUARD = 2, ROLE_TEXT = 4 };
#define MAX_BOXES 32
#define MORPH_SWELL 2.0f  /* pixels the morphing shape is thickened by halfway */
#define MELT_SWELL 3.0f   /* pixels the melting translation swells by */
#define MELT_EAT 4.0f     /* pixels deep it is eaten away at the end */
#define SCROLL_FAR 64     /* pixels the text may have scrolled between the frame read and the overlay's arrival */
#define SCROLL_STEP 4     /* pixels it may scroll from one frame to the next */
#define SCROLL_SAMPLES 256 /* ink pixels the shift is looked for on */
#define SCROLL_HOLD 0.5f  /* share of them that must match at the shift found, or the text is lost */
#define SCROLL_KEEP 0.1f  /* share of them a new overlay's shift that keeps the lines read where they were
                           * may match less than the best one by, and still be taken */
#define MAX_LINES 64      /* lines of a plane of line numbers */
#define LINE_MORPH 12     /* frames a line's translation takes to morph in from its original */
#define LINE_MELT 8       /* frames it takes to melt away */
#define SOFT_OFF 32       /* off the fit by this much on its 3x3 mean, and by 48 on itself, a guard pixel changed */
#define VIDEO_COLOURS 0.2f /* text whose ink has this many colours per pixel is over compressed video (frames.py) */
#define VIDEO_PIXELS 64   /* pixels its ink needs for that to be judged */
#define VIDEO_CHANGED 0.2f /* share of such ink that may be off, the video's noise, with the text the same */
#define LINE_EDGE 2       /* pixels from the screen's edge within which a line is leaving */
#define GLASS_PAD 2       /* pixels the server's glass keeps around the original text (erase.py, PAD) */
enum { KEY_AUTO, KEY_TRANSLATE, KEY_VOICE, KEYS };

static void *core;
static env_t frontend_env;
static video_t frontend_video;
static int pixel_format = PIXEL_0RGB1555;
static uint8_t *frame;        /* our copy of the last frame, with the overlay */
static size_t frame_size;
static unsigned last_w, last_h;
static size_t last_pitch;
static uint8_t *raw;          /* the core's last frame, untouched, for duplicate frames */

static uint8_t *frames_map;  /* the shared ring of the last frames, or NULL */
static size_t frames_len, frames_slot;
static uint64_t frames_seq;

#ifdef _WIN32
static uint8_t *overlay_map;  /* a copy of the overlay file */
#else
static int overlay_fd = -1;
static uint8_t *overlay_map;  /* the overlay file, mapped */
#endif
static size_t overlay_len;
static uint32_t overlay_version = (uint32_t)-1;
static struct overlay_header ov;  /* the overlay being drawn */
static uint32_t box[MAX_BOXES][4];
static uint8_t *overlay_px;   /* RGBA copy of the current overlay */
static uint8_t *overlay_role; /* ROLE_* bits per pixel */
static int16_t *morph_from, *morph_to; /* signed distances (1/8 px) to the original's ink and to */
static uint8_t *morph_cfrom, *morph_cto; /* the translation, and the nearest colour of each */
static bool morph_on;
static int from_box[4], to_box[4];   /* bounding boxes of the two shapes, x0 y0 x1 y1 */
static uint32_t *guard_at;    /* offsets of the guard pixels */
static uint8_t *guard_ref;    /* their colours in the frame read, or when the overlay came */
static float *guard_soft;     /* the same, each the mean of its 3x3 pixels (the text's shape, not its noise) */
static float *guard_now;      /* this frame's, as they are and as 3x3 means, and whether each is on it */
static uint8_t *guard_on;
static keyfn_t core_key;      /* the wrapped core's keyboard callback, or NULL */
static struct key { unsigned code; uint16_t mod; bool held; } keys[KEYS];
static struct keys_header *keys_map; /* the shared counts of presses, or NULL */
static char game_name[64];
static char game_path[1024];
static uint8_t *ref_px;       /* the frame the translation was made from (RGB), or NULL */
static size_t guard_n;
static uint16_t *guard_band;  /* the line of each (a band of rows with ink), for the colour fit */
static size_t band_n;
static bool guard_armed;
static bool guard_video;      /* the ink is over compressed video: its noise is not a change of text */
static uint8_t tone[3][256];  /* what the game does to the original's colours, applied to ours */
static uint32_t *ring_at;     /* pixels around the ink (the original text's, not its ink) */
static size_t ring_n;
static float contrast_ref;    /* how much the ink stood out from them when the overlay came */
static double guard_us;       /* time the last check took */
static float guard_off, guard_contrast; /* last check: share of the ink off the fit, contrast left */
static unsigned age;          /* frames since the overlay arrived, or since it began to go */
static bool scroll_on;        /* the overlay follows its text (bit 8) */
static bool scroll_found;     /* its shift has been found once since it arrived */
static int sx, sy;            /* where the text is now from where it was drawn, in pixels */
static bool keep_on;          /* a new overlay of the same scrolling text: the shift that keeps the */
static int keep_x, keep_y;    /* lines shown where they were drawn on the last frame */
enum { LINE_HIDDEN, LINE_APPEARING, LINE_SHOWN, LINE_LEAVING, LINE_GONE };
struct line {
    uint16_t id;              /* its number, the same from one overlay to the next */
    int orig[4];              /* bounding boxes, x0 y0 x1 y1 inclusive: its original's pixels, */
    int from[4], to[4];       /* the original's ink and its translation's */
    int state;
    unsigned age;             /* frames in its state */
    uint16_t takes;           /* the line shown before in its place, under another number, whose
                               * translation it morphs from (take_over); 0: none */
};
#define LINE_TAKES_OVER       /* film_state reports `takes` */
static struct line lines[MAX_LINES];
static int line_n;            /* 0: no plane of line numbers */
static uint8_t *line_at;      /* per pixel, its line's index + 1, or 0 */
static int8_t box_line[MAX_BOXES]; /* per box of glass, its line's index, or -1 */
static int box_from[MAX_BOXES][4]; /* per box, where its glass starts as the translation morphs in:
                                    * the original's extent on the sides the translation reaches past */
static bool leaving;
static int16_t *prev_to;      /* the last overlay's translation shapes, colours and line numbers, */
static uint8_t *prev_cto, *prev_at; /* kept when a new overlay comes for take_over */
static size_t prev_n;         /* their pixels; 0: none kept */

static struct frost_work fw;
static uint8_t *crop, *glass, *hole_crop, *mixed;
static size_t crop_cap;
static FILE *timing;          /* PALIMPSEST_TIMING: per drawn frame, version, age, boxes, microseconds,
                               * then the guard's last share of ink off the fit, contrast left and
                               * microseconds it took */

/* PALIMPSEST_PACING: per retro_run, when it started and where its time went (the real core, our
 * work, RetroArch's video and audio callbacks), kept in memory and written out when the game is
 * unloaded (or when the buffer is full), so measuring writes nothing while the game runs.
 * PALIMPSEST_BARE=1 hands every frame to RetroArch untouched: the wrapper costs a call and no more. */
struct pace {
    double t0;                /* start of retro_run, seconds (CLOCK_MONOTONIC) */
    float run;                /* microseconds inside the wrapped core's retro_run, all callbacks included */
    float fe_video, audio;    /* of them, inside RetroArch's video and audio callbacks */
    float keep, refresh, guard, draw; /* of them, ours: frame copies and the ring, the overlay's re-read,
                                       * the text guard, drawing */
    uint32_t version;         /* the overlay's version after the frame */
    uint32_t flags;           /* PACE_* */
};
enum { PACE_NEW_OVERLAY = 1, PACE_REMAP = 2, PACE_DUPE = 4, PACE_NO_VIDEO = 8 };
#define PACE_MAX (1 << 18)    /* about 73 minutes at 60 fps */
static struct pace *paces, *pace_now;
static size_t pace_n;
static FILE *pacing;
static bool bare;

/* What differs between POSIX and Windows: loading the wrapped core, the shared files, the clocks. */

static void *open_library(const char *path) {
#ifdef _WIN32
    return (void *)LoadLibraryExA(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);  /* its own folder for its DLLs */
#else
    return dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
}

static void *library_symbol(const char *name) {
#ifdef _WIN32
    return (void *)GetProcAddress((HMODULE)core, name);
#else
    return dlsym(core, name);
#endif
}

static const char *library_error(void) {
#ifdef _WIN32
    static char s[32];
    snprintf(s, sizeof s, "error %lu", (unsigned long)GetLastError());
    return s;
#else
    return dlerror();
#endif
}

/* The file named by the environment variable `var`, or `name` in the temporary folder: /tmp, or
 * %TEMP% on Windows. */
static const char *shared_path(const char *var, const char *name, char *buf, size_t n) {
    const char *path = getenv(var);
    if (path) snprintf(buf, n, "%s", path);
#ifdef _WIN32
    else snprintf(buf, n, "%s\\%s", getenv("TEMP") ? getenv("TEMP") : ".", name);
#else
    else snprintf(buf, n, "/tmp/%s", name);
#endif
    return buf;
}

static const char *overlay_path(void) {
    static char buf[1024];
    return *buf ? buf : shared_path("PALIMPSEST_OVERLAY", "palimpsest-overlay", buf, sizeof buf);
}

/* Map `len` bytes of the file at `path`, shared and writable, made or resized to that length;
 * `kept`: it had that length already. NULL on failure. */
static uint8_t *map_shared(const char *path, size_t len, bool *kept) {
#ifdef _WIN32
    HANDLE f = CreateFileA(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (f == INVALID_HANDLE_VALUE) return NULL;
    LARGE_INTEGER size, to = {.QuadPart = (LONGLONG)len};
    *kept = GetFileSizeEx(f, &size) && (size_t)size.QuadPart == len;
    void *p = NULL;
    if (*kept || (SetFilePointerEx(f, to, NULL, FILE_BEGIN) && SetEndOfFile(f))) {
        HANDLE m = CreateFileMappingA(f, NULL, PAGE_READWRITE, 0, 0, NULL);
        if (m) { p = MapViewOfFile(m, FILE_MAP_WRITE, 0, 0, len); CloseHandle(m); }  /* the view keeps it */
    }
    CloseHandle(f);
    return p;
#else
    int fd = open(path, O_RDWR | O_CREAT, 0644);
    if (fd < 0) return NULL;
    struct stat st;
    *kept = !fstat(fd, &st) && (size_t)st.st_size == len;
    void *p = *kept || !ftruncate(fd, (off_t)len) ? mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
    close(fd);
    return p == MAP_FAILED ? NULL : p;
#endif
}

static void unmap_shared(void *p, size_t len) {
#ifdef _WIN32
    (void)len;
    UnmapViewOfFile(p);
#else
    munmap(p, len);
#endif
}

static double now(void) {
#ifdef _WIN32
    static LARGE_INTEGER hz;
    LARGE_INTEGER t;
    if (!hz.QuadPart) QueryPerformanceFrequency(&hz);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)hz.QuadPart;
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
#endif
}

/* Seconds since 1970, to line the frames up with the server's log. */
static double wall_clock(void) {
#ifdef _WIN32
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);  /* 100 ns since 1601 */
    return (((uint64_t)ft.dwHighDateTime << 32 | ft.dwLowDateTime) - 116444736000000000ULL) * 1e-7;
#else
    struct timespec real;
    clock_gettime(CLOCK_REALTIME, &real);
    return real.tv_sec + real.tv_nsec * 1e-9;
#endif
}

static void net_declare_option(void);  /* net.h */
static void pad_declare_option(void);  /* pad.h */
static void extra_options(void) { net_declare_option(); pad_declare_option(); }
#define WRAPPER_EXTRA_OPTIONS extra_options
#include "core_options.h"
#include "core_picker.h"
#include "net.h"
#include "pad.h"
#include "audio_ring.h"
#include "voice.h"

#define SYM(name) static __typeof__(&name) p_##name
#define LOAD(name) p_##name = (__typeof__(p_##name))library_symbol(#name)

void retro_set_environment(env_t);
void retro_set_video_refresh(video_t);
void retro_set_audio_sample(void *);
void retro_set_audio_sample_batch(void *);
void retro_set_input_poll(void *);
void retro_set_input_state(void *);
void retro_init(void);
void retro_deinit(void);
unsigned retro_api_version(void);
void retro_get_system_info(struct retro_system_info *);
void retro_get_system_av_info(struct retro_system_av_info *);
void retro_set_controller_port_device(unsigned, unsigned);
void retro_reset(void);
void retro_run(void);
size_t retro_serialize_size(void);
bool retro_serialize(void *, size_t);
bool retro_unserialize(const void *, size_t);
void retro_cheat_reset(void);
void retro_cheat_set(unsigned, bool, const char *);
bool retro_load_game(const struct retro_game_info *);
bool retro_load_game_special(unsigned, const struct retro_game_info *, size_t);
void retro_unload_game(void);
unsigned retro_get_region(void);
void *retro_get_memory_data(unsigned);
size_t retro_get_memory_size(unsigned);

SYM(retro_set_environment); SYM(retro_set_video_refresh); SYM(retro_set_audio_sample);
SYM(retro_set_audio_sample_batch); SYM(retro_set_input_poll); SYM(retro_set_input_state);
SYM(retro_init); SYM(retro_deinit); SYM(retro_api_version); SYM(retro_get_system_info);
SYM(retro_get_system_av_info); SYM(retro_set_controller_port_device); SYM(retro_reset);
SYM(retro_run); SYM(retro_serialize_size); SYM(retro_serialize); SYM(retro_unserialize);
SYM(retro_cheat_reset); SYM(retro_cheat_set); SYM(retro_load_game); SYM(retro_load_game_special);
SYM(retro_unload_game); SYM(retro_get_region); SYM(retro_get_memory_data); SYM(retro_get_memory_size);

static size_t (*fe_audio_batch)(const int16_t *, size_t);
static void (*fe_audio_sample)(int16_t, int16_t);

static void flush_pacing(void) {
    if (!pacing) return;
    for (size_t i = 0; i < pace_n; i++) {
        const struct pace *p = &paces[i];
        fprintf(pacing, "%.6f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %u %u\n", p->t0, p->run, p->fe_video, p->audio,
                p->keep, p->refresh, p->guard, p->draw, p->version, p->flags);
    }
    fflush(pacing);
    pace_n = 0;
}

static void start_pacing(void) {
    static bool asked;
    if (asked) return;
    asked = true;
    const char *b = getenv("PALIMPSEST_BARE");
    bare = b && *b == '1';
    const char *path = getenv("PALIMPSEST_PACING");
    if (!path || !(paces = calloc(PACE_MAX, sizeof *paces)) || !(pacing = fopen(path, "w"))) return;
    fprintf(pacing, "# monotonic %.6f realtime %.6f bare %d\n", now(), wall_clock(), bare);
}

/* RetroArch's audio callbacks, timed: with audio sync on, RetroArch blocks in them to pace the game. */
/* Faded too, as the pause asks (pad_audio), with the spoken translation mixed in first (voice.h). */
static size_t audio_batch(const int16_t *data, size_t frames) {
    double t0 = pace_now ? now() : 0;
    audio_ring_write(data, frames, pad_rate, frames_seq);  /* the game's own sound, before the voice */
    size_t n = fe_audio_batch(pad_audio(voice_mix(data, frames), frames), frames);
    if (pace_now) pace_now->audio += (float)((now() - t0) * 1e6);
    return n;
}

static void audio_sample(int16_t l, int16_t r) {
    double t0 = pace_now ? now() : 0;
    int16_t in[2] = {l, r};
    audio_ring_write(in, 1, pad_rate, frames_seq);
    const int16_t *out = pad_audio(voice_mix(in, 1), 1);
    fe_audio_sample(out[0], out[1]);
    if (pace_now) pace_now->audio += (float)((now() - t0) * 1e6);
}

/* PALIMPSEST_CORE names the real core, as it always did. Without it the wrapper chooses one when
 * the game arrives (core_picker.h): everything RetroArch hands over before that is kept, and
 * given to the real core once it is open (open_inner). */
static bool override_core(void) {
    const char *path = getenv("PALIMPSEST_CORE");
    return path && *path;
}

static void open_symbols(void) {
    LOAD(retro_set_environment); LOAD(retro_set_video_refresh); LOAD(retro_set_audio_sample);
    LOAD(retro_set_audio_sample_batch); LOAD(retro_set_input_poll); LOAD(retro_set_input_state);
    LOAD(retro_init); LOAD(retro_deinit); LOAD(retro_api_version); LOAD(retro_get_system_info);
    LOAD(retro_get_system_av_info); LOAD(retro_set_controller_port_device); LOAD(retro_reset);
    LOAD(retro_run); LOAD(retro_serialize_size); LOAD(retro_serialize); LOAD(retro_unserialize);
    LOAD(retro_cheat_reset); LOAD(retro_cheat_set); LOAD(retro_load_game); LOAD(retro_load_game_special);
    LOAD(retro_unload_game); LOAD(retro_get_region); LOAD(retro_get_memory_data); LOAD(retro_get_memory_size);
}

static void load_core(void) {
    if (core || !override_core()) return;
    const char *path = getenv("PALIMPSEST_CORE");
    if (!(core = open_library(path))) {
        fprintf(stderr, "[palimpsest] cannot load PALIMPSEST_CORE=%s: %s\n", path, library_error());
        abort();
    }
    open_symbols();
}

/* An error the player sees: RetroArch's on-screen message, and the log. */
struct retro_message_ext { const char *msg; unsigned duration, priority; int level, target, type; int8_t progress; };
static void report(const char *what) {
    char text[600];
    snprintf(text, sizeof text, "Palimpsest: %s", what);
    fprintf(stderr, "[palimpsest] %s\n", what);
    struct retro_message_ext m = { text, 10000, 3, 3, 0, 0, -1 };  /* error, on screen and in the log */
    if (frontend_env) frontend_env(60, &m);
}

static void *cb_audio_sample, *cb_audio_batch, *cb_input_poll, *cb_input_state;
static unsigned port_device[16];
static bool port_set[16];
static uint8_t *game_data;    /* the content, read for a core that wants it in memory */

static bool environment(unsigned cmd, void *data);
static void video(const void *data, unsigned width, unsigned height, size_t pitch);

/* The callbacks RetroArch gave, to the real core. */
static void bind_inner(void) {
    if (frontend_env) p_retro_set_environment(environment);
    if (frontend_video) p_retro_set_video_refresh(video);
    if (cb_audio_sample) p_retro_set_audio_sample(bare ? cb_audio_sample : (void *)audio_sample);
    if (cb_audio_batch) p_retro_set_audio_sample_batch(bare ? cb_audio_batch : (void *)audio_batch);
    if (cb_input_poll) p_retro_set_input_poll(bare ? cb_input_poll : (void *)pad_input_poll);
    if (cb_input_state) p_retro_set_input_state(bare ? cb_input_state : (void *)pad_input_state);
}

/* The real core for this game, opened and brought to where RetroArch has the wrapper: false, with
 * the reason shown to the player, when there is none. */
static bool open_inner(const struct retro_game_info *g) {
    if (!g || !g->path || !*g->path) { report("no content path to choose a core from"); return false; }
    char lib[1024], why[300];
    if (!pick_core(g->path, lib, sizeof lib, why, sizeof why)) { report(pick_error); return false; }
    if (!(core = open_library(lib))) {
        snprintf(pick_error, sizeof pick_error, "cannot open %s: %s", lib, library_error());
        report(pick_error);
        return false;
    }
    open_symbols();
    if (!p_retro_run || !p_retro_load_game || !p_retro_init || !p_retro_set_environment) {
        snprintf(pick_error, sizeof pick_error, "%s is not a libretro core", lib);
        report(pick_error);
        core = NULL;
        return false;
    }
    fprintf(stderr, "[palimpsest] real core %s\n", why);
    wrapper_declare_options();
    options_seen = false;
    bind_inner();
    p_retro_init();
    for (unsigned i = 0; i < 16; i++) if (port_set[i]) p_retro_set_controller_port_device(i, port_device[i]);
    return true;
}

/* The real core's game: from memory when it wants that, as RetroArch would have given it. */
static bool load_inner_game(const struct retro_game_info *g) {
    struct retro_game_info gi = *g;
    struct retro_system_info si;
    memset(&si, 0, sizeof si);
    p_retro_get_system_info(&si);
    if (!si.need_fullpath && !g->data) {
        FILE *f = fopen(g->path, "rb");
        long len = 0;
        if (f && !fseek(f, 0, SEEK_END)) len = ftell(f);
        if (f && len > 0 && len < (1L << 30) && !fseek(f, 0, SEEK_SET) && (game_data = malloc((size_t)len)) &&
            fread(game_data, 1, (size_t)len, f) == (size_t)len) {
            gi.data = game_data;
            gi.size = (size_t)len;
        } else {
            snprintf(pick_error, sizeof pick_error, "cannot read %s", g->path);
            report(pick_error);
            if (f) fclose(f);
            free(game_data); game_data = NULL;
            return false;
        }
        fclose(f);
    }
    bool ok = p_retro_load_game(&gi);
    if (ok) options_register_alone();
    else report("the real core refused the game");
    return ok;
}

static void grow(int *b, int x, int y) {
    if (x < b[0]) b[0] = x;
    if (y < b[1]) b[1] = y;
    if (x > b[2]) b[2] = x;
    if (y > b[3]) b[3] = y;
}

static void keep_shift(const struct line *before, int before_n, int was_x, int was_y) {
    int dx[MAX_LINES], dy[MAX_LINES], m = 0;
    for (int k = 0; k < line_n; k++)
        for (int j = 0; j < before_n; j++)
            if (before[j].id == lines[k].id && (before[j].state == LINE_SHOWN || before[j].state == LINE_APPEARING)
                && before[j].to[2] >= 0 && lines[k].to[2] >= 0) {
                dx[m] = (before[j].to[0] + before[j].to[2]) / 2 + was_x - (lines[k].to[0] + lines[k].to[2]) / 2;
                dy[m++] = before[j].to[1] + was_y - lines[k].to[1];
            }
    if (!m) return;
    for (int a = 1; a < m; a++)  /* insertion sorts: a handful of lines */
        for (int b = a; b > 0 && dx[b] < dx[b - 1]; b--) { int t = dx[b]; dx[b] = dx[b - 1]; dx[b - 1] = t; }
    for (int a = 1; a < m; a++)
        for (int b = a; b > 0 && dy[b] < dy[b - 1]; b--) { int t = dy[b]; dy[b] = dy[b - 1]; dy[b - 1] = t; }
    keep_on = true; keep_x = dx[m / 2]; keep_y = dy[m / 2];
}

/* Share of the smaller of two boxes (x0 y0 x1 y1 inclusive, `b` moved by dx, dy) the other covers. */
static float box_share(const int *a, const int *b, int dx, int dy) {
    int w = (a[2] < b[2] + dx ? a[2] : b[2] + dx) - (a[0] > b[0] + dx ? a[0] : b[0] + dx) + 1;
    int h = (a[3] < b[3] + dy ? a[3] : b[3] + dy) - (a[1] > b[1] + dy ? a[1] : b[1] + dy) + 1;
    if (w <= 0 || h <= 0) return 0;
    float sa = (float)(a[2] - a[0] + 1) * (a[3] - a[1] + 1), sb = (float)(b[2] - b[0] + 1) * (b[3] - b[1] + 1);
    return (float)w * h / (sa < sb ? sa : sb);
}

/* A line shown on the last frame that the new overlay leaves out, with a line of another number
 * in its place: the same text, numbered afresh (the server read a line a little off and started
 * a translation for it, then knew it again; a revision numbers its lines anew). Dropped, its
 * translation would vanish at once and the new line morph in from the original. The new line
 * takes its place instead: it morphs from the translation shown into its own. A revision's
 * planes do that already (the server makes them from what was shown); on other overlays the
 * shown line's translation shape and colours, kept from the last overlay, become the new line's
 * first morph shape, where the player saw them. */
static void take_over(const struct line *before, int before_n, size_t n, unsigned w, bool revise, bool scrolled,
                      int was_x, int was_y) {
    if (!before_n || !morph_from || prev_n != n) return;
    /* Where the last overlay's pixels are in the new one's: moved by the text's shift then, less
     * the shift the new one will take (keep_shift). Scrolling text not followed: not known. */
    if (scroll_on && !(scrolled && keep_on)) return;
    int ox = was_x - (scroll_on ? keep_x : 0), oy = was_y - (scroll_on ? keep_y : 0);
    int h = (int)(n / w);
    bool used[MAX_LINES] = {false};
    for (int k = 0; k < line_n; k++) {
        struct line *l = &lines[k];
        if (l->state != LINE_HIDDEN || l->orig[2] < 0 || (revise && l->from[2] < 0)) continue;
        int best = -1;
        float best_share = 0.5f;
        for (int j = 0; j < before_n; j++) {
            if (used[j] || (before[j].state != LINE_SHOWN && before[j].state != LINE_APPEARING) || before[j].to[2] < 0)
                continue;
            bool kept = false;
            for (int i = 0; i < line_n && !kept; i++) kept = lines[i].id == before[j].id;
            if (kept) continue;
            /* A revision's line morphs from the translation shown: its first shape is there. */
            float s = revise ? box_share(l->from, before[j].to, ox, oy) : box_share(l->orig, before[j].orig, ox, oy);
            if (s >= best_share) { best = j; best_share = s; }
        }
        if (best < 0) continue;
        used[best] = true;
        l->takes = before[best].id;
        if (revise) continue;
        const struct line *b = &before[best];
        int f[4] = {1 << 30, 1 << 30, -1, -1};
        for (int y = b->to[1] - 1; y <= b->to[3] + 1; y++)
            for (int x = b->to[0] - 1; x <= b->to[2] + 1; x++) {
                int qx = x + ox, qy = y + oy;
                if (x < 0 || y < 0 || x >= (int)w || y >= h || qx < 0 || qy < 0 || qx >= (int)w || qy >= h) continue;
                size_t p = (size_t)y * w + x, q = (size_t)qy * w + qx;
                if (line_at[q] && line_at[q] != k + 1) continue;  /* another line's */
                morph_from[q] = prev_at[p] == best + 1 ? prev_to[p] : (prev_to[p] < 8 ? 8 : prev_to[p]);
                memcpy(morph_cfrom + q * 3, prev_cto + p * 3, 3);
                if (morph_from[q] < 0) grow(f, qx, qy);
            }
        if (f[2] >= 0) memcpy(l->from, f, sizeof f);
        else l->takes = 0;
    }
}

/* The lines of a plane of line numbers (`p`, uint16 per pixel; NULL: none), with their boxes
 * from the roles. A line already on screen in the overlay before keeps its state: it does not
 * morph in again when the server redraws the text. */
static void read_lines(const uint8_t *p, size_t n, unsigned w, bool revise, bool planes, bool scrolled, int was_x,
                       int was_y) {
    struct line before[MAX_LINES];
    int before_n = ov.visible ? line_n : 0;
    memcpy(before, lines, sizeof before);
    line_n = 0;
    keep_on = false;
    if (!p) return;
    line_at = realloc(line_at, n);
    for (size_t i = 0; i < n; i++) {
        uint16_t id = (uint16_t)(p[2 * i] | p[2 * i + 1] << 8);
        int k = 0;
        if (id) {
            while (k < line_n && lines[k].id != id) k++;
            if (k == line_n && line_n < MAX_LINES) {
                struct line l = {id, {1 << 30, 1 << 30, -1, -1}, {1 << 30, 1 << 30, -1, -1}, {1 << 30, 1 << 30, -1, -1},
                                 LINE_HIDDEN, 0, 0};
                for (int j = 0; j < before_n; j++)
                    if (before[j].id == id) { l.state = before[j].state; l.age = before[j].age; }
                lines[line_n++] = l;
            }
        }
        line_at[i] = id && k < line_n ? (uint8_t)(k + 1) : 0;
        if (!line_at[i]) continue;
        int x = (int)(i % w), y = (int)(i / w);
        if (revise || overlay_role[i] & (ROLE_HOLE | ROLE_GUARD)) grow(lines[k].orig, x, y);
        if (revise ? morph_from && morph_from[i] < 0 : (overlay_role[i] & ROLE_GUARD) != 0) grow(lines[k].from, x, y);
        if (overlay_role[i] & ROLE_TEXT) grow(lines[k].to, x, y);
    }
    /* The same scrolling text drawn again (the server redraws it as lines come in): the lines
     * shown on the last frame and in the new overlay say where it must be placed for them not to
     * move (the median of their translations' moves: the server reads each line's place a pixel
     * off now and then). track_scroll takes that shift when the ink nearly agrees. */
    if (scrolled) keep_shift(before, before_n, was_x, was_y);
    if (planes) take_over(before, before_n, n, w, revise, scrolled, was_x, was_y);
}
/* Where box `b`'s glass starts (box_from): the server grows a box past its original text where
 * the translation is wider or taller (erase.cover), so on each side the translation's pixels reach
 * past the original's by more than the glass's margin, it starts at the original's extent and
 * the margin; elsewhere, at the box's edge. */
static void glass_start(uint32_t b, unsigned w) {
    int o[4] = {1 << 30, 1 << 30, -1, -1}, t[4] = {1 << 30, 1 << 30, -1, -1};
    for (uint32_t y = box[b][1]; y < box[b][3]; y++)
        for (uint32_t x = box[b][0]; x < box[b][2]; x++) {
            uint8_t r = overlay_role[(size_t)y * w + x];
            if (r & ROLE_HOLE) grow(o, (int)x, (int)y);
            if (r & ROLE_TEXT) grow(t, (int)x, (int)y);
        }
    for (int k = 0; k < 4; k++) box_from[b][k] = (int)box[b][k];
    if (o[2] < 0 || t[2] < 0) return;
    if (t[0] < o[0] - GLASS_PAD && o[0] - GLASS_PAD > box_from[b][0]) box_from[b][0] = o[0] - GLASS_PAD;
    if (t[1] < o[1] - GLASS_PAD && o[1] - GLASS_PAD > box_from[b][1]) box_from[b][1] = o[1] - GLASS_PAD;
    if (t[2] > o[2] + GLASS_PAD && o[2] + 1 + GLASS_PAD < box_from[b][2]) box_from[b][2] = o[2] + 1 + GLASS_PAD;
    if (t[3] > o[3] + GLASS_PAD && o[3] + 1 + GLASS_PAD < box_from[b][3]) box_from[b][3] = o[3] + 1 + GLASS_PAD;
}

/* Whether a line's glass and other pixels show: from when it starts coming in to when it has
 * melted away. */
static bool line_drawn(int k) {
    int s = lines[k].state;
    return s == LINE_APPEARING || s == LINE_SHOWN || s == LINE_LEAVING;
}

#ifdef _WIN32
/* On Windows the overlay file is read by a thread of its own, never on RetroArch's: the antivirus
 * scans a file written since its last open when it is opened again, 10 to 30 ms, and Windows
 * cannot replace a file that is open or mapped while the server renames each overlay over the
 * last. The thread opens the file every few milliseconds, reads its header, reads it whole when
 * its version changed and closes it at once (the server tries its rename again if it falls in
 * between); the frame takes the newest copy. */
static SRWLOCK overlay_lock = SRWLOCK_INIT;
static uint8_t *overlay_next;            /* a whole copy read by the thread, not taken yet */
static size_t overlay_next_len;
static struct overlay_header overlay_head; /* the file's header as last read */
static HANDLE overlay_thread;
static volatile LONG overlay_stop;

static DWORD WINAPI overlay_reader(LPVOID path) {
    uint32_t read_version = 0;
    bool have = false;
    while (!overlay_stop) {
        HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (f != INVALID_HANDLE_VALUE) {
            LARGE_INTEGER size;
            struct overlay_header h;
            DWORD got = 0;
            bool ok = GetFileSizeEx(f, &size) && size.QuadPart >= (LONGLONG)sizeof h && size.QuadPart < (1LL << 31)
                      && ReadFile(f, &h, sizeof h, &got, NULL) && got == sizeof h;
            uint8_t *b = NULL;
            size_t n = ok ? (size_t)size.QuadPart : 0;
            if (ok && (!have || h.version != read_version) && (b = malloc(n))) {
                memcpy(b, &h, sizeof h);
                if (!ReadFile(f, b + sizeof h, (DWORD)(n - sizeof h), &got, NULL) || got != n - sizeof h) { free(b); b = NULL; }
            }
            CloseHandle(f);
            if (ok) {
                AcquireSRWLockExclusive(&overlay_lock);
                overlay_head = h;
                if (b) { free(overlay_next); overlay_next = b; overlay_next_len = n; read_version = h.version; have = true; }
                ReleaseSRWLockExclusive(&overlay_lock);
            }
        }
        Sleep(4);
    }
    return 0;
}

static void stop_overlay_reader(void) {
    if (!overlay_thread) return;
    overlay_stop = 1;
    WaitForSingleObject(overlay_thread, INFINITE);  /* before RetroArch unloads this DLL */
    CloseHandle(overlay_thread);
    overlay_thread = NULL;
    overlay_stop = 0;
}
#endif

/* Bring overlay_map and overlay_len up to date with the overlay file; false without one. */
static bool read_overlay_file(const char *path) {
    if (net_on) return net_overlay_take();  /* over HTTP: the overlay comes from the down thread */
#ifdef _WIN32
    if (!overlay_thread) overlay_thread = CreateThread(NULL, 0, overlay_reader, (LPVOID)path, 0, NULL);
    if (!TryAcquireSRWLockExclusive(&overlay_lock)) return overlay_len > 0;  /* the thread is handing over: next frame */
    if (overlay_next) {
        free(overlay_map);
        overlay_map = overlay_next; overlay_len = overlay_next_len; overlay_next = NULL;
        if (pace_now) pace_now->flags |= PACE_REMAP;
    } else if (overlay_len && overlay_head.version == ((struct overlay_header *)overlay_map)->version) {
        memcpy(overlay_map, &overlay_head, sizeof overlay_head);  /* automatic mode's bit, flipped in place */
    }
    ReleaseSRWLockExclusive(&overlay_lock);
    return overlay_len > 0;
#else
    struct stat st, named;
    /* The server writes each overlay into a new file renamed over the old one: follow the name. */
    if (overlay_fd >= 0 && !stat(path, &named) && !fstat(overlay_fd, &st) && named.st_ino != st.st_ino) {
        if (overlay_map) munmap(overlay_map, overlay_len);
        overlay_map = NULL; overlay_len = 0;
        close(overlay_fd); overlay_fd = -1;
    }
    if (overlay_fd < 0) {
        overlay_fd = open(path, O_RDONLY);
        if (overlay_fd < 0) return false;
    }
    if (fstat(overlay_fd, &st) || (size_t)st.st_size < sizeof(struct overlay_header)) return false;
    if ((size_t)st.st_size != overlay_len) {
        if (overlay_map) munmap(overlay_map, overlay_len);
        if (pace_now) pace_now->flags |= PACE_REMAP;
        overlay_len = st.st_size;
        overlay_map = mmap(NULL, overlay_len, PROT_READ, MAP_SHARED, overlay_fd, 0);
        if (overlay_map == MAP_FAILED) { overlay_map = NULL; overlay_len = 0; return false; }
    }
    return true;
#endif
}

#include "indicator.h"
#include "sheet.h"

/* Read the overlay file and copy the overlay when its version changed. */
static void refresh_overlay(void) {
    if (net_on) {  /* what the network threads have to tell the player, said by the indicator */
        int e = net_take_event();
        if (e) indicator_event(e == NET_EV_REFUSED ? IND_ERR_FAIL : IND_ERR_NET);
    }
    if (!read_overlay_file(overlay_path())) return;
    struct overlay_header h;
    memcpy(&h, overlay_map, sizeof h);
    if (memcmp(h.magic, "PLMPSST2", 8)) return;
    indicator_read(h.morph);  /* read on every frame: the server flips its bits in place */
    if (h.version == overlay_version) return;
    overlay_version = h.version;
    if (pace_now) pace_now->flags |= PACE_NEW_OVERLAY;
    if (!h.visible) {  /* keep what is drawn, to fade it out */
        if (ov.visible && h.fade_out && !leaving) { leaving = true; age = 0; ov.fade_out = h.fade_out; }
        else if (!leaving) ov.visible = 0;
        return;
    }
    size_t n = (size_t)h.width * h.height;
    if (h.boxes > MAX_BOXES || overlay_len < sizeof h + (size_t)h.boxes * 16
        + n * ((h.morph & 1 ? 15 : 5) + (h.morph & 2 ? 3 : 0) + (h.morph & 16 ? 2 : 0))) return;
    const uint8_t *p = overlay_map + sizeof h;
    memcpy(box, p, (size_t)h.boxes * 16); p += (size_t)h.boxes * 16;
    overlay_px = realloc(overlay_px, n * 4); memcpy(overlay_px, p, n * 4); p += n * 4;
    overlay_role = realloc(overlay_role, n); memcpy(overlay_role, p, n); p += n;
    morph_on = false;
    bool scrolled = ov.visible && !leaving && scroll_on && scroll_found && (h.morph & 8);  /* the same text, followed */
    int was_x = sx, was_y = sy;
    /* The translation shapes of the lines shown, for a line that takes one's place (take_over). */
    prev_n = 0;
    if (ov.visible && !leaving && line_n && (ov.morph & 1) && line_at && (size_t)ov.width * ov.height == n) {
        prev_to = realloc(prev_to, n * 2); memcpy(prev_to, morph_to, n * 2);
        prev_cto = realloc(prev_cto, n * 3); memcpy(prev_cto, morph_cto, n * 3);
        prev_at = realloc(prev_at, n); memcpy(prev_at, line_at, n);
        prev_n = n;
    }
    scroll_on = (h.morph & 8) != 0; scroll_found = false; sx = sy = 0;
    if (h.morph & 1) {  /* two int16 distance planes, then two RGB colour planes */
        morph_from = realloc(morph_from, n * 2); memcpy(morph_from, p, n * 2);
        morph_to = realloc(morph_to, n * 2); memcpy(morph_to, p + n * 2, n * 2);
        morph_cfrom = realloc(morph_cfrom, n * 3); memcpy(morph_cfrom, p + n * 4, n * 3);
        morph_cto = realloc(morph_cto, n * 3); memcpy(morph_cto, p + n * 7, n * 3);
        int fb[4] = {(int)h.width, (int)h.height, -1, -1}, tb[4] = {(int)h.width, (int)h.height, -1, -1};
        for (size_t i = 0; i < n; i++) {
            int x = (int)(i % h.width), y = (int)(i / h.width);
            for (int s = 0; s < 2; s++) {
                int *b = s ? tb : fb;
                if ((s ? morph_to : morph_from)[i] >= 0) continue;
                if (x < b[0]) b[0] = x;
                if (y < b[1]) b[1] = y;
                if (x > b[2]) b[2] = x;
                if (y > b[3]) b[3] = y;
            }
        }
        morph_on = fb[2] >= 0 && tb[2] >= 0 && !scroll_on && !(h.morph & 16);
        for (int k = 0; k < 4; k++) { from_box[k] = fb[k]; to_box[k] = tb[k]; }
        p += n * 10;
    }
    /* The frame read: the translation's colours are those of its ink then, so the guard's
     * colours are taken from it, not from the frame the overlay arrives on (a fade may have
     * gone on meanwhile, while the translation was made). */
    if (h.morph & 2) { ref_px = realloc(ref_px, n * 3); memcpy(ref_px, p, n * 3); p += n * 3; }
    else { free(ref_px); ref_px = NULL; }
    read_lines(h.morph & 16 ? p : NULL, n, h.width, (h.morph & 33) == 33, (h.morph & 1) != 0, scrolled, was_x, was_y);
    guard_n = 0;
    for (size_t i = 0; i < n; i++) guard_n += (overlay_role[i] & ROLE_GUARD) != 0;
    guard_at = realloc(guard_at, (guard_n + 1) * sizeof *guard_at);
    guard_ref = realloc(guard_ref, (guard_n + 1) * 3);
    guard_soft = realloc(guard_soft, (guard_n + 1) * 3 * sizeof *guard_soft);
    guard_now = realloc(guard_now, (guard_n + 1) * 6 * sizeof *guard_now);
    guard_on = realloc(guard_on, guard_n + 1);
    for (size_t i = 0, j = 0; i < n; i++) if (overlay_role[i] & ROLE_GUARD) guard_at[j++] = (uint32_t)i;
    guard_band = realloc(guard_band, (guard_n + 1) * sizeof *guard_band);
    band_n = 0;
    for (size_t j = 0; j < guard_n; j++) {  /* offsets ascend: rows do too */
        uint32_t row = guard_at[j] / h.width, last = j ? guard_at[j - 1] / h.width : 0;
        if (j == 0 || (row > last + 1 && band_n < UINT16_MAX)) band_n++;
        guard_band[j] = (uint16_t)(band_n - 1);
    }
    ring_n = 0;
    for (size_t i = 0; i < n; i++) ring_n += (overlay_role[i] & (ROLE_HOLE | ROLE_GUARD)) == ROLE_HOLE;
    ring_at = realloc(ring_at, (ring_n + 1) * sizeof *ring_at);
    for (size_t i = 0, j = 0; i < n; i++)
        if ((overlay_role[i] & (ROLE_HOLE | ROLE_GUARD)) == ROLE_HOLE) ring_at[j++] = (uint32_t)i;
    for (uint32_t b = 0; b < h.boxes; b++) {  /* boxes stay inside the frame */
        if (box[b][2] > h.width) box[b][2] = h.width;
        if (box[b][3] > h.height) box[b][3] = h.height;
    }
    ov = h;
    for (uint32_t b = 0; b < h.boxes; b++) {  /* a box of glass belongs to the line at its centre */
        size_t c = (size_t)((box[b][1] + box[b][3]) / 2) * h.width + (box[b][0] + box[b][2]) / 2;
        box_line[b] = line_n && c < n ? (int8_t)(line_at[c] - 1) : -1;
        glass_start(b, h.width);
        if (box_line[b] >= 0 && lines[box_line[b]].takes && (h.morph & 33) != 33)  /* its glass is there already */
            for (int k = 0; k < 4; k++) box_from[b][k] = (int)box[b][k];
    }
    guard_armed = false;  /* taken from the next frame */
    for (int k = 0; k < 3; k++) for (int v = 0; v < 256; v++) tone[k][v] = (uint8_t)v;
    age = 0; leaving = false;
}

enum { TEXT_SAME, TEXT_GONE, TEXT_CHANGED };

/* The current frame's colour at overlay pixel `i`, moved by the text's shift (none unless the
 * overlay scrolls); false off the frame. */
static bool read_moved(uint32_t i, unsigned w, size_t pitch, uint8_t c[3]) {
    int x = (int)(i % w) + sx, y = (int)(i / w) + sy;
    if (x < 0 || y < 0 || x >= (int)w || y >= (int)last_h) return false;
    frost_unpack(pixel_format, raw + (size_t)y * pitch, (unsigned)x, c);
    return true;
}

/* The mean colour of the 3x3 pixels around overlay pixel `i` of the current frame, moved as
 * `read_moved` does (the frame's edge repeated past it); false when `i` itself is off the frame.
 * Text in video (a PC-FX game's intro) has ink whose brightness varies by a third from pixel to
 * pixel and from frame to frame, the background still: its strokes, a pixel or two wide, cannot
 * be thinned to a steady core, but over 3x3 pixels the noise averages out and the strokes stay.
 * The mean alone would see the ink typed out beside the guard (a dialogue going on): a pixel
 * changed only when it is off both as it is and as its mean. */
static bool read_soft(uint32_t i, unsigned w, size_t pitch, float c[3]) {
    int x = (int)(i % w) + sx, y = (int)(i / w) + sy;
    if (x < 0 || y < 0 || x >= (int)w || y >= (int)last_h) return false;
    c[0] = c[1] = c[2] = 0;
    for (int dy = -1; dy <= 1; dy++) {
        int yy = y + dy < 0 ? 0 : y + dy >= (int)last_h ? (int)last_h - 1 : y + dy;
        for (int dx = -1; dx <= 1; dx++) {
            int xx = x + dx < 0 ? 0 : x + dx >= (int)w ? (int)w - 1 : x + dx;
            uint8_t p[3];
            frost_unpack(pixel_format, raw + (size_t)yy * pitch, (unsigned)xx, p);
            for (int k = 0; k < 3; k++) c[k] += p[k];
        }
    }
    for (int k = 0; k < 3; k++) c[k] /= 9;
    return true;
}

/* The same in the frame the translation was made from. */
static void ref_soft(uint32_t i, float c[3]) {
    int x = (int)(i % ov.width), y = (int)(i / ov.width);
    c[0] = c[1] = c[2] = 0;
    for (int dy = -1; dy <= 1; dy++) {
        int yy = y + dy < 0 ? 0 : y + dy >= (int)ov.height ? (int)ov.height - 1 : y + dy;
        for (int dx = -1; dx <= 1; dx++) {
            int xx = x + dx < 0 ? 0 : x + dx >= (int)ov.width ? (int)ov.width - 1 : x + dx;
            for (int k = 0; k < 3; k++) c[k] += ref_px[((size_t)yy * ov.width + xx) * 3 + k];
        }
    }
    for (int k = 0; k < 3; k++) c[k] /= 9;
}

/* Mean of R + G + B over a list of pixels of the current frame (those still on it). */
static float mean_sum(const uint32_t *at, size_t n, unsigned w, size_t pitch) {
    size_t sum = 0, in = 0;
    for (size_t j = 0; j < n; j++) {
        uint8_t c[3];
        if (!read_moved(at[j], w, pitch, c)) continue;
        sum += c[0] + c[1] + c[2];
        in++;
    }
    return in ? (float)sum / in : 0;
}

/* What became of the original text since the overlay came, from its ink (the guard pixels,
 * whose colours are taken on the first frame, as they are and as the mean of their 3x3:
 * `read_soft`). The translation follows whatever the game does to that ink: per channel, the
 * ink's colour now is fitted as its colour then times a factor (or, for a dark channel, plus an
 * offset), which covers fades to black or white, tints and flashes, and `tone` maps the
 * translation's colours the same way. If more than a tenth of the ink does not follow that fit,
 * on its pixels and on their means both, other text took its place: TEXT_CHANGED, and `tone`
 * keeps its last values. If the ink follows but no longer stands out from the pixels around it
 * (under 15% of its contrast then), the text cannot be seen any more: TEXT_GONE. */
static float ref_mean_sum(const uint32_t *at, size_t n) {
    size_t sum = 0;
    for (size_t j = 0; j < n; j++) sum += ref_px[at[j] * 3] + ref_px[at[j] * 3 + 1] + ref_px[at[j] * 3 + 2];
    return n ? (float)sum / n : 0;
}

/* A key as PALIMPSEST_KEY_* gives it: modifiers ("shift+", "ctrl+", "alt+", "meta+"), then "f1" to
 * "f15", a single character (a letter, a figure) or "none". */
static struct key parse_key(const char *s, const char *fallback) {
    struct key k = {0};
    if (!s || !*s) s = fallback;
    static const struct { const char *name; uint16_t mod; } MODS[] = {
        {"shift+", RETROKMOD_SHIFT}, {"ctrl+", RETROKMOD_CTRL}, {"alt+", RETROKMOD_ALT}, {"meta+", RETROKMOD_META}};
    for (bool again = true; again;) {
        again = false;
        for (size_t i = 0; i < sizeof MODS / sizeof *MODS; i++)
            if (!strncasecmp(s, MODS[i].name, strlen(MODS[i].name))) { k.mod |= MODS[i].mod; s += strlen(MODS[i].name); again = true; }
    }
    if (tolower((unsigned char)s[0]) == 'f' && isdigit((unsigned char)s[1])) {
        int n = atoi(s + 1);
        if (n >= 1 && n <= 15) k.code = RETROK_F1 + n - 1;
    } else if (s[0] && !s[1] && s[0] > ' ' && s[0] < 127) {
        k.code = (unsigned)tolower((unsigned char)s[0]);  /* RETROK_* are lower-case ASCII there */
    }
    return k;  /* "none", or what cannot be read: code 0, never pressed */
}

/* Map the file of key presses, keeping the counts it has: the server compares them with the last
 * it read, so a restarted core must not count from 0 again. */
static void open_keys(void) {
    char name[1040];
    snprintf(name, sizeof name, "%s-keys", overlay_path());
    bool kept;
    keys_map = (struct keys_header *)map_channel(CH_KEYS, name, sizeof(struct keys_header), &kept);
    if (!keys_map) return;
    if (!kept || memcmp(keys_map->magic, "PLMPKEY1", 8)) {
        memset(keys_map, 0, sizeof *keys_map);
        memcpy(keys_map->magic, "PLMPKEY1", 8);
    }
    memcpy(keys_map->game, game_name, sizeof keys_map->game);
    memcpy(keys_map->path, game_path, sizeof keys_map->path);
}

static struct key sheet_key;  /* opens the cheat sheet, its next page: the core's alone, not counted */

/* RetroArch's key events: a press of one of our keys (its modifiers exactly, held keys not
 * repeated) is counted; every event goes on to the wrapped core. */
static void key_event(bool down, unsigned code, uint32_t character, uint16_t mod) {
    uint16_t mods = mod & (RETROKMOD_SHIFT | RETROKMOD_CTRL | RETROKMOD_ALT | RETROKMOD_META);
    for (int i = 0; i < KEYS; i++) {
        struct key *k = &keys[i];
        if (!k->code || code != k->code) continue;
        if (!down) { k->held = false; continue; }
        if (k->held || mods != k->mod) continue;
        k->held = true;
        if (keys_map) __atomic_add_fetch(i == KEY_VOICE ? &keys_map->voice : &keys_map->presses[i], 1, __ATOMIC_RELEASE);
    }
    if (sheet_key.code && code == sheet_key.code) {
        if (!down) sheet_key.held = false;
        else if (!sheet_key.held && mods == sheet_key.mod) { sheet_key.held = true; sheet_page++; }
    }
    pad_key(down, code, mods);
    if (core_key) core_key(down, code, character, mod);
}

/* Our keys, and the callback that catches them, once the game is loaded. */
static void listen_keys(const struct retro_game_info *g) {
    net_setup();  /* the files over HTTP or not, before any channel is opened */
    const char *base = g && g->path ? g->path : "";
    for (const char *c = base; *c; c++)
        if (*c == '/' || *c == '\\') base = c + 1;
    snprintf(game_name, sizeof game_name, "%s", base);
    snprintf(game_path, sizeof game_path, "%s", g && g->path ? g->path : "");
    char *dot = strrchr(game_name, '.');
    if (dot && dot != game_name) *dot = 0;
    keys[KEY_AUTO] = parse_key(getenv("PALIMPSEST_KEY_AUTO"), "none");  /* F12 is the gesture key now */
    keys[KEY_TRANSLATE] = parse_key(getenv("PALIMPSEST_KEY_TRANSLATE"), "shift+f12");
    keys[KEY_VOICE] = parse_key(getenv("PALIMPSEST_KEY_VOICE"), "shift+f10");
    sheet_key = parse_key(getenv("PALIMPSEST_KEY_SHEET"), "shift+f11");  /* the cheat sheet (sheet.h) */
    if (!keys_map) open_keys();
    else {
        memcpy(keys_map->game, game_name, sizeof keys_map->game);
        memcpy(keys_map->path, game_path, sizeof keys_map->path);
    }
    pad_start();
    struct retro_keyboard_callback cb = { key_event };
    frontend_env(RETRO_ENVIRONMENT_SET_KEYBOARD_CALLBACK, &cb);
}

static int by_value(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return x < y ? -1 : x > y;
}

/* Whether the ink's colours, as armed, are compressed video's (frames.on_video): many of them,
 * one to a few pixels each, where drawn text has one to a few colours whatever lies behind it. */
static bool judge_video(void) {
    if (guard_n < VIDEO_PIXELS) return false;
    uint32_t *c = malloc(guard_n * sizeof *c);
    if (!c) return false;
    for (size_t j = 0; j < guard_n; j++)
        c[j] = (uint32_t)guard_ref[j * 3] << 16 | (uint32_t)guard_ref[j * 3 + 1] << 8 | guard_ref[j * 3 + 2];
    qsort(c, guard_n, sizeof *c, by_value);
    size_t distinct = 1;
    for (size_t j = 1; j < guard_n; j++) distinct += c[j] != c[j - 1];
    free(c);
    return distinct >= VIDEO_COLOURS * guard_n;
}

/* The ink's colours and contrast from the frame the translation was made from. */
static void arm_from_ref(void) {
    for (size_t j = 0; j < guard_n; j++) {
        memcpy(guard_ref + j * 3, ref_px + guard_at[j] * 3, 3);
        ref_soft(guard_at[j], guard_soft + j * 3);
    }
    contrast_ref = fabsf(ref_mean_sum(guard_at, guard_n) - ref_mean_sum(ring_at, ring_n));
    guard_video = judge_video();
    guard_armed = true;
}

static int guard_check(unsigned w, size_t pitch) {
    if (!guard_armed && ref_px) arm_from_ref();
    if (!guard_armed) {
        for (size_t j = 0; j < guard_n; j++) {
            if (!read_moved(guard_at[j], w, pitch, guard_ref + j * 3)) memset(guard_ref + j * 3, 0, 3);
            if (!read_soft(guard_at[j], w, pitch, guard_soft + j * 3)) memset(guard_soft + j * 3, 0, 3 * sizeof *guard_soft);
        }
        contrast_ref = fabsf(mean_sum(guard_at, guard_n, w, pitch) - mean_sum(ring_at, ring_n, w, pitch));
        guard_video = judge_video();
        guard_armed = true;
        return TEXT_SAME;
    }
    double now_sum[3] = {0, 0, 0}, ref_sum[3] = {0, 0, 0};
    size_t in = 0;  /* ink still on the frame: scrolling text leaves it line by line */
    for (size_t j = 0; j < guard_n; j++) {
        float *c = guard_now + j * 6;  /* the pixel, then the mean of its 3x3 */
        uint8_t px[3];
        if (!(guard_on[j] = read_moved(guard_at[j], w, pitch, px))) continue;
        read_soft(guard_at[j], w, pitch, c + 3);
        for (int k = 0; k < 3; k++) { c[k] = px[k]; now_sum[k] += px[k]; ref_sum[k] += guard_ref[j * 3 + k]; }
        in++;
    }
    if (in * 10 < guard_n) return TEXT_GONE;
    float a[3], b[3];
    for (int k = 0; k < 3; k++) {
        double now_mean = now_sum[k] / in, ref_mean = ref_sum[k] / in;
        if (ref_mean > 32) { a[k] = (float)(now_mean / ref_mean); b[k] = 0; }
        else { a[k] = 1; b[k] = (float)(now_mean - ref_mean); }
    }
    /* The fit is made line by line, as above for the whole: one line whose colour pulses (the
     * choice a menu points at) keeps its text. It is made twice, on the pixels and on their
     * 3x3 means: a pixel is off when it is off in both (`SOFT_OFF`). */
    double *bsum = calloc(band_n * 13 + 1, sizeof *bsum);  /* per line: now, then, soft now, soft then, count */
    float *fit = malloc((band_n * 12 + 1) * sizeof *fit);   /* per line: gain, offset, soft gain, soft offset */
    if (!bsum || !fit) { free(bsum); free(fit); return TEXT_SAME; }
    for (size_t j = 0; j < guard_n; j++) {
        if (!guard_on[j]) continue;
        const float *c = guard_now + j * 6;
        double *t = bsum + guard_band[j] * 13;
        for (int k = 0; k < 3; k++) {
            t[k] += c[k]; t[3 + k] += guard_ref[j * 3 + k];
            t[6 + k] += c[3 + k]; t[9 + k] += guard_soft[j * 3 + k];
        }
        t[12]++;
    }
    for (size_t l = 0; l < band_n; l++) {
        double *t = bsum + l * 13;
        for (int s = 0; s < 2; s++)
            for (int k = 0; k < 3; k++) {
                double now_mean = t[12] ? t[s * 6 + k] / t[12] : 0, ref_mean = t[12] ? t[s * 6 + 3 + k] / t[12] : 0;
                float *f = fit + l * 12 + s * 6;
                if (ref_mean > 32) { f[k] = (float)(now_mean / ref_mean); f[3 + k] = 0; }
                else { f[k] = 1; f[3 + k] = (float)(now_mean - ref_mean); }
            }
    }
    size_t off = 0;
    for (size_t j = 0; j < guard_n; j++) {
        if (!guard_on[j]) continue;
        const float *c = guard_now + j * 6, *f = fit + guard_band[j] * 12;
        float d = 0, ds = 0;
        for (int k = 0; k < 3; k++) {
            d += fabsf(c[k] - (guard_ref[j * 3 + k] * f[k] + f[3 + k]));
            ds += fabsf(c[3 + k] - (guard_soft[j * 3 + k] * f[6 + k] + f[9 + k]));
        }
        off += d > 48 && ds > SOFT_OFF;
    }
    free(bsum);
    free(fit);
    guard_off = (float)off / in;
    if (off > (guard_video ? VIDEO_CHANGED : 0.1f) * in) return TEXT_CHANGED;
    for (int k = 0; k < 3; k++)
        for (int v = 0; v < 256; v++) {
            float t = v * a[k] + b[k];
            tone[k][v] = (uint8_t)(t <= 0 ? 0 : t >= 255 ? 255 : t + 0.5f);
        }
    float contrast = fabsf(mean_sum(guard_at, guard_n, w, pitch) - mean_sum(ring_at, ring_n, w, pitch));
    guard_contrast = contrast_ref > 0 ? contrast / contrast_ref : 1;
    if (contrast_ref > 0 && contrast < 0.15f * contrast_ref) return TEXT_GONE;
    return TEXT_SAME;
}

/* The share of a sample of the original's ink pixels that have their colours from the frame read
 * at the shift (x, y), or -1 with fewer than 8 of them on the frame. */
static float scroll_score(int x, int y, size_t step, unsigned w, size_t pitch) {
    int ox = sx, oy = sy;
    sx = x; sy = y;
    size_t in = 0, hit = 0;
    for (size_t j = 0; j < guard_n; j += step) {
        uint8_t c[3];
        if (!read_moved(guard_at[j], w, pitch, c)) continue;
        in++;
        const uint8_t *g = guard_ref + j * 3;
        hit += abs(c[0] - g[0]) + abs(c[1] - g[1]) + abs(c[2] - g[2]) <= 48;
    }
    sx = ox; sy = oy;
    return in < 8 ? -1 : (float)hit / in;
}

/* Where the original's ink is now, for an overlay that scrolls: the shift, within SCROLL_FAR
 * pixels of where it was drawn when the overlay arrived and SCROLL_STEP pixels of the last one
 * after, at which most of a sample of its pixels have their colours from the frame read; the
 * smallest move wins a tie. A new overlay of the text followed takes the shift that keeps its
 * lines where they were shown when that one matches within SCROLL_KEEP of the best: a redraw
 * does not move what the player reads. False when no shift holds SCROLL_HOLD of them: the text
 * is lost. */
static bool track_scroll(unsigned w, size_t pitch) {
    size_t step = guard_n / SCROLL_SAMPLES + 1;
    int r = scroll_found ? SCROLL_STEP : SCROLL_FAR, ox = sx, oy = sy;
    float best = -1;
    int bx = sx, by = sy, bmove = 0;
    for (int dy = -r; dy <= r; dy++)
        for (int dx = -r; dx <= r; dx++) {
            float score = scroll_score(ox + dx, oy + dy, step, w, pitch);
            int move = abs(dx) + abs(dy);
            if (score < 0) continue;
            if (score > best || (score == best && move < bmove)) { best = score; bx = ox + dx; by = oy + dy; bmove = move; }
        }
    if (!scroll_found && keep_on) {
        float kept = scroll_score(keep_x, keep_y, step, w, pitch);
        if (kept >= SCROLL_HOLD && kept >= best - SCROLL_KEEP) { best = kept; bx = keep_x; by = keep_y; }
    }
    keep_on = false;
    if (best < SCROLL_HOLD) { sx = ox; sy = oy; return false; }
    sx = bx; sy = by;
    scroll_found = true;
    return true;
}

/* How far the overlay has come, 0 to 1, rising linearly as it appears and falling as it goes:
 * the glass's blur radius, like a knob turned up. */
static float glass_shown(void) {
    if (leaving) return age >= ov.fade_out ? 0 : 1 - (float)(age + 1) / (ov.fade_out + 1);
    if (!ov.fade_in || age + 1 >= ov.fade_in) return 1;
    return (float)(age + 1) / ov.fade_in;
}

/* How much of the text shows: it fades in over the last `text_in` frames of the glass's. */
static float text_shown(void) {
    if (leaving) return glass_shown();
    if (!ov.fade_in || age + 1 >= ov.fade_in) return 1;
    int frames = ov.text_in ? (int)ov.text_in : 1;
    float t = (float)((int)age + 1 - ((int)ov.fade_in - frames)) / frames;
    return t <= 0 ? 0 : t >= 1 ? 1 : t;
}

static int reserve_crop(size_t n) {
    if (n <= crop_cap) return 1;
    free(crop); free(glass); free(hole_crop); free(mixed);
    crop = malloc(n * 3); glass = malloc(n * 3); hole_crop = malloc(n); mixed = malloc(n * 3);
    crop_cap = crop && glass && hole_crop && mixed ? n : 0;
    return crop_cap != 0;
}

/* How much glass a pixel `dx`, `dy` pixels outside its box gets: 1 inside, down to 0 at
 * `feather` pixels away, smoothly, with round corners. */
static float feathered(int dx, int dy) {
    if (dx <= 0 && dy <= 0) return 1;
    if (!ov.feather) return 0;
    float d = sqrtf((float)(dx > 0 ? dx * dx : 0) + (float)(dy > 0 ? dy * dy : 0)) / (ov.feather + 1);
    if (d >= 1) return 0;
    return 1 - d * d * (3 - 2 * d);
}

/* How far box `b`'s glass has grown from where it starts (box_from) to the whole box, 0 to 1: with
 * the morph, as the original's shape slides to the translation's (its line's, for a box of a
 * line) and back as the translation melts away; else whole. */
static float glass_grown(uint32_t b) {
    if (box_line[b] >= 0) {
        const struct line *l = &lines[box_line[b]];
        if (l->state == LINE_APPEARING) return (float)l->age / (LINE_MORPH - 1);
        if (l->state == LINE_LEAVING) return 1 - (float)(l->age + 1) / (LINE_MELT + 1);
        return 1;
    }
    if (morph_on && !leaving && ov.fade_in && age + 1 < ov.fade_in) return (float)age / (ov.fade_in - 1);
    if (morph_on && leaving) return 1 - (float)(age + 1) / (ov.fade_out + 1);
    return 1;
}

/* Box `b`'s glass on this frame, x0 y0 x1 y1, before the text's shift: from where it starts to
 * the whole box, as far as it has grown. */
static void glass_box(uint32_t b, int *g) {
    float p = glass_grown(b);
    for (int k = 0; k < 4; k++) g[k] = box_from[b][k] + (int)lroundf(((int)box[b][k] - box_from[b][k]) * p);
}

/* Frosted glass of the current frame in each box and its feathered edge. While it appears
 * (`e` below 1) the glass is not faded in: its blur radius grows with `e`, and the original
 * text melts into it, its pixels going from the frame's to the full glass's as the radius
 * grows, so at the end nothing of it is left. A box grown over a translation larger than its
 * original grows with the morph (glass_grown). */
static void draw_glass(uint8_t *dst, unsigned w, unsigned h, size_t pitch, float e) {
    for (uint32_t b = 0; b < ov.boxes; b++) {
        int g[4];
        glass_box(b, g);
        int mx0 = g[0] + sx, my0 = g[1] + sy, mx1 = g[2] + sx, my1 = g[3] + sy;
        unsigned bx0 = mx0 < 0 ? 0 : (unsigned)mx0, by0 = my0 < 0 ? 0 : (unsigned)my0;
        unsigned bx1 = mx1 < 0 ? 0 : mx1 > (int)w ? w : (unsigned)mx1, by1 = my1 < 0 ? 0 : my1 > (int)h ? h : (unsigned)my1;
        unsigned f = ov.feather;
        if (bx1 <= bx0 || by1 <= by0) continue;
        if (line_n && box_line[b] >= 0 && !line_drawn(box_line[b])) continue;
        unsigned x0 = bx0 > f ? bx0 - f : 0, y0 = by0 > f ? by0 - f : 0;
        unsigned x1 = bx1 + f < w ? bx1 + f : w, y1 = by1 + f < h ? by1 + f : h;
        int bw = x1 - x0, bh = y1 - y0;
        size_t n = (size_t)bw * bh;
        if (!reserve_crop(n)) return;
        for (int y = 0; y < bh; y++)
            for (int x = 0; x < bw; x++) {
                size_t i = (size_t)y * bw + x;
                frost_unpack(pixel_format, raw + (y0 + y) * pitch, x0 + x, crop + i * 3);
                int ux = (int)(x0 + x) - sx, uy = (int)(y0 + y) - sy;  /* where it was drawn */
                hole_crop[i] = ux < 0 || uy < 0 || ux >= (int)w || uy >= (int)h ? 0
                               : overlay_role[(size_t)uy * w + ux] & ROLE_HOLE;
            }
        frost_glass(&fw, crop, hole_crop, bw, bh, ov.sigma, glass);
        if (e < 1) {
            /* While a morph appears it draws the original's shape itself; going, the frame shows. */
            int m = morph_on && !leaving ? 256 : (int)(e * 256);
            for (size_t i = 0; i < n * 3; i++)
                mixed[i] = hole_crop[i / 3] ? (uint8_t)((crop[i] * (256 - m) + glass[i] * m) >> 8) : crop[i];
            if (ov.sigma * e >= 0.3f) frost_plain(&fw, mixed, bw, bh, ov.sigma * e, glass);
            else memcpy(glass, mixed, n * 3);
        }
        for (int y = 0; y < bh; y++)
            for (int x = 0; x < bw; x++) {
                size_t i = (size_t)y * bw + x;
                int gx = (int)(x0 + x), gy = (int)(y0 + y);
                int dx = gx < (int)bx0 ? (int)bx0 - gx : gx - ((int)bx1 - 1);
                int dy = gy < (int)by0 ? (int)by0 - gy : gy - ((int)by1 - 1);
                int a = (int)(feathered(dx, dy) * 256);
                if (!a) continue;
                /* The edge fades into what is drawn already, not into the game's frame: it may
                 * reach into a neighbouring box, whose glass hides text the frame still has. */
                uint8_t c[3], under[3];
                uint8_t *row = dst + (y0 + y) * pitch;
                if (a < 256) frost_unpack(pixel_format, row, x0 + x, under);
                for (int k = 0; k < 3; k++)
                    c[k] = a < 256 ? (uint8_t)((under[k] * (256 - a) + glass[i * 3 + k] * a) >> 8) : glass[i * 3 + k];
                frost_pack(pixel_format, row, x0 + x, c);
            }
    }
}

/* The RGBA pixels over the glass: the text by `t`, everything else (a flat fill, LaMa's
 * erase) by `e`. */
static void draw_pixels(uint8_t *dst, unsigned w, unsigned h, size_t pitch, float e, float t) {
    int ae = (int)(e * 256), at = (int)(t * 256);
    for (unsigned y = 0; y < h; y++) {
        int uy = (int)y - sy;  /* the overlay's row drawn here: moved with scrolling text */
        if (uy < 0 || uy >= (int)h) continue;
        const uint8_t *role = overlay_role + (size_t)uy * w;
        uint8_t *row = dst + y * pitch;
        for (unsigned x = 0; x < w; x++) {
            int ux = (int)x - sx;
            if (ux < 0 || ux >= (int)w) continue;
            const uint8_t *o = overlay_px + ((size_t)uy * w + ux) * 4;
            if (!o[3]) continue;
            if (line_n) {  /* a line's translation shows once it has come in; its morph draws it meanwhile */
                int k = line_at[(size_t)uy * w + ux] - 1;
                if (k >= 0 && (!line_drawn(k) || (lines[k].state != LINE_SHOWN && role[ux] & ROLE_TEXT))) continue;
            }
            int a = (o[3] * (role[ux] & ROLE_TEXT ? at : ae)) >> 8;
            if (!a) continue;
            uint8_t c[3];
            if (a < 255) {
                frost_unpack(pixel_format, row, x, c);
                for (int k = 0; k < 3; k++) c[k] = (uint8_t)((c[k] * (255 - a) + tone[k][o[k]] * a) / 255);
            } else {
                for (int k = 0; k < 3; k++) c[k] = tone[k][o[k]];
            }
            frost_pack(pixel_format, row, x, c);
        }
    }
}

/* The original text's shape morphing into the translation's, `t` from 0 to 1. The frame of the
 * shape slides from the original's bounding box to the translation's; each pixel in it reads
 * both shapes at the same relative place in their own boxes, and shows where the blend of the
 * two signed distances is inside, in the blend of the two colours. Strokes one or two pixels
 * wide rarely overlap, so halfway the blend is seldom inside: the shape is thickened, by up to
 * MORPH_SWELL pixels at the middle and not at all at either end. */
static void morph_shape(uint8_t *dst, unsigned w, unsigned h, size_t pitch, float t,
                        const int *from_box, const int *to_box, int dx, int dy) {
    float b[4];
    for (int k = 0; k < 4; k++) b[k] = from_box[k] + (to_box[k] - from_box[k]) * t;
    float bw = b[2] - b[0] + 1, bh = b[3] - b[1] + 1;
    float sw = (float)(from_box[2] - from_box[0] + 1), sh = (float)(from_box[3] - from_box[1] + 1);
    float tw = (float)(to_box[2] - to_box[0] + 1), th = (float)(to_box[3] - to_box[1] + 1);
    int a = (int)(t * 256);
    int swell = (int)(MORPH_SWELL * 8 * 256 * sinf(3.14159265f * t));
    for (int y = (int)b[1]; y <= (int)b[3]; y++)
        for (int x = (int)b[0]; x <= (int)b[2]; x++) {
            if (x < 0 || y < 0 || x >= (int)w || y >= (int)h) continue;
            float u = (x + 0.5f - b[0]) / bw, v = (y + 0.5f - b[1]) / bh;
            int fx = from_box[0] + (int)(u * sw), fy = from_box[1] + (int)(v * sh);
            int tx = to_box[0] + (int)(u * tw), ty = to_box[1] + (int)(v * th);
            size_t fi = (size_t)fy * w + fx, ti = (size_t)ty * w + tx;
            if (morph_from[fi] * (256 - a) + morph_to[ti] * a >= swell) continue;
            if (x + dx < 0 || y + dy < 0 || x + dx >= (int)w || y + dy >= (int)h) continue;
            uint8_t c[3];
            for (int k = 0; k < 3; k++)
                c[k] = tone[k][(morph_cfrom[fi * 3 + k] * (256 - a) + morph_cto[ti * 3 + k] * a) >> 8];
            frost_pack(pixel_format, dst + (y + dy) * pitch, (unsigned)(x + dx), c);
        }
}

static void draw_morph(uint8_t *dst, unsigned w, unsigned h, size_t pitch, float t) {
    morph_shape(dst, w, h, pitch, t, from_box, to_box, 0, 0);
}

/* The translation melting away, `t` from 0 to 1: its shape swells, by up to MELT_SWELL pixels,
 * then is eaten away from its edges, MELT_EAT pixels deep at the end, while its colour fades
 * into what is beneath near the end. */
static void melt_shape(uint8_t *dst, unsigned w, unsigned h, size_t pitch, float t, const int *to_box,
                       int dx, int dy, int only) {
    int limit = (int)(8 * (MELT_SWELL * sinf(3.14159265f * t) - MELT_EAT * t * t));
    int pad = (int)MELT_SWELL + 1, alpha = (int)((1 - t * t * t) * 256);
    for (int y = to_box[1] - pad; y <= to_box[3] + pad; y++)
        for (int x = to_box[0] - pad; x <= to_box[2] + pad; x++) {
            if (x < 0 || y < 0 || x >= (int)w || y >= (int)h) continue;
            if (x + dx < 0 || y + dy < 0 || x + dx >= (int)w || y + dy >= (int)h) continue;
            size_t i = (size_t)y * w + x;
            if (morph_to[i] >= limit) continue;
            if (only && line_at[i] && line_at[i] != only) continue;  /* another line's translation */
            uint8_t c[3];
            uint8_t *row = dst + (y + dy) * pitch;
            frost_unpack(pixel_format, row, (unsigned)(x + dx), c);
            for (int k = 0; k < 3; k++) c[k] = (uint8_t)((c[k] * (256 - alpha) + tone[k][morph_cto[i * 3 + k]] * alpha) >> 8);
            frost_pack(pixel_format, row, (unsigned)(x + dx), c);
        }
}

static void draw_melt(uint8_t *dst, unsigned w, unsigned h, size_t pitch, float t) {
    melt_shape(dst, w, h, pitch, t, to_box, 0, 0, 0);
}

/* Each line of a plane of line numbers, from frame to frame: it comes in once its original is
 * wholly on the screen (morphing in when there are morph planes) and goes as soon as it is not
 * (melting away). */
static void update_lines(unsigned w, unsigned h) {
    bool morph = (ov.morph & 1) != 0;
    for (int k = 0; k < line_n; k++) {
        struct line *l = &lines[k];
        bool inside = l->orig[2] >= 0 && l->orig[0] + sx >= LINE_EDGE && l->orig[1] + sy >= LINE_EDGE
                      && l->orig[2] + sx < (int)w - LINE_EDGE && l->orig[3] + sy < (int)h - LINE_EDGE;
        bool shapes = morph && l->from[2] >= 0 && l->to[2] >= 0;
        int was = l->state;
        switch (l->state) {
        case LINE_HIDDEN: case LINE_GONE:
            if (inside) l->state = shapes ? LINE_APPEARING : LINE_SHOWN;
            break;
        case LINE_APPEARING:
            if (!inside) l->state = LINE_LEAVING;
            else if (l->age + 1 >= LINE_MORPH) l->state = LINE_SHOWN;
            break;
        case LINE_SHOWN:
            if (!inside) l->state = shapes ? LINE_LEAVING : LINE_GONE;
            break;
        case LINE_LEAVING:
            if (l->age + 1 >= LINE_MELT) l->state = LINE_GONE;
            break;
        }
        l->age = l->state == was ? l->age + 1 : 0;
    }
}


static void draw(uint8_t *dst, unsigned w, unsigned h, size_t pitch) {
    if (!ov.visible || ov.width != w || ov.height != h || pad_peek()) return;  /* pad_peek: the original asked for */
    double t0 = now();
    unsigned drawn_age = age;
    float e = glass_shown();
    if (e > 0) {
        draw_glass(dst, w, h, pitch, e);
        bool morphing = morph_on && !leaving && ov.fade_in && age + 1 < ov.fade_in;
        bool melting = morph_on && leaving;
        draw_pixels(dst, w, h, pitch, e, morphing || melting ? 0 : text_shown());
        if (morphing) draw_morph(dst, w, h, pitch, (float)age / (ov.fade_in - 1));
        if (melting) draw_melt(dst, w, h, pitch, (float)(age + 1) / (ov.fade_out + 1));
        for (int k = 0; k < line_n; k++) {
            struct line *l = &lines[k];
            if (l->state == LINE_APPEARING)
                morph_shape(dst, w, h, pitch, (float)l->age / (LINE_MORPH - 1), l->from, l->to, sx, sy);
            else if (l->state == LINE_LEAVING)
                melt_shape(dst, w, h, pitch, (float)(l->age + 1) / (LINE_MELT + 1), l->to, sx, sy, k + 1);
        }
    }
    age++;
    if (leaving && age > ov.fade_out) { ov.visible = 0; leaving = false; }
    static bool asked;
    if (!asked) { const char *path = getenv("PALIMPSEST_TIMING"); timing = path ? fopen(path, "a") : NULL; asked = true;
                  if (timing) setvbuf(timing, NULL, _IOLBF, BUFSIZ); }
    if (timing) fprintf(timing, "%u %u %u %.1f %.3f %.2f %.1f %d %d\n", ov.version, drawn_age, ov.boxes,
                        (now() - t0) * 1e6, guard_off, guard_contrast, guard_us, sx, sy);
}

/* Keep a frame in the shared ring, (re)making the file when the frame's size changes. */
static void keep_frame(const void *data, unsigned w, unsigned h, size_t pitch) {
    size_t slot = sizeof(struct slot_header) + pitch * h;
    if (slot != frames_slot) {
        if (frames_map) unmap_channel(CH_FRAMES, frames_map, frames_len);
        char path[1024];
        bool kept;
        frames_len = sizeof(struct frames_header) + RING * slot;
        frames_map = map_channel(CH_FRAMES, shared_path("PALIMPSEST_FRAMES", "palimpsest-frames", path, sizeof path), frames_len, &kept);
        if (!frames_map) return;
        memset(frames_map, 0, frames_len);
        struct frames_header fh = { .ring = RING, .slot = (uint32_t)slot };
        memcpy(fh.magic, "PLMPFRM1", 8);
        memcpy(frames_map, &fh, sizeof fh);
        frames_slot = slot;
    }
    uint8_t *at = frames_map + sizeof(struct frames_header) + (frames_seq % RING) * slot;
    struct slot_header sh = { 0, w, h, (uint32_t)pitch, (uint32_t)pixel_format };
    memcpy(at, &sh, sizeof sh);
    memcpy(at + sizeof sh, data, pitch * h);
    sh.seq = ++frames_seq;
    __atomic_store_n((uint64_t *)at, sh.seq, __ATOMIC_RELEASE);
    audio_ring_mark(sh.seq);
}

static void video(const void *data, unsigned w, unsigned h, size_t pitch) {
    struct pace *p = pace_now;
    double t0 = p ? now() : 0, t1;
    if (p) p->flags &= ~PACE_NO_VIDEO;
    if (data == RETRO_HW_FRAME_BUFFER_VALID || bare) {
        frontend_video(data, w, h, pitch);
        if (p) p->fe_video += (float)((now() - t0) * 1e6);
        return;
    }
    if (data) {  /* keep the untouched frame: a duplicate frame must be re-drawn from it */
        size_t size = pitch * h;
        if (size != frame_size) {
            frame = realloc(frame, size); raw = realloc(raw, size); frame_size = size;
        }
        memcpy(raw, data, size);
        last_w = w; last_h = h; last_pitch = pitch;
        keep_frame(data, w, h, pitch);
    } else if (!raw) {
        frontend_video(data, w, h, pitch);
        return;
    } else if (p) {
        p->flags |= PACE_DUPE;
    }
    if (p) { t1 = now(); p->keep += (float)((t1 - t0) * 1e6); t0 = t1; }
    refresh_overlay();
    if (p) { t1 = now(); p->refresh += (float)((t1 - t0) * 1e6); t0 = t1; }
    /* The translation follows what the game does to the original text (`tone`; the glass, made
     * from the frame, follows by itself). Once that text cannot be seen any more, the translation
     * goes at once; once other text took its place, it melts away when it can morph, and goes at
     * once otherwise. */
    if (ov.visible && !leaving && ov.width == last_w && ov.height == last_h && guard_n) {
        double t0 = now();
        if (scroll_on && !guard_armed && ref_px) arm_from_ref();
        if (scroll_on && guard_armed && !track_scroll(last_w, last_pitch)) ov.visible = 0;  /* its text is lost */
        else {
            /* Scrolling text that changed is lost by track_scroll: lines come in and leave, and
             * the background moves behind the ink (a prologue's white letters over a
             * light map were "changed" a frame after each redraw: the translation blinked). */
            int seen = guard_check(last_w, last_pitch);
            if (seen == TEXT_CHANGED && scroll_on) seen = TEXT_SAME;
            if (seen == TEXT_GONE || (seen == TEXT_CHANGED && !(morph_on && ov.fade_out))) ov.visible = 0;
            else if (seen == TEXT_CHANGED) { leaving = true; age = 0; }
        }
        guard_us = (now() - t0) * 1e6;
        if (ov.visible && line_n) update_lines(last_w, last_h);
    }
    if (p) { t1 = now(); p->guard += (float)((t1 - t0) * 1e6); t0 = t1; }
    memcpy(frame, raw, frame_size);
    draw(frame, last_w, last_h, last_pitch);
    ind.paused = p_state != P_RUN;  /* the pause's ribbon (pad.h) */
    indicator_draw(frame, last_w, last_h, last_pitch);
    if (p) { t1 = now(); p->draw += (float)((t1 - t0) * 1e6); t0 = t1; }
    pad_draw(frame, last_w, last_h, last_pitch);  /* a chord's mark */
    sheet_draw(frame, last_w, last_h, last_pitch);  /* the cheat sheet, over all */
    frontend_video(frame, last_w, last_h, last_pitch);
    if (p) p->fe_video += (float)((now() - t0) * 1e6);
}

static bool environment(unsigned cmd, void *data) {
    if (cmd == RETRO_ENVIRONMENT_SET_KEYBOARD_CALLBACK && data) {  /* ours stays, and calls it */
        core_key = ((const struct retro_keyboard_callback *)data)->callback;
        return true;
    }
    if (cmd == RETRO_ENVIRONMENT_SET_INPUT_DESCRIPTORS) return frontend_env(cmd, (void *)pad_descriptors(data));
    /* content info: the wrapper gave the path only, and gives the data itself (load_inner_game) */
    if (!override_core() && ((cmd & 0xFFFF) == 65 || (cmd & 0xFFFF) == 66)) return false;
    bool handled, ok = options_intercept(cmd, data, &handled);
    if (handled) return ok;
    ok = frontend_env(cmd, data);
    if ((cmd & 0xFFFF) == RETRO_ENVIRONMENT_SET_PIXEL_FORMAT && ok) pixel_format = *(const int *)data;
    if (cmd == RETRO_ENVIRONMENT_SET_SYSTEM_AV_INFO && ok) pad_av(data);
    return ok;
}

void retro_set_environment(env_t cb) {
    frontend_env = cb; load_core();
    if (core) { wrapper_declare_options(); p_retro_set_environment(environment); }
}
void retro_set_video_refresh(video_t cb) { frontend_video = cb; load_core(); if (core) p_retro_set_video_refresh(video); }
void retro_set_audio_sample(void *cb) {
    start_pacing();
    fe_audio_sample = (void (*)(int16_t, int16_t))cb; cb_audio_sample = cb;
    load_core();
    if (core) p_retro_set_audio_sample(bare ? cb : (void *)audio_sample);
}
void retro_set_audio_sample_batch(void *cb) {
    start_pacing();
    fe_audio_batch = (size_t (*)(const int16_t *, size_t))cb; cb_audio_batch = cb;
    load_core();
    if (core) p_retro_set_audio_sample_batch(bare ? cb : (void *)audio_batch);
}
void retro_set_input_poll(void *cb) {
    fe_input_poll = (input_poll_t)cb; cb_input_poll = cb;
    load_core();
    if (core) p_retro_set_input_poll(bare ? cb : (void *)pad_input_poll);
}
void retro_set_input_state(void *cb) {
    fe_input_state = (input_state_t)cb; cb_input_state = cb;
    load_core();
    if (core) p_retro_set_input_state(bare ? cb : (void *)pad_input_state);
}
void retro_init(void) { load_core(); if (core) p_retro_init(); }  /* without PALIMPSEST_CORE: in open_inner */
void retro_deinit(void) {
    if (timing) fflush(timing);
    flush_pacing();
#ifdef _WIN32
    stop_overlay_reader();
#endif
    net_stop();
    if (!core) return;
    p_retro_deinit();
    if (!override_core()) {  /* the next game may be of another system */
#ifdef _WIN32
        FreeLibrary((HMODULE)core);
#else
        dlclose(core);
#endif
        core = NULL;
    }
}
unsigned retro_api_version(void) { load_core(); return core ? p_retro_api_version() : 1; }
void retro_get_system_info(struct retro_system_info *i) {
    load_core();
    /* The picked core's own answer is never passed on: RetroArch asks again after the game is
     * loaded and files the options, saves and overrides under the name it gets, which has to be
     * the one it got before (the options are read under that one). An override keeps the real core's. */
    if (core && override_core()) p_retro_get_system_info(i);
    else union_system_info(i);
}
void retro_get_system_av_info(struct retro_system_av_info *i) { p_retro_get_system_av_info(i); pad_av(i); }
void retro_set_controller_port_device(unsigned port, unsigned dev) {
    if (port < 16) { port_device[port] = dev; port_set[port] = true; }
    if (core) p_retro_set_controller_port_device(port, dev);
}
void retro_reset(void) { p_retro_reset(); }
/* A frame while our pause holds: the buttons read (no one else polls), the last frame kept again
 * in the ring (the server sees a still screen, and automatic mode goes on looking at it), shown
 * again with the overlay drawn on it, a frame's worth of silence. */
static void paused_frame(void) {
    if (fe_input_poll) fe_input_poll();
    pad_read();
    if (raw) keep_frame(raw, last_w, last_h, last_pitch);
    video(NULL, last_w, last_h, last_pitch);
    pad_silence(fe_audio_batch);
}

/* The wrapped core's frame, or ours while the game is paused; then the gamepad's gestures. */
static void run_frame(void) {
    if (bare) { p_retro_run(); return; }
    double t0 = now();
    bool run = pad_pause_step(t0);
    double t1 = now();
    if (run) p_retro_run();
    else paused_frame();
    double t2 = now();
    pad_frame(t2);
    voice_refresh();
    voice_frame(ov.visible && !leaving);
    double us = ((now() - t2) + (t1 - t0)) * 1e6;
    pad_us += us; pad_frames++;
    if (us > pad_us_most) pad_us_most = us;
}

void retro_run(void) {
    if (!pacing) { run_frame(); return; }
    if (pace_n == PACE_MAX) flush_pacing();
    struct pace *p = &paces[pace_n++];
    memset(p, 0, sizeof *p);
    p->t0 = now();
    p->flags = PACE_NO_VIDEO;  /* cleared below if the core sent a frame */
    pace_now = p;
    run_frame();
    p->run = (float)((now() - p->t0) * 1e6);
    pace_now = NULL;
    p->version = overlay_version;
}
size_t retro_serialize_size(void) { return p_retro_serialize_size(); }
bool retro_serialize(void *d, size_t s) { return p_retro_serialize(d, s); }
bool retro_unserialize(const void *d, size_t s) { return p_retro_unserialize(d, s); }
void retro_cheat_reset(void) { p_retro_cheat_reset(); }
void retro_cheat_set(unsigned i, bool e, const char *c) { p_retro_cheat_set(i, e, c); }
bool retro_load_game(const struct retro_game_info *g) {
    if (!core && !open_inner(g)) return false;
    listen_keys(g);
    return override_core() ? p_retro_load_game(g) : load_inner_game(g);
}
bool retro_load_game_special(unsigned t, const struct retro_game_info *g, size_t n) {
    if (!core) { report("subsystem content is not supported through the wrapper"); return false; }
    listen_keys(n ? g : NULL);
    return p_retro_load_game_special(t, g, n);
}
void retro_unload_game(void) {
    flush_pacing();
    if (core) p_retro_unload_game();
    free(game_data); game_data = NULL;
}
unsigned retro_get_region(void) { return p_retro_get_region(); }
void *retro_get_memory_data(unsigned id) { return p_retro_get_memory_data(id); }
size_t retro_get_memory_size(unsigned id) { return p_retro_get_memory_size(id); }
