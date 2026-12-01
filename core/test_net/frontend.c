/* SPDX-License-Identifier: AGPL-3.0-only */
/* A stand-in for RetroArch: loads the wrapper core, runs it at 60 fps, presses Shift+F12 at a
 * given frame, and prints the pixel at (10,10) of every frame it is given, with the wall clock.
 *   frontend WRAPPER.dylib FRAMES [KEY_FRAME]   (PALIMPSEST_CORE names the core wrapped) */
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct retro_game_info { const char *path; const void *data; size_t size; const char *meta; };
struct retro_system_av_info { struct { unsigned w, h, mw, mh; float a; } g; struct { double fps, rate; } t; };
typedef bool (*env_t)(unsigned, void *);
struct kb { void (*cb)(bool, unsigned, uint32_t, uint16_t); };
static struct kb kb;
static uint32_t shown;

static double wall(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static bool env(unsigned cmd, void *data) {
    cmd &= 0xFFFF;
    if (cmd == 10) return true;
    if (cmd == 12) { kb = *(struct kb *)data; return true; }
    (void)data;
    return false;
}
static void video(const void *d, unsigned w, unsigned h, size_t pitch) {
    (void)w; (void)h;
    if (d) shown = ((const uint32_t *)((const char *)d + 10 * pitch))[10] & 0xFFFFFF;
}
static size_t audio(const int16_t *d, size_t n) { (void)d; return n; }
static void poll(void) {}
static int16_t input(unsigned a, unsigned b, unsigned c, unsigned d) { (void)a; (void)b; (void)c; (void)d; return 0; }

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "%s\n", dlerror()); return 1; }
#define F(n) __typeof__(&n) n##_ = 0
    void (*set_env)(env_t) = dlsym(lib, "retro_set_environment");
    void (*set_video)(void *) = dlsym(lib, "retro_set_video_refresh");
    void (*set_audio)(void *) = dlsym(lib, "retro_set_audio_sample_batch");
    void (*set_sample)(void *) = dlsym(lib, "retro_set_audio_sample");
    void (*set_poll)(void *) = dlsym(lib, "retro_set_input_poll");
    void (*set_state)(void *) = dlsym(lib, "retro_set_input_state");
    void (*init)(void) = dlsym(lib, "retro_init");
    void (*deinit)(void) = dlsym(lib, "retro_deinit");
    bool (*load)(const struct retro_game_info *) = dlsym(lib, "retro_load_game");
    void (*run)(void) = dlsym(lib, "retro_run");
    set_env(env); set_video(video); set_audio(audio); set_sample(NULL); set_poll(poll); set_state(input);
    init();
    struct retro_game_info g = { "/games/Test Game.bin", NULL, 0, NULL };
    load(&g);
    int frames = atoi(argv[2]), press = argc > 3 ? atoi(argv[3]) : -1;
    double start = wall();
    for (int i = 0; i < frames; i++) {
        if (i == press && kb.cb) { kb.cb(true, 293, 0, 1); kb.cb(false, 293, 0, 1); }  /* Shift+F12 */
        run();
        printf("F %d %06x %.4f\n", i, shown, wall());
        fflush(stdout);
        double next = start + (i + 1) / 60.0, d = next - wall();
        if (d > 0) { struct timespec t = { 0, (long)(d * 1e9) }; nanosleep(&t, NULL); }
    }
    deinit();
    return 0;
}
