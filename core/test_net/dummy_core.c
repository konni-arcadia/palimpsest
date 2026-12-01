/* SPDX-License-Identifier: AGPL-3.0-only */
/* A libretro core that is no game: 64x48 XRGB8888 frames, a moving stripe, silence. The wrapper
 * core wraps it in test_net.py (the files over HTTP, no RetroArch, no ROM). */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

struct retro_game_info { const char *path; const void *data; size_t size; const char *meta; };
struct retro_system_info { const char *library_name, *library_version, *valid_extensions; bool need_fullpath, block_extract; };
struct retro_system_av_info { struct { unsigned base_width, base_height, max_width, max_height; float aspect_ratio; } geometry;
                              struct { double fps, sample_rate; } timing; };
typedef bool (*env_t)(unsigned, void *);
static env_t env;
static void (*video)(const void *, unsigned, unsigned, size_t);
static size_t (*audio)(const int16_t *, size_t);
static unsigned tick;

void retro_set_environment(env_t cb) { env = cb; }
void retro_set_video_refresh(void *cb) { video = cb; }
void retro_set_audio_sample(void *cb) { (void)cb; }
void retro_set_audio_sample_batch(void *cb) { audio = cb; }
void retro_set_input_poll(void *cb) { (void)cb; }
void retro_set_input_state(void *cb) { (void)cb; }
void retro_init(void) {}
void retro_deinit(void) {}
unsigned retro_api_version(void) { return 1; }
void retro_get_system_info(struct retro_system_info *i) { memset(i, 0, sizeof *i); i->library_name = "dummy"; i->library_version = "0"; i->valid_extensions = "bin"; }
void retro_get_system_av_info(struct retro_system_av_info *i) {
    memset(i, 0, sizeof *i);
    i->geometry.base_width = i->geometry.max_width = 64; i->geometry.base_height = i->geometry.max_height = 48;
    i->geometry.aspect_ratio = 64.0f / 48; i->timing.fps = 60; i->timing.sample_rate = 44100;
}
void retro_set_controller_port_device(unsigned p, unsigned d) { (void)p; (void)d; }
void retro_reset(void) {}
void retro_run(void) {
    static uint32_t px[64 * 48];
    static int16_t sound[735 * 2];
    for (int y = 0; y < 48; y++)
        for (int x = 0; x < 64; x++) px[y * 64 + x] = ((x + tick) & 63) < 8 ? 0x00404060u : 0x00202020u;
    tick++;
    if (video) video(px, 64, 48, 256);
    if (audio) audio(sound, 735);
}
size_t retro_serialize_size(void) { return 0; }
bool retro_serialize(void *d, size_t s) { (void)d; (void)s; return false; }
bool retro_unserialize(const void *d, size_t s) { (void)d; (void)s; return false; }
void retro_cheat_reset(void) {}
void retro_cheat_set(unsigned i, bool e, const char *c) { (void)i; (void)e; (void)c; }
bool retro_load_game(const struct retro_game_info *g) { (void)g; int fmt = 1; if (env) env(10, &fmt); return true; }
bool retro_load_game_special(unsigned t, const struct retro_game_info *g, size_t n) { (void)t; (void)g; (void)n; return false; }
void retro_unload_game(void) {}
unsigned retro_get_region(void) { return 0; }
void *retro_get_memory_data(unsigned id) { (void)id; return NULL; }
size_t retro_get_memory_size(unsigned id) { (void)id; return 0; }
