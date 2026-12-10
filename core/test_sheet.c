/* SPDX-License-Identifier: AGPL-3.0-only */
/*
 * The cheat sheet (sheet.h) drawn without a frontend, every page at a few game resolutions and in
 * each of the indicator's languages, over a test pattern: one PPM per page, to look at, and a
 * failure if a page has nothing on it or the pages never close.
 *
 *     cc -O2 -o test_sheet test_sheet.c && ./test_sheet <out folder>
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "frost.h"

#define MAX_BOXES 32
static int pixel_format = FROST_XRGB8888;
static struct { uint32_t visible, boxes; } ov;
static uint32_t box[MAX_BOXES][4];
enum { PAD_B, PAD_Y, PAD_SELECT, PAD_START, PAD_UP, PAD_DOWN, PAD_LEFT, PAD_RIGHT, PAD_A, PAD_X, PAD_L, PAD_R,
       PAD_L2, PAD_R2, PAD_L3, PAD_R3 };
#define BIT(id) (1u << (id))
static uint32_t pad_button = BIT(PAD_R3);
static unsigned pad_shown_age = ~0u;
static int sheet_page;

#include "indicator.h"
#include "sheet.h"

static uint32_t screen[320 * 240];

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_sheet <out folder>\n"); return 2; }
    static const unsigned SIZES[3][2] = {{160, 144}, {256, 224}, {320, 240}};
    static const char *const LANG[IND_LANGS] = {"en", "fr", "es", "de", "it", "pt"};
    int bad = 0;
    for (int s = 0; s < 3; s++)
        for (unsigned lang = 0; lang < IND_LANGS; lang++) {
            unsigned w = SIZES[s][0], h = SIZES[s][1];
            ind.lang = lang;
            int page;
            for (page = 1; page < 20; page++) {
                for (unsigned y = 0; y < h; y++)
                    for (unsigned x = 0; x < w; x++)
                        screen[y * w + x] = ((x / 16 + y / 16) % 2) ? 0x3060a0 : 0x80c060;
                sheet_page = page;
                ind.tick = 7;
                sheet_draw((uint8_t *)screen, w, h, w * 4);
                if (!sheet_page) break;  /* past the last page: closed */
                char path[1024];
                snprintf(path, sizeof path, "%s/sheet-%ux%u-%s-%d.ppm", argv[1], w, h, LANG[lang], page);
                FILE *f = fopen(path, "wb");
                if (!f) return 2;
                fprintf(f, "P6\n%u %u\n255\n", w, h);
                unsigned lit = 0;
                for (unsigned i = 0; i < w * h; i++) {
                    uint8_t rgb[3] = {(uint8_t)(screen[i] >> 16), (uint8_t)(screen[i] >> 8), (uint8_t)screen[i]};
                    lit += rgb[0] > 200 || rgb[1] > 200;
                    fwrite(rgb, 1, 3, f);
                }
                fclose(f);
                if (lit < 50) { fprintf(stderr, "%s: next to nothing drawn\n", path); bad = 1; }
            }
            if (page >= 20) { fprintf(stderr, "%ux%u %s: never closes\n", w, h, LANG[lang]); bad = 1; }
            printf("%ux%u %s: %d pages\n", w, h, LANG[lang], page - 1);
        }
    return bad;
}
