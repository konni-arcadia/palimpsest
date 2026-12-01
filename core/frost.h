/* SPDX-License-Identifier: AGPL-3.0-only */
/*
 * Frosted glass computed from the current frame, for the wrapper core.
 *
 * The same blur as blur.frost in erase-and-write: a Gaussian inside the box only (reflected at
 * its edges), that ignores the pixels of the original text (normalised convolution), so the
 * text never reaches the glass. Pixels are float RGB plus a weight, four floats each, which
 * the compiler vectorises.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { FROST_0RGB1555 = 0, FROST_XRGB8888 = 1, FROST_RGB565 = 2 };

static inline void frost_unpack(int fmt, const uint8_t *row, unsigned x, uint8_t rgb[3]) {
    if (fmt == FROST_XRGB8888) {
        uint32_t p = ((const uint32_t *)row)[x];
        rgb[0] = p >> 16; rgb[1] = p >> 8; rgb[2] = p;
    } else {
        uint16_t p = ((const uint16_t *)row)[x];
        if (fmt == FROST_RGB565) {
            rgb[0] = (p >> 11) << 3; rgb[1] = ((p >> 5) & 63) << 2; rgb[2] = (p & 31) << 3;
        } else {
            rgb[0] = ((p >> 10) & 31) << 3; rgb[1] = ((p >> 5) & 31) << 3; rgb[2] = (p & 31) << 3;
        }
        rgb[0] |= rgb[0] >> 5; rgb[1] |= fmt == FROST_RGB565 ? rgb[1] >> 6 : rgb[1] >> 5; rgb[2] |= rgb[2] >> 5;
    }
}

static inline void frost_pack(int fmt, uint8_t *row, unsigned x, const uint8_t rgb[3]) {
    if (fmt == FROST_XRGB8888)
        ((uint32_t *)row)[x] = 0xFF000000u | (rgb[0] << 16) | (rgb[1] << 8) | rgb[2];
    else if (fmt == FROST_RGB565)
        ((uint16_t *)row)[x] = (uint16_t)(((rgb[0] >> 3) << 11) | ((rgb[1] >> 2) << 5) | (rgb[2] >> 3));
    else
        ((uint16_t *)row)[x] = (uint16_t)(((rgb[0] >> 3) << 10) | ((rgb[1] >> 3) << 5) | (rgb[2] >> 3));
}

/* OpenCV's BORDER_REFLECT (fedcba|abcdef), repeated for boxes narrower than the kernel. */
static inline int frost_reflect(int i, int n) {
    while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - i - 1;
    return i;
}

/* Kernel of OpenCV's GaussianBlur for a float image: 2 * round(4 sigma) + 1 taps. */
static inline int frost_kernel(float sigma, float *k, int max_radius) {
    int r = (int)lrintf(sigma * 4);
    if (r > max_radius) r = max_radius;
    float sum = 0;
    for (int i = -r; i <= r; i++) sum += k[i + r] = expf(-(float)(i * i) / (2 * sigma * sigma));
    for (int i = 0; i <= 2 * r; i++) k[i] /= sum;
    return r;
}

#define FROST_MAX_RADIUS 64

/* Separable Gaussian of a w*h buffer of float4 (r, g, b, weight), in place; `tmp` holds w*h
 * float4 and `line` max(w, h) + 2 * FROST_MAX_RADIUS float4. */
static inline void frost_gauss4(float *buf, int w, int h, float sigma, float *tmp, float *line) {
    float k[2 * FROST_MAX_RADIUS + 1];
    int r = frost_kernel(sigma, k, FROST_MAX_RADIUS);
    for (int y = 0; y < h; y++) {
        float *src = buf + (size_t)y * w * 4, *dst = tmp + (size_t)y * w * 4;
        for (int i = -r; i < w + r; i++) memcpy(line + (size_t)(i + r) * 4, src + (size_t)frost_reflect(i, w) * 4, 16);
        for (int x = 0; x < w; x++) {
            float a[4] = {0, 0, 0, 0};
            const float *l = line + (size_t)x * 4;
            for (int j = 0; j <= 2 * r; j++)
                for (int c = 0; c < 4; c++) a[c] += k[j] * l[j * 4 + c];
            memcpy(dst + (size_t)x * 4, a, 16);
        }
    }
    for (int y = 0; y < h; y++) {
        float *dst = buf + (size_t)y * w * 4;
        memset(dst, 0, (size_t)w * 16);
        for (int j = 0; j <= 2 * r; j++) {
            const float *src = tmp + (size_t)frost_reflect(y + j - r, h) * w * 4;
            float kj = k[j];
            for (int i = 0; i < w * 4; i++) dst[i] += kj * src[i];
        }
    }
}

struct frost_work { float *buf, *tmp, *line; size_t cap, line_cap; };

/* Room for a w*h box: the area and the line are checked apart, since a box of smaller area
 * can still be wider or taller than the last one. */
static inline int frost_reserve(struct frost_work *fw, int w, int h) {
    size_t n = (size_t)w * h, l = (size_t)(w > h ? w : h) + 2 * FROST_MAX_RADIUS;
    if (n <= fw->cap && l <= fw->line_cap) return 1;
    if (n > fw->cap) {
        free(fw->buf); free(fw->tmp);
        fw->buf = malloc(n * 16); fw->tmp = malloc(n * 16);
        fw->cap = fw->buf && fw->tmp ? n : 0;
    }
    if (l > fw->line_cap) {
        free(fw->line);
        fw->line = malloc(l * 16);
        fw->line_cap = fw->line ? l : 0;
    }
    return fw->cap != 0 && fw->line_cap != 0;
}

/* Frosted glass of `rgb` (w*h*3 bytes), leaving out the pixels where `hole` is set, into
 * `out`. Like blur.frost, the radius doubles until every hole has background around it. */
static inline void frost_glass(struct frost_work *fw, const uint8_t *rgb, const uint8_t *hole, int w, int h,
                        float sigma, uint8_t *out) {
    if (!frost_reserve(fw, w, h)) return;
    for (;;) {
        for (int i = 0; i < w * h; i++) {
            float keep = hole[i] ? 0.f : 1.f;
            fw->buf[i * 4 + 0] = rgb[i * 3 + 0] * keep;
            fw->buf[i * 4 + 1] = rgb[i * 3 + 1] * keep;
            fw->buf[i * 4 + 2] = rgb[i * 3 + 2] * keep;
            fw->buf[i * 4 + 3] = keep;
        }
        frost_gauss4(fw->buf, w, h, sigma, fw->tmp, fw->line);
        int bare = 0;
        for (int i = 0; i < w * h && !bare; i++) bare = hole[i] && fw->buf[i * 4 + 3] <= 1e-3f;
        if (!bare || sigma * 4 >= FROST_MAX_RADIUS || sigma > (w > h ? w : h)) break;
        sigma *= 2;
    }
    for (int i = 0; i < w * h; i++) {
        float d = fw->buf[i * 4 + 3] > 1e-6f ? fw->buf[i * 4 + 3] : 1e-6f;
        for (int c = 0; c < 3; c++) {
            float v = fw->buf[i * 4 + c] / d;
            out[i * 3 + c] = v <= 0 ? 0 : v >= 255 ? 255 : (uint8_t)v;
        }
    }
}

/* A plain Gaussian of `rgb` into `out` (both w*h*3), for the glass while it appears. */
static inline void frost_plain(struct frost_work *fw, const uint8_t *rgb, int w, int h, float sigma, uint8_t *out) {
    if (!frost_reserve(fw, w, h)) return;
    for (int i = 0; i < w * h; i++) {
        for (int c = 0; c < 3; c++) fw->buf[i * 4 + c] = rgb[i * 3 + c];
        fw->buf[i * 4 + 3] = 1;
    }
    frost_gauss4(fw->buf, w, h, sigma, fw->tmp, fw->line);
    for (int i = 0; i < w * h; i++)
        for (int c = 0; c < 3; c++) {
            float v = fw->buf[i * 4 + c] + 0.5f;
            out[i * 3 + c] = v <= 0 ? 0 : v >= 255 ? 255 : (uint8_t)v;
        }
}
