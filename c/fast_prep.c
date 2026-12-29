#if !defined(_WIN32) && !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "fast_prep.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <malloc.h>
static void *mango_aligned_alloc64(size_t sz) {
    return _aligned_malloc(sz, 64u);
}
static void mango_aligned_free(void *p) {
    if (p) _aligned_free(p);
}
#else
static void *mango_aligned_alloc64(size_t sz) {
    void *mem = NULL;
    if (posix_memalign(&mem, 64u, sz) != 0) return NULL;
    return mem;
}
static void mango_aligned_free(void *p) {
    free(p);
}
#endif

#if defined(__APPLE__) && !defined(FAST_PREP_FORCE_PORTABLE)
#define MANGO_USE_ACCELERATE 1
#include <Accelerate/Accelerate.h>
#else
#define MANGO_USE_ACCELERATE 0
#endif

#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(FAST_PREP_FORCE_PORTABLE)
#define MANGO_USE_NEON 1
#include <arm_neon.h>
#else
#define MANGO_USE_NEON 0
#endif

/* ============================================================================
 * Scratch Management (Zero Steady-State Allocations)
 * ============================================================================ */

void fast_prep_scratch_init(FastPrepScratch *scratch) {
    if (!scratch) return;
    memset(scratch, 0, sizeof(*scratch));
}

void fast_prep_scratch_destroy(FastPrepScratch *scratch) {
    if (!scratch) return;
    mango_aligned_free(scratch->resize_buf);
    mango_aligned_free(scratch->vimage_temp);
    mango_aligned_free(scratch->blur_tmp);
    mango_aligned_free(scratch->blur_tmp2);
    memset(scratch, 0, sizeof(*scratch));
}

static uint8_t *ensure_u8_buf(uint8_t **ptr, size_t *cap, size_t needed) {
    if (needed == 0) return *ptr;
    if (*ptr && *cap >= needed) return *ptr;
    size_t alloc_sz = (needed + 63u) & ~(size_t)63u;
    void *mem = mango_aligned_alloc64(alloc_sz);
    if (!mem) {
        return NULL;
    }
    mango_aligned_free(*ptr);
    *ptr = (uint8_t *)mem;
    *cap = alloc_sz;
    return *ptr;
}

#if MANGO_USE_ACCELERATE
static void *ensure_void_buf(void **ptr, size_t *cap, size_t needed) {
    if (needed == 0) return *ptr;
    if (*ptr && *cap >= needed) return *ptr;
    size_t alloc_sz = (needed + 63u) & ~(size_t)63u;
    void *mem = mango_aligned_alloc64(alloc_sz);
    if (!mem) {
        return NULL;
    }
    mango_aligned_free(*ptr);
    *ptr = mem;
    *cap = alloc_sz;
    return *ptr;
}
#endif

int32_t fast_prep_has_apple_accel(void) {
    return (MANGO_USE_ACCELERATE && MANGO_USE_NEON) ? 1 : 0;
}

/* ============================================================================
 * Fast Float Fill Helpers (Pad Bands Only)
 * ============================================================================ */

static void fill_f32_range(float *dst, size_t count, float val) {
    size_t i = 0;
#if MANGO_USE_NEON
    float32x4_t v = vdupq_n_f32(val);
    for (; i + 16u <= count; i += 16u) {
        vst1q_f32(dst + i,       v);
        vst1q_f32(dst + i + 4u,  v);
        vst1q_f32(dst + i + 8u,  v);
        vst1q_f32(dst + i + 12u, v);
    }
    for (; i + 4u <= count; i += 4u) {
        vst1q_f32(dst + i, v);
    }
#endif
    for (; i < count; i++) {
        dst[i] = val;
    }
}

/* Fill only the padding borders around [dx..dx+nw, dy..dy+nh) in all 3 NCHW planes. */
static void fill_nchw_pad_borders(
    float *out_nchw,
    uint32_t dst_w,
    uint32_t dst_h,
    uint32_t dx,
    uint32_t dy,
    uint32_t nw,
    uint32_t nh,
    float pad_val
) {
    size_t plane = (size_t)dst_w * (size_t)dst_h;
    size_t top_elems = (size_t)dy * (size_t)dst_w;
    size_t bot_start = (size_t)(dy + nh) * (size_t)dst_w;
    size_t bot_elems = (bot_start < plane) ? (plane - bot_start) : 0u;
    uint32_t right_x = dx + nw;
    uint32_t right_w = (right_x < dst_w) ? (dst_w - right_x) : 0u;

    for (size_t c = 0; c < 3u; c++) {
        float *pl = out_nchw + c * plane;
        if (top_elems > 0u) {
            fill_f32_range(pl, top_elems, pad_val);
        }
        if (bot_elems > 0u) {
            fill_f32_range(pl + bot_start, bot_elems, pad_val);
        }
        if (dx > 0u || right_w > 0u) {
            for (uint32_t y = 0; y < nh; y++) {
                float *row = pl + (size_t)(dy + y) * (size_t)dst_w;
                if (dx > 0u) {
                    fill_f32_range(row, (size_t)dx, pad_val);
                }
                if (right_w > 0u) {
                    fill_f32_range(row + right_x, (size_t)right_w, pad_val);
                }
            }
        }
    }
}

/* ============================================================================
 * Deinterleave 8-bit 4-Channel Packed Image -> NCHW FP32 [0, 1]
 * ============================================================================ */

static void deinterleave_u8x4_to_nchw_f32(
    const uint8_t *src,
    uint32_t       src_w,
    uint32_t       src_h,
    uint32_t       src_stride_bytes,
    int32_t        is_bgra,
    uint32_t       dst_w,
    uint32_t       dst_h,
    uint32_t       dx,
    uint32_t       dy,
    float         *out_nchw
) {
    size_t plane = (size_t)dst_w * (size_t)dst_h;
    /* Plane 0 = R, Plane 1 = G, Plane 2 = B.
     * For RGBA: ch0->plane0 (R), ch1->plane1 (G), ch2->plane2 (B).
     * For BGRA: ch0->plane2 (B), ch1->plane1 (G), ch2->plane0 (R). */
    float *c0_base = out_nchw + (is_bgra ? (2u * plane) : 0u);
    float *c1_base = out_nchw + plane;
    float *c2_base = out_nchw + (is_bgra ? 0u : (2u * plane));
    const float inv255 = 1.0f / 255.0f;

#if MANGO_USE_NEON
    const float32x4_t vinv = vdupq_n_f32(inv255);
#endif

    for (uint32_t y = 0; y < src_h; y++) {
        const uint8_t *row = src + (size_t)y * (size_t)src_stride_bytes;
        size_t doff = (size_t)(dy + y) * (size_t)dst_w + (size_t)dx;
        float *p0 = c0_base + doff;
        float *p1 = c1_base + doff;
        float *p2 = c2_base + doff;

        uint32_t x = 0;
#if MANGO_USE_NEON
        for (; x + 16u <= src_w; x += 16u) {
            uint8x16x4_t px = vld4q_u8(row + (size_t)x * 4u);

            uint16x8_t c0_lo = vmovl_u8(vget_low_u8(px.val[0]));
            uint16x8_t c0_hi = vmovl_u8(vget_high_u8(px.val[0]));
            uint16x8_t c1_lo = vmovl_u8(vget_low_u8(px.val[1]));
            uint16x8_t c1_hi = vmovl_u8(vget_high_u8(px.val[1]));
            uint16x8_t c2_lo = vmovl_u8(vget_low_u8(px.val[2]));
            uint16x8_t c2_hi = vmovl_u8(vget_high_u8(px.val[2]));

            vst1q_f32(p0 + x,       vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(c0_lo))),  vinv));
            vst1q_f32(p0 + x + 4u,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(c0_lo))), vinv));
            vst1q_f32(p0 + x + 8u,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(c0_hi))),  vinv));
            vst1q_f32(p0 + x + 12u, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(c0_hi))), vinv));

            vst1q_f32(p1 + x,       vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(c1_lo))),  vinv));
            vst1q_f32(p1 + x + 4u,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(c1_lo))), vinv));
            vst1q_f32(p1 + x + 8u,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(c1_hi))),  vinv));
            vst1q_f32(p1 + x + 12u, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(c1_hi))), vinv));

            vst1q_f32(p2 + x,       vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(c2_lo))),  vinv));
            vst1q_f32(p2 + x + 4u,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(c2_lo))), vinv));
            vst1q_f32(p2 + x + 8u,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(c2_hi))),  vinv));
            vst1q_f32(p2 + x + 12u, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(c2_hi))), vinv));
        }
#endif
        for (; x < src_w; x++) {
            size_t o = (size_t)x * 4u;
            p0[x] = (float)row[o + 0u] * inv255;
            p1[x] = (float)row[o + 1u] * inv255;
            p2[x] = (float)row[o + 2u] * inv255;
        }
    }
}

/* ============================================================================
 * Fused 2x2 Downscale + Deinterleave -> NCHW FP32 (Zero Intermediate Buffer!)
 * ============================================================================ */

static void fused_2x2_u8x4_to_nchw_f32(
    const uint8_t *src,
    uint32_t       src_stride_bytes,
    int32_t        is_bgra,
    uint32_t       dst_w,
    uint32_t       dst_h,
    uint32_t       dx,
    uint32_t       dy,
    uint32_t       nw,
    uint32_t       nh,
    float         *out_nchw
) {
    size_t plane = (size_t)dst_w * (size_t)dst_h;
    float *c0_base = out_nchw + (is_bgra ? (2u * plane) : 0u);
    float *c1_base = out_nchw + plane;
    float *c2_base = out_nchw + (is_bgra ? 0u : (2u * plane));
    const float inv = 1.0f / (4.0f * 255.0f);

#if MANGO_USE_NEON
    const float32x4_t vscale = vdupq_n_f32(inv);
#endif

    for (uint32_t y = 0; y < nh; y++) {
        const uint8_t *r0 = src + (size_t)(y * 2u) * (size_t)src_stride_bytes;
        const uint8_t *r1 = r0 + (size_t)src_stride_bytes;
        size_t doff = (size_t)(dy + y) * (size_t)dst_w + (size_t)dx;
        float *p0 = c0_base + doff;
        float *p1 = c1_base + doff;
        float *p2 = c2_base + doff;

        uint32_t x = 0;
#if MANGO_USE_NEON
        for (; x + 8u <= nw; x += 8u) {
            size_t soff = (size_t)x * 8u;
            uint8x16x4_t a0 = vld4q_u8(r0 + soff);
            uint8x16x4_t a1 = vld4q_u8(r1 + soff);

            /* Pairwise horizontal sum (2 adjacent px -> 8 x u16) + vertical sum of 2 rows */
            uint16x8_t s0 = vaddq_u16(vpaddlq_u8(a0.val[0]), vpaddlq_u8(a1.val[0]));
            uint16x8_t s1 = vaddq_u16(vpaddlq_u8(a0.val[1]), vpaddlq_u8(a1.val[1]));
            uint16x8_t s2 = vaddq_u16(vpaddlq_u8(a0.val[2]), vpaddlq_u8(a1.val[2]));

            vst1q_f32(p0 + x,      vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s0))),  vscale));
            vst1q_f32(p0 + x + 4u, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s0))), vscale));
            vst1q_f32(p1 + x,      vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s1))),  vscale));
            vst1q_f32(p1 + x + 4u, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s1))), vscale));
            vst1q_f32(p2 + x,      vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s2))),  vscale));
            vst1q_f32(p2 + x + 4u, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s2))), vscale));
        }
#endif
        for (; x < nw; x++) {
            size_t o = (size_t)x * 8u;
            uint32_t sum0 = (uint32_t)r0[o + 0u] + (uint32_t)r0[o + 4u] +
                            (uint32_t)r1[o + 0u] + (uint32_t)r1[o + 4u];
            uint32_t sum1 = (uint32_t)r0[o + 1u] + (uint32_t)r0[o + 5u] +
                            (uint32_t)r1[o + 1u] + (uint32_t)r1[o + 5u];
            uint32_t sum2 = (uint32_t)r0[o + 2u] + (uint32_t)r0[o + 6u] +
                            (uint32_t)r1[o + 2u] + (uint32_t)r1[o + 6u];
            p0[x] = (float)sum0 * inv;
            p1[x] = (float)sum1 * inv;
            p2[x] = (float)sum2 * inv;
        }
    }
}

/* ============================================================================
 * Portable C17 Box-Area Resize -> NCHW FP32 (Linux / Fallback)
 * ============================================================================ */

#if !MANGO_USE_ACCELERATE
static void portable_area_resize_to_nchw_f32(
    const uint8_t *src,
    uint32_t       src_w,
    uint32_t       src_h,
    uint32_t       src_stride_bytes,
    int32_t        is_bgra,
    uint32_t       dst_w,
    uint32_t       dst_h,
    uint32_t       dx,
    uint32_t       dy,
    uint32_t       nw,
    uint32_t       nh,
    float         *out_nchw
) {
    size_t plane = (size_t)dst_w * (size_t)dst_h;
    float *c0_base = out_nchw + (is_bgra ? (2u * plane) : 0u);
    float *c1_base = out_nchw + plane;
    float *c2_base = out_nchw + (is_bgra ? 0u : (2u * plane));
    const float inv255 = 1.0f / 255.0f;
    const float scale_x = (float)src_w / (float)nw;
    const float scale_y = (float)src_h / (float)nh;

    for (uint32_t y = 0; y < nh; y++) {
        float sy0 = (float)y * scale_y;
        float sy1 = (float)(y + 1u) * scale_y;
        uint32_t iy0 = (uint32_t)floorf(sy0);
        uint32_t iy1 = (uint32_t)ceilf(sy1);
        if (iy0 >= src_h) iy0 = src_h - 1u;
        if (iy1 > src_h) iy1 = src_h;
        if (iy1 <= iy0) iy1 = iy0 + 1u;

        size_t doff = (size_t)(dy + y) * (size_t)dst_w + (size_t)dx;
        float *p0 = c0_base + doff;
        float *p1 = c1_base + doff;
        float *p2 = c2_base + doff;

        for (uint32_t x = 0; x < nw; x++) {
            float sx0 = (float)x * scale_x;
            float sx1 = (float)(x + 1u) * scale_x;
            uint32_t ix0 = (uint32_t)floorf(sx0);
            uint32_t ix1 = (uint32_t)ceilf(sx1);
            if (ix0 >= src_w) ix0 = src_w - 1u;
            if (ix1 > src_w) ix1 = src_w;
            if (ix1 <= ix0) ix1 = ix0 + 1u;

            uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
            uint32_t cnt = (iy1 - iy0) * (ix1 - ix0);
            for (uint32_t sy = iy0; sy < iy1; sy++) {
                const uint8_t *srow = src + (size_t)sy * (size_t)src_stride_bytes;
                for (uint32_t sx = ix0; sx < ix1; sx++) {
                    size_t o = (size_t)sx * 4u;
                    s0 += srow[o + 0u];
                    s1 += srow[o + 1u];
                    s2 += srow[o + 2u];
                }
            }
            float inv = inv255 / (float)cnt;
            p0[x] = (float)s0 * inv;
            p1[x] = (float)s1 * inv;
            p2[x] = (float)s2 * inv;
        }
    }
}
#endif

/* ============================================================================
 * Accelerate vImage Scale Helper (Zero Steady-State Alloc)
 * ============================================================================ */

#if MANGO_USE_ACCELERATE
static int32_t vimage_scale_to_nchw_f32(
    FastPrepScratch *scratch,
    const uint8_t   *src,
    uint32_t         src_w,
    uint32_t         src_h,
    uint32_t         src_stride_bytes,
    int32_t          is_bgra,
    uint32_t         dst_w,
    uint32_t         dst_h,
    uint32_t         dx,
    uint32_t         dy,
    uint32_t         nw,
    uint32_t         nh,
    float           *out_nchw
) {
    FastPrepScratch local_sc;
    int owns_sc = 0;
    if (!scratch) {
        fast_prep_scratch_init(&local_sc);
        scratch = &local_sc;
        owns_sc = 1;
    }

    size_t dst_stride = ((size_t)nw * 4u + 63u) & ~(size_t)63u;
    size_t dst_bytes = dst_stride * (size_t)nh;
    uint8_t *tmp_rgba = ensure_u8_buf(&scratch->resize_buf, &scratch->resize_cap, dst_bytes);
    if (!tmp_rgba) {
        if (owns_sc) fast_prep_scratch_destroy(&local_sc);
        return -2;
    }

    vImage_Buffer vsrc = {
        .data     = (void *)(uintptr_t)src,
        .height   = (vImagePixelCount)src_h,
        .width    = (vImagePixelCount)src_w,
        .rowBytes = (size_t)src_stride_bytes
    };
    vImage_Buffer vdst = {
        .data     = tmp_rgba,
        .height   = (vImagePixelCount)nh,
        .width    = (vImagePixelCount)nw,
        .rowBytes = dst_stride
    };

    /* Single-threaded kvImageDoNotTile avoids GCD wakeup overhead on small 384/640 targets. */
    vImage_Flags flags = kvImageDoNotTile;
    vImage_Error temp_sz = vImageScale_ARGB8888(&vsrc, &vdst, NULL, flags | kvImageGetTempBufferSize);
    void *temp_ptr = NULL;
    if (temp_sz > 0) {
        temp_ptr = ensure_void_buf(&scratch->vimage_temp, &scratch->vimage_temp_cap, (size_t)temp_sz);
        if (!temp_ptr) {
            if (owns_sc) fast_prep_scratch_destroy(&local_sc);
            return -2;
        }
    }

    vImage_Error err = vImageScale_ARGB8888(&vsrc, &vdst, temp_ptr, flags);
    if (err != kvImageNoError) {
        if (owns_sc) fast_prep_scratch_destroy(&local_sc);
        return -3;
    }

    deinterleave_u8x4_to_nchw_f32(
        tmp_rgba, nw, nh, (uint32_t)dst_stride, is_bgra,
        dst_w, dst_h, dx, dy, out_nchw
    );

    if (owns_sc) fast_prep_scratch_destroy(&local_sc);
    return 0;
}
#endif

#if MANGO_USE_NEON
/* Single-pass NEON bilinear downscale -> NCHW FP32 [0, 1] (zero intermediate buffer, zero Lanczos3 sinf!) */
static void neon_bilinear_to_nchw_f32(
    const uint8_t *src,
    uint32_t       src_w,
    uint32_t       src_h,
    uint32_t       src_stride_bytes,
    int32_t        is_bgra,
    uint32_t       dst_w,
    uint32_t       dst_h,
    uint32_t       dx,
    uint32_t       dy,
    uint32_t       nw,
    uint32_t       nh,
    float         *out_nchw
) {
    size_t plane = (size_t)dst_w * (size_t)dst_h;
    float *c0_base = out_nchw + (is_bgra ? (2u * plane) : 0u);
    float *c1_base = out_nchw + plane;
    float *c2_base = out_nchw + (is_bgra ? 0u : (2u * plane));

    const int32_t step_x = (int32_t)(((uint64_t)src_w << 16u) / nw);
    const int32_t step_y = (int32_t)(((uint64_t)src_h << 16u) / nh);
    const int32_t max_x  = ((int32_t)src_w - 1) << 16;
    const int32_t max_y  = ((int32_t)src_h - 1) << 16;

    uint32_t x0_tbl[640], x1_tbl[640];
    uint16_t fx_tbl[640];
    for (uint32_t x = 0u; x < nw; x++) {
        int32_t sx = (int32_t)(((int64_t)x * step_x) + (step_x >> 1) - 32768);
        if (sx < 0) sx = 0;
        if (sx > max_x) sx = max_x;
        uint32_t ix = (uint32_t)(sx >> 16);
        x0_tbl[x] = ix * 4u;
        x1_tbl[x] = ((ix + 1u < src_w) ? (ix + 1u) : ix) * 4u;
        fx_tbl[x] = (uint16_t)((sx >> 9) & 0x7F);
    }

    const float kScale = 1.0f / (255.0f * 16384.0f);
    const float32x4_t vscale = vdupq_n_f32(kScale);

    for (uint32_t y = 0u; y < nh; y++) {
        int32_t sy = (int32_t)(((int64_t)y * step_y) + (step_y >> 1) - 32768);
        if (sy < 0) sy = 0;
        if (sy > max_y) sy = max_y;
        uint32_t iy = (uint32_t)(sy >> 16);
        uint32_t iy1 = (iy + 1u < src_h) ? (iy + 1u) : iy;
        uint16_t fy  = (uint16_t)((sy >> 9) & 0x7F);
        uint16_t ify = (uint16_t)(128u - fy);

        const uint8_t *r0 = src + (size_t)iy  * (size_t)src_stride_bytes;
        const uint8_t *r1 = src + (size_t)iy1 * (size_t)src_stride_bytes;
        size_t doff = (size_t)(dy + y) * (size_t)dst_w + (size_t)dx;
        float *p0 = c0_base + doff, *p1 = c1_base + doff, *p2 = c2_base + doff;

        uint32_t x = 0u;
        for (; x + 4u <= nw; x += 4u) {
            uint32_t a0[4], a1[4], a2[4];
            for (int k = 0; k < 4; k++) {
                uint32_t ox0 = x0_tbl[x + (uint32_t)k], ox1 = x1_tbl[x + (uint32_t)k];
                uint32_t fx = fx_tbl[x + (uint32_t)k], ifx = 128u - fx;
                uint32_t w00 = ifx * ify, w01 = fx * ify, w10 = ifx * fy, w11 = fx * fy;
                uint32_t u00, u01, u10, u11;
                memcpy(&u00, r0 + ox0, 4u); memcpy(&u01, r0 + ox1, 4u);
                memcpy(&u10, r1 + ox0, 4u); memcpy(&u11, r1 + ox1, 4u);
                uint32x2_t pair0 = { u00, u01 };
                uint32x2_t pair1 = { u10, u11 };
                uint16x8_t q0 = vmovl_u8(vreinterpret_u8_u32(pair0));
                uint16x8_t q1 = vmovl_u8(vreinterpret_u8_u32(pair1));
                uint32x4_t acc = vmulq_n_u32(vmovl_u16(vget_low_u16(q0)), w00);
                acc = vmlaq_n_u32(acc, vmovl_u16(vget_high_u16(q0)), w01);
                acc = vmlaq_n_u32(acc, vmovl_u16(vget_low_u16(q1)),  w10);
                acc = vmlaq_n_u32(acc, vmovl_u16(vget_high_u16(q1)), w11);
                a0[k] = vgetq_lane_u32(acc, 0);
                a1[k] = vgetq_lane_u32(acc, 1);
                a2[k] = vgetq_lane_u32(acc, 2);
            }
            vst1q_f32(p0 + x, vmulq_f32(vcvtq_f32_u32(vld1q_u32(a0)), vscale));
            vst1q_f32(p1 + x, vmulq_f32(vcvtq_f32_u32(vld1q_u32(a1)), vscale));
            vst1q_f32(p2 + x, vmulq_f32(vcvtq_f32_u32(vld1q_u32(a2)), vscale));
        }
        for (; x < nw; x++) {
            uint32_t ox0 = x0_tbl[x], ox1 = x1_tbl[x];
            uint32_t fx = fx_tbl[x], ifx = 128u - fx;
            uint32_t w00 = ifx * ify, w01 = fx * ify, w10 = ifx * fy, w11 = fx * fy;
            const uint8_t *q00 = r0 + ox0, *q01 = r0 + ox1, *q10 = r1 + ox0, *q11 = r1 + ox1;
            p0[x] = (float)(q00[0]*w00 + q01[0]*w01 + q10[0]*w10 + q11[0]*w11) * kScale;
            p1[x] = (float)(q00[1]*w00 + q01[1]*w01 + q10[1]*w10 + q11[1]*w11) * kScale;
            p2[x] = (float)(q00[2]*w00 + q01[2]*w01 + q10[2]*w10 + q11[2]*w11) * kScale;
        }
    }
}
#endif

/* ============================================================================
 * Public Preprocessors
 * ============================================================================ */

int32_t fast_prep_imagenet_square(
    FastPrepScratch *scratch,
    const uint8_t   *src,
    uint32_t         src_w,
    uint32_t         src_h,
    uint32_t         src_stride_bytes,
    int32_t          is_bgra,
    uint32_t         dst_size,
    float           *out_nchw
) {
    if (!src || !out_nchw || src_w == 0u || src_h == 0u || dst_size == 0u) {
        return -1;
    }
    uint32_t stride = (src_stride_bytes == 0u) ? (src_w * 4u) : src_stride_bytes;
    if (stride < src_w * 4u) return -1;

    uint32_t side = (src_w > src_h) ? src_w : src_h;
    float scale = (float)dst_size / (float)side;
    uint32_t nw = (uint32_t)lroundf((float)src_w * scale);
    uint32_t nh = (uint32_t)lroundf((float)src_h * scale);
    if (nw < 1u) nw = 1u;
    if (nh < 1u) nh = 1u;
    if (nw > dst_size) nw = dst_size;
    if (nh > dst_size) nh = dst_size;
    uint32_t dx = (dst_size - nw) / 2u;
    uint32_t dy = (dst_size - nh) / 2u;

    fill_nchw_pad_borders(out_nchw, dst_size, dst_size, dx, dy, nw, nh, 1.0f);

    if (src_w == nw && src_h == nh) {
        deinterleave_u8x4_to_nchw_f32(src, nw, nh, stride, is_bgra,
                                      dst_size, dst_size, dx, dy, out_nchw);
        return 0;
    }
    if (src_w == nw * 2u && src_h == nh * 2u) {
        fused_2x2_u8x4_to_nchw_f32(src, stride, is_bgra,
                                   dst_size, dst_size, dx, dy, nw, nh, out_nchw);
        return 0;
    }

#if MANGO_USE_NEON
    if (nw <= 640u && src_w <= 1280u && src_h <= 1280u) {
        (void)scratch;
        neon_bilinear_to_nchw_f32(
            src, src_w, src_h, stride, is_bgra,
            dst_size, dst_size, dx, dy, nw, nh, out_nchw
        );
        return 0;
    }
#endif

#if MANGO_USE_ACCELERATE
    return vimage_scale_to_nchw_f32(
        scratch, src, src_w, src_h, stride, is_bgra,
        dst_size, dst_size, dx, dy, nw, nh, out_nchw
    );
#else
    (void)scratch;
    portable_area_resize_to_nchw_f32(
        src, src_w, src_h, stride, is_bgra,
        dst_size, dst_size, dx, dy, nw, nh, out_nchw
    );
    return 0;
#endif
}

int32_t fast_prep_yolo_letterbox_ex(
    FastPrepScratch   *scratch,
    const uint8_t     *src,
    uint32_t           src_w,
    uint32_t           src_h,
    uint32_t           src_stride_bytes,
    int32_t            is_bgra,
    uint32_t           dst_w,
    uint32_t           dst_h,
    float              pad_value,
    float             *out_nchw,
    FastLetterboxMeta *out_meta
) {
    if (!src || !out_nchw || src_w == 0u || src_h == 0u || dst_w == 0u || dst_h == 0u) {
        return -1;
    }
    uint32_t stride = (src_stride_bytes == 0u) ? (src_w * 4u) : src_stride_bytes;
    if (stride < src_w * 4u) return -1;

    float sx = (float)dst_w / (float)src_w;
    float sy = (float)dst_h / (float)src_h;
    float scale = (sx < sy) ? sx : sy;
    uint32_t nw = (uint32_t)lroundf((float)src_w * scale);
    uint32_t nh = (uint32_t)lroundf((float)src_h * scale);
    if (nw < 1u) nw = 1u;
    if (nh < 1u) nh = 1u;
    if (nw > dst_w) nw = dst_w;
    if (nh > dst_h) nh = dst_h;
    uint32_t dx = (dst_w - nw) / 2u;
    uint32_t dy = (dst_h - nh) / 2u;

    if (out_meta) {
        out_meta->scale = scale;
        out_meta->dx    = (float)dx;
        out_meta->dy    = (float)dy;
        out_meta->dst_w = dst_w;
        out_meta->dst_h = dst_h;
        out_meta->nw    = nw;
        out_meta->nh    = nh;
    }

    fill_nchw_pad_borders(out_nchw, dst_w, dst_h, dx, dy, nw, nh, pad_value);

    if (src_w == nw && src_h == nh) {
        deinterleave_u8x4_to_nchw_f32(src, nw, nh, stride, is_bgra,
                                      dst_w, dst_h, dx, dy, out_nchw);
        return 0;
    }
    if (src_w == nw * 2u && src_h == nh * 2u) {
        fused_2x2_u8x4_to_nchw_f32(src, stride, is_bgra,
                                   dst_w, dst_h, dx, dy, nw, nh, out_nchw);
        return 0;
    }

#if MANGO_USE_ACCELERATE
    return vimage_scale_to_nchw_f32(
        scratch, src, src_w, src_h, stride, is_bgra,
        dst_w, dst_h, dx, dy, nw, nh, out_nchw
    );
#else
    (void)scratch;
    portable_area_resize_to_nchw_f32(
        src, src_w, src_h, stride, is_bgra,
        dst_w, dst_h, dx, dy, nw, nh, out_nchw
    );
    return 0;
#endif
}

int32_t fast_prep_yolo_letterbox(
    FastPrepScratch   *scratch,
    const uint8_t     *src,
    uint32_t           src_w,
    uint32_t           src_h,
    uint32_t           src_stride_bytes,
    int32_t            is_bgra,
    uint32_t           dst_size,
    float             *out_nchw,
    FastLetterboxMeta *out_meta
) {
    return fast_prep_yolo_letterbox_ex(
        scratch, src, src_w, src_h, src_stride_bytes, is_bgra,
        dst_size, dst_size, 114.0f / 255.0f, out_nchw, out_meta
    );
}

/* ============================================================================
 * Fast ROI Box Blur (Accelerate vImageBoxConvolve_ARGB8888 / Portable Fallback)
 * ============================================================================ */

#if !MANGO_USE_ACCELERATE
static inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static void portable_box_blur_h(
    const uint8_t *src, size_t src_stride,
    uint8_t *dst, size_t dst_stride,
    uint32_t w, uint32_t h, uint32_t r
) {
    int32_t wi = (int32_t)w;
    int32_t ri = (int32_t)r;
    uint32_t win = 2u * r + 1u;
    uint32_t half = win / 2u;

    for (uint32_t y = 0; y < h; y++) {
        const uint8_t *srow = src + (size_t)y * src_stride;
        uint8_t *drow = dst + (size_t)y * dst_stride;
        uint32_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
        for (int32_t k = -ri; k <= ri; k++) {
            int32_t sx = clamp_i32(k, 0, wi - 1);
            size_t o = (size_t)sx * 4u;
            s0 += srow[o + 0u];
            s1 += srow[o + 1u];
            s2 += srow[o + 2u];
            s3 += srow[o + 3u];
        }
        for (uint32_t x = 0; x < w; x++) {
            size_t doff = (size_t)x * 4u;
            drow[doff + 0u] = (uint8_t)((s0 + half) / win);
            drow[doff + 1u] = (uint8_t)((s1 + half) / win);
            drow[doff + 2u] = (uint8_t)((s2 + half) / win);
            drow[doff + 3u] = (uint8_t)((s3 + half) / win);

            int32_t lx = clamp_i32((int32_t)x - ri, 0, wi - 1);
            int32_t rx = clamp_i32((int32_t)x + ri + 1, 0, wi - 1);
            size_t lo = (size_t)lx * 4u;
            size_t ro = (size_t)rx * 4u;
            s0 = s0 + srow[ro + 0u] - srow[lo + 0u];
            s1 = s1 + srow[ro + 1u] - srow[lo + 1u];
            s2 = s2 + srow[ro + 2u] - srow[lo + 2u];
            s3 = s3 + srow[ro + 3u] - srow[lo + 3u];
        }
    }
}

static void portable_box_blur_v(
    const uint8_t *src, size_t src_stride,
    uint8_t *dst, size_t dst_stride,
    uint32_t w, uint32_t h, uint32_t r
) {
    int32_t hi = (int32_t)h;
    int32_t ri = (int32_t)r;
    uint32_t win = 2u * r + 1u;
    uint32_t half = win / 2u;

    for (uint32_t x = 0; x < w; x++) {
        size_t col = (size_t)x * 4u;
        uint32_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
        for (int32_t k = -ri; k <= ri; k++) {
            int32_t sy = clamp_i32(k, 0, hi - 1);
            const uint8_t *p = src + (size_t)sy * src_stride + col;
            s0 += p[0]; s1 += p[1]; s2 += p[2]; s3 += p[3];
        }
        for (uint32_t y = 0; y < h; y++) {
            uint8_t *dp = dst + (size_t)y * dst_stride + col;
            dp[0] = (uint8_t)((s0 + half) / win);
            dp[1] = (uint8_t)((s1 + half) / win);
            dp[2] = (uint8_t)((s2 + half) / win);
            dp[3] = (uint8_t)((s3 + half) / win);

            int32_t ty = clamp_i32((int32_t)y - ri, 0, hi - 1);
            int32_t by = clamp_i32((int32_t)y + ri + 1, 0, hi - 1);
            const uint8_t *tp = src + (size_t)ty * src_stride + col;
            const uint8_t *bp = src + (size_t)by * src_stride + col;
            s0 = s0 + bp[0] - tp[0];
            s1 = s1 + bp[1] - tp[1];
            s2 = s2 + bp[2] - tp[2];
            s3 = s3 + bp[3] - tp[3];
        }
    }
}
#endif

int32_t fast_blur_roi_box(
    FastPrepScratch *scratch,
    const uint8_t   *src,
    uint32_t         src_w,
    uint32_t         src_h,
    uint32_t         src_stride_bytes,
    uint32_t         roi_x,
    uint32_t         roi_y,
    uint32_t         roi_w,
    uint32_t         roi_h,
    uint32_t         radius,
    int32_t          passes,
    uint8_t         *dst_roi,
    uint32_t         dst_stride_bytes
) {
    if (!src || !dst_roi || src_w == 0u || src_h == 0u || roi_w == 0u || roi_h == 0u) {
        return -1;
    }
    if (roi_x >= src_w || roi_y >= src_h || roi_x + roi_w > src_w || roi_y + roi_h > src_h) {
        return -1;
    }
    uint32_t sstride = (src_stride_bytes == 0u) ? (src_w * 4u) : src_stride_bytes;
    uint32_t dstride = (dst_stride_bytes == 0u) ? (roi_w * 4u) : dst_stride_bytes;
    if (sstride < src_w * 4u || dstride < roi_w * 4u) return -1;

    const uint8_t *roi_src = src + (size_t)roi_y * (size_t)sstride + (size_t)roi_x * 4u;

    if (radius == 0u || passes <= 0) {
        for (uint32_t y = 0; y < roi_h; y++) {
            memcpy(dst_roi + (size_t)y * (size_t)dstride,
                   roi_src + (size_t)y * (size_t)sstride,
                   (size_t)roi_w * 4u);
        }
        return 0;
    }
    if (passes > 3) passes = 3;

    /* Match blur.blood's effective per-pass radius for 3-pass Gaussian equivalence */
    uint32_t r_eff = (passes == 3)
        ? ((radius < 2u) ? 1u : (radius * 72u) / 100u)
        : radius;
    if (r_eff < 1u) r_eff = 1u;

    FastPrepScratch local_sc;
    int owns_sc = 0;
    if (!scratch) {
        fast_prep_scratch_init(&local_sc);
        scratch = &local_sc;
        owns_sc = 1;
    }

    size_t tmp_stride = ((size_t)roi_w * 4u + 63u) & ~(size_t)63u;
    size_t tmp_bytes = tmp_stride * (size_t)roi_h;

#if MANGO_USE_ACCELERATE
    uint32_t ksize = 2u * r_eff + 1u;
    /* vImageBoxConvolve requires kernel <= dimension or edge-extend handles larger; clamp safely. */
    if ((ksize & 1u) == 0u) ksize += 1u;

    uint8_t *ping = ensure_u8_buf(&scratch->blur_tmp, &scratch->blur_tmp_cap, tmp_bytes);
    if (!ping) {
        if (owns_sc) fast_prep_scratch_destroy(&local_sc);
        return -2;
    }

    vImage_Buffer v_in = {
        .data     = (void *)(uintptr_t)roi_src,
        .height   = (vImagePixelCount)roi_h,
        .width    = (vImagePixelCount)roi_w,
        .rowBytes = (size_t)sstride
    };
    vImage_Buffer v_dst = {
        .data     = dst_roi,
        .height   = (vImagePixelCount)roi_h,
        .width    = (vImagePixelCount)roi_w,
        .rowBytes = (size_t)dstride
    };
    vImage_Buffer v_ping = {
        .data     = ping,
        .height   = (vImagePixelCount)roi_h,
        .width    = (vImagePixelCount)roi_w,
        .rowBytes = tmp_stride
    };

    vImage_Flags flags = kvImageEdgeExtend;
    vImage_Error tsz = vImageBoxConvolve_ARGB8888(
        &v_in, &v_dst, NULL, 0, 0, ksize, ksize, NULL, flags | kvImageGetTempBufferSize
    );
    void *vtmp = NULL;
    if (tsz > 0) {
        vtmp = ensure_void_buf(&scratch->vimage_temp, &scratch->vimage_temp_cap, (size_t)tsz);
        if (!vtmp) {
            if (owns_sc) fast_prep_scratch_destroy(&local_sc);
            return -2;
        }
    }

    vImage_Error err = kvImageNoError;
    if (passes == 1) {
        err = vImageBoxConvolve_ARGB8888(&v_in, &v_dst, vtmp, 0, 0, ksize, ksize, NULL, flags);
    } else if (passes == 2) {
        err = vImageBoxConvolve_ARGB8888(&v_in, &v_ping, vtmp, 0, 0, ksize, ksize, NULL, flags);
        if (err == kvImageNoError) {
            err = vImageBoxConvolve_ARGB8888(&v_ping, &v_dst, vtmp, 0, 0, ksize, ksize, NULL, flags);
        }
    } else {
        /* 3 passes: in -> dst -> ping -> dst (zero extra copy!) */
        err = vImageBoxConvolve_ARGB8888(&v_in, &v_dst, vtmp, 0, 0, ksize, ksize, NULL, flags);
        if (err == kvImageNoError) {
            err = vImageBoxConvolve_ARGB8888(&v_dst, &v_ping, vtmp, 0, 0, ksize, ksize, NULL, flags);
        }
        if (err == kvImageNoError) {
            err = vImageBoxConvolve_ARGB8888(&v_ping, &v_dst, vtmp, 0, 0, ksize, ksize, NULL, flags);
        }
    }

    if (owns_sc) fast_prep_scratch_destroy(&local_sc);
    return (err == kvImageNoError) ? 0 : -3;
#else
    uint8_t *buf_a = ensure_u8_buf(&scratch->blur_tmp, &scratch->blur_tmp_cap, tmp_bytes);
    uint8_t *buf_b = ensure_u8_buf(&scratch->blur_tmp2, &scratch->blur_tmp2_cap, tmp_bytes);
    if (!buf_a || !buf_b) {
        if (owns_sc) fast_prep_scratch_destroy(&local_sc);
        return -2;
    }

    for (uint32_t y = 0; y < roi_h; y++) {
        memcpy(buf_a + (size_t)y * tmp_stride,
               roi_src + (size_t)y * (size_t)sstride,
               (size_t)roi_w * 4u);
    }

    for (int32_t p = 0; p < passes; p++) {
        portable_box_blur_h(buf_a, tmp_stride, buf_b, tmp_stride, roi_w, roi_h, r_eff);
        if (p == passes - 1) {
            portable_box_blur_v(buf_b, tmp_stride, dst_roi, (size_t)dstride, roi_w, roi_h, r_eff);
        } else {
            portable_box_blur_v(buf_b, tmp_stride, buf_a, tmp_stride, roi_w, roi_h, r_eff);
        }
    }

    if (owns_sc) fast_prep_scratch_destroy(&local_sc);
    return 0;
#endif
}
