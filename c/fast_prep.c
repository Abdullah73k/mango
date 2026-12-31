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
    mango_aligned_free(scratch->tent_tmp);
    mango_aligned_free(scratch->tent_x0);
    mango_aligned_free(scratch->tent_xn);
    mango_aligned_free(scratch->tent_xw);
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
 * Zero-Ringing Separable Triangle (Tent) Resizer (Exact PIL.Image.BILINEAR)
 * NEON v5: 4-tap FP32 horizontal + 128-row L2-resident ring buffer + 4x4
 * in-register transpose (rot=90/270) + zero-cost rot=180 & hflip.
 * ============================================================================ */

#define MANGO_TENT_MAX_K     64u
#define MANGO_TENT_RING_ROWS 128u
#define MANGO_TENT_RING_MASK (MANGO_TENT_RING_ROWS - 1u)

static int32_t ensure_tent_scratch(FastPrepScratch *sc, size_t ring_elems, size_t x_len) {
    if (ring_elems > sc->tent_tmp_cap) {
        size_t bytes = ((ring_elems * sizeof(float)) + 63u) & ~(size_t)63u;
        float *mem = (float *)mango_aligned_alloc64(bytes);
        if (!mem) return -2;
        mango_aligned_free(sc->tent_tmp);
        sc->tent_tmp = mem;
        sc->tent_tmp_cap = bytes / sizeof(float);
    }
    if (x_len > sc->tent_x_cap) {
        size_t n = (x_len < 640u) ? 640u : x_len;
        size_t b_i32 = ((n * sizeof(int32_t)) + 63u) & ~(size_t)63u;
        size_t b_xw  = ((n * MANGO_TENT_MAX_K * sizeof(float)) + 63u) & ~(size_t)63u;
        int32_t *x0 = (int32_t *)mango_aligned_alloc64(b_i32);
        int32_t *xn = (int32_t *)mango_aligned_alloc64(b_i32);
        float   *xw = (float   *)mango_aligned_alloc64(b_xw);
        if (!x0 || !xn || !xw) {
            mango_aligned_free(x0);
            mango_aligned_free(xn);
            mango_aligned_free(xw);
            return -2;
        }
        mango_aligned_free(sc->tent_x0);
        mango_aligned_free(sc->tent_xn);
        mango_aligned_free(sc->tent_xw);
        sc->tent_x0 = x0;
        sc->tent_xn = xn;
        sc->tent_xw = xw;
        sc->tent_x_cap = n;
    }
    return 0;
}

static inline void tent_h_row_f32(
    const uint8_t *srow,
    float         *trow,
    uint32_t       ow_img,
    const int32_t *x0_arr,
    const int32_t *xn_arr,
    const float   *xw_arr
) {
#if MANGO_USE_NEON
    for (uint32_t ox = 0u; ox < ow_img; ox++) {
        const uint8_t *p = srow + (size_t)x0_arr[ox] * 4u;
        int32_t cnt = xn_arr[ox];
        const float *wp = xw_arr + (size_t)ox * MANGO_TENT_MAX_K;

        float32x4_t acc = vdupq_n_f32(0.0f);
        int32_t k = 0;
        for (; k + 4 <= cnt; k += 4, p += 16) {
            uint8x16_t raw = vld1q_u8(p);
            float32x4_t wv = vld1q_f32(wp + k);
            uint16x8_t lo16 = vmovl_u8(vget_low_u8(raw));
            uint16x8_t hi16 = vmovl_u8(vget_high_u8(raw));
            acc = vfmaq_laneq_f32(acc, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))),  wv, 0);
            acc = vfmaq_laneq_f32(acc, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), wv, 1);
            acc = vfmaq_laneq_f32(acc, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))),  wv, 2);
            acc = vfmaq_laneq_f32(acc, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), wv, 3);
        }
        for (; k < cnt; k++, p += 4) {
            uint32_t px32 = 0u;
            memcpy(&px32, p, 4u);
            uint16x4_t u16 = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(px32))));
            acc = vfmaq_n_f32(acc, vcvtq_f32_u32(vmovl_u16(u16)), wp[k]);
        }
        vst1q_f32(trow + (size_t)ox * 4u, acc);
    }
#else
    for (uint32_t ox = 0u; ox < ow_img; ox++) {
        const uint8_t *p = srow + (size_t)x0_arr[ox] * 4u;
        int32_t cnt = xn_arr[ox];
        const float *wp = xw_arr + (size_t)ox * MANGO_TENT_MAX_K;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        for (int32_t k = 0; k < cnt; k++, p += 4) {
            float w = wp[k];
            s0 += (float)p[0] * w;
            s1 += (float)p[1] * w;
            s2 += (float)p[2] * w;
        }
        size_t o = (size_t)ox * 4u;
        trow[o + 0u] = s0;
        trow[o + 1u] = s1;
        trow[o + 2u] = s2;
        trow[o + 3u] = 0.0f;
    }
#endif
}

int32_t fast_prep_yolo_tent_roi_ex(
    FastPrepScratch *scratch,
    const uint8_t   *src,
    uint32_t         img_w,
    uint32_t         img_h,
    uint32_t         src_stride_bytes,
    int32_t          is_bgra,
    uint32_t         rx,
    uint32_t         ry,
    uint32_t         rw,
    uint32_t         rh,
    int32_t          rot,
    int32_t          hflip,
    uint32_t         dst_w,
    uint32_t         dst_h,
    float            pad_value,
    float           *out_nchw,
    FastRoiMeta     *out_meta
) {
    if (!src || !out_nchw || img_w == 0u || img_h == 0u || rw == 0u || rh == 0u || dst_w == 0u || dst_h == 0u) {
        return -1;
    }
    if (rx >= img_w || ry >= img_h || rx + rw > img_w || ry + rh > img_h) {
        return -1;
    }
    uint32_t stride = (src_stride_bytes == 0u) ? (img_w * 4u) : src_stride_bytes;
    if (stride < img_w * 4u) return -1;

    int32_t norm_rot = (rot == 90 || rot == 180 || rot == 270) ? rot : 0;
    int32_t norm_hf  = (hflip != 0) ? 1 : 0;
    uint32_t src_w = (norm_rot == 90 || norm_rot == 270) ? rh : rw;
    uint32_t src_h = (norm_rot == 90 || norm_rot == 270) ? rw : rh;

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
        out_meta->rx    = rx;
        out_meta->ry    = ry;
        out_meta->roi_w = rw;
        out_meta->roi_h = rh;
        out_meta->rot   = norm_rot;
        out_meta->hflip = norm_hf;
    }

    fill_nchw_pad_borders(out_nchw, dst_w, dst_h, dx, dy, nw, nh, pad_value);

    /* Fast path: exact 1:1 upright non-mirrored ROI copy/deinterleave */
    if (norm_rot == 0 && !norm_hf && rw == nw && rh == nh) {
        const uint8_t *roi_src = src + (size_t)ry * (size_t)stride + (size_t)rx * 4u;
        deinterleave_u8x4_to_nchw_f32(
            roi_src, nw, nh, stride, is_bgra,
            dst_w, dst_h, dx, dy, out_nchw
        );
        return 0;
    }

    FastPrepScratch local_sc;
    int owns_sc = 0;
    if (!scratch) {
        fast_prep_scratch_init(&local_sc);
        scratch = &local_sc;
        owns_sc = 1;
    }

    uint32_t ow_img = (norm_rot == 90 || norm_rot == 270) ? nh : nw;
    uint32_t oh_img = (norm_rot == 90 || norm_rot == 270) ? nw : nh;
    size_t ring_stride = (size_t)ow_img * 4u;
    size_t ring_elems  = (size_t)MANGO_TENT_RING_ROWS * ring_stride;
    if (ensure_tent_scratch(scratch, ring_elems, (size_t)ow_img) != 0) {
        if (owns_sc) fast_prep_scratch_destroy(&local_sc);
        return -2;
    }

    float   *ring_f32 = scratch->tent_tmp;
    int32_t *x0_arr   = scratch->tent_x0;
    int32_t *xn_arr   = scratch->tent_xn;
    float   *xw_arr   = scratch->tent_xw;

    float x_ratio = (float)rw / (float)ow_img;
    float x_sup = (x_ratio > 1.0f) ? x_ratio : 1.0f;
    float x_inv_sup = 1.0f / x_sup;
    int32_t max_kx = (int32_t)ceilf(x_sup * 2.0f) + 2;
    if (max_kx > (int32_t)MANGO_TENT_MAX_K) max_kx = (int32_t)MANGO_TENT_MAX_K;

    for (uint32_t ox = 0u; ox < ow_img; ox++) {
        float center = ((float)ox + 0.5f) * x_ratio;
        int32_t xmin = (int32_t)floorf(center - x_sup);
        int32_t xmax = (int32_t)ceilf(center + x_sup);
        if (xmin < 0) xmin = 0;
        if (xmax > (int32_t)rw) xmax = (int32_t)rw;
        if (xmax <= xmin) xmax = xmin + 1;
        int32_t cnt = xmax - xmin;
        if (cnt > max_kx) cnt = max_kx;
        x0_arr[ox] = xmin;
        xn_arr[ox] = cnt;
        float wsum = 0.0f;
        float *wp = xw_arr + (size_t)ox * MANGO_TENT_MAX_K;
        for (int32_t k = 0; k < cnt; k++) {
            float d = fabsf(((float)(xmin + k) + 0.5f - center) * x_inv_sup);
            float w = (d < 1.0f) ? (1.0f - d) : 0.0f;
            wp[k] = w;
            wsum += w;
        }
        float inv = (wsum > 1e-8f) ? (1.0f / (wsum * 255.0f)) : (1.0f / 255.0f);
        for (int32_t k = 0; k < cnt; k++) wp[k] *= inv;
    }

    uint32_t next_h_y = 0u;
    float y_ratio = (float)rh / (float)oh_img;
    float y_sup = (y_ratio > 1.0f) ? y_ratio : 1.0f;
    float y_inv_sup = 1.0f / y_sup;
    size_t plane = (size_t)dst_w * (size_t)dst_h;
    /* Plane 0 = R, Plane 1 = G, Plane 2 = B.
     * In BGRA input, ch0 is B (-> plane 2) and ch2 is R (-> plane 0). */
    float *pl0 = out_nchw + (is_bgra ? (2u * plane) : 0u);
    float *pl1 = out_nchw + plane;
    float *pl2 = out_nchw + (is_bgra ? 0u : (2u * plane));

    if (norm_rot == 0 || norm_rot == 180) {
        int rev_x = (norm_rot == 180) ? (!norm_hf) : norm_hf;
        float yw[MANGO_TENT_MAX_K];
        const float *rptr[MANGO_TENT_MAX_K];
        for (uint32_t oy = 0u; oy < oh_img; oy++) {
            float center = ((float)oy + 0.5f) * y_ratio;
            int32_t ymin = (int32_t)floorf(center - y_sup);
            int32_t ymax = (int32_t)ceilf(center + y_sup);
            if (ymin < 0) ymin = 0;
            if (ymax > (int32_t)rh) ymax = (int32_t)rh;
            if (ymax <= ymin) ymax = ymin + 1;
            int32_t cnt = ymax - ymin;
            if (cnt > (int32_t)MANGO_TENT_MAX_K) cnt = (int32_t)MANGO_TENT_MAX_K;

            uint32_t tgt = (uint32_t)(ymin + cnt);
            if (tgt > rh) tgt = rh;
            while (next_h_y < tgt) {
                tent_h_row_f32(
                    src + (size_t)(ry + next_h_y) * (size_t)stride + (size_t)rx * 4u,
                    ring_f32 + (size_t)(next_h_y & MANGO_TENT_RING_MASK) * ring_stride,
                    ow_img, x0_arr, xn_arr, xw_arr
                );
                next_h_y++;
            }

            float wsum = 0.0f;
            for (int32_t k = 0; k < cnt; k++) {
                float d = fabsf(((float)(ymin + k) + 0.5f - center) * y_inv_sup);
                float w = (d < 1.0f) ? (1.0f - d) : 0.0f;
                yw[k] = w;
                wsum += w;
                rptr[k] = ring_f32 + (size_t)((uint32_t)(ymin + k) & MANGO_TENT_RING_MASK) * ring_stride;
            }
            float inv = (wsum > 1e-8f) ? (1.0f / wsum) : 1.0f;
            for (int32_t k = 0; k < cnt; k++) yw[k] *= inv;

            uint32_t fy = (norm_rot == 180) ? (dy + (oh_img - 1u - oy)) : (dy + oy);
            size_t row_off = (size_t)fy * (size_t)dst_w + (size_t)dx;
            float *d0 = pl0 + row_off;
            float *d1 = pl1 + row_off;
            float *d2 = pl2 + row_off;

            uint32_t ox = 0u;
#if MANGO_USE_NEON
            for (; ox + 4u <= ow_img; ox += 4u) {
                size_t col = (size_t)ox * 4u;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                for (int32_t k = 0; k < cnt; k++) {
                    const float *tp = rptr[k] + col;
                    float w = yw[k];
                    a0 = vfmaq_n_f32(a0, vld1q_f32(tp),      w);
                    a1 = vfmaq_n_f32(a1, vld1q_f32(tp + 4),  w);
                    a2 = vfmaq_n_f32(a2, vld1q_f32(tp + 8),  w);
                    a3 = vfmaq_n_f32(a3, vld1q_f32(tp + 12), w);
                }
                float32x4_t t0 = vtrn1q_f32(a0, a1), t1 = vtrn2q_f32(a0, a1);
                float32x4_t t2 = vtrn1q_f32(a2, a3), t3 = vtrn2q_f32(a2, a3);
                float32x4_t c0 = vcombine_f32(vget_low_f32(t0),  vget_low_f32(t2));
                float32x4_t c1 = vcombine_f32(vget_low_f32(t1),  vget_low_f32(t3));
                float32x4_t c2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
                if (rev_x) {
                    c0 = vextq_f32(vrev64q_f32(c0), vrev64q_f32(c0), 2);
                    c1 = vextq_f32(vrev64q_f32(c1), vrev64q_f32(c1), 2);
                    c2 = vextq_f32(vrev64q_f32(c2), vrev64q_f32(c2), 2);
                    uint32_t dxo = ow_img - 4u - ox;
                    vst1q_f32(d0 + dxo, c0);
                    vst1q_f32(d1 + dxo, c1);
                    vst1q_f32(d2 + dxo, c2);
                } else {
                    vst1q_f32(d0 + ox, c0);
                    vst1q_f32(d1 + ox, c1);
                    vst1q_f32(d2 + ox, c2);
                }
            }
            for (; ox < ow_img; ox++) {
                size_t col = (size_t)ox * 4u;
                float32x4_t a0 = vdupq_n_f32(0.0f);
                for (int32_t k = 0; k < cnt; k++) {
                    a0 = vfmaq_n_f32(a0, vld1q_f32(rptr[k] + col), yw[k]);
                }
                uint32_t dxo = rev_x ? (ow_img - 1u - ox) : ox;
                d0[dxo] = vgetq_lane_f32(a0, 0);
                d1[dxo] = vgetq_lane_f32(a0, 1);
                d2[dxo] = vgetq_lane_f32(a0, 2);
            }
#else
            for (; ox < ow_img; ox++) {
                size_t col = (size_t)ox * 4u;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                for (int32_t k = 0; k < cnt; k++) {
                    const float *tp = rptr[k] + col;
                    float w = yw[k];
                    s0 += tp[0] * w;
                    s1 += tp[1] * w;
                    s2 += tp[2] * w;
                }
                uint32_t dxo = rev_x ? (ow_img - 1u - ox) : ox;
                d0[dxo] = s0;
                d1[dxo] = s1;
                d2[dxo] = s2;
            }
#endif
        }
    } else {
        /* rot == 90 (CCW) or rot == 270 (CW) */
        uint32_t oy = 0u;
#if MANGO_USE_NEON
        int32_t cnt4[4];
        float yw4[4][MANGO_TENT_MAX_K];
        const float *rp4[4][MANGO_TENT_MAX_K];
        while (oy + 4u <= oh_img) {
            int32_t min_ym = (int32_t)rh;
            int32_t max_need = 0;
            for (int r = 0; r < 4; r++) {
                float center = ((float)(oy + (uint32_t)r) + 0.5f) * y_ratio;
                int32_t ym = (int32_t)floorf(center - y_sup);
                int32_t yx = (int32_t)ceilf(center + y_sup);
                if (ym < 0) ym = 0;
                if (yx > (int32_t)rh) yx = (int32_t)rh;
                if (yx <= ym) yx = ym + 1;
                int32_t c = yx - ym;
                if (c > (int32_t)MANGO_TENT_MAX_K) c = (int32_t)MANGO_TENT_MAX_K;
                cnt4[r] = c;
                if (ym < min_ym) min_ym = ym;
                if (ym + c > max_need) max_need = ym + c;
                float wsum = 0.0f;
                for (int32_t k = 0; k < c; k++) {
                    float d = fabsf(((float)(ym + k) + 0.5f - center) * y_inv_sup);
                    float w = (d < 1.0f) ? (1.0f - d) : 0.0f;
                    yw4[r][k] = w;
                    wsum += w;
                    rp4[r][k] = ring_f32 + (size_t)((uint32_t)(ym + k) & MANGO_TENT_RING_MASK) * ring_stride;
                }
                float inv = (wsum > 1e-8f) ? (1.0f / wsum) : 1.0f;
                for (int32_t k = 0; k < c; k++) yw4[r][k] *= inv;
            }
            /* Guard ring wrap on extreme downscales (> 32x): fall back cleanly to 1-row loop */
            if (max_need - min_ym > (int32_t)MANGO_TENT_RING_ROWS) {
                break;
            }
            uint32_t tgt = (uint32_t)max_need;
            if (tgt > rh) tgt = rh;
            while (next_h_y < tgt) {
                tent_h_row_f32(
                    src + (size_t)(ry + next_h_y) * (size_t)stride + (size_t)rx * 4u,
                    ring_f32 + (size_t)(next_h_y & MANGO_TENT_RING_MASK) * ring_stride,
                    ow_img, x0_arr, xn_arr, xw_arr
                );
                next_h_y++;
            }
            uint32_t fx_base = (norm_rot == 90) ? (dx + oy) : (dx + (oh_img - 4u - oy));
            for (uint32_t ox = 0u; ox < ow_img; ox++) {
                size_t col = (size_t)ox * 4u;
                float32x4_t r0 = vdupq_n_f32(0.0f), r1 = vdupq_n_f32(0.0f);
                float32x4_t r2 = vdupq_n_f32(0.0f), r3 = vdupq_n_f32(0.0f);
                for (int32_t k = 0; k < cnt4[0]; k++) r0 = vfmaq_n_f32(r0, vld1q_f32(rp4[0][k] + col), yw4[0][k]);
                for (int32_t k = 0; k < cnt4[1]; k++) r1 = vfmaq_n_f32(r1, vld1q_f32(rp4[1][k] + col), yw4[1][k]);
                for (int32_t k = 0; k < cnt4[2]; k++) r2 = vfmaq_n_f32(r2, vld1q_f32(rp4[2][k] + col), yw4[2][k]);
                for (int32_t k = 0; k < cnt4[3]; k++) r3 = vfmaq_n_f32(r3, vld1q_f32(rp4[3][k] + col), yw4[3][k]);
                float32x4_t t0 = vtrn1q_f32(r0, r1), t1 = vtrn2q_f32(r0, r1);
                float32x4_t t2 = vtrn1q_f32(r2, r3), t3 = vtrn2q_f32(r2, r3);
                float32x4_t c0 = vcombine_f32(vget_low_f32(t0),  vget_low_f32(t2));
                float32x4_t c1 = vcombine_f32(vget_low_f32(t1),  vget_low_f32(t3));
                float32x4_t c2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
                if (norm_rot == 270) {
                    c0 = vextq_f32(vrev64q_f32(c0), vrev64q_f32(c0), 2);
                    c1 = vextq_f32(vrev64q_f32(c1), vrev64q_f32(c1), 2);
                    c2 = vextq_f32(vrev64q_f32(c2), vrev64q_f32(c2), 2);
                }
                uint32_t ux = norm_hf ? (ow_img - 1u - ox) : ox;
                uint32_t fy = (norm_rot == 90) ? (dy + (ow_img - 1u - ux)) : (dy + ux);
                size_t off = (size_t)fy * (size_t)dst_w + (size_t)fx_base;
                vst1q_f32(pl0 + off, c0);
                vst1q_f32(pl1 + off, c1);
                vst1q_f32(pl2 + off, c2);
            }
            oy += 4u;
        }
#endif
        float yw[MANGO_TENT_MAX_K];
        const float *rptr[MANGO_TENT_MAX_K];
        for (; oy < oh_img; oy++) {
            float center = ((float)oy + 0.5f) * y_ratio;
            int32_t ym = (int32_t)floorf(center - y_sup);
            int32_t yx = (int32_t)ceilf(center + y_sup);
            if (ym < 0) ym = 0;
            if (yx > (int32_t)rh) yx = (int32_t)rh;
            if (yx <= ym) yx = ym + 1;
            int32_t cnt = yx - ym;
            if (cnt > (int32_t)MANGO_TENT_MAX_K) cnt = (int32_t)MANGO_TENT_MAX_K;

            uint32_t tgt = (uint32_t)(ym + cnt);
            if (tgt > rh) tgt = rh;
            while (next_h_y < tgt) {
                tent_h_row_f32(
                    src + (size_t)(ry + next_h_y) * (size_t)stride + (size_t)rx * 4u,
                    ring_f32 + (size_t)(next_h_y & MANGO_TENT_RING_MASK) * ring_stride,
                    ow_img, x0_arr, xn_arr, xw_arr
                );
                next_h_y++;
            }

            float wsum = 0.0f;
            for (int32_t k = 0; k < cnt; k++) {
                float d = fabsf(((float)(ym + k) + 0.5f - center) * y_inv_sup);
                float w = (d < 1.0f) ? (1.0f - d) : 0.0f;
                yw[k] = w;
                wsum += w;
                rptr[k] = ring_f32 + (size_t)((uint32_t)(ym + k) & MANGO_TENT_RING_MASK) * ring_stride;
            }
            float inv = (wsum > 1e-8f) ? (1.0f / wsum) : 1.0f;
            for (int32_t k = 0; k < cnt; k++) yw[k] *= inv;

            uint32_t fx = (norm_rot == 90) ? (dx + oy) : (dx + (oh_img - 1u - oy));
            for (uint32_t ox = 0u; ox < ow_img; ox++) {
                size_t col = (size_t)ox * 4u;
                uint32_t ux = norm_hf ? (ow_img - 1u - ox) : ox;
                uint32_t fy = (norm_rot == 90) ? (dy + (ow_img - 1u - ux)) : (dy + ux);
                size_t off = (size_t)fy * (size_t)dst_w + (size_t)fx;
#if MANGO_USE_NEON
                float32x4_t r0 = vdupq_n_f32(0.0f);
                for (int32_t k = 0; k < cnt; k++) {
                    r0 = vfmaq_n_f32(r0, vld1q_f32(rptr[k] + col), yw[k]);
                }
                pl0[off] = vgetq_lane_f32(r0, 0);
                pl1[off] = vgetq_lane_f32(r0, 1);
                pl2[off] = vgetq_lane_f32(r0, 2);
#else
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                for (int32_t k = 0; k < cnt; k++) {
                    const float *tp = rptr[k] + col;
                    float w = yw[k];
                    s0 += tp[0] * w;
                    s1 += tp[1] * w;
                    s2 += tp[2] * w;
                }
                pl0[off] = s0;
                pl1[off] = s1;
                pl2[off] = s2;
#endif
            }
        }
    }

    if (owns_sc) fast_prep_scratch_destroy(&local_sc);
    return 0;
}

int32_t fast_prep_yolo_tent_roi(
    FastPrepScratch *scratch,
    const uint8_t   *src,
    uint32_t         img_w,
    uint32_t         img_h,
    uint32_t         src_stride_bytes,
    int32_t          is_bgra,
    uint32_t         rx,
    uint32_t         ry,
    uint32_t         rw,
    uint32_t         rh,
    int32_t          rot,
    uint32_t         dst_w,
    uint32_t         dst_h,
    float            pad_value,
    float           *out_nchw,
    FastRoiMeta     *out_meta
) {
    return fast_prep_yolo_tent_roi_ex(
        scratch, src, img_w, img_h, src_stride_bytes, is_bgra,
        rx, ry, rw, rh, rot, 0, dst_w, dst_h, pad_value, out_nchw, out_meta
    );
}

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
    return fast_prep_yolo_tent_roi(
        scratch, src, src_w, src_h, src_stride_bytes, is_bgra,
        0u, 0u, src_w, src_h, 0, dst_size, dst_size, 1.0f, out_nchw, NULL
    );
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
    FastRoiMeta rm;
    memset(&rm, 0, sizeof(rm));
    int32_t rc = fast_prep_yolo_tent_roi(
        scratch, src, src_w, src_h, src_stride_bytes, is_bgra,
        0u, 0u, src_w, src_h, 0, dst_w, dst_h, pad_value, out_nchw, &rm
    );
    if (rc == 0 && out_meta) {
        out_meta->scale = rm.scale;
        out_meta->dx    = rm.dx;
        out_meta->dy    = rm.dy;
        out_meta->dst_w = rm.dst_w;
        out_meta->dst_h = rm.dst_h;
        out_meta->nw    = rm.nw;
        out_meta->nh    = rm.nh;
    }
    return rc;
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
