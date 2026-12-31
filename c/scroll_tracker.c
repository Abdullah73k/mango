#include "scroll_tracker.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__) && !defined(SCROLL_TRACKER_FORCE_PORTABLE)
#define MANGO_USE_VDSP 1
#include <Accelerate/Accelerate.h>
#else
#define MANGO_USE_VDSP 0
#endif

#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(SCROLL_TRACKER_FORCE_PORTABLE)
#define MANGO_ST_USE_NEON 1
#include <arm_neon.h>
#else
#define MANGO_ST_USE_NEON 0
#endif

#define ST_NUM_VSTRIPS  7u
#define ST_NUM_HBANDS   3u
#define ST_MAX_DIM      2048u
#define ST_MAX_FFT_N    4096u
#define ST_MAX_FFT_HALF (ST_MAX_FFT_N / 2u)
#define ST_MAX_LOG2N    12u
#define ST_PI_F         3.14159265358979323846f

/* ============================================================================
 * Internal Tracker Struct (Pre-Allocated Scratch, Zero Per-Frame Malloc)
 * ============================================================================ */

struct ScrollTracker {
    int32_t  has_anchor;
    uint32_t anchor_w;
    uint32_t anchor_h;
    uint32_t fft_n_y;
    uint32_t log2n_y;
    uint32_t fft_n_x;
    uint32_t log2n_x;

    float prev_anchor_dx;
    float prev_anchor_dy;

    /* Anchor vertical strip luma & cached forward FFTs */
    float anchor_v_luma[ST_NUM_VSTRIPS][ST_MAX_DIM];
    float anchor_v_grad[ST_NUM_VSTRIPS][ST_MAX_DIM];
    float anchor_v_fft_re[ST_NUM_VSTRIPS][ST_MAX_FFT_HALF];
    float anchor_v_fft_im[ST_NUM_VSTRIPS][ST_MAX_FFT_HALF];
    float anchor_v_var[ST_NUM_VSTRIPS];

    /* Half-res 8-bit anchor luma map (w/2 x h/2) -> 4x faster set_anchor, 150 KB fits in L2! */
    uint8_t *anchor_luma;
    size_t   anchor_luma_cap;
    uint32_t anchor_lw;
    uint32_t anchor_lh;

    /* Scratch buffers for current frame (reused every call) */
    float curr_v_luma[ST_NUM_VSTRIPS][ST_MAX_DIM];
    float curr_v_grad[ST_NUM_VSTRIPS][ST_MAX_DIM];
    float row_diff_mean[ST_MAX_DIM];

    float anchor_h_luma[ST_NUM_HBANDS][ST_MAX_DIM];
    float curr_h_luma[ST_NUM_HBANDS][ST_MAX_DIM];
    float work_sig_a[ST_MAX_FFT_N];
    float work_sig_b[ST_MAX_FFT_N];
    float work_corr[ST_MAX_FFT_N];
    float sum_corr[ST_MAX_FFT_N];

    float fft_a_re[ST_MAX_FFT_HALF];
    float fft_a_im[ST_MAX_FFT_HALF];
    float fft_b_re[ST_MAX_FFT_HALF];
    float fft_b_im[ST_MAX_FFT_HALF];
    float fft_c_re[ST_MAX_FFT_HALF];
    float fft_c_im[ST_MAX_FFT_HALF];

#if MANGO_USE_VDSP
    FFTSetup vdsp_setup;
#else
    float cfft_re[ST_MAX_FFT_N];
    float cfft_im[ST_MAX_FFT_N];
    float cfft_re2[ST_MAX_FFT_N];
    float cfft_im2[ST_MAX_FFT_N];
#endif
};

/* ============================================================================
 * Utilities & Helpers
 * ============================================================================ */

static inline float st_clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static uint32_t next_pow2_min(uint32_t v, uint32_t *out_log2) {
    uint32_t n = 16u;
    uint32_t l2 = 4u;
    while (n < v && l2 < ST_MAX_LOG2N) {
        n <<= 1u;
        l2++;
    }
    if (out_log2) *out_log2 = l2;
    return n;
}

static inline float pixel_luma_approx(const uint8_t *p, int32_t is_bgra) {
    /* Fast BT.601 approx: (R + 2*G + B) * 0.25 -> invariant to B/R swap! */
    (void)is_bgra;
    return (float)((uint32_t)p[0] + ((uint32_t)p[1] << 1u) + (uint32_t)p[2]) * 0.25f;
}

int32_t scroll_tracker_has_vdsp(void) {
    return MANGO_USE_VDSP;
}

ScrollTrackerConfig scroll_tracker_default_config(void) {
    ScrollTrackerConfig c;
    c.trigger_dy_px    = 48.0f;
    c.trigger_dx_px    = 64.0f;
    c.settle_ms        = 55.0;
    c.offscreen_margin = 24.0f;
    c.lead_pad_gain_s  = 0.014f;
    c.lead_pad_max_px  = 12.0f;
    c.grace_frames     = 3;
    c.iou_merge_thresh = 0.30f;
    c.ema_new_weight   = 0.80f;
    return c;
}

ScrollTracker *scroll_tracker_create(void) {
    ScrollTracker *t = (ScrollTracker *)calloc(1u, sizeof(ScrollTracker));
    if (!t) return NULL;
#if MANGO_USE_VDSP
    t->vdsp_setup = vDSP_create_fftsetup(ST_MAX_LOG2N, kFFTRadix2);
    if (!t->vdsp_setup) {
        free(t);
        return NULL;
    }
#endif
    return t;
}

void scroll_tracker_destroy(ScrollTracker *t) {
    if (!t) return;
#if MANGO_USE_VDSP
    if (t->vdsp_setup) {
        vDSP_destroy_fftsetup(t->vdsp_setup);
        t->vdsp_setup = NULL;
    }
#endif
    free(t->anchor_luma);
    free(t);
}

/* ============================================================================
 * 1D Real FFT & Regularized Phase Correlation (vDSP on macOS / Portable Radix-2)
 * ============================================================================ */

#if !MANGO_USE_VDSP
static void portable_fft_c32(float *re, float *im, uint32_t n, int inverse) {
    /* Bit-reversal permutation */
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    const float sign = inverse ? 1.0f : -1.0f;
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        float ang = sign * 2.0f * ST_PI_F / (float)len;
        float wlen_re = cosf(ang);
        float wlen_im = sinf(ang);
        uint32_t half = len >> 1u;
        for (uint32_t i = 0u; i < n; i += len) {
            float w_re = 1.0f;
            float w_im = 0.0f;
            for (uint32_t j = 0u; j < half; j++) {
                uint32_t u = i + j;
                uint32_t v = u + half;
                float vr = re[v] * w_re - im[v] * w_im;
                float vi = re[v] * w_im + im[v] * w_re;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                float nw_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re;
            }
        }
    }
    if (inverse) {
        float inv_n = 1.0f / (float)n;
        for (uint32_t i = 0u; i < n; i++) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}
#endif

/* Compute forward real FFT into packed half-spectrum (out_re[0..N/2-1], out_im[0..N/2-1]). */
static void st_real_fft_forward(
    ScrollTracker *t,
    const float   *sig,
    uint32_t       n,
    uint32_t       log2n,
    float         *out_re,
    float         *out_im
) {
    uint32_t half = n >> 1u;
#if MANGO_USE_VDSP
    DSPSplitComplex split = { .realp = out_re, .imagp = out_im };
    vDSP_ctoz((const DSPComplex *)sig, 2, &split, 1, (vDSP_Length)half);
    vDSP_fft_zrip(t->vdsp_setup, &split, 1, (vDSP_Length)log2n, kFFTDirection_Forward);
#else
    (void)log2n;
    memcpy(t->cfft_re, sig, (size_t)n * sizeof(float));
    memset(t->cfft_im, 0, (size_t)n * sizeof(float));
    portable_fft_c32(t->cfft_re, t->cfft_im, n, 0);
    /* Store DC at re[0], Nyquist at im[0], and bins 1..N/2-1 matching vDSP layout */
    out_re[0] = t->cfft_re[0];
    out_im[0] = t->cfft_re[half];
    for (uint32_t k = 1u; k < half; k++) {
        out_re[k] = t->cfft_re[k];
        out_im[k] = t->cfft_im[k];
    }
#endif
}

/* Compute regularized PHAT cross-correlation r[0..N-1] from cached anchor F and current G.
 * Sign convention: g[y] = f[y - dy] => peak at circular index dy mod N. */
static void st_phase_corr_from_spectra(
    ScrollTracker *t,
    const float   *g_re,
    const float   *g_im,
    const float   *f_re,
    const float   *f_im,
    uint32_t       n,
    uint32_t       log2n,
    float         *out_corr
) {
    uint32_t half = n >> 1u;
    float *c_re = t->fft_c_re;
    float *c_im = t->fft_c_im;

    /* Pass 1: Cross-power C = G * conj(F) and mean magnitude for PHAT regularization */
    c_re[0] = 0.0f; /* Zero DC & Nyquist */
    c_im[0] = 0.0f;
    float mag_sum = 0.0f;
    for (uint32_t k = 1u; k < half; k++) {
        float gr = g_re[k], gi = g_im[k];
        float fr = f_re[k], fi = f_im[k];
        float re = gr * fr + gi * fi;
        float im = gi * fr - gr * fi;
        c_re[k] = re;
        c_im[k] = im;
        mag_sum += sqrtf(re * re + im * im);
    }
    float mean_mag = mag_sum / (float)(half > 1u ? (half - 1u) : 1u);
    float eps = 0.05f * mean_mag + 1e-6f;

    /* Pass 2: Regularized PHAT normalization */
    for (uint32_t k = 1u; k < half; k++) {
        float re = c_re[k];
        float im = c_im[k];
        float inv = 1.0f / (sqrtf(re * re + im * im) + eps);
        c_re[k] = re * inv;
        c_im[k] = im * inv;
    }

#if MANGO_USE_VDSP
    DSPSplitComplex split = { .realp = c_re, .imagp = c_im };
    vDSP_fft_zrip(t->vdsp_setup, &split, 1, (vDSP_Length)log2n, kFFTDirection_Inverse);
    vDSP_ztoc(&split, 1, (DSPComplex *)out_corr, 2, (vDSP_Length)half);
#else
    (void)log2n;
    t->cfft_re2[0] = 0.0f;
    t->cfft_im2[0] = 0.0f;
    t->cfft_re2[half] = 0.0f;
    t->cfft_im2[half] = 0.0f;
    for (uint32_t k = 1u; k < half; k++) {
        t->cfft_re2[k]     = c_re[k];
        t->cfft_im2[k]     = c_im[k];
        t->cfft_re2[n - k] = c_re[k];
        t->cfft_im2[n - k] = -c_im[k];
    }
    portable_fft_c32(t->cfft_re2, t->cfft_im2, n, 1);
    memcpy(out_corr, t->cfft_re2, (size_t)n * sizeof(float));
#endif
}

/* ============================================================================
 * Peak Extraction, PSR, Anti-Chrome Secondary Peak & Parabolic Sub-Pixel Refine
 * ============================================================================ */

typedef struct PeakResult {
    float   shift;
    float   psr;
    int32_t valid;
} PeakResult;

static float compute_psr_at(const float *corr, uint32_t n, int32_t best_shift, int32_t max_shift) {
    uint32_t mask = n - 1u;
    uint32_t best_idx = ((uint32_t)best_shift) & mask;
    float peak_val = corr[best_idx];

    double sum = 0.0;
    double sum2 = 0.0;
    uint32_t cnt = 0u;
    for (int32_t s = -max_shift; s <= max_shift; s++) {
        int32_t dist = s - best_shift;
        if (dist < 0) dist = -dist;
        if (dist <= 6) continue;
        float v = corr[((uint32_t)s) & mask];
        sum  += (double)v;
        sum2 += (double)v * (double)v;
        cnt++;
    }
    if (cnt < 8u) return 0.0f;
    double mean = sum / (double)cnt;
    double var  = (sum2 / (double)cnt) - mean * mean;
    if (var < 1e-12) return 0.0f;
    double std = sqrt(var);
    return (float)(((double)peak_val - mean) / std);
}

static float parabolic_refine(const float *corr, uint32_t n, int32_t s_int) {
    uint32_t mask = n - 1u;
    float y_m = corr[((uint32_t)(s_int - 1)) & mask];
    float y_0 = corr[((uint32_t)s_int)       & mask];
    float y_p = corr[((uint32_t)(s_int + 1)) & mask];
    float denom = y_m - 2.0f * y_0 + y_p;
    if (fabsf(denom) < 1e-9f) return (float)s_int;
    float delta = 0.5f * (y_m - y_p) / denom;
    return (float)s_int + st_clampf(delta, -0.5f, 0.5f);
}

static PeakResult find_correlation_peak(
    const float *corr,
    uint32_t     n,
    int32_t      max_shift,
    float        dirty_ratio
) {
    PeakResult res = { 0.0f, 0.0f, 0 };
    if (max_shift < 4) return res;
    uint32_t mask = n - 1u;

    int32_t best_s = 0;
    float   best_v = -1e30f;
    int32_t best_nz_s = 0;
    float   best_nz_v = -1e30f;

    for (int32_t s = -max_shift; s <= max_shift; s++) {
        float v = corr[((uint32_t)s) & mask];
        if (v > best_v) {
            best_v = v;
            best_s = s;
        }
        if (s < -1 || s > 1) {
            if (v > best_nz_v) {
                best_nz_v = v;
                best_nz_s = s;
            }
        }
    }

    float psr_best = compute_psr_at(corr, n, best_s, max_shift);
    int32_t chosen_s = best_s;
    float   chosen_psr = psr_best;

    /* Anti-sticky-chrome check: sticky chrome sits strictly at s == 0.
     * If top peak sits at s == 0 while frame moved substantially, prefer a strong non-zero peak. */
    if (dirty_ratio > 0.05f && best_s == 0) {
        float psr_nz = compute_psr_at(corr, n, best_nz_s, max_shift);
        if (psr_nz >= 6.0f && psr_nz >= 0.45f * psr_best) {
            chosen_s = best_nz_s;
            chosen_psr = psr_nz;
        }
    }

    res.shift = parabolic_refine(corr, n, chosen_s);
    res.psr   = chosen_psr;
    res.valid = (chosen_psr >= 5.5f) ? 1 : 0;
    return res;
}

/* ============================================================================
 * Strip Projection Extraction & Half-Res Anchor Luma
 * ============================================================================ */

static void compute_vertical_strip_luma(
    const uint8_t *pixels,
    uint32_t       w,
    uint32_t       h,
    uint32_t       stride_bytes,
    int32_t        is_bgra,
    float          out_luma[ST_NUM_VSTRIPS][ST_MAX_DIM]
) {
    uint32_t x_margin = (uint32_t)((float)w * 0.08f);
    uint32_t active_w = (w > 2u * x_margin + ST_NUM_VSTRIPS) ? (w - 2u * x_margin) : w;
    if (active_w == w) x_margin = 0u;

    uint32_t x0[ST_NUM_VSTRIPS];
    uint32_t x1[ST_NUM_VSTRIPS];
    float    inv_cnt[ST_NUM_VSTRIPS];
    const uint32_t step_x = 8u;

    for (uint32_t s = 0u; s < ST_NUM_VSTRIPS; s++) {
        x0[s] = x_margin + (active_w * s) / ST_NUM_VSTRIPS;
        x1[s] = x_margin + (active_w * (s + 1u)) / ST_NUM_VSTRIPS;
        if (x1[s] <= x0[s]) x1[s] = x0[s] + 1u;
        uint32_t cnt = (x1[s] - x0[s] + step_x - 1u) / step_x;
        inv_cnt[s] = 1.0f / (float)(cnt > 0u ? cnt : 1u);
    }

    for (uint32_t y = 0u; y < h; y++) {
        const uint8_t *row = pixels + (size_t)y * (size_t)stride_bytes;
        for (uint32_t s = 0u; s < ST_NUM_VSTRIPS; s++) {
            uint32_t sum = 0u;
            for (uint32_t x = x0[s]; x < x1[s]; x += step_x) {
                const uint8_t *p = row + (size_t)x * 4u;
                sum += (uint32_t)p[0] + ((uint32_t)p[1] << 1u) + (uint32_t)p[2];
            }
            out_luma[s][y] = ((float)sum * 0.25f) * inv_cnt[s];
        }
    }
    (void)is_bgra;
}

static float build_windowed_grad(
    const float *luma,
    uint32_t     len,
    uint32_t     r0,
    uint32_t     r1,
    uint32_t     fft_n,
    float       *out_sig,
    float       *out_raw_grad /* optional */
) {
    memset(out_sig, 0, (size_t)fft_n * sizeof(float));
    if (out_raw_grad) {
        memset(out_raw_grad, 0, (size_t)len * sizeof(float));
    }
    if (r1 <= r0 + 4u || r1 > len) return 0.0f;

    uint32_t span = r1 - r0;
    float inv_span_m1 = 1.0f / (float)(span - 1u);
    double sum = 0.0;
    double sum2 = 0.0;

    for (uint32_t i = 0u; i < span; i++) {
        uint32_t idx = r0 + i;
        float g = (idx > r0) ? (luma[idx] - luma[idx - 1u]) : 0.0f;
        if (out_raw_grad) out_raw_grad[idx] = g;
        float w = 0.5f * (1.0f - cosf(2.0f * ST_PI_F * (float)i * inv_span_m1));
        float gw = g * w;
        out_sig[idx] = gw;
        sum  += (double)g;
        sum2 += (double)g * (double)g;
    }
    double mean = sum / (double)span;
    double var  = (sum2 / (double)span) - mean * mean;
    return (var > 0.0) ? (float)var : 0.0f;
}

/* ============================================================================
 * Anchor Keyframe Setup
 * ============================================================================ */

int32_t scroll_tracker_set_anchor(
    ScrollTracker *t,
    const uint8_t *pixels,
    uint32_t       w,
    uint32_t       h,
    uint32_t       stride_bytes,
    int32_t        is_bgra
) {
    if (!t || !pixels || w < 32u || h < 32u || w > ST_MAX_DIM || h > ST_MAX_DIM) {
        return -1;
    }
    uint32_t stride = (stride_bytes == 0u) ? (w * 4u) : stride_bytes;
    if (stride < w * 4u) return -1;

    t->anchor_w = w;
    t->anchor_h = h;
    t->fft_n_y = next_pow2_min(2u * h, &t->log2n_y);
    t->fft_n_x = next_pow2_min(2u * w, &t->log2n_x);
    t->prev_anchor_dx = 0.0f;
    t->prev_anchor_dy = 0.0f;

    /* 1. Extract 7 vertical strip luma profiles & cache their forward FFTs */
    compute_vertical_strip_luma(pixels, w, h, stride, is_bgra, t->anchor_v_luma);
    for (uint32_t s = 0u; s < ST_NUM_VSTRIPS; s++) {
        t->anchor_v_var[s] = build_windowed_grad(
            t->anchor_v_luma[s], h, 0u, h, t->fft_n_y,
            t->work_sig_a, t->anchor_v_grad[s]
        );
        st_real_fft_forward(
            t, t->work_sig_a, t->fft_n_y, t->log2n_y,
            t->anchor_v_fft_re[s], t->anchor_v_fft_im[s]
        );
    }

    /* 2. Build anti-aliased 2x2 box-averaged half-res 8-bit anchor luma map (w/2 x h/2).
     *    2x2 box averaging eliminates 1-2px B&W manga ink-line aliasing in verify_shift_256
     *    that otherwise caused false scene_cut=1 on crisp manga pages with Brave chrome! */
    uint32_t lw = (w + 1u) >> 1u;
    uint32_t lh = (h + 1u) >> 1u;
    t->anchor_lw = lw;
    t->anchor_lh = lh;
    size_t needed = (size_t)lw * (size_t)lh;
    if (!t->anchor_luma || t->anchor_luma_cap < needed) {
        uint8_t *nb = (uint8_t *)malloc(needed);
        if (!nb) return -2;
        free(t->anchor_luma);
        t->anchor_luma = nb;
        t->anchor_luma_cap = needed;
    }

    for (uint32_t hy = 0u; hy < lh; hy++) {
        uint32_t sy0 = hy << 1u;
        uint32_t sy1 = (sy0 + 1u < h) ? (sy0 + 1u) : sy0;
        const uint8_t *r0 = pixels + (size_t)sy0 * (size_t)stride;
        const uint8_t *r1 = pixels + (size_t)sy1 * (size_t)stride;
        uint8_t *drow = t->anchor_luma + (size_t)hy * (size_t)lw;
        for (uint32_t hx = 0u; hx < lw; hx++) {
            uint32_t sx0 = hx << 1u;
            uint32_t sx1 = (sx0 + 1u < w) ? (sx0 + 1u) : sx0;
            const uint8_t *p00 = r0 + (size_t)sx0 * 4u;
            const uint8_t *p01 = r0 + (size_t)sx1 * 4u;
            const uint8_t *p10 = r1 + (size_t)sx0 * 4u;
            const uint8_t *p11 = r1 + (size_t)sx1 * 4u;
            uint32_t l00 = (uint32_t)p00[0] + ((uint32_t)p00[1] << 1u) + (uint32_t)p00[2];
            uint32_t l01 = (uint32_t)p01[0] + ((uint32_t)p01[1] << 1u) + (uint32_t)p01[2];
            uint32_t l10 = (uint32_t)p10[0] + ((uint32_t)p10[1] << 1u) + (uint32_t)p10[2];
            uint32_t l11 = (uint32_t)p11[0] + ((uint32_t)p11[1] << 1u) + (uint32_t)p11[2];
            drow[hx] = (uint8_t)((l00 + l01 + l10 + l11 + 8u) >> 4u);
        }
    }

    t->has_anchor = 1;
    return 0;
}

/* ============================================================================
 * PSR-Weighted Median Consensus Helper
 * ============================================================================ */

static float psr_weighted_median(const float *vals, const float *weights, uint32_t count) {
    if (count == 0u) return 0.0f;
    if (count == 1u) return vals[0];

    float sv[ST_NUM_VSTRIPS];
    float sw[ST_NUM_VSTRIPS];
    float w_total = 0.0f;
    for (uint32_t i = 0u; i < count; i++) {
        sv[i] = vals[i];
        sw[i] = weights[i];
        w_total += weights[i];
    }
    /* Insertion sort (count <= 5) */
    for (uint32_t i = 1u; i < count; i++) {
        float kv = sv[i], kw = sw[i];
        uint32_t j = i;
        while (j > 0u && sv[j - 1u] > kv) {
            sv[j] = sv[j - 1u];
            sw[j] = sw[j - 1u];
            j--;
        }
        sv[j] = kv;
        sw[j] = kw;
    }
    float acc = 0.0f;
    float half_w = 0.5f * w_total;
    for (uint32_t i = 0u; i < count; i++) {
        acc += sw[i];
        if (acc >= half_w) return sv[i];
    }
    return sv[count - 1u];
}

/* Bilinear sample from 2x2 box-averaged half-res anchor luma map at full-res coordinates (fx, fy).
 * Note: texel (hx, hy) is centered at full-res (2*hx + 0.5, 2*hy + 0.5), so hx = (fx - 0.5) * 0.5. */
static inline float sample_anchor_luma_bilinear(const ScrollTracker *t, float fx, float fy) {
    float hx = (fx - 0.5f) * 0.5f;
    float hy = (fy - 0.5f) * 0.5f;
    float max_x = (float)(t->anchor_lw - 1u);
    float max_y = (float)(t->anchor_lh - 1u);
    if (hx < 0.0f) hx = 0.0f; else if (hx > max_x) hx = max_x;
    if (hy < 0.0f) hy = 0.0f; else if (hy > max_y) hy = max_y;

    uint32_t x0 = (uint32_t)hx;
    uint32_t y0 = (uint32_t)hy;
    uint32_t x1 = (x0 + 1u < t->anchor_lw) ? (x0 + 1u) : x0;
    uint32_t y1 = (y0 + 1u < t->anchor_lh) ? (y0 + 1u) : y0;
    float tx = hx - (float)x0;
    float ty = hy - (float)y0;

    const uint8_t *r0 = t->anchor_luma + (size_t)y0 * (size_t)t->anchor_lw;
    const uint8_t *r1 = t->anchor_luma + (size_t)y1 * (size_t)t->anchor_lw;
    float top = (float)r0[x0] * (1.0f - tx) + (float)r0[x1] * tx;
    float bot = (float)r1[x0] * (1.0f - tx) + (float)r1[x1] * tx;
    return top * (1.0f - ty) + bot * ty;
}

/* Matching 2x2 box-averaged luma of current frame centered at (ix + 0.5, iy + 0.5). */
static inline float sample_curr_luma_2x2(
    const uint8_t *pixels, uint32_t w, uint32_t h, uint32_t stride, uint32_t ix, uint32_t iy
) {
    uint32_t ix1 = (ix + 1u < w) ? (ix + 1u) : ix;
    uint32_t iy1 = (iy + 1u < h) ? (iy + 1u) : iy;
    const uint8_t *r0 = pixels + (size_t)iy  * (size_t)stride;
    const uint8_t *r1 = pixels + (size_t)iy1 * (size_t)stride;
    const uint8_t *p00 = r0 + (size_t)ix  * 4u;
    const uint8_t *p01 = r0 + (size_t)ix1 * 4u;
    const uint8_t *p10 = r1 + (size_t)ix  * 4u;
    const uint8_t *p11 = r1 + (size_t)ix1 * 4u;
    uint32_t s =
        ((uint32_t)p00[0] + ((uint32_t)p00[1] << 1u) + (uint32_t)p00[2]) +
        ((uint32_t)p01[0] + ((uint32_t)p01[1] << 1u) + (uint32_t)p01[2]) +
        ((uint32_t)p10[0] + ((uint32_t)p10[1] << 1u) + (uint32_t)p10[2]) +
        ((uint32_t)p11[0] + ((uint32_t)p11[1] << 1u) + (uint32_t)p11[2]);
    return (float)s * 0.0625f;
}

static void verify_shift_256(
    const ScrollTracker *t,
    const uint8_t       *pixels,
    uint32_t             w,
    uint32_t             h,
    uint32_t             stride,
    int32_t              is_bgra,
    uint32_t             y_top,
    uint32_t             y_bot,
    float                est_dx,
    float                est_dy,
    float               *out_verify_ratio,
    float               *out_mean_sad_shift,
    float               *out_mean_sad_zero,
    uint32_t            *out_vpts
) {
    int32_t dy_int = (int32_t)lrintf(est_dy);
    int32_t dx_int = (int32_t)lrintf(est_dx);
    int32_t ov_y0 = (int32_t)y_top + (dy_int > 0 ? dy_int : 0);
    int32_t ov_y1 = (int32_t)y_bot + (dy_int < 0 ? dy_int : 0);
    if (ov_y0 < (int32_t)y_top) ov_y0 = (int32_t)y_top;
    if (ov_y1 > (int32_t)y_bot) ov_y1 = (int32_t)y_bot;

    int32_t vx0 = (int32_t)((float)w * 0.20f) + (dx_int > 0 ? dx_int : 0);
    int32_t vx1 = (int32_t)((float)w * 0.80f) + (dx_int < 0 ? dx_int : 0);
    int32_t vy0 = ov_y0 + 4;
    int32_t vy1 = ov_y1 - 4;

    double sad_shifted = 0.0;
    double sad_zero    = 0.0;
    uint32_t vpts      = 0u;
    (void)is_bgra;

    if (vx1 > vx0 + 16 && vy1 > vy0 + 16) {
        const uint32_t gx = 16u;
        const uint32_t gy = 16u;
        float step_gx = (float)(vx1 - vx0) / (float)gx;
        float step_gy = (float)(vy1 - vy0) / (float)gy;

        for (uint32_t j = 0u; j < gy; j++) {
            float fy = (float)vy0 + ((float)j + 0.5f) * step_gy;
            uint32_t iy = (uint32_t)fy;
            if (iy + 1u >= h) continue;
            float cy_center = (float)iy + 0.5f;
            float ay_exact = cy_center - est_dy;
            if (ay_exact < 0.5f || ay_exact >= (float)h - 1.5f) continue;

            for (uint32_t i = 0u; i < gx; i++) {
                float fx = (float)vx0 + ((float)i + 0.5f) * step_gx;
                uint32_t ix = (uint32_t)fx;
                if (ix + 1u >= w) continue;
                float cx_center = (float)ix + 0.5f;
                float ax = cx_center - est_dx;
                if (ax < 0.5f || ax >= (float)w - 1.5f) continue;

                float lc = sample_curr_luma_2x2(pixels, w, h, stride, ix, iy);
                float la_shift = sample_anchor_luma_bilinear(t, ax, ay_exact);
                float la_zero  = sample_anchor_luma_bilinear(t, cx_center, cy_center);
                sad_shifted += (double)fabsf(lc - la_shift);
                sad_zero    += (double)fabsf(lc - la_zero);
                vpts++;
            }
        }
    }

    *out_mean_sad_shift = (vpts > 0u) ? (float)(sad_shifted / (double)vpts) : 255.0f;
    if (out_mean_sad_zero) {
        *out_mean_sad_zero = (vpts > 0u) ? (float)(sad_zero / (double)vpts) : 255.0f;
    }
    *out_verify_ratio   = (vpts > 0u) ? (float)(sad_shifted / (sad_zero + 1e-3)) : 1.0f;
    *out_vpts           = vpts;
}

static float estimate_horizontal_dx(
    ScrollTracker *t,
    const uint8_t *pixels,
    uint32_t       w,
    uint32_t       h,
    uint32_t       stride,
    int32_t        is_bgra,
    uint32_t       y_top,
    uint32_t       y_bot,
    float          est_dy
) {
    int32_t dy_int = (int32_t)lrintf(est_dy);
    int32_t ov_y0 = (int32_t)y_top + (dy_int > 0 ? dy_int : 0);
    int32_t ov_y1 = (int32_t)y_bot + (dy_int < 0 ? dy_int : 0);
    if (ov_y0 < (int32_t)y_top) ov_y0 = (int32_t)y_top;
    if (ov_y1 > (int32_t)y_bot) ov_y1 = (int32_t)y_bot;
    if ((ov_y1 - ov_y0) < 64) return 0.0f;

    uint32_t x_margin = (uint32_t)((float)w * 0.08f);
    uint32_t x_lo = x_margin;
    uint32_t x_hi = w - x_margin;
    uint32_t ov_h = (uint32_t)(ov_y1 - ov_y0);

    float cand_dx[ST_NUM_HBANDS];
    float cand_dx_psr[ST_NUM_HBANDS];
    uint32_t n_hvalid = 0u;
    int32_t max_shift_x = (int32_t)((float)(x_hi - x_lo) * 0.35f);
    if (max_shift_x > (int32_t)(t->fft_n_x / 2u) - 8) {
        max_shift_x = (int32_t)(t->fft_n_x / 2u) - 8;
    }

    for (uint32_t b = 0u; b < ST_NUM_HBANDS; b++) {
        int32_t by0 = ov_y0 + (int32_t)((ov_h * b) / ST_NUM_HBANDS);
        int32_t by1 = ov_y0 + (int32_t)((ov_h * (b + 1u)) / ST_NUM_HBANDS);
        if (by1 <= by0 + 4) continue;

        memset(t->anchor_h_luma[b], 0, (size_t)w * sizeof(float));
        memset(t->curr_h_luma[b],   0, (size_t)w * sizeof(float));

        uint32_t rcnt = 0u;
        for (int32_t cy = by0; cy < by1; cy += 4) {
            int32_t ay = cy - dy_int;
            if (ay < 0 || ay >= (int32_t)h) continue;
            uint32_t hay = (uint32_t)ay >> 1u;
            if (hay >= t->anchor_lh) hay = t->anchor_lh - 1u;
            const uint8_t *crow = pixels + (size_t)cy * (size_t)stride;
            const uint8_t *arow = t->anchor_luma + (size_t)hay * (size_t)t->anchor_lw;
            for (uint32_t x = x_lo; x < x_hi; x++) {
                uint32_t hax = x >> 1u;
                if (hax >= t->anchor_lw) hax = t->anchor_lw - 1u;
                t->curr_h_luma[b][x] += pixel_luma_approx(crow + (size_t)x * 4u, is_bgra);
                t->anchor_h_luma[b][x] += (float)arow[hax];
            }
            rcnt++;
        }
        if (rcnt == 0u) continue;
        float inv_rcnt = 1.0f / (float)rcnt;
        for (uint32_t x = x_lo; x < x_hi; x++) {
            t->curr_h_luma[b][x]   *= inv_rcnt;
            t->anchor_h_luma[b][x] *= inv_rcnt;
        }

        float va = build_windowed_grad(t->anchor_h_luma[b], w, x_lo, x_hi, t->fft_n_x, t->work_sig_a, NULL);
        float vb = build_windowed_grad(t->curr_h_luma[b],   w, x_lo, x_hi, t->fft_n_x, t->work_sig_b, NULL);
        if (va < 1.5f || vb < 1.5f) continue;

        st_real_fft_forward(t, t->work_sig_a, t->fft_n_x, t->log2n_x, t->fft_a_re, t->fft_a_im);
        st_real_fft_forward(t, t->work_sig_b, t->fft_n_x, t->log2n_x, t->fft_b_re, t->fft_b_im);
        st_phase_corr_from_spectra(
            t, t->fft_b_re, t->fft_b_im, t->fft_a_re, t->fft_a_im,
            t->fft_n_x, t->log2n_x, t->work_corr
        );
        PeakResult hpk = find_correlation_peak(t->work_corr, t->fft_n_x, max_shift_x, 0.0f);
        if (hpk.valid) {
            cand_dx[n_hvalid] = hpk.shift;
            cand_dx_psr[n_hvalid] = hpk.psr;
            n_hvalid++;
        }
    }
    if (n_hvalid > 0u) {
        float dx_med = psr_weighted_median(cand_dx, cand_dx_psr, n_hvalid);
        return (fabsf(dx_med) < 0.75f) ? 0.0f : dx_med;
    }
    return 0.0f;
}

/* ============================================================================
 * Scroll Estimation (<0.4 ms)
 * ============================================================================ */

int32_t scroll_tracker_estimate(
    ScrollTracker  *t,
    const uint8_t  *pixels,
    uint32_t        w,
    uint32_t        h,
    uint32_t        stride_bytes,
    int32_t         is_bgra,
    ScrollEstimate *out_est
) {
    if (!t || !pixels || !out_est || w < 32u || h < 32u || w > ST_MAX_DIM || h > ST_MAX_DIM) {
        return -1;
    }
    uint32_t stride = (stride_bytes == 0u) ? (w * 4u) : stride_bytes;
    if (stride < w * 4u) return -1;

    memset(out_est, 0, sizeof(*out_est));

    if (!t->has_anchor || t->anchor_w != w || t->anchor_h != h) {
        int32_t rc = scroll_tracker_set_anchor(t, pixels, w, h, stride, is_bgra);
        if (rc != 0) return rc;
        out_est->confidence = 0.0f;
        out_est->scene_cut  = 1;
        return 0;
    }

    /* 1. Extract 7 vertical strip profiles (full-res vertical for 0.40 pt sub-pixel lock!) */
    compute_vertical_strip_luma(pixels, w, h, stride, is_bgra, t->curr_v_luma);

    /* 2. Row temporal difference & dirty ratio (middle strips, ignoring top 10% menu/tab chrome
     *    and bottom 5% status/scrollbar so clocks/tabs never break 0% static idle short-circuit!) */
    uint32_t y_chk0 = h / 10u;
    uint32_t y_chk1 = h - (h / 20u);
    if (y_chk1 <= y_chk0 + 16u) { y_chk0 = 0u; y_chk1 = h; }
    uint32_t dirty_rows = 0u;
    for (uint32_t y = 0u; y < h; y++) {
        float dsum = 0.0f;
        for (uint32_t s = 1u; s < ST_NUM_VSTRIPS - 1u; s++) {
            dsum += fabsf(t->curr_v_luma[s][y] - t->anchor_v_luma[s][y]);
        }
        float dmean = dsum / (float)(ST_NUM_VSTRIPS - 2u);
        t->row_diff_mean[y] = dmean;
        if (y >= y_chk0 && y < y_chk1 && dmean > 2.2f) dirty_rows++;
    }
    float dirty_ratio = (float)dirty_rows / (float)(y_chk1 - y_chk0);
    out_est->dirty_ratio = dirty_ratio;

    /* Fast short-circuit on static / unchanged frame */
    if (dirty_ratio < 0.008f) {
        out_est->anchor_dx = 0.0f;
        out_est->anchor_dy = 0.0f;
        out_est->frame_dx  = 0.0f - t->prev_anchor_dx;
        out_est->frame_dy  = 0.0f - t->prev_anchor_dy;
        out_est->confidence = 1.0f;
        out_est->verify_ratio = 0.0f;
        out_est->mean_sad_shift = 0.0f;
        out_est->median_psr = 30.0f;
        out_est->inlier_strips = (int32_t)ST_NUM_VSTRIPS;
        out_est->scene_cut = 0;
        out_est->need_reanchor = 0;
        t->prev_anchor_dx = 0.0f;
        t->prev_anchor_dy = 0.0f;
        return 0;
    }

    /* 3. Dynamic static-chrome detection (sticky top navbar & bottom toolbar).
     *    After finding the static prefix, trim trailing featureless uniform bands (solid white
     *    or solid black manga page top/bottom margins) back to the real chrome divider edge so
     *    a dark/white manga margin NEVER latches as browser chrome and clips top-of-page blurs! */
    uint32_t y_top = 0u;
    uint32_t max_top = h / 4u;
    uint32_t consec_moving = 0u;
    for (uint32_t y = 0u; y < max_top; y++) {
        if (t->row_diff_mean[y] < 1.5f) {
            y_top = y + 1u;
            consec_moving = 0u;
        } else {
            consec_moving++;
            if (consec_moving >= 4u) break;
        }
    }
    while (y_top > 0u) {
        uint32_t ry = y_top - 1u;
        float lo = t->curr_v_luma[1][ry], hi = lo;
        float vg = 0.0f;
        for (uint32_t s = 1u; s < ST_NUM_VSTRIPS - 1u; s++) {
            float v = t->curr_v_luma[s][ry];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
            if (ry > 0u) vg += fabsf(v - t->curr_v_luma[s][ry - 1u]);
        }
        float vgrad = vg / (float)(ST_NUM_VSTRIPS - 2u);
        float hspan = hi - lo;
        if (vgrad < 1.2f && hspan < 3.0f) {
            y_top--;
        } else {
            break;
        }
    }
    if (y_top > 0u && y_top + 4u < max_top) {
        y_top += 2u; /* Step cleanly past navbar bottom border */
    }

    uint32_t y_bot = h;
    uint32_t min_bot = (h * 3u) / 4u;
    consec_moving = 0u;
    for (uint32_t y = h; y > min_bot; y--) {
        if (t->row_diff_mean[y - 1u] < 1.5f) {
            y_bot = y - 1u;
            consec_moving = 0u;
        } else {
            consec_moving++;
            if (consec_moving >= 4u) break;
        }
    }
    while (y_bot < h) {
        uint32_t ry = y_bot;
        float lo = t->curr_v_luma[1][ry], hi = lo;
        float vg = 0.0f;
        for (uint32_t s = 1u; s < ST_NUM_VSTRIPS - 1u; s++) {
            float v = t->curr_v_luma[s][ry];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
            if (ry + 1u < h) vg += fabsf(v - t->curr_v_luma[s][ry + 1u]);
        }
        float vgrad = vg / (float)(ST_NUM_VSTRIPS - 2u);
        float hspan = hi - lo;
        if (vgrad < 1.2f && hspan < 3.0f) {
            y_bot++;
        } else {
            break;
        }
    }
    if (y_bot < h && y_bot > min_bot + 4u) {
        y_bot -= 2u;
    }
    if (y_bot <= y_top + 64u) {
        y_top = 0u;
        y_bot = h;
    }
    out_est->chrome_top_px = y_top;
    out_est->chrome_bot_px = h - y_bot;

    /* 4. Multi-strip 1D regularized phase correlation for vertical dy */
    int32_t max_shift_y = (int32_t)((float)(y_bot - y_top) * 0.52f);
    if (max_shift_y > (int32_t)(t->fft_n_y / 2u) - 4) {
        max_shift_y = (int32_t)(t->fft_n_y / 2u) - 4;
    }

    float cand_dy[ST_NUM_VSTRIPS];
    float cand_psr[ST_NUM_VSTRIPS];
    uint32_t n_valid = 0u;
    memset(t->sum_corr, 0, (size_t)t->fft_n_y * sizeof(float));

    for (uint32_t s = 0u; s < ST_NUM_VSTRIPS; s++) {
        if (t->anchor_v_var[s] < 2.0f) continue;

        float curr_var = build_windowed_grad(
            t->curr_v_luma[s], h, y_top, y_bot, t->fft_n_y,
            t->work_sig_b, t->curr_v_grad[s]
        );
        if (curr_var < 2.0f) continue;

        /* Suppress any remaining isolated static-chrome edges inside [y_top, y_bot)
         * ONLY when the page actually moved (dirty_ratio >= 0.15); on stationary frames
         * with minor cursor/scrollbar/tooltip changes, zeroing static rows destroys 99%
         * of the page gradient signal and triggers false scene_cut=1 overlay wipes! */
        if (dirty_ratio >= 0.15f) {
            for (uint32_t y = y_top; y < y_bot; y++) {
                float diff = fabsf(t->curr_v_luma[s][y] - t->anchor_v_luma[s][y]);
                if (diff < 1.5f &&
                    fabsf(t->curr_v_grad[s][y]) > 3.0f &&
                    fabsf(t->anchor_v_grad[s][y]) > 3.0f) {
                    t->work_sig_b[y] = 0.0f;
                }
            }
        }

        st_real_fft_forward(t, t->work_sig_b, t->fft_n_y, t->log2n_y, t->fft_b_re, t->fft_b_im);
        st_phase_corr_from_spectra(
            t,
            t->fft_b_re, t->fft_b_im,
            t->anchor_v_fft_re[s], t->anchor_v_fft_im[s],
            t->fft_n_y, t->log2n_y,
            t->work_corr
        );

        /* Accumulate strip correlation across valid shift range for 4-koma alias disambiguation */
        uint32_t ymask = t->fft_n_y - 1u;
        for (int32_t sh = -max_shift_y; sh <= max_shift_y; sh++) {
            uint32_t idx = ((uint32_t)sh) & ymask;
            t->sum_corr[idx] += t->work_corr[idx];
        }

        PeakResult pk = find_correlation_peak(t->work_corr, t->fft_n_y, max_shift_y, dirty_ratio);
        if (pk.valid) {
            cand_dy[n_valid]  = pk.shift;
            cand_psr[n_valid] = pk.psr;
            n_valid++;
        }
    }

    float est_dy = 0.0f;
    float med_psr = 0.0f;
    int32_t inliers = 0;

    if (n_valid > 0u) {
        float dy_med = psr_weighted_median(cand_dy, cand_psr, n_valid);
        float w_sum = 0.0f;
        float dy_sum = 0.0f;
        float inlier_psrs[ST_NUM_VSTRIPS];
        float ones[ST_NUM_VSTRIPS];

        for (uint32_t i = 0u; i < n_valid; i++) {
            if (fabsf(cand_dy[i] - dy_med) <= 3.0f) {
                dy_sum += cand_dy[i] * cand_psr[i];
                w_sum  += cand_psr[i];
                inlier_psrs[inliers] = cand_psr[i];
                ones[inliers] = 1.0f;
                inliers++;
            }
        }
        if (w_sum > 0.0f) {
            est_dy = dy_sum / w_sum;
            med_psr = psr_weighted_median(inlier_psrs, ones, (uint32_t)inliers);
        }
    }

    /* 5. Fast 256-pt check at (dx=0, est_dy): on pure vertical scroll, skip horizontal FFTs! */
    float est_dx = 0.0f;
    float verify_ratio = 1.0f;
    float mean_sad_shift = 255.0f;
    float mean_sad_zero = 255.0f;
    uint32_t vpts = 0u;
    verify_shift_256(t, pixels, w, h, stride, is_bgra, y_top, y_bot, 0.0f, est_dy,
                     &verify_ratio, &mean_sad_shift, &mean_sad_zero, &vpts);

    /* 6. Horizontal dx pass (only when vertical-only lock did not already match pixels cleanly) */
    if (inliers >= 1 && !(vpts >= 32u && verify_ratio < 0.22f && mean_sad_shift < 8.5f)) {
        est_dx = estimate_horizontal_dx(t, pixels, w, h, stride, is_bgra, y_top, y_bot, est_dy);
        if (fabsf(est_dx) >= 0.5f) {
            verify_shift_256(t, pixels, w, h, stride, is_bgra, y_top, y_bot, est_dx, est_dy,
                             &verify_ratio, &mean_sad_shift, &mean_sad_zero, &vpts);
        }
    }

    /* 6B. 4-Koma / Periodic Panel / Dark-Panel Alias Disambiguation:
     * Fires if peak #1 failed pixel verification OR individual strip PSRs were diluted on dark/
     * cross-hatched manga art while sum_corr retains a pixel-verified rigid shift peak. */
    if ((n_valid >= 2u && verify_ratio > 0.35f && mean_sad_shift > 8.0f) ||
        (inliers < 2 && dirty_ratio >= 0.04f)) {
        uint32_t ymask = t->fft_n_y - 1u;
        int32_t excl[8];
        int32_t n_excl = 0;
        if (n_valid >= 2u) {
            excl[n_excl++] = (int32_t)lrintf(est_dy);
        }

        for (int attempt = 0; attempt < 6; attempt++) {
            int32_t best_s = 0;
            float best_v = -1e30f;
            for (int32_t sh = -max_shift_y; sh <= max_shift_y; sh++) {
                if (dirty_ratio > 0.05f && sh >= -1 && sh <= 1) continue;
                int skip = 0;
                for (int e = 0; e < n_excl; e++) {
                    int32_t d = sh - excl[e];
                    if (d < 0) d = -d;
                    if (d <= 8) { skip = 1; break; }
                }
                if (skip) continue;
                float v = t->sum_corr[((uint32_t)sh) & ymask];
                if (v > best_v) {
                    best_v = v;
                    best_s = sh;
                }
            }
            if (n_excl < 8) excl[n_excl++] = best_s;

            float alt_psr = compute_psr_at(t->sum_corr, t->fft_n_y, best_s, max_shift_y);
            float min_alt_psr = (inliers < 2) ? 3.5f : 2.5f;
            if (alt_psr < min_alt_psr) break;

            float alt_dy = parabolic_refine(t->sum_corr, t->fft_n_y, best_s);
            float alt_dx = estimate_horizontal_dx(t, pixels, w, h, stride, is_bgra, y_top, y_bot, alt_dy);
            float alt_vr = 1.0f, alt_sad = 255.0f, alt_sad0 = 255.0f;
            uint32_t alt_vpts = 0u;
            verify_shift_256(t, pixels, w, h, stride, is_bgra, y_top, y_bot, alt_dx, alt_dy,
                             &alt_vr, &alt_sad, &alt_sad0, &alt_vpts);
            int pass_alt = (inliers < 2)
                ? (alt_vpts >= 32u && alt_vr < 0.28f && alt_sad < 10.0f)
                : (alt_vpts >= 32u && alt_sad < mean_sad_shift * 0.5f && alt_vr < 0.30f && alt_sad < 12.0f);
            if (pass_alt) {
                est_dy = alt_dy;
                est_dx = alt_dx;
                verify_ratio = alt_vr;
                mean_sad_shift = alt_sad;
                mean_sad_zero = alt_sad0;
                vpts = alt_vpts;
                /* Multi-peak periodic patterns inflate sidelobe std; floor PSR on verified pixel lock */
                med_psr = (alt_psr < 8.5f && alt_vr < 0.20f && alt_sad < 8.0f) ? 8.5f : alt_psr;
                inliers = (n_valid >= 2u) ? (int32_t)n_valid : 3;
                break;
            }
        }
    }

    /* 7. Combine Confidence & Scene-Cut Decision */
    int32_t hard_fail = 0;
    if (inliers < 2 && !(inliers == 1 && med_psr >= 12.0f)) {
        hard_fail = 1;
    }
    if (vpts < 32u) {
        hard_fail = 1;
    }
    /* On mostly-white manga pages with strong unanimous strip consensus, sad_zero is small;
     * do not false-cut solely on verify_ratio when >=5 strips lock cleanly and SAD is low. */
    int32_t strong_consensus = (inliers >= 5 && med_psr >= 10.0f && mean_sad_shift < 18.0f) ? 1 : 0;
    if (!strong_consensus && verify_ratio > 0.70f && mean_sad_shift > 10.0f) {
        hard_fail = 1;
    }
    if (mean_sad_shift > 28.0f) {
        hard_fail = 1;
    }

    float conf = 0.0f;
    if (!hard_fail) {
        float c_ver = st_clampf((0.70f - verify_ratio) / 0.35f, 0.0f, 1.0f);
        float c_sad = st_clampf((26.0f - mean_sad_shift) / 16.0f, 0.0f, 1.0f);
        float c_psr = st_clampf((med_psr - 5.5f) / 6.0f, 0.0f, 1.0f);
        float c_inl = st_clampf((float)inliers / 3.0f, 0.0f, 1.0f);
        float c_fit = (c_ver > c_sad) ? c_ver : c_sad; /* Handles near-zero shifts cleanly */
        conf = st_clampf(0.50f * c_fit + 0.30f * c_psr + 0.20f * c_inl, 0.0f, 1.0f);
    }

    int32_t scene_cut = (hard_fail || conf < 0.55f) ? 1 : 0;

    /* Anti-false-cut guard on stationary pages with minor UI overlays / cursor / scrollbar /
     * hover tooltips: if unshifted 256-pt luma error vs anchor is tiny, NEVER wipe blurs! */
    if (scene_cut && vpts >= 32u &&
        ((dirty_ratio < 0.15f && mean_sad_zero < 8.0f) ||
         (dirty_ratio < 0.25f && mean_sad_zero < 5.0f))) {
        out_est->anchor_dx      = 0.0f;
        out_est->anchor_dy      = 0.0f;
        out_est->frame_dx       = 0.0f - t->prev_anchor_dx;
        out_est->frame_dy       = 0.0f - t->prev_anchor_dy;
        out_est->confidence     = 0.90f;
        out_est->verify_ratio   = 0.0f;
        out_est->mean_sad_shift = mean_sad_zero;
        out_est->median_psr     = 20.0f;
        out_est->inlier_strips  = (int32_t)ST_NUM_VSTRIPS;
        out_est->scene_cut      = 0;
        out_est->need_reanchor  = 0;
        t->prev_anchor_dx       = 0.0f;
        t->prev_anchor_dy       = 0.0f;
        return 0;
    }

    out_est->verify_ratio   = verify_ratio;
    out_est->mean_sad_shift = mean_sad_shift;
    out_est->median_psr     = med_psr;
    out_est->inlier_strips  = inliers;
    out_est->confidence     = conf;
    out_est->scene_cut      = scene_cut;

    if (scene_cut) {
        out_est->anchor_dx     = 0.0f;
        out_est->anchor_dy     = 0.0f;
        out_est->frame_dx      = 0.0f;
        out_est->frame_dy      = 0.0f;
        out_est->need_reanchor = 1;
    } else {
        out_est->anchor_dx = est_dx;
        out_est->anchor_dy = est_dy;
        out_est->frame_dx  = est_dx - t->prev_anchor_dx;
        out_est->frame_dy  = est_dy - t->prev_anchor_dy;
        t->prev_anchor_dx  = est_dx;
        t->prev_anchor_dy  = est_dy;

        float content_h = (float)(y_bot - y_top);
        int32_t far_y = (fabsf(est_dy) > 0.14f * content_h) ? 1 : 0;
        int32_t far_x = (fabsf(est_dx) > 0.18f * (float)w) ? 1 : 0;
        out_est->need_reanchor = (far_y || far_x) ? 1 : 0;
    }
    return 0;
}

/* ============================================================================
 * High-Level Box State Machine (Rigid Shift + World-Space Memory + Delta-Y)
 * ============================================================================ */

static float box_area_f(float x1, float y1, float x2, float y2) {
    return fmaxf(0.0f, x2 - x1) * fmaxf(0.0f, y2 - y1);
}

static float box_inter_f(
    float ax1, float ay1, float ax2, float ay2,
    float bx1, float by1, float bx2, float by2
) {
    float ix1 = (ax1 > bx1) ? ax1 : bx1;
    float iy1 = (ay1 > by1) ? ay1 : by1;
    float ix2 = (ax2 < bx2) ? ax2 : bx2;
    float iy2 = (ay2 < by2) ? ay2 : by2;
    if (ix2 <= ix1 || iy2 <= iy1) return 0.0f;
    return (ix2 - ix1) * (iy2 - iy1);
}

static float box_iou(const ScrollBox *a, const ScrollBox *b) {
    float inter = box_inter_f(a->x1, a->y1, a->x2, a->y2, b->x1, b->y1, b->x2, b->y2);
    if (inter <= 0.0f) return 0.0f;
    float area_a = box_area_f(a->x1, a->y1, a->x2, a->y2);
    float area_b = box_area_f(b->x1, b->y1, b->x2, b->y2);
    float uni = area_a + area_b - inter;
    return (uni > 1e-6f) ? (inter / uni) : 0.0f;
}

static float box_max_edge_delta(const ScrollBox *a, const ScrollBox *b) {
    float d1 = fabsf(a->x1 - b->x1);
    float d2 = fabsf(a->y1 - b->y1);
    float d3 = fabsf(a->x2 - b->x2);
    float d4 = fabsf(a->y2 - b->y2);
    float m12 = (d1 > d2) ? d1 : d2;
    float m34 = (d3 > d4) ? d3 : d4;
    return (m12 > m34) ? m12 : m34;
}

/* Returns >0 match score if boxes associate via IoU OR tight containment (e.g. partial Pass-1
 * crop inside a full Deep Pass-2 box), 0 otherwise. */
static float box_match_score(const ScrollBox *a, const ScrollBox *b, float iou_thresh) {
    float inter = box_inter_f(a->x1, a->y1, a->x2, a->y2, b->x1, b->y1, b->x2, b->y2);
    if (inter <= 0.0f) return 0.0f;
    float aa = box_area_f(a->x1, a->y1, a->x2, a->y2);
    float ab = box_area_f(b->x1, b->y1, b->x2, b->y2);
    float uni = aa + ab - inter;
    float iou = (uni > 1e-6f) ? (inter / uni) : 0.0f;
    if (iou >= iou_thresh) return iou;
    float min_a = (aa < ab) ? aa : ab;
    float max_a = (aa > ab) ? aa : ab;
    if (min_a > 1e-6f && max_a > 1e-6f) {
        float cov_min = inter / min_a;
        float cov_max = inter / max_a;
        if (cov_min >= 0.60f && cov_max >= 0.18f) {
            return 0.5f * iou + 0.25f * cov_min;
        }
    }
    return 0.0f;
}

static inline ScrollBox world_box_to_screen(
    const ScrollWorldBox *wb,
    float                 cum_dx,
    float                 cum_dy,
    int32_t               grace_frames
) {
    ScrollBox b;
    b.x1            = wb->wx1 + cum_dx;
    b.y1            = wb->wy1 + cum_dy;
    b.x2            = wb->wx2 + cum_dx;
    b.y2            = wb->wy2 + cum_dy;
    b.conf          = wb->conf;
    b.kind          = wb->kind;
    b.grace_left    = grace_frames;
    b.verified_deep = wb->verified_deep;
    return b;
}

static float world_box_identity_score(const ScrollBox *a, const ScrollBox *b, float req_iou) {
    float inter = box_inter_f(a->x1, a->y1, a->x2, a->y2, b->x1, b->y1, b->x2, b->y2);
    if (inter <= 0.0f) return 0.0f;
    float aa = box_area_f(a->x1, a->y1, a->x2, a->y2);
    float ab = box_area_f(b->x1, b->y1, b->x2, b->y2);
    float uni = aa + ab - inter;
    float iou = (uni > 1e-6f) ? (inter / uni) : 0.0f;
    if (iou >= req_iou) return iou;
    /* Also match strongly contained clipped-entry boxes (inter / min_area >= 0.85) so a
     * partially entered box expands cleanly in-place without duplicating in world memory,
     * while keeping adjacent overlapping regions (e.g. chest + torso at ~0.57) distinct! */
    float min_a = (aa < ab) ? aa : ab;
    if (min_a > 1e-6f && (inter / min_a) >= 0.85f) {
        return 0.5f * iou + 0.25f * (inter / min_a);
    }
    return 0.0f;
}

static int32_t world_cache_find_match(
    const ScrollBoxState *st,
    const ScrollBox      *screen_box,
    float                 iou_thresh
) {
    float req_iou = (iou_thresh > 0.45f) ? iou_thresh : 0.45f;
    int32_t best_idx = -1;
    float best_sc = 0.0f;
    for (uint32_t i = 0u; i < st->world_count; i++) {
        ScrollBox wb_s = world_box_to_screen(&st->world_boxes[i], st->cum_dx, st->cum_dy, 0);
        float sc = world_box_identity_score(screen_box, &wb_s, req_iou);
        if (sc > best_sc) {
            best_sc = sc;
            best_idx = (int32_t)i;
        }
    }
    return best_idx;
}

static void world_cache_remove_idx(ScrollBoxState *st, uint32_t idx) {
    if (idx >= st->world_count) return;
    st->world_count--;
    if (idx < st->world_count) {
        st->world_boxes[idx] = st->world_boxes[st->world_count];
    }
}

/* Insert or update a box in invariant page/world coordinates (wx = x - cum_dx, wy = y - cum_dy). */
static void world_cache_upsert(
    ScrollBoxState  *st,
    const ScrollBox *screen_box,
    int32_t          is_deep_verified,
    float            ema_w
) {
    int32_t idx = world_cache_find_match(st, screen_box, st->cfg.iou_merge_thresh);
    float wx1 = screen_box->x1 - st->cum_dx;
    float wy1 = screen_box->y1 - st->cum_dy;
    float wx2 = screen_box->x2 - st->cum_dx;
    float wy2 = screen_box->y2 - st->cum_dy;

    if (idx >= 0) {
        ScrollWorldBox *wb = &st->world_boxes[idx];
        ScrollBox wb_s = world_box_to_screen(wb, st->cum_dx, st->cum_dy, 0);
        float edge_delta = box_max_edge_delta(&wb_s, screen_box);
        float iou = box_iou(&wb_s, screen_box);

        if (is_deep_verified) {
            float old_a = box_area_f(wb->wx1, wb->wy1, wb->wx2, wb->wy2);
            float new_a = box_area_f(wx1, wy1, wx2, wy2);
            if (wb->verified_deep && (edge_delta <= 8.0f || new_a < old_a * 0.92f)) {
                /* Anti-jitter deadband & anti-shrink: keep rock-steady verified world envelope
                 * (expand smoothly when clearer view sees more, never pump inward on crop jitter!). */
            } else {
                float w = (wb->verified_deep && iou >= 0.60f && edge_delta <= 16.0f) ? 0.35f : ema_w;
                float wo = 1.0f - w;
                wb->wx1 = wo * wb->wx1 + w * wx1;
                wb->wy1 = wo * wb->wy1 + w * wy1;
                wb->wx2 = wo * wb->wx2 + w * wx2;
                wb->wy2 = wo * wb->wy2 + w * wy2;
            }
            wb->verified_deep = 1;
            wb->deep_miss_cnt = 0;
        } else if (wb->verified_deep) {
            /* NEVER shrink or destabilize a deep-verified world box using a shallow Pass-1 hit */
            float old_a = box_area_f(wb->wx1, wb->wy1, wb->wx2, wb->wy2);
            float new_a = box_area_f(wx1, wy1, wx2, wy2);
            if (new_a > old_a * 1.15f && edge_delta > 6.0f) {
                wb->wx1 = 0.70f * wb->wx1 + 0.30f * wx1;
                wb->wy1 = 0.70f * wb->wy1 + 0.30f * wy1;
                wb->wx2 = 0.70f * wb->wx2 + 0.30f * wx2;
                wb->wy2 = 0.70f * wb->wy2 + 0.30f * wy2;
            }
        } else {
            float wo = 1.0f - ema_w;
            wb->wx1 = wo * wb->wx1 + ema_w * wx1;
            wb->wy1 = wo * wb->wy1 + ema_w * wy1;
            wb->wx2 = wo * wb->wx2 + ema_w * wx2;
            wb->wy2 = wo * wb->wy2 + ema_w * wy2;
        }
        if (screen_box->conf > wb->conf) wb->conf = screen_box->conf;
        wb->seen_count++;
        wb->last_seen_seq = st->last_frame_seq;
        return;
    }

    /* Evict oldest entry (preferring non-deep entries) if full */
    uint32_t dst = st->world_count;
    if (dst >= SCROLL_MAX_WORLD_BOXES) {
        uint32_t evict = 0u;
        int32_t found_shallow = 0;
        for (uint32_t i = 0u; i < st->world_count; i++) {
            if (!st->world_boxes[i].verified_deep) {
                if (!found_shallow || st->world_boxes[i].last_seen_seq < st->world_boxes[evict].last_seen_seq) {
                    evict = i;
                    found_shallow = 1;
                }
            } else if (!found_shallow && st->world_boxes[i].last_seen_seq < st->world_boxes[evict].last_seen_seq) {
                evict = i;
            }
        }
        dst = evict;
    } else {
        st->world_count++;
    }

    ScrollWorldBox *wb = &st->world_boxes[dst];
    wb->wx1           = wx1;
    wb->wy1           = wy1;
    wb->wx2           = wx2;
    wb->wy2           = wy2;
    wb->conf          = screen_box->conf;
    wb->kind          = screen_box->kind;
    wb->verified_deep = is_deep_verified ? 1 : 0;
    wb->seen_count    = 1;
    wb->deep_miss_cnt = 0;
    wb->last_seen_seq = st->last_frame_seq;
}

/* Rehydrate any persistent verified world-space box that just scrolled back into view (0 ms!). */
static int32_t world_cache_rehydrate(ScrollBoxState *st, float img_w, float img_h) {
    if (st->world_count == 0u) return 0;
    float clip_top = (st->content_top_px > 0.0f && st->content_top_px < img_h * 0.25f)
        ? st->content_top_px : 0.0f;
    float clip_bot = (st->content_bot_px > 0.0f && st->content_bot_px < img_h * 0.25f)
        ? (img_h - st->content_bot_px) : img_h;
    const float enter_margin = 12.0f; /* < offscreen_margin (24 px) for clean edge hysteresis */
    int32_t added = 0;

    for (uint32_t i = 0u; i < st->world_count; i++) {
        const ScrollWorldBox *wb = &st->world_boxes[i];
        if (!wb->verified_deep && wb->seen_count < 2) continue;

        ScrollBox sb = world_box_to_screen(wb, st->cum_dx, st->cum_dy, st->cfg.grace_frames);
        if (sb.x2 <= -enter_margin || sb.x1 >= img_w + enter_margin ||
            sb.y2 <= clip_top - enter_margin || sb.y1 >= clip_bot + enter_margin) {
            continue;
        }

        int32_t already_present = 0;
        float sb_area = box_area_f(sb.x1, sb.y1, sb.x2, sb.y2);
        for (uint32_t k = 0u; k < st->explicit_count; k++) {
            const ScrollBox *ex = &st->explicit_boxes[k];
            float iou = box_iou(&sb, ex);
            float inter = box_inter_f(sb.x1, sb.y1, sb.x2, sb.y2, ex->x1, ex->y1, ex->x2, ex->y2);
            /* Only consider `sb` already present if IoU >= 0.45 OR `ex` already covers >= 85% of `sb`.
             * NEVER let a small existing sub-box block a larger verified world box from rehydrating! */
            if (iou >= 0.45f || (sb_area > 1e-6f && (inter / sb_area) >= 0.85f)) {
                if (wb->verified_deep) st->explicit_boxes[k].verified_deep = 1;
                already_present = 1;
                break;
            }
        }
        if (!already_present && st->explicit_count < SCROLL_MAX_EXPLICIT_BOXES) {
            st->explicit_boxes[st->explicit_count++] = sb;
            added = 1;
        }
    }
    return added;
}

static void shift_and_prune_boxes(
    ScrollBox *boxes,
    uint32_t  *count,
    float      dx,
    float      dy,
    float      img_w,
    float      img_h,
    float      margin
) {
    uint32_t dst = 0u;
    for (uint32_t i = 0u; i < *count; i++) {
        ScrollBox b = boxes[i];
        b.x1 += dx;
        b.x2 += dx;
        b.y1 += dy;
        b.y2 += dy;
        if (b.x2 < -margin || b.x1 > img_w + margin ||
            b.y2 < -margin || b.y1 > img_h + margin) {
            continue;
        }
        boxes[dst++] = b;
    }
    *count = dst;
}

void scroll_state_init(ScrollBoxState *st, const ScrollTrackerConfig *cfg) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->cfg = cfg ? *cfg : scroll_tracker_default_config();
}

int32_t scroll_state_has_active_deep_boxes(const ScrollBoxState *st) {
    if (!st) return 0;
    for (uint32_t i = 0u; i < st->explicit_count; i++) {
        if (st->explicit_boxes[i].verified_deep) return 1;
    }
    return 0;
}

int32_t scroll_state_needs_settle_scan(const ScrollBoxState *st) {
    if (!st || !st->dirty_since_settle) return 0;
    if (!st->has_settled_deep) return 1;
    /* If any active box hasn't been deep-verified yet, always settle to confirm/refine/prune it */
    for (uint32_t i = 0u; i < st->explicit_count; i++) {
        if (!st->explicit_boxes[i].verified_deep) return 1;
    }
    /* Suppress needless settle jitter for tiny < 16 px micro-scrolls on an already deep-settled page */
    if (fabsf(st->cum_dy - st->last_deep_settle_dy) >= 16.0f ||
        fabsf(st->cum_dx - st->last_deep_settle_dx) >= 16.0f) {
        return 1;
    }
    return 0;
}

ScrollTriggerReason scroll_state_on_frame(
    ScrollBoxState       *st,
    uint64_t              frame_seq,
    double                now_ms,
    float                 img_w,
    float                 img_h,
    const ScrollEstimate *est
) {
    if (!st || !est) return SCROLL_TRIGGER_NONE;

    double dt_ms = (st->last_frame_ms > 0.0 && now_ms > st->last_frame_ms)
        ? (now_ms - st->last_frame_ms)
        : 16.6667;
    if (dt_ms < 1.0) dt_ms = 1.0;
    if (dt_ms > 250.0) dt_ms = 250.0;
    st->last_frame_ms = now_ms;
    st->last_frame_seq = frame_seq;
    st->rehydrated_on_frame = 0;

    ScrollTriggerReason reason = SCROLL_TRIGGER_NONE;

    if (est->scene_cut) {
        st->cut_epoch++;
        st->explicit_count = 0u;
        st->shield_count   = 0u;
        st->world_count    = 0u;
        st->has_settled_deep = 0;
        st->last_deep_settle_dx = st->cum_dx;
        st->last_deep_settle_dy = st->cum_dy;
        st->accum_dx_since_scan = 0.0f;
        st->accum_dy_since_scan = 0.0f;
        st->vx_px_s  = 0.0f;
        st->vy_px_s  = 0.0f;
        st->ax_px_s2 = 0.0f;
        st->ay_px_s2 = 0.0f;
        st->dirty_since_settle = 0;
        st->last_motion_ms = now_ms;
        st->content_top_px = 0.0f;
        st->content_bot_px = 0.0f;
        st->chrome_top_streak = 0u;
        st->chrome_bot_streak = 0u;
        reason = SCROLL_TRIGGER_SCENE_CUT;
    } else {
        float fdx = est->frame_dx;
        float fdy = est->frame_dy;

        st->cum_dx += fdx;
        st->cum_dy += fdy;
        st->accum_dx_since_scan += fdx;
        st->accum_dy_since_scan += fdy;

        /* Instantaneous velocity & acceleration smoothed with EMA; clean decay at rest */
        float dt_s = (float)(dt_ms * 0.001);
        float prev_vx = st->vx_px_s;
        float prev_vy = st->vy_px_s;
        if (fabsf(fdx) < 0.25f && fabsf(fdy) < 0.25f) {
            float decay = expf(-dt_s / 0.018f);
            st->vx_px_s *= decay;
            st->vy_px_s *= decay;
            if (fabsf(st->vx_px_s) < 1.0f) st->vx_px_s = 0.0f;
            if (fabsf(st->vy_px_s) < 1.0f) st->vy_px_s = 0.0f;
            st->ax_px_s2 *= decay;
            st->ay_px_s2 *= decay;
            if (fabsf(st->ax_px_s2) < 10.0f) st->ax_px_s2 = 0.0f;
            if (fabsf(st->ay_px_s2) < 10.0f) st->ay_px_s2 = 0.0f;
        } else {
            float inst_vx = fdx / dt_s;
            float inst_vy = fdy / dt_s;
            st->vx_px_s = 0.25f * prev_vx + 0.75f * inst_vx;
            st->vy_px_s = 0.25f * prev_vy + 0.75f * inst_vy;
            float inst_ax = st_clampf((inst_vx - prev_vx) / dt_s, -15000.0f, 15000.0f);
            float inst_ay = st_clampf((inst_vy - prev_vy) / dt_s, -15000.0f, 15000.0f);
            st->ax_px_s2 = 0.50f * st->ax_px_s2 + 0.50f * inst_ax;
            st->ay_px_s2 = 0.50f * st->ay_px_s2 + 0.50f * inst_ay;
        }

        if (fabsf(fdx) >= 0.5f || fabsf(fdy) >= 0.5f) {
            st->last_motion_ms = now_ms;
            st->dirty_since_settle = 1;
            /* Learn fixed browser navbar/footer boundaries conservatively across >=3 real
             * vertical scroll frames (capped at 14% top / 10% bottom, and uniform page margins
             * already trimmed back to real divider edges above). */
            if (fabsf(fdy) >= 4.0f) {
                uint32_t max_top_chrome = (uint32_t)(img_h * 0.14f);
                uint32_t max_bot_chrome = (uint32_t)(img_h * 0.10f);
                if (est->chrome_top_px >= 12u && est->chrome_top_px <= max_top_chrome) {
                    st->chrome_top_streak++;
                    float obs_top = (float)(est->chrome_top_px > 2u ? (est->chrome_top_px - 2u) : 0u);
                    if (st->content_top_px > 0.0f && obs_top < st->content_top_px) {
                        st->content_top_px = obs_top;
                    } else if (st->chrome_top_streak >= 3u) {
                        st->content_top_px = (st->content_top_px <= 0.0f)
                            ? obs_top : fminf(st->content_top_px, obs_top);
                    }
                } else if (est->chrome_top_px < 8u) {
                    st->chrome_top_streak = 0u;
                    st->content_top_px = 0.0f;
                }
                if (est->chrome_bot_px >= 12u && est->chrome_bot_px <= max_bot_chrome) {
                    st->chrome_bot_streak++;
                    float obs_bot = (float)(est->chrome_bot_px > 2u ? (est->chrome_bot_px - 2u) : 0u);
                    if (st->content_bot_px > 0.0f && obs_bot < st->content_bot_px) {
                        st->content_bot_px = obs_bot;
                    } else if (st->chrome_bot_streak >= 3u) {
                        st->content_bot_px = (st->content_bot_px <= 0.0f)
                            ? obs_bot : fminf(st->content_bot_px, obs_bot);
                    }
                } else if (est->chrome_bot_px < 8u) {
                    st->chrome_bot_streak = 0u;
                    st->content_bot_px = 0.0f;
                }
            }
            shift_and_prune_boxes(st->explicit_boxes, &st->explicit_count,
                                  fdx, fdy, img_w, img_h, st->cfg.offscreen_margin);
            shift_and_prune_boxes(st->shield_boxes, &st->shield_count,
                                  fdx, fdy, img_w, img_h, st->cfg.offscreen_margin);
            /* Instant 0-ms re-entry of verified page boxes scrolling back into the viewport! */
            st->rehydrated_on_frame = world_cache_rehydrate(st, img_w, img_h);
        }

        if (!st->has_scanned_once) {
            reason = SCROLL_TRIGGER_INIT;
        } else if (fabsf(st->accum_dy_since_scan) >= st->cfg.trigger_dy_px ||
                   fabsf(st->accum_dx_since_scan) >= st->cfg.trigger_dx_px) {
            reason = SCROLL_TRIGGER_DISPLACEMENT;
        } else if (scroll_state_needs_settle_scan(st) &&
                   fabsf(st->vx_px_s) < 15.0f &&
                   fabsf(st->vy_px_s) < 15.0f &&
                   (now_ms - st->last_motion_ms) >= st->cfg.settle_ms) {
            reason = SCROLL_TRIGGER_SETTLE;
        }
    }

    /* Record cumulative scroll state into 128-entry ring buffer for async Delta-Y compensation */
    ScrollRingEntry *slot = &st->ring[frame_seq & (SCROLL_RING_SIZE - 1u)];
    slot->frame_seq = frame_seq;
    slot->cum_dx    = st->cum_dx;
    slot->cum_dy    = st->cum_dy;
    slot->cut_epoch = st->cut_epoch;
    slot->valid     = 1;

    return reason;
}

void scroll_state_mark_scan_dispatched(ScrollBoxState *st, ScrollTriggerReason reason) {
    if (!st) return;
    st->has_scanned_once = 1;
    st->accum_dx_since_scan = 0.0f;
    st->accum_dy_since_scan = 0.0f;
    if (reason == SCROLL_TRIGGER_SETTLE || reason == SCROLL_TRIGGER_SCENE_CUT || reason == SCROLL_TRIGGER_INIT) {
        st->dirty_since_settle = 0;
    }
}

int32_t scroll_state_apply_async_detections(
    ScrollBoxState  *st,
    uint64_t         snapshot_frame_seq,
    uint32_t         snapshot_cut_epoch,
    float            img_w,
    float            img_h,
    const ScrollBox *new_explicit,
    uint32_t         new_explicit_count,
    const ScrollBox *new_shields,
    uint32_t         new_shield_count,
    int32_t          is_full_scan,
    float           *out_inflight_dx,
    float           *out_inflight_dy
) {
    if (!st) return 0;
    if (out_inflight_dx) *out_inflight_dx = 0.0f;
    if (out_inflight_dy) *out_inflight_dy = 0.0f;

    /* Discard stale results if a scene cut occurred while ANE was in flight! */
    if (snapshot_cut_epoch != st->cut_epoch) {
        return 0;
    }

    float inflight_dx = 0.0f;
    float inflight_dy = 0.0f;
    const ScrollRingEntry *slot = &st->ring[snapshot_frame_seq & (SCROLL_RING_SIZE - 1u)];
    if (!slot->valid || slot->frame_seq != snapshot_frame_seq || slot->cut_epoch != snapshot_cut_epoch) {
        /* Discard stale inference whose ring slot was overwritten instead of applying with inflight=0 */
        return 0;
    }
    inflight_dx = st->cum_dx - slot->cum_dx;
    inflight_dy = st->cum_dy - slot->cum_dy;
    if (out_inflight_dx) *out_inflight_dx = inflight_dx;
    if (out_inflight_dy) *out_inflight_dy = inflight_dy;

    /* ScrollApplyMode semantics:
     *   0 (ADDITIVE):                Phase 1 when Phase 2 follows -> NEVER delete existing boxes!
     *   1/2 (MIDSCROLL_FULL/NOSH):   Mid-scroll shallow Pass 1 -> NEVER drop verified_deep boxes!
     *   3/4 (SETTLE_DEEP/NOSH):      Complete uncancelled Deep Pass 2 (or safe-gate clear on 4)
     *   5/6 (SETTLE_SHALLOW/NOSH):   Settle Pass 1 when Deep Pass 2 did not run */
    int is_additive       = (is_full_scan == SCROLL_APPLY_ADDITIVE) ? 1 : 0;
    int is_midscroll      = (is_full_scan == SCROLL_APPLY_MIDSCROLL_FULL ||
                             is_full_scan == SCROLL_APPLY_MIDSCROLL_NOSHIELD) ? 1 : 0;
    int is_settle_deep    = (is_full_scan == SCROLL_APPLY_SETTLE_DEEP ||
                             is_full_scan == SCROLL_APPLY_SETTLE_DEEP_NOSHIELD) ? 1 : 0;
    int is_safe_gate_clr  = (is_full_scan == SCROLL_APPLY_SETTLE_DEEP_NOSHIELD &&
                             new_explicit_count == 0u) ? 1 : 0;
    int is_settle_shallow = (is_full_scan == SCROLL_APPLY_SETTLE_SHALLOW ||
                             is_full_scan == SCROLL_APPLY_SETTLE_SHALLOW_NOSHIELD) ? 1 : 0;

    /* Transform newly detected explicit boxes forward by (inflight_dx, inflight_dy) */
    ScrollBox shifted_new[SCROLL_MAX_EXPLICIT_BOXES];
    uint32_t n_new = 0u;
    uint32_t cap_new = (new_explicit_count > SCROLL_MAX_EXPLICIT_BOXES)
        ? SCROLL_MAX_EXPLICIT_BOXES : new_explicit_count;
    for (uint32_t i = 0u; i < cap_new && new_explicit; i++) {
        ScrollBox b = new_explicit[i];
        b.x1 += inflight_dx;
        b.x2 += inflight_dx;
        b.y1 += inflight_dy;
        b.y2 += inflight_dy;
        b.grace_left = st->cfg.grace_frames;
        if (is_settle_deep) b.verified_deep = 1;
        if (b.x2 < -st->cfg.offscreen_margin || b.x1 > img_w + st->cfg.offscreen_margin ||
            b.y2 < -st->cfg.offscreen_margin || b.y1 > img_h + st->cfg.offscreen_margin) {
            continue;
        }
        shifted_new[n_new++] = b;
    }

    uint8_t matched_new[SCROLL_MAX_EXPLICIT_BOXES];
    memset(matched_new, 0, sizeof(matched_new));

    ScrollBox merged[SCROLL_MAX_EXPLICIT_BOXES];
    uint32_t n_merged = 0u;
    float clip_top = (st->content_top_px > 0.0f && st->content_top_px < img_h * 0.25f)
        ? st->content_top_px : 0.0f;
    float clip_bot = (st->content_bot_px > 0.0f && st->content_bot_px < img_h * 0.25f)
        ? (img_h - st->content_bot_px) : img_h;

    for (uint32_t i = 0u; i < st->explicit_count; i++) {
        ScrollBox old_b = st->explicit_boxes[i];
        int32_t best_j = -1;
        float best_score = 0.0f;
        for (uint32_t j = 0u; j < n_new; j++) {
            if (matched_new[j]) continue;
            float sc = box_match_score(&old_b, &shifted_new[j], st->cfg.iou_merge_thresh);
            if (sc > best_score) {
                best_score = sc;
                best_j = (int32_t)j;
            }
        }

        if (best_j >= 0) {
            matched_new[best_j] = 1u;
            ScrollBox nb = shifted_new[best_j];
            ScrollBox m = nb;
            float edge_delta = box_max_edge_delta(&old_b, &nb);
            float iou = box_iou(&old_b, &nb);

            if (is_settle_deep) {
                m.verified_deep = 1;
                float old_a = box_area_f(old_b.x1, old_b.y1, old_b.x2, old_b.y2);
                float new_a = box_area_f(nb.x1, nb.y1, nb.x2, nb.y2);
                if (old_b.verified_deep && (edge_delta <= 8.0f || new_a < old_a * 0.92f)) {
                    /* Anti-jitter deadband & anti-shrink: keep rock-steady verified envelope */
                    m.x1 = old_b.x1; m.y1 = old_b.y1;
                    m.x2 = old_b.x2; m.y2 = old_b.y2;
                } else {
                    float w_new = (old_b.verified_deep && iou >= 0.60f && edge_delta <= 16.0f) ? 0.35f : 0.85f;
                    float w_old = 1.0f - w_new;
                    m.x1 = w_old * old_b.x1 + w_new * nb.x1;
                    m.y1 = w_old * old_b.y1 + w_new * nb.y1;
                    m.x2 = w_old * old_b.x2 + w_new * nb.x2;
                    m.y2 = w_old * old_b.y2 + w_new * nb.y2;
                }
            } else if (old_b.verified_deep) {
                /* Shallow Pass 1 matched a deep-verified box: NEVER shrink or destabilize it! */
                m.verified_deep = 1;
                float old_a = box_area_f(old_b.x1, old_b.y1, old_b.x2, old_b.y2);
                float new_a = box_area_f(nb.x1, nb.y1, nb.x2, nb.y2);
                if (new_a < old_a * 0.85f || edge_delta <= 6.0f) {
                    m.x1 = old_b.x1; m.y1 = old_b.y1;
                    m.x2 = old_b.x2; m.y2 = old_b.y2;
                } else {
                    m.x1 = 0.65f * old_b.x1 + 0.35f * nb.x1;
                    m.y1 = 0.65f * old_b.y1 + 0.35f * nb.y1;
                    m.x2 = 0.65f * old_b.x2 + 0.35f * nb.x2;
                    m.y2 = 0.65f * old_b.y2 + 0.35f * nb.y2;
                }
            } else {
                float w_new = is_settle_shallow ? 1.0f : st->cfg.ema_new_weight;
                float w_old = 1.0f - w_new;
                m.verified_deep = 0;
                m.x1 = w_old * old_b.x1 + w_new * nb.x1;
                m.y1 = w_old * old_b.y1 + w_new * nb.y1;
                m.x2 = w_old * old_b.x2 + w_new * nb.x2;
                m.y2 = w_old * old_b.y2 + w_new * nb.y2;
            }
            m.grace_left = st->cfg.grace_frames;
            if (n_merged < SCROLL_MAX_EXPLICIT_BOXES) merged[n_merged++] = m;
            world_cache_upsert(st, &m, m.verified_deep, is_settle_deep ? 0.85f : st->cfg.ema_new_weight);
        } else {
            /* Unmatched existing box */
            int32_t widx = world_cache_find_match(st, &old_b, st->cfg.iou_merge_thresh);
            int32_t out_of_content = (old_b.y2 <= clip_top + 2.0f || old_b.y1 >= clip_bot - 2.0f ||
                                      old_b.x2 <= 2.0f || old_b.x1 >= img_w - 2.0f) ? 1 : 0;

            if (is_additive) {
                /* Phase 1 while Phase 2 is pending: NEVER delete any existing box! */
                if (n_merged < SCROLL_MAX_EXPLICIT_BOXES) merged[n_merged++] = old_b;
            } else if (is_midscroll) {
                if (old_b.verified_deep) {
                    /* Deep-verified boxes are IMMUNE to shallow mid-scroll Pass-1 expiry! */
                    old_b.grace_left = st->cfg.grace_frames;
                    if (n_merged < SCROLL_MAX_EXPLICIT_BOXES) merged[n_merged++] = old_b;
                } else if (widx >= 0 && st->world_boxes[widx].seen_count >= 2 && !out_of_content) {
                    /* Multi-scan confirmed box mid-scroll: hold stably until Deep Pass 2 on settle */
                    old_b.grace_left = st->cfg.grace_frames;
                    if (n_merged < SCROLL_MAX_EXPLICIT_BOXES) merged[n_merged++] = old_b;
                } else if (old_b.grace_left > 1) {
                    old_b.grace_left--;
                    if (n_merged < SCROLL_MAX_EXPLICIT_BOXES) merged[n_merged++] = old_b;
                }
            } else if (is_settle_deep) {
                if (out_of_content) {
                    /* Scrolled behind chrome / offscreen -> drop from active (stays in world cache!) */
                } else if (is_safe_gate_clr) {
                    /* Unmistakable clean SFW safe-gate clear -> drop & purge world entry */
                    if (widx >= 0) world_cache_remove_idx(st, (uint32_t)widx);
                } else if (!old_b.verified_deep) {
                    /* Unverified shallow mid-scroll box rejected by Deep Pass 2 -> drop immediately */
                    if (widx >= 0 && !st->world_boxes[widx].verified_deep) {
                        world_cache_remove_idx(st, (uint32_t)widx);
                    }
                } else {
                    /* Deep-verified box still visible inside content region on the SAME cut_epoch */
                    int32_t edge_clipped = (old_b.y1 < clip_top + 16.0f || old_b.y2 > clip_bot - 16.0f ||
                                            old_b.x1 < 16.0f || old_b.x2 > img_w - 16.0f) ? 1 : 0;
                    if (edge_clipped) {
                        /* Half-visible anatomy at viewport edge is naturally missed by YOLO; keep locked! */
                        old_b.grace_left = st->cfg.grace_frames;
                        if (n_merged < SCROLL_MAX_EXPLICIT_BOXES) merged[n_merged++] = old_b;
                    } else if (widx >= 0) {
                        ScrollWorldBox *wb = &st->world_boxes[widx];
                        if (n_new > 0u) {
                            /* Same cut_epoch & page is still actively explicit: NEVER drop a
                             * deep-verified world box due to borderline crop/tile threshold dips! */
                            old_b.grace_left = st->cfg.grace_frames;
                            if (n_merged < SCROLL_MAX_EXPLICIT_BOXES) merged[n_merged++] = old_b;
                        } else {
                            /* Entire viewport returned 0 explicit detections on a full Deep Pass 2:
                             * drop after 2 consecutive full empty settles (or weak 1-seen box) so an
                             * in-place DOM change without a scene cut can never leave a stuck blur. */
                            wb->deep_miss_cnt++;
                            if (wb->deep_miss_cnt >= 2 ||
                                (wb->seen_count <= 1 && wb->conf < 0.55f)) {
                                world_cache_remove_idx(st, (uint32_t)widx);
                            } else {
                                old_b.grace_left = st->cfg.grace_frames;
                                if (n_merged < SCROLL_MAX_EXPLICIT_BOXES) merged[n_merged++] = old_b;
                            }
                        }
                    }
                }
            } else if (is_settle_shallow) {
                /* Low-risk settle without Deep Pass 2: drop shallow boxes, preserve verified_deep */
                if (old_b.verified_deep && !out_of_content) {
                    if (n_merged < SCROLL_MAX_EXPLICIT_BOXES) merged[n_merged++] = old_b;
                } else if (!old_b.verified_deep && widx >= 0 && !st->world_boxes[widx].verified_deep) {
                    world_cache_remove_idx(st, (uint32_t)widx);
                }
            }
        }
    }

    for (uint32_t j = 0u; j < n_new; j++) {
        if (!matched_new[j] && n_merged < SCROLL_MAX_EXPLICIT_BOXES) {
            ScrollBox nb = shifted_new[j];
            nb.verified_deep = is_settle_deep ? 1 : 0;
            nb.grace_left = st->cfg.grace_frames;
            merged[n_merged++] = nb;
            world_cache_upsert(st, &nb, nb.verified_deep, 1.0f);
        }
    }

    memcpy(st->explicit_boxes, merged, (size_t)n_merged * sizeof(ScrollBox));
    st->explicit_count = n_merged;

    if (is_settle_deep && !is_safe_gate_clr) {
        st->has_settled_deep    = 1;
        st->last_deep_settle_dx = st->cum_dx;
        st->last_deep_settle_dy = st->cum_dy;
    }

    /* Replace shields only when a shield pass ran (preserve translated shields on fast-scroll skip!) */
    if (new_shields != NULL || new_shield_count > 0u ||
        is_full_scan == SCROLL_APPLY_MIDSCROLL_FULL ||
        is_full_scan == SCROLL_APPLY_SETTLE_DEEP ||
        is_full_scan == SCROLL_APPLY_SETTLE_SHALLOW) {
        uint32_t n_sh = 0u;
        uint32_t cap_sh = (new_shield_count > SCROLL_MAX_SHIELD_BOXES)
            ? SCROLL_MAX_SHIELD_BOXES : new_shield_count;
        for (uint32_t i = 0u; i < cap_sh && new_shields; i++) {
            ScrollBox b = new_shields[i];
            b.x1 += inflight_dx;
            b.x2 += inflight_dx;
            b.y1 += inflight_dy;
            b.y2 += inflight_dy;
            if (b.x2 < -st->cfg.offscreen_margin || b.x1 > img_w + st->cfg.offscreen_margin ||
                b.y2 < -st->cfg.offscreen_margin || b.y1 > img_h + st->cfg.offscreen_margin) {
                continue;
            }
            st->shield_boxes[n_sh++] = b;
        }
        st->shield_count = n_sh;
    }
    return 1;
}

void scroll_state_get_render_boxes(
    const ScrollBoxState *st,
    float                 img_w,
    float                 img_h,
    ScrollBox            *out_explicit,
    uint32_t              max_explicit,
    uint32_t             *out_explicit_count,
    ScrollBox            *out_shields,
    uint32_t              max_shields,
    uint32_t             *out_shield_count
) {
    if (out_explicit_count) *out_explicit_count = 0u;
    if (out_shield_count)   *out_shield_count   = 0u;
    if (!st) return;

    /* Velocity-adaptive leading-edge pad: expands asymmetrically in direction of motion */
    float lead_y = st_clampf(fabsf(st->vy_px_s) * st->cfg.lead_pad_gain_s, 0.0f, st->cfg.lead_pad_max_px);
    float lead_x = st_clampf(fabsf(st->vx_px_s) * st->cfg.lead_pad_gain_s, 0.0f, st->cfg.lead_pad_max_px);
    if (fabsf(st->vy_px_s) < 120.0f) lead_y = 0.0f;
    if (fabsf(st->vx_px_s) < 120.0f) lead_x = 0.0f;

    /* Visible content region (exclude static browser navbar / footer).
     * Skip boxes completely hidden behind chrome, but DO NOT squish partially visible boxes
     * to clip_y_min before mask baking: _clipLayer clips cleanly at content_top_px so the
     * superellipse stays 100% opaque right up to the navbar edge and slides out pre-blurred! */
    float clip_y_min = (st->content_top_px > 0.0f && st->content_top_px < img_h * 0.25f)
        ? st->content_top_px : 0.0f;
    float clip_y_max = (st->content_bot_px > 0.0f && st->content_bot_px < img_h * 0.25f)
        ? (img_h - st->content_bot_px) : img_h;

    uint32_t n_exp = 0u;
    for (uint32_t i = 0u; i < st->explicit_count && n_exp < max_explicit; i++) {
        ScrollBox b = st->explicit_boxes[i];
        /* If scrolling down (vy < 0, content moves up), expand top leading edge y1 upward */
        if (st->vy_px_s < 0.0f)      b.y1 -= lead_y;
        else if (st->vy_px_s > 0.0f) b.y2 += lead_y;
        if (st->vx_px_s < 0.0f)      b.x1 -= lead_x;
        else if (st->vx_px_s > 0.0f) b.x2 += lead_x;

        if (b.x2 <= 2.0f || b.x1 >= img_w - 2.0f ||
            b.y2 <= clip_y_min + 2.0f || b.y1 >= clip_y_max - 2.0f) {
            continue;
        }
        b.x1 = st_clampf(b.x1, 0.0f, img_w);
        b.y1 = st_clampf(b.y1, 0.0f, img_h);
        b.x2 = st_clampf(b.x2, 0.0f, img_w);
        b.y2 = st_clampf(b.y2, 0.0f, img_h);
        if (b.x2 <= b.x1 + 2.0f || b.y2 <= b.y1 + 2.0f) continue;
        if (out_explicit) out_explicit[n_exp] = b;
        n_exp++;
    }
    if (out_explicit_count) *out_explicit_count = n_exp;

    uint32_t n_sh = 0u;
    for (uint32_t i = 0u; i < st->shield_count && n_sh < max_shields; i++) {
        ScrollBox b = st->shield_boxes[i];
        if (b.x2 <= 2.0f || b.x1 >= img_w - 2.0f ||
            b.y2 <= clip_y_min + 2.0f || b.y1 >= clip_y_max - 2.0f) {
            continue;
        }
        b.x1 = st_clampf(b.x1, 0.0f, img_w);
        b.y1 = st_clampf(b.y1, 0.0f, img_h);
        b.x2 = st_clampf(b.x2, 0.0f, img_w);
        b.y2 = st_clampf(b.y2, 0.0f, img_h);
        if (b.x2 <= b.x1 + 2.0f || b.y2 <= b.y1 + 2.0f) continue;
        if (out_shields) out_shields[n_sh] = b;
        n_sh++;
    }
    if (out_shield_count) *out_shield_count = n_sh;
}
