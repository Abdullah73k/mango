#ifndef MANGO_PIPELINE_INTERNAL_H
#define MANGO_PIPELINE_INTERNAL_H

#if !defined(_WIN32) && !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "mango_engine.h"
#include "fast_prep.h"
#include "ort_shim.h"

#include <errno.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <pthread.h>
#  include <time.h>
#  include <unistd.h>
#endif

#ifdef __APPLE__
#  include <dispatch/dispatch.h>
#endif

/* ============================================================================
 * Internal Constants & Types
 * ============================================================================ */

#define MANGO_MAX_EXPLICIT      64u
#define MANGO_MAX_SHIELDS       128u
#define MANGO_MAX_CANDS         512u
#define MANGO_MAX_IGNORED_APPS  128u
#define MANGO_APP_STR_CAP       256u
#define MANGO_OUT_BUF_CAP       (30u * 8400u + 256u)
#define MANGO_BUF384_ELEMS      (3u * 384u * 384u)
#define MANGO_BUF640_ELEMS      (3u * 640u * 640u)
#define MANGO_BUFAUX_ELEMS      (3u * 640u * 480u) /* Fits both 384x640 and 480x480 */

typedef struct MangoConfig {
    int32_t enabled;
    int32_t paused;
    int32_t display_mode;
    int32_t style_mode;
    int32_t blur_radius;
    int32_t feather_px;
    int32_t padding_px;
    int32_t mosaic_block;
    float   dim_opacity;
    int32_t debug_boxes;
    float   gate_thresh;
    float   det_thresh;
    int32_t parts_mask;
    int32_t shields_mask;
    int32_t male_chest_veto;
    int32_t scroll_tracking;
    int32_t scroll_guard;
    int32_t strict_seinen;
    int32_t cadence_ms;
    float   panel_det_thresh;
    int32_t scroll_guard_hold_ms;
} MangoConfig;

typedef struct MangoDet {
    float   x1;
    float   y1;
    float   x2;
    float   y2;
    float   conf;
    int32_t kind;
    int32_t src;  /* 0=booru, 1=nevermore_breast/nip, 2=nevermore_other, 3=shield */
} MangoDet;

typedef struct MangoModels {
    uint64_t stage0_gate;
    uint64_t stage1_booru;      /* Primary live detector (384x640 rect or 640 fallback) */
    uint64_t stage1_booru_640;  /* Lazy-loaded 640x640 detector for portrait full-page scans */
    uint64_t stage1b_nevermore;
    uint64_t stage2a_balloon;
    uint64_t stage2b_manga109;

    int32_t  stage0_is_v1_3cls; /* 1 = anime_rating_mnv3_v1 [safe, r15, r18]; 0 = dbrating 4-cls */
    uint32_t stage1_in_w;       /* 640 */
    uint32_t stage1_in_h;       /* 384 for 384x640 rect, 640 for square fallback */
    uint32_t stage2a_in_size;   /* 480 for marco_balloon_v8n_480 */
    int32_t  active_mode;       /* 0 = CPU, 1 = CoreML ANE, 2 = CoreML All */
    int32_t  ready;             /* 1 iff stage0_gate != 0 && stage1_booru != 0 */
    int32_t  stage1_640_tried;  /* 1 once lazy 640x640 open has been attempted */
    int32_t  compute_mode;
    int32_t  ort_threads;
    char     models_dir[1024];
} MangoModels;

typedef struct MangoInferWorkspace {
    FastPrepScratch prep;
    FastPrepScratch prep_pipe; /* Secondary thread-confined scratch for async Pass-2 prep */
    float          *buf_384;
    float          *buf_640;
    float          *buf_pipe;  /* Lazy 640x640 double-buffer for async Pass-2 CPU/ANE overlap */
    float          *buf_aux;
    float          *out_buf;
    int32_t         allocated;
} MangoInferWorkspace;

typedef struct MangoIgnoredList {
    char     entries[MANGO_MAX_IGNORED_APPS][MANGO_APP_STR_CAP];
    uint32_t count;
} MangoIgnoredList;

typedef struct MangoWakePipe {
    _Atomic int32_t read_fd;
    _Atomic int32_t write_fd;
} MangoWakePipe;

/* ============================================================================
 * Small Math, Time & String Helpers
 * ============================================================================ */

static inline float mango_clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline int32_t mango_clampi(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline uint64_t mango_now_ns(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, counter;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&counter);
    if (freq.QuadPart <= 0) return 0uLL;
    uint64_t sec = (uint64_t)(counter.QuadPart / freq.QuadPart);
    uint64_t rem = (uint64_t)(counter.QuadPart % freq.QuadPart);
    return sec * 1000000000uLL + (rem * 1000000000uLL) / (uint64_t)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000uLL + (uint64_t)ts.tv_nsec;
#endif
}

static inline double mango_now_ms(void) {
    return (double)mango_now_ns() * 1e-6;
}

static inline float mango_det_area(const MangoDet *a) {
    return fmaxf(0.0f, a->x2 - a->x1) * fmaxf(0.0f, a->y2 - a->y1);
}

static inline float mango_det_inter(const MangoDet *a, const MangoDet *b) {
    float ix1 = (a->x1 > b->x1) ? a->x1 : b->x1;
    float iy1 = (a->y1 > b->y1) ? a->y1 : b->y1;
    float ix2 = (a->x2 < b->x2) ? a->x2 : b->x2;
    float iy2 = (a->y2 < b->y2) ? a->y2 : b->y2;
    if (ix2 <= ix1 || iy2 <= iy1) return 0.0f;
    return (ix2 - ix1) * (iy2 - iy1);
}

static inline float mango_det_iou(const MangoDet *a, const MangoDet *b) {
    float inter = mango_det_inter(a, b);
    if (inter <= 0.0f) return 0.0f;
    float uni = mango_det_area(a) + mango_det_area(b) - inter;
    return (uni > 1e-6f) ? (inter / uni) : 0.0f;
}

/* True if chest box `e` overlaps male-chest box `m` by IoU OR because wide `e` wraps
 * both pecs containing single-pec `m`, OR small `e` (e.g. nipple) sits inside `m`. */
static inline int32_t mango_chest_matches_male(const MangoDet *e, const MangoDet *m) {
    float inter = mango_det_inter(e, m);
    if (inter <= 0.0f) return 0;
    float ae = mango_det_area(e) + 1e-6f;
    float am = mango_det_area(m) + 1e-6f;
    float iou = inter / (ae + am - inter);
    if (iou >= 0.22f) return 1;
    if ((inter / am) >= 0.55f && (inter / ae) >= 0.16f) return 1;
    if ((inter / ae) >= 0.45f) return 1;
    return 0;
}

static inline void mango_unmap_roi_box(
    float              cx,
    float              cy,
    float              bw,
    float              bh,
    const FastRoiMeta *rm,
    float              img_w,
    float              img_h,
    MangoDet          *out
) {
    float inv = 1.0f / rm->scale;
    float ux1 = (cx - bw * 0.5f - rm->dx) * inv;
    float uy1 = (cy - bh * 0.5f - rm->dy) * inv;
    float ux2 = (cx + bw * 0.5f - rm->dx) * inv;
    float uy2 = (cy + bh * 0.5f - rm->dy) * inv;
    float x1, y1, x2, y2;
    if (rm->rot == 90) {
        float a = (float)rm->roi_w - uy1;
        float b = (float)rm->roi_w - uy2;
        x1 = fminf(a, b);
        x2 = fmaxf(a, b);
        y1 = fminf(ux1, ux2);
        y2 = fmaxf(ux1, ux2);
    } else if (rm->rot == 270) {
        x1 = fminf(uy1, uy2);
        x2 = fmaxf(uy1, uy2);
        float a = (float)rm->roi_h - ux1;
        float b = (float)rm->roi_h - ux2;
        y1 = fminf(a, b);
        y2 = fmaxf(a, b);
    } else if (rm->rot == 180) {
        float a = (float)rm->roi_w - ux1;
        float b = (float)rm->roi_w - ux2;
        float c = (float)rm->roi_h - uy1;
        float d = (float)rm->roi_h - uy2;
        x1 = fminf(a, b);
        x2 = fmaxf(a, b);
        y1 = fminf(c, d);
        y2 = fmaxf(c, d);
    } else {
        x1 = ux1;
        y1 = uy1;
        x2 = ux2;
        y2 = uy2;
    }
    if (rm->hflip) {
        float a = (float)rm->roi_w - x2;
        float b = (float)rm->roi_w - x1;
        x1 = fminf(a, b);
        x2 = fmaxf(a, b);
    }
    out->x1 = mango_clampf(x1 + (float)rm->rx, 0.0f, img_w);
    out->y1 = mango_clampf(y1 + (float)rm->ry, 0.0f, img_h);
    out->x2 = mango_clampf(x2 + (float)rm->rx, 0.0f, img_w);
    out->y2 = mango_clampf(y2 + (float)rm->ry, 0.0f, img_h);
}

/* Zero-malloc auto content-ROI detector for landscape desktop/browser captures (<0.1 ms):
 * strips top OS/browser chrome bar and left/right uniform reader gutters (even behind thin
 * vertical browser icon sidebars) so YOLO sees full-resolution manga panels. */
static inline void mango_detect_content_roi(
    const uint8_t *pixels,
    uint32_t       w,
    uint32_t       h,
    uint32_t       stride,
    uint32_t       known_top_px,
    uint32_t      *out_x,
    uint32_t      *out_y,
    uint32_t      *out_w,
    uint32_t      *out_h
) {
    *out_x = 0u;
    *out_y = 0u;
    *out_w = w;
    *out_h = h;
    if (!pixels || w <= h || w < 256u || h < 256u) return;

    uint32_t top_y = 0u;
    uint32_t max_top = (uint32_t)((float)h * 0.16f);
    if (known_top_px >= (uint32_t)((float)h * 0.03f) && known_top_px <= max_top) {
        top_y = known_top_px;
    } else {
        float ref_sum = 0.0f, ref_sum2 = 0.0f;
        uint32_t ref_cnt = 0u;
        uint32_t ref_x = (uint32_t)((float)w * 0.04f);
        uint32_t rstep = (h / 32u > 0u) ? (h / 32u) : 1u;
        for (uint32_t y = (uint32_t)((float)h * 0.25f); y < (uint32_t)((float)h * 0.75f); y += rstep) {
            const uint8_t *p = pixels + (size_t)y * (size_t)stride + (size_t)ref_x * 4u;
            float l = ((float)p[0] + 2.0f * (float)p[1] + (float)p[2]) * 0.25f;
            ref_sum += l;
            ref_sum2 += l * l;
            ref_cnt++;
        }
        if (ref_cnt > 0u) {
            float ref_mean = ref_sum / (float)ref_cnt;
            float ref_var  = (ref_sum2 / (float)ref_cnt) - ref_mean * ref_mean;
            float ref_std  = (ref_var > 0.0f) ? sqrtf(ref_var) : 0.0f;
            if (ref_std < 3.0f) {
                uint32_t last_chrome = 0u;
                for (uint32_t y = 0u; y < max_top; y++) {
                    const uint8_t *p = pixels + (size_t)y * (size_t)stride + (size_t)ref_x * 4u;
                    float l = ((float)p[0] + 2.0f * (float)p[1] + (float)p[2]) * 0.25f;
                    if (fabsf(l - ref_mean) > 6.0f) last_chrome = y + 1u;
                }
                if (last_chrome >= (uint32_t)((float)h * 0.03f) && last_chrome <= max_top) {
                    top_y = last_chrome;
                }
            }
        }
    }

    uint32_t y_s0 = top_y + (uint32_t)((float)(h - top_y) * 0.06f);
    uint32_t y_s1 = h - (uint32_t)((float)(h - top_y) * 0.06f);
    if (y_s1 <= y_s0 + 16u) {
        *out_y = top_y;
        *out_h = h - top_y;
        return;
    }
    uint32_t y_step = (y_s1 - y_s0) / 36u;
    if (y_step < 1u) y_step = 1u;

    uint32_t x_step = (w / 320u > 4u) ? (w / 320u) : 4u;
    uint32_t nx = w / x_step;
    if (nx > 512u) nx = 512u;
    if (nx < 32u) {
        *out_y = top_y;
        *out_h = h - top_y;
        return;
    }

    float col_std[512];
    for (uint32_t xi = 0u; xi < nx; xi++) {
        uint32_t x = xi * x_step + (x_step >> 1u);
        if (x >= w) x = w - 1u;
        float sum = 0.0f, sum2 = 0.0f;
        uint32_t cnt = 0u;
        for (uint32_t y = y_s0; y < y_s1; y += y_step) {
            const uint8_t *p = pixels + (size_t)y * (size_t)stride + (size_t)x * 4u;
            float l = ((float)p[0] + 2.0f * (float)p[1] + (float)p[2]) * 0.25f;
            sum += l;
            sum2 += l * l;
            cnt++;
        }
        float m = (cnt > 0u) ? (sum / (float)cnt) : 0.0f;
        float v = (cnt > 0u) ? ((sum2 / (float)cnt) - m * m) : 0.0f;
        col_std[xi] = (v > 0.0f) ? sqrtf(v) : 0.0f;
    }

    /* Require sustained content (>= 3 of 4 consecutive cols with std >= 4.0) so 1-2 col browser
     * scrollbars, thin sidebar icons, or window dividers NEVER trap the gutter scan. */
    uint32_t lx = 0u;
    uint32_t max_l = (uint32_t)((float)nx * 0.12f);
    for (uint32_t xi = 0u; xi <= max_l && xi + 2u < nx / 3u; xi++) {
        if (col_std[xi] < 3.5f && col_std[xi + 1u] < 3.5f && col_std[xi + 2u] < 3.5f) {
            lx = xi;
            break;
        }
    }
    while (lx + 3u < nx / 3u) {
        int active = (col_std[lx] >= 4.0f) + (col_std[lx + 1u] >= 4.0f) +
                     (col_std[lx + 2u] >= 4.0f) + (col_std[lx + 3u] >= 4.0f);
        if (active >= 3) break;
        lx++;
    }

    uint32_t rx = nx - 1u;
    uint32_t max_r = (uint32_t)((float)nx * 0.15f);
    for (uint32_t xi = nx - 1u; xi > nx - 1u - max_r && xi > nx / 2u + 2u; xi--) {
        if (col_std[xi] < 3.5f && col_std[xi - 1u] < 3.5f && col_std[xi - 2u] < 3.5f) {
            rx = xi;
            break;
        }
    }
    while (rx > (nx * 55u) / 100u && rx >= 3u) {
        int active = (col_std[rx] >= 4.0f) + (col_std[rx - 1u] >= 4.0f) +
                     (col_std[rx - 2u] >= 4.0f) + (col_std[rx - 3u] >= 4.0f);
        if (active >= 3) break;
        rx--;
    }

    uint32_t cx0 = (lx > 2u) ? (lx - 2u) * x_step : 0u;
    uint32_t cx1 = (rx + 3u < nx) ? (rx + 3u) * x_step : w;
    if (cx1 > w) cx1 = w;
    *out_y = top_y;
    *out_h = h - top_y;
    if (cx1 > cx0 + w / 3u && (cx1 - cx0) < (uint32_t)((float)w * 0.96f)) {
        *out_x = cx0;
        *out_w = cx1 - cx0;
    }
}

static inline MangoConfig mango_default_config(void) {
    MangoConfig c;
    c.enabled         = 0;
    c.paused          = 0;
    c.display_mode    = MANGO_DISPLAY_UNDER_CURSOR;
    c.style_mode      = MANGO_STYLE_GAUSSIAN;
    c.blur_radius     = 22;
    c.feather_px      = 12;
    c.padding_px      = 4;
    c.mosaic_block    = 16;
    c.dim_opacity     = 0.85f;
    c.debug_boxes     = 0;
    c.gate_thresh     = 0.0f;
    c.det_thresh      = 0.45f;
    c.parts_mask      = MANGO_PART_BREASTS | MANGO_PART_SIDEB |
                        MANGO_PART_BUTTOCKS | MANGO_PART_CROTCH;
    c.shields_mask    = MANGO_SHIELD_BUBBLES | MANGO_SHIELD_TEXT | MANGO_SHIELD_FACES;
    c.male_chest_veto = 1;
    c.scroll_tracking = 1;
    c.scroll_guard    = 1;
    c.strict_seinen        = 0;
    c.cadence_ms           = 16;
    c.panel_det_thresh     = 0.34f;
    c.scroll_guard_hold_ms = 60;
    return c;
}

static inline void mango_sanitize_config(MangoConfig *c) {
    c->enabled              = c->enabled ? 1 : 0;
    c->paused               = c->paused ? 1 : 0;
    c->display_mode         = (c->display_mode == MANGO_DISPLAY_MAIN)
                                  ? MANGO_DISPLAY_MAIN : MANGO_DISPLAY_UNDER_CURSOR;
    c->style_mode           = mango_clampi(c->style_mode, MANGO_STYLE_GAUSSIAN, MANGO_STYLE_SOFT_DIM);
    c->blur_radius          = mango_clampi(c->blur_radius, 4, 64);
    c->feather_px           = mango_clampi(c->feather_px, 0, 48);
    c->padding_px           = mango_clampi(c->padding_px, -16, 48);
    c->mosaic_block         = mango_clampi(c->mosaic_block, 4, 48);
    c->dim_opacity          = mango_clampf(c->dim_opacity, 0.15f, 1.0f);
    c->debug_boxes          = c->debug_boxes ? 1 : 0;
    c->gate_thresh          = mango_clampf(c->gate_thresh, 0.0f, 0.99f);
    c->det_thresh           = mango_clampf(c->det_thresh, 0.05f, 0.95f);
    c->parts_mask           = c->parts_mask & 0x0F;
    c->shields_mask         = c->shields_mask & 0x07;
    c->male_chest_veto      = c->male_chest_veto ? 1 : 0;
    c->scroll_tracking      = c->scroll_tracking ? 1 : 0;
    c->scroll_guard         = c->scroll_guard ? 1 : 0;
    c->strict_seinen        = c->strict_seinen ? 1 : 0;
    c->cadence_ms           = mango_clampi(c->cadence_ms, 8, 1000);
    c->panel_det_thresh     = mango_clampf(c->panel_det_thresh, 0.20f, 0.90f);
    c->scroll_guard_hold_ms = mango_clampi(c->scroll_guard_hold_ms, 50, 800);
}

static inline uint64_t mango_copy_cstr(const char *src, char *dst, uint64_t cap) {
    if (!dst || cap == 0u) return 0u;
    dst[0] = '\0';
    if (!src || src[0] == '\0') return 0u;
    size_t len = strlen(src);
    if (len >= (size_t)cap) {
        len = (size_t)cap - 1u;
        while (len > 0u && (((unsigned char)src[len]) & 0xC0u) == 0x80u) {
            len--;
        }
    }
    memcpy(dst, src, len);
    dst[len] = '\0';
    return (uint64_t)len;
}

/* ============================================================================
 * Non-Blocking Wakeup Pipe (for Blood ui.app.Runner `sh.fd`)
 * ============================================================================ */

static inline void mango_wake_pipe_init_empty(MangoWakePipe *p) {
    atomic_store_explicit(&p->read_fd, -1, memory_order_relaxed);
    atomic_store_explicit(&p->write_fd, -1, memory_order_relaxed);
}

static inline int32_t mango_wake_pipe_open(MangoWakePipe *p) {
#ifdef _WIN32
    (void)p;
    return 0;
#else
    int32_t existing = atomic_load_explicit(&p->read_fd, memory_order_acquire);
    if (existing >= 0) return 0;

    int fds[2] = { -1, -1 };
    if (pipe(fds) != 0) return -1;

    for (int i = 0; i < 2; i++) {
        int fl = fcntl(fds[i], F_GETFL, 0);
        if (fl >= 0) (void)fcntl(fds[i], F_SETFL, fl | O_NONBLOCK);
        int fdfl = fcntl(fds[i], F_GETFD, 0);
        if (fdfl >= 0) (void)fcntl(fds[i], F_SETFD, fdfl | FD_CLOEXEC);
    }

    atomic_store_explicit(&p->read_fd,  fds[0], memory_order_release);
    atomic_store_explicit(&p->write_fd, fds[1], memory_order_release);
    return 0;
#endif
}

static inline void mango_wake_pipe_close(MangoWakePipe *p) {
#ifdef _WIN32
    atomic_store_explicit(&p->write_fd, -1, memory_order_release);
    atomic_store_explicit(&p->read_fd,  -1, memory_order_release);
#else
    int32_t wfd = atomic_exchange_explicit(&p->write_fd, -1, memory_order_acq_rel);
    int32_t rfd = atomic_exchange_explicit(&p->read_fd,  -1, memory_order_acq_rel);
    if (wfd >= 0) (void)close(wfd);
    if (rfd >= 0) (void)close(rfd);
#endif
}

static inline int32_t mango_wake_pipe_get_fd(const MangoWakePipe *p) {
    return atomic_load_explicit(&p->read_fd, memory_order_acquire);
}

static inline void mango_wake_pipe_notify(const MangoWakePipe *p) {
#ifdef _WIN32
    (void)p;
#else
    int32_t wfd = atomic_load_explicit(&p->write_fd, memory_order_acquire);
    if (wfd < 0) return;
    uint8_t b = 1u;
    for (;;) {
        ssize_t n = write(wfd, &b, 1u);
        if (n >= 0) break;
        if (errno == EINTR) continue;
        break; /* EAGAIN/EWOULDBLOCK means byte already queued; EBADF on shutdown */
    }
#endif
}

static inline void mango_wake_pipe_drain(const MangoWakePipe *p) {
#ifdef _WIN32
    (void)p;
#else
    int32_t rfd = atomic_load_explicit(&p->read_fd, memory_order_acquire);
    if (rfd < 0) return;
    uint8_t sink[64];
    for (;;) {
        ssize_t n = read(rfd, sink, sizeof(sink));
        if (n > 0) continue;
        if (n < 0 && errno == EINTR) continue;
        break;
    }
#endif
}

/* ============================================================================
 * Ignored App List Parsing & Matching
 * ============================================================================ */

static inline void mango_ignored_parse(MangoIgnoredList *list, const char *newline_ids) {
    list->count = 0u;
    if (!newline_ids || newline_ids[0] == '\0') return;

    const char *p = newline_ids;
    while (*p != '\0' && list->count < MANGO_MAX_IGNORED_APPS) {
        while (*p == '\n' || *p == '\r' || *p == ' ' || *p == '\t') p++;
        if (*p == '\0') break;
        const char *start = p;
        while (*p != '\0' && *p != '\n' && *p != '\r') p++;
        const char *end = p;
        while (end > start && (end[-1] == ' ' || end[-1] == '\t')) end--;
        size_t len = (size_t)(end - start);
        if (len > 0u) {
            if (len >= MANGO_APP_STR_CAP) len = MANGO_APP_STR_CAP - 1u;
            memcpy(list->entries[list->count], start, len);
            list->entries[list->count][len] = '\0';
            list->count++;
        }
    }
}

static inline int32_t mango_ignored_matches(
    const MangoIgnoredList *list,
    const char *app_name,
    const char *bundle_id
) {
    for (uint32_t i = 0u; i < list->count; i++) {
        const char *e = list->entries[i];
        if (e[0] == '\0') continue;
        if (bundle_id && bundle_id[0] != '\0' && strcmp(e, bundle_id) == 0) return 1;
        if (app_name && app_name[0] != '\0' && strcmp(e, app_name) == 0) return 1;
    }
    return 0;
}

/* ============================================================================
 * Preallocated Inference Workspace (0 Bytes/Frame Steady-State Churn)
 * ============================================================================ */

static inline int32_t mango_workspace_init(MangoInferWorkspace *ws) {
    if (!ws) return -1;
    if (ws->allocated) return 0;
    memset(ws, 0, sizeof(*ws));
    fast_prep_scratch_init(&ws->prep);
    fast_prep_scratch_init(&ws->prep_pipe);
    /* Share buf_384 & buf_aux inside buf_640 (442K <= 921K <= 1228K; stage2b runs before
     * stage2a so buf_640 is never clobbered while needed -> -5.5 MB RAM!).
     * buf_pipe is allocated lazily on first Deep Pass 2 call (+0 MB on clean pages). */
    ws->buf_640  = (float *)malloc(MANGO_BUF640_ELEMS * sizeof(float));
    ws->buf_pipe = NULL;
    ws->buf_aux  = ws->buf_640;
    ws->buf_384  = ws->buf_640;
    ws->out_buf  = (float *)malloc(MANGO_OUT_BUF_CAP  * sizeof(float));
    if (!ws->buf_640 || !ws->out_buf) {
        free(ws->buf_640);
        free(ws->out_buf);
        fast_prep_scratch_destroy(&ws->prep);
        fast_prep_scratch_destroy(&ws->prep_pipe);
        memset(ws, 0, sizeof(*ws));
        return -1;
    }
    ws->allocated = 1;
    return 0;
}

static inline void mango_workspace_destroy(MangoInferWorkspace *ws) {
    if (!ws) return;
    free(ws->buf_640);
    free(ws->buf_pipe);
    free(ws->out_buf);
    fast_prep_scratch_destroy(&ws->prep);
    fast_prep_scratch_destroy(&ws->prep_pipe);
    memset(ws, 0, sizeof(*ws));
}

/* ============================================================================
 * Model Loading with Winning ANE Priority + Graceful Fallback Chains
 * ============================================================================ */

static inline int mango_file_exists(const char *path) {
    if (!path || path[0] == '\0') return 0;
#ifdef _WIN32
    struct _stat st;
    return (_stat(path, &st) == 0 && (st.st_mode & _S_IFREG) != 0) ? 1 : 0;
#else
    struct stat st;
    return (stat(path, &st) == 0 && S_ISREG(st.st_mode)) ? 1 : 0;
#endif
}

/* Optional direct CoreML MLModel backend on macOS (zero ORT Malloc weight copy, -65 MB RAM!).
 * When MANGO_USE_COREML_DIRECT is defined by mango_engine_macos.m, these hooks are provided
 * before including mango_pipeline_internal.h. Otherwise they map straight to ort_shim. */
#ifndef MANGO_USE_COREML_DIRECT
static inline uint64_t mango_backend_open(
    const char *onnx_path, const char *cache_dir, int32_t compute_mode, int32_t ort_threads
) {
    return ort_shim_open_ex(onnx_path, ort_threads, compute_mode, cache_dir);
}
static inline void mango_backend_close(uint64_t h) {
    ort_shim_close(h);
}
static inline int32_t mango_backend_active_mode(uint64_t h) {
    return ort_shim_active_mode(h);
}
static inline int32_t mango_backend_run_f32(
    uint64_t h, const float *in_data, uint64_t in_len,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    float *out_data, uint64_t out_cap, uint64_t *out_len,
    int64_t *out_d0, int64_t *out_d1, int64_t *out_d2
) {
    return ort_shim_run_f32(h, in_data, in_len, d0, d1, d2, d3, out_data, out_cap, out_len, out_d0, out_d1, out_d2);
}
#endif

static inline uint64_t mango_try_open_model(
    const char *models_dir,
    const char *filename,
    const char *cache_tag,
    int32_t     compute_mode,
    int32_t     ort_threads
) {
    char path[1024];
    int n = snprintf(path, sizeof(path), "%s/%s", models_dir, filename);
    if (n <= 0 || (size_t)n >= sizeof(path)) return 0u;
    if (!mango_file_exists(path)) return 0u;

    char cache_dir[1024];
    const char *cptr = NULL;
    if (compute_mode == MANGO_COMPUTE_ANE || compute_mode == MANGO_COMPUTE_COREML_ALL) {
        int cn = snprintf(cache_dir, sizeof(cache_dir), "%s/coreml_cache/%s", models_dir, cache_tag);
        if (cn > 0 && (size_t)cn < sizeof(cache_dir)) {
            cptr = cache_dir;
        }
    }
    return mango_backend_open(path, cptr, compute_mode, ort_threads);
}

static inline void mango_models_close(MangoModels *m) {
    if (!m) return;
    if (m->stage2b_manga109)  mango_backend_close(m->stage2b_manga109);
    if (m->stage2a_balloon)   mango_backend_close(m->stage2a_balloon);
    if (m->stage1b_nevermore) mango_backend_close(m->stage1b_nevermore);
    if (m->stage1_booru_640)  mango_backend_close(m->stage1_booru_640);
    if (m->stage1_booru)      mango_backend_close(m->stage1_booru);
    if (m->stage0_gate)       mango_backend_close(m->stage0_gate);
    memset(m, 0, sizeof(*m));
}

/* Lazy-open 640x640 portrait detector ONLY when a portrait frame is analyzed (+0 MB in live 16:10 mode). */
static inline uint64_t mango_models_ensure_booru_640(MangoModels *m) {
    if (!m || !m->ready) return 0u;
    if (m->stage1_in_w == 640u && m->stage1_in_h == 640u) return m->stage1_booru;
    if (m->stage1_booru_640 != 0u) return m->stage1_booru_640;
    if (m->stage1_640_tried) return 0u;
    m->stage1_640_tried = 1;
    uint64_t h = mango_try_open_model(
        m->models_dir, "booru_yolov11m_aa24_640_static_fp16.onnx",
        "stage1_aa24_640_fp16", m->compute_mode, m->ort_threads
    );
    if (h == 0u) {
        h = mango_try_open_model(
            m->models_dir, "booru_yolov11m_aa24.onnx",
            "stage1_aa24_640", m->compute_mode, m->ort_threads
        );
    }
    m->stage1_booru_640 = h;
    return h;
}

static inline int32_t mango_resolve_models_dir(const char *models_dir, char *out, size_t cap) {
    if (models_dir && models_dir[0] != '\0') {
        size_t len = strlen(models_dir);
        if (len >= cap) return -1;
        memcpy(out, models_dir, len + 1u);
        return 0;
    }
    const char *env = getenv("MANGO_MODELS");
    if (env && env[0]) {
        size_t len = strlen(env);
        if (len >= cap) return -1;
        memcpy(out, env, len + 1u);
        return 0;
    }
    const char *xdg_cache = getenv("XDG_CACHE_HOME");
    if (xdg_cache && xdg_cache[0]) {
        int n = snprintf(out, cap, "%s/mango/models", xdg_cache);
        if (n > 0 && (size_t)n < cap) return 0;
    }
#ifdef _WIN32
    const char *local_app = getenv("LOCALAPPDATA");
    if (local_app && local_app[0]) {
        int n = snprintf(out, cap, "%s/mango/models", local_app);
        if (n > 0 && (size_t)n < cap) return 0;
    }
#endif
    const char *home = getenv("HOME");
#ifdef _WIN32
    if (!home || !home[0]) home = getenv("USERPROFILE");
#endif
    if (home && home[0]) {
        int n = snprintf(out, cap, "%s/.cache/mango/models", home);
        if (n > 0 && (size_t)n < cap) return 0;
    }
    return -1;
}

static inline int32_t mango_models_load(
    const char  *models_dir,
    int32_t      compute_mode,
    int32_t      ort_threads,
    MangoModels *out_models
) {
    if (!out_models) return -1;
    memset(out_models, 0, sizeof(*out_models));

    char dir[1024];
    if (mango_resolve_models_dir(models_dir, dir, sizeof(dir)) != 0) {
        return -2;
    }

    int32_t threads = mango_clampi(ort_threads > 0 ? ort_threads : 4, 1, 12);
    int32_t cmode   = mango_clampi(compute_mode, MANGO_COMPUTE_CPU, MANGO_COMPUTE_COREML_ALL);

    /* Stage 0: Gatekeeper (winning anime_rating_mnv3_v1_384 -> dbrating fallback) */
    const char *s0_files[4] = {
        "anime_rating_mnv3_v1_384_static_fp16.onnx",
        "anime_rating_mnv3_v1_384.onnx",
        "anime_dbrating_mnv3_static_fp16.onnx",
        "anime_dbrating_mnv3.onnx"
    };
    const char *s0_tags[4] = {
        "stage0_rating_v1_fp16",
        "stage0_rating_v1",
        "stage0_dbrating_fp16",
        "stage0_dbrating"
    };
    const int32_t s0_is_v1[4] = { 1, 1, 0, 0 };

    for (int i = 0; i < 4; i++) {
        uint64_t h = mango_try_open_model(dir, s0_files[i], s0_tags[i], cmode, threads);
        if (h != 0u) {
            out_models->stage0_gate      = h;
            out_models->stage0_is_v1_3cls = s0_is_v1[i];
            break;
        }
    }

    /* Stage 1: Explicit Detector (winning aa24_384x640 -> aa24_640 -> aa11_640 fallback) */
    const char *s1_files[4] = {
        "booru_yolov11m_aa24_384x640_static_fp16.onnx",
        "booru_yolov11m_aa24_640_static_fp16.onnx",
        "booru_yolov8s_aa11_static_fp16.onnx",
        "booru_yolov8s_aa11.onnx"
    };
    const char *s1_tags[4] = {
        "stage1_aa24_384x640_fp16",
        "stage1_aa24_640_fp16",
        "stage1_aa11_640_fp16",
        "stage1_aa11_640"
    };
    const uint32_t s1_w[4] = { 640u, 640u, 640u, 640u };
    const uint32_t s1_h[4] = { 384u, 640u, 640u, 640u };

    for (int i = 0; i < 4; i++) {
        uint64_t h = mango_try_open_model(dir, s1_files[i], s1_tags[i], cmode, threads);
        if (h != 0u) {
            out_models->stage1_booru = h;
            out_models->stage1_in_w  = s1_w[i];
            out_models->stage1_in_h  = s1_h[i];
            break;
        }
    }

    if (out_models->stage0_gate == 0u || out_models->stage1_booru == 0u) {
        mango_models_close(out_models);
        return -2;
    }

    /* Stage 1B (optional): Male-Chest Veto (nevermore_v2_big_640) */
    out_models->stage1b_nevermore = mango_try_open_model(
        dir, "nevermore_v2_big_640_static_fp16.onnx", "stage1b_nevermore_640_fp16", cmode, threads
    );
    if (out_models->stage1b_nevermore == 0u) {
        out_models->stage1b_nevermore = mango_try_open_model(
            dir, "nevermore_v2_big_640.onnx", "stage1b_nevermore_640", cmode, threads
        );
    }

    /* Stage 2A (optional): Speech Bubbles (marco_balloon_v8n_480) */
    out_models->stage2a_balloon = mango_try_open_model(
        dir, "marco_balloon_v8n_480_static_fp16.onnx", "stage2a_marco_480_fp16", cmode, threads
    );
    if (out_models->stage2a_balloon == 0u) {
        out_models->stage2a_balloon = mango_try_open_model(
            dir, "marco_balloon_v8n_480.onnx", "stage2a_marco_480", cmode, threads
        );
    }
    out_models->stage2a_in_size = 480u;

    /* Stage 2B (optional): Faces + Text (manga109_yolo11n) */
    out_models->stage2b_manga109 = mango_try_open_model(
        dir, "manga109_yolo11n_static_fp16.onnx", "stage2b_manga109_640_fp16", cmode, threads
    );
    if (out_models->stage2b_manga109 == 0u) {
        out_models->stage2b_manga109 = mango_try_open_model(
            dir, "manga109_yolo11n.onnx", "stage2b_manga109_640", cmode, threads
        );
    }

    out_models->active_mode = mango_backend_active_mode(out_models->stage1_booru);
    if (out_models->active_mode < 0) out_models->active_mode = 0;
    out_models->compute_mode = cmode;
    out_models->ort_threads  = threads;
    (void)mango_copy_cstr(dir, out_models->models_dir, sizeof(out_models->models_dir));
    out_models->ready = 1;
    return 0;
}

/* ============================================================================
 * NMS & Model Output Decoders (Exact Verified Class Indices)
 * ============================================================================ */

static inline uint32_t mango_nms_dets(
    MangoDet *cands,
    uint32_t  count,
    float     iou_thresh,
    int32_t   same_kind_only,
    MangoDet *out_kept,
    uint32_t  max_out
) {
    if (count == 0u || max_out == 0u) return 0u;
    /* Insertion sort descending by confidence (count <= MANGO_MAX_CANDS) */
    for (uint32_t i = 1u; i < count; i++) {
        MangoDet key = cands[i];
        uint32_t j = i;
        while (j > 0u && cands[j - 1u].conf < key.conf) {
            cands[j] = cands[j - 1u];
            j--;
        }
        cands[j] = key;
    }

    uint32_t kept = 0u;
    for (uint32_t i = 0u; i < count && kept < max_out; i++) {
        const MangoDet *c = &cands[i];
        int suppressed = 0;
        for (uint32_t j = 0u; j < kept; j++) {
            if ((!same_kind_only || out_kept[j].kind == c->kind) &&
                mango_det_iou(&out_kept[j], c) > iou_thresh) {
                suppressed = 1;
                break;
            }
        }
        if (!suppressed) {
            out_kept[kept++] = *c;
        }
    }
    return kept;
}

/* Non-destructive cross-model Enclosing Box-Union Merge:
 * Merges overlapping detections into their enclosing union when IoU > iou_thresh OR
 * containment >= 0.65 && IoU >= 0.15 (capped at 1.55x max_area), preserving booru
 * provenance (src == 0) so tight nipple/nevermore boxes never suppress larger anatomy boxes. */
static inline uint32_t mango_merge_dets(
    MangoDet *cands,
    uint32_t  count,
    float     iou_thresh,
    MangoDet *out_kept,
    uint32_t  max_out
) {
    if (count == 0u || max_out == 0u) return 0u;
    for (uint32_t i = 1u; i < count; i++) {
        MangoDet key = cands[i];
        uint32_t j = i;
        while (j > 0u && cands[j - 1u].conf < key.conf) {
            cands[j] = cands[j - 1u];
            j--;
        }
        cands[j] = key;
    }

    uint32_t kept = 0u;
    for (uint32_t i = 0u; i < count; i++) {
        const MangoDet *c = &cands[i];
        float ac = mango_det_area(c) + 1e-6f;
        int merged = 0;
        for (uint32_t j = 0u; j < kept; j++) {
            MangoDet *k = &out_kept[j];
            float inter = mango_det_inter(k, c);
            if (inter <= 0.0f) continue;
            float ak = mango_det_area(k) + 1e-6f;
            float ov = inter / (ak + ac - inter);
            float cont = inter / fminf(ac, ak);
            if (ov > iou_thresh || (cont >= 0.65f && ov >= 0.15f)) {
                float ux1 = fminf(k->x1, c->x1);
                float uy1 = fminf(k->y1, c->y1);
                float ux2 = fmaxf(k->x2, c->x2);
                float uy2 = fmaxf(k->y2, c->y2);
                float uarea = (ux2 - ux1) * (uy2 - uy1);
                float max_a = fmaxf(ac, ak);
                if (uarea <= max_a * 1.55f) {
                    k->x1 = ux1;
                    k->y1 = uy1;
                    k->x2 = ux2;
                    k->y2 = uy2;
                    if (c->conf > k->conf) k->conf = c->conf;
                    if (c->src == 0) k->src = 0;
                    merged = 1;
                    break;
                } else if (ov > iou_thresh) {
                    if (ac > ak * 1.15f && c->conf >= 0.30f) {
                        k->x1 = c->x1;
                        k->y1 = c->y1;
                        k->x2 = c->x2;
                        k->y2 = c->y2;
                        if (c->src == 0) k->src = 0;
                    }
                    merged = 1;
                    break;
                }
            }
        }
        if (!merged && kept < max_out) {
            out_kept[kept++] = *c;
        }
    }
    return kept;
}

static inline void mango_softmax_vec(const float *vals, uint32_t n, float *out_probs) {
    if (n == 0u) return;
    float min_v = vals[0];
    float max_v = vals[0];
    float sum_v = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        if (vals[i] < min_v) min_v = vals[i];
        if (vals[i] > max_v) max_v = vals[i];
        sum_v += vals[i];
    }
    if (min_v >= -0.001f && max_v <= 1.001f && sum_v >= 0.98f && sum_v <= 1.02f) {
        for (uint32_t i = 0u; i < n; i++) {
            out_probs[i] = mango_clampf(vals[i], 0.0f, 1.0f);
        }
        return;
    }
    float esum = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        out_probs[i] = expf(vals[i] - max_v);
        esum += out_probs[i];
    }
    float inv = (esum > 1e-12f) ? (1.0f / esum) : (1.0f / (float)n);
    for (uint32_t i = 0u; i < n; i++) {
        out_probs[i] *= inv;
    }
}

/* booru_yolo (aa11 & aa24 26-class schema):
 * 2:boob, 4:sideb, 6:nopan, 8:ass, 10:sprd, 12:vsprd */
static inline int32_t mango_booru_part_bit(uint32_t cls_id, int32_t parts_mask) {
    switch (cls_id) {
        case 2u:
            return (parts_mask & MANGO_PART_BREASTS) ? MANGO_PART_BREASTS : 0;
        case 4u:
            return (parts_mask & MANGO_PART_SIDEB) ? MANGO_PART_SIDEB : 0;
        case 6u:
        case 10u:
        case 12u:
            return (parts_mask & MANGO_PART_CROTCH) ? MANGO_PART_CROTCH : 0;
        case 8u:
            return (parts_mask & MANGO_PART_BUTTOCKS) ? MANGO_PART_BUTTOCKS : 0;
        default:
            return 0;
    }
}

static inline uint32_t mango_parse_booru_roi(
    const float       *raw,
    uint64_t           d1,
    uint64_t           d2,
    const FastRoiMeta *rm,
    float              img_w,
    float              img_h,
    float              conf_thresh,
    int32_t            parts_mask,
    MangoDet          *out_dets,
    uint32_t           max_dets
) {
    int channels_first = (d1 <= 100u && d2 > d1);
    uint64_t n_anchors = channels_first ? d2 : d1;
    uint64_t stride    = channels_first ? d1 : d2;
    if (stride <= 4u || n_anchors == 0u || rm->scale <= 1e-6f) return 0u;

    uint64_t n_classes = stride - 4u;
    float sprd_thresh = (conf_thresh < 0.30f) ? conf_thresh : 0.30f;

    MangoDet cands[MANGO_MAX_CANDS];
    uint32_t n_cands = 0u;

    for (uint64_t a = 0u; a < n_anchors; a++) {
        if (channels_first && n_classes >= 13u) {
            float m = raw[6u * n_anchors + a]; /* cls 2: boob */
            float v = raw[8u * n_anchors + a]; if (v > m) m = v; /* cls 4: sideb */
            v = raw[10u * n_anchors + a];      if (v > m) m = v; /* cls 6: nopan */
            v = raw[12u * n_anchors + a];      if (v > m) m = v; /* cls 8: ass */
            v = raw[14u * n_anchors + a];      if (v > m) m = v; /* cls 10: sprd */
            v = raw[16u * n_anchors + a];      if (v > m) m = v; /* cls 12: vsprd */
            if (m < sprd_thresh) continue;
        }
        uint32_t best_cls = 0u;
        float best_sc = 0.0f;
        for (uint64_t c = 0u; c < n_classes; c++) {
            float sc = channels_first
                ? raw[(4u + c) * n_anchors + a]
                : raw[a * stride + (4u + c)];
            if (sc > best_sc) {
                best_sc = sc;
                best_cls = (uint32_t)c;
            }
        }
        float req_thresh = (best_cls == 10u || best_cls == 12u) ? sprd_thresh : conf_thresh;
        if (best_sc < req_thresh) continue;
        int32_t part = mango_booru_part_bit(best_cls, parts_mask);
        if (part == 0) continue;

        float cx = channels_first ? raw[a] : raw[a * stride];
        float cy = channels_first ? raw[n_anchors + a] : raw[a * stride + 1u];
        float bw = channels_first ? raw[2u * n_anchors + a] : raw[a * stride + 2u];
        float bh = channels_first ? raw[3u * n_anchors + a] : raw[a * stride + 3u];

        MangoDet d;
        memset(&d, 0, sizeof(d));
        mango_unmap_roi_box(cx, cy, bw, bh, rm, img_w, img_h, &d);
        if (d.x2 > d.x1 + 2.0f && d.y2 > d.y1 + 2.0f && n_cands < MANGO_MAX_CANDS) {
            d.conf = best_sc;
            d.kind = part;
            d.src  = 0;
            cands[n_cands++] = d;
        }
    }
    return mango_nms_dets(cands, n_cands, 0.45f, 1, out_dets, max_dets);
}

/* Extracts anatomical auxiliary cues from Stage-1 booru output:
 *   - out_lower: nopan(6)/ass(8)/sprd(10)/vsprd(12) >= 0.15 (male-chest veto exemption)
 *   - out_hips:  hip(13) >= 0.65 (full-body confirmation for borderline chest fallback)
 *   - out_soft_chests: boob(2)/sideb(4) >= 0.35 (used only when hip-confirmed) */
static inline void mango_parse_booru_aux_roi(
    const float       *raw,
    uint64_t           d1,
    uint64_t           d2,
    const FastRoiMeta *rm,
    float              img_w,
    float              img_h,
    int32_t            parts_mask,
    MangoDet          *out_lower,
    uint32_t           max_lower,
    uint32_t          *out_lower_cnt,
    MangoDet          *out_hips,
    uint32_t           max_hips,
    uint32_t          *out_hips_cnt,
    MangoDet          *out_soft_chests,
    uint32_t           max_soft_chests,
    uint32_t          *out_soft_chests_cnt
) {
    if (out_lower_cnt)       *out_lower_cnt       = 0u;
    if (out_hips_cnt)        *out_hips_cnt        = 0u;
    if (out_soft_chests_cnt) *out_soft_chests_cnt = 0u;

    int channels_first = (d1 <= 100u && d2 > d1);
    uint64_t n_anchors = channels_first ? d2 : d1;
    uint64_t stride    = channels_first ? d1 : d2;
    if (stride <= 4u || n_anchors == 0u || rm->scale <= 1e-6f) return;

    uint64_t n_classes = stride - 4u;

    MangoDet c_low[MANGO_MAX_CANDS];
    MangoDet c_hip[MANGO_MAX_CANDS];
    MangoDet c_sc[MANGO_MAX_CANDS];
    uint32_t n_low = 0u, n_hip = 0u, n_sc = 0u;

    for (uint64_t a = 0u; a < n_anchors; a++) {
        uint32_t best_cls = 0u;
        float best_sc = 0.0f;
        for (uint64_t c = 0u; c < n_classes; c++) {
            float sc = channels_first
                ? raw[(4u + c) * n_anchors + a]
                : raw[a * stride + (4u + c)];
            if (sc > best_sc) {
                best_sc = sc;
                best_cls = (uint32_t)c;
            }
        }
        int want_low = (out_lower && (best_cls == 6u || best_cls == 8u || best_cls == 10u || best_cls == 12u) && best_sc >= 0.15f);
        int want_hip = (out_hips && best_cls == 13u && best_sc >= 0.65f);
        int want_sc  = (out_soft_chests && (best_cls == 2u || best_cls == 4u) && best_sc >= 0.35f &&
                        mango_booru_part_bit(best_cls, parts_mask) != 0);
        if (!want_low && !want_hip && !want_sc) continue;

        float cx = channels_first ? raw[a] : raw[a * stride];
        float cy = channels_first ? raw[n_anchors + a] : raw[a * stride + 1u];
        float bw = channels_first ? raw[2u * n_anchors + a] : raw[a * stride + 2u];
        float bh = channels_first ? raw[3u * n_anchors + a] : raw[a * stride + 3u];

        MangoDet d;
        memset(&d, 0, sizeof(d));
        mango_unmap_roi_box(cx, cy, bw, bh, rm, img_w, img_h, &d);
        if (d.x2 <= d.x1 + 2.0f || d.y2 <= d.y1 + 2.0f) continue;

        if (want_low && n_low < MANGO_MAX_CANDS) {
            d.conf = best_sc;
            d.kind = (int32_t)best_cls;
            d.src  = 0;
            c_low[n_low++] = d;
        }
        if (want_hip && n_hip < MANGO_MAX_CANDS) {
            d.conf = best_sc;
            d.kind = 13;
            d.src  = 0;
            c_hip[n_hip++] = d;
        }
        if (want_sc && n_sc < MANGO_MAX_CANDS) {
            d.conf = best_sc;
            d.kind = mango_booru_part_bit(best_cls, parts_mask);
            d.src  = 0;
            c_sc[n_sc++] = d;
        }
    }

    if (out_lower && out_lower_cnt) {
        *out_lower_cnt = mango_nms_dets(c_low, n_low, 0.45f, 0, out_lower, max_lower);
    }
    if (out_hips && out_hips_cnt) {
        *out_hips_cnt = mango_nms_dets(c_hip, n_hip, 0.45f, 1, out_hips, max_hips);
    }
    if (out_soft_chests && out_soft_chests_cnt) {
        *out_soft_chests_cnt = mango_nms_dets(c_sc, n_sc, 0.45f, 1, out_soft_chests, max_soft_chests);
    }
}

static inline int32_t mango_box_has_below(
    const MangoDet *upper,
    const MangoDet *below_list,
    uint32_t        below_cnt,
    float           x_factor,
    float           y_factor
) {
    float cx_u = 0.5f * (upper->x1 + upper->x2);
    float cy_u = 0.5f * (upper->y1 + upper->y2);
    float wu   = fmaxf(1.0f, upper->x2 - upper->x1);
    float hu   = fmaxf(1.0f, upper->y2 - upper->y1);
    for (uint32_t i = 0u; i < below_cnt; i++) {
        float cx_b = 0.5f * (below_list[i].x1 + below_list[i].x2);
        float cy_b = 0.5f * (below_list[i].y1 + below_list[i].y2);
        float dy = cy_b - cy_u;
        if (fabsf(cx_b - cx_u) < x_factor * wu && dy > 0.0f && dy < y_factor * hu) {
            return 1;
        }
    }
    return 0;
}

/* Optional strict-seinen dark-manga fallback (hip class 13 >= 0.70 or bust class 1 >= 0.45) */
static inline uint32_t mango_parse_booru_seinen_fallback_roi(
    const float       *raw,
    uint64_t           d1,
    uint64_t           d2,
    const FastRoiMeta *rm,
    float              img_w,
    float              img_h,
    MangoDet          *out_dets,
    uint32_t           max_dets
) {
    int channels_first = (d1 <= 100u && d2 > d1);
    uint64_t n_anchors = channels_first ? d2 : d1;
    uint64_t stride    = channels_first ? d1 : d2;
    if (stride <= 17u || n_anchors == 0u || rm->scale <= 1e-6f) return 0u;

    MangoDet cands[MANGO_MAX_CANDS];
    uint32_t n_cands = 0u;

    for (uint64_t a = 0u; a < n_anchors; a++) {
        float hip_sc  = channels_first ? raw[(4u + 13u) * n_anchors + a] : raw[a * stride + (4u + 13u)];
        float bust_sc = channels_first ? raw[(4u + 1u)  * n_anchors + a] : raw[a * stride + (4u + 1u)];
        float hit_sc = 0.0f;
        int32_t kind = MANGO_PART_CROTCH;
        if (hip_sc >= 0.70f) {
            hit_sc = hip_sc;
            kind = MANGO_PART_BUTTOCKS;
        } else if (bust_sc >= 0.45f) {
            hit_sc = bust_sc;
            kind = MANGO_PART_BREASTS;
        }
        if (hit_sc <= 0.0f) continue;

        float cx = channels_first ? raw[a] : raw[a * stride];
        float cy = channels_first ? raw[n_anchors + a] : raw[a * stride + 1u];
        float bw = channels_first ? raw[2u * n_anchors + a] : raw[a * stride + 2u];
        float bh = channels_first ? raw[3u * n_anchors + a] : raw[a * stride + 3u];

        MangoDet d;
        memset(&d, 0, sizeof(d));
        mango_unmap_roi_box(cx, cy, bw, bh, rm, img_w, img_h, &d);
        if (d.x2 > d.x1 + 8.0f && d.y2 > d.y1 + 8.0f && n_cands < MANGO_MAX_CANDS) {
            d.conf = hit_sc;
            d.kind = kind;
            d.src  = 0;
            cands[n_cands++] = d;
        }
    }
    return mango_nms_dets(cands, n_cands, 0.45f, 0, out_dets, max_dets);
}

/* Single-pass nevermore_v2_big_640 parser:
 *   2: female_breast_exposed, 4: male_breast_exposed, 6: nipple_exposed (expanded 1.45x),
 *   7: penis_exposed, 9: vagina_exposed, 11: buttocks_exposed.
 * Emits positive anatomy detections (respecting parts_mask), male chest boxes (for veto),
 * and female-breast/nipple evidence boxes (so real female breasts are never falsely vetoed). */
static inline void mango_parse_nevermore_all_roi(
    const float       *raw,
    uint64_t           d1,
    uint64_t           d2,
    const FastRoiMeta *rm,
    float              img_w,
    float              img_h,
    int32_t            parts_mask,
    float              fbr_thr,
    float              nip_thr,
    float              other_thr,
    MangoDet          *out_exp,
    uint32_t          *out_exp_cnt,
    MangoDet          *out_male,
    uint32_t          *out_male_cnt,
    MangoDet          *out_fcheck,
    uint32_t          *out_fcheck_cnt
) {
    if (out_exp_cnt)    *out_exp_cnt    = 0u;
    if (out_male_cnt)   *out_male_cnt   = 0u;
    if (out_fcheck_cnt) *out_fcheck_cnt = 0u;

    int channels_first = (d1 <= 100u && d2 > d1);
    uint64_t n_anchors = channels_first ? d2 : d1;
    uint64_t stride    = channels_first ? d1 : d2;
    if (stride <= 15u || n_anchors == 0u || rm->scale <= 1e-6f) return;

    uint64_t n_classes = stride - 4u;
    float floor_t = fminf(fminf(fbr_thr, nip_thr), fminf(other_thr, 0.22f));

    MangoDet c_exp[MANGO_MAX_CANDS];
    MangoDet c_male[MANGO_MAX_CANDS];
    MangoDet c_fchk[MANGO_MAX_CANDS];
    uint32_t ne = 0u, nm = 0u, nf = 0u;

    for (uint64_t a = 0u; a < n_anchors; a++) {
        if (channels_first && n_classes >= 12u) {
            float mx = raw[6u * n_anchors + a];  /* cls 2: f_breast */
            float v  = raw[8u * n_anchors + a];  if (v > mx) mx = v; /* cls 4: m_breast */
            v        = raw[10u * n_anchors + a]; if (v > mx) mx = v; /* cls 6: nipple */
            v        = raw[11u * n_anchors + a]; if (v > mx) mx = v; /* cls 7: penis */
            v        = raw[13u * n_anchors + a]; if (v > mx) mx = v; /* cls 9: vagina */
            v        = raw[15u * n_anchors + a]; if (v > mx) mx = v; /* cls 11: buttocks */
            if (mx < floor_t) continue;
        }

        uint32_t best_cls = 0u;
        float best_sc = 0.0f;
        for (uint64_t c = 0u; c < n_classes; c++) {
            float sc = channels_first
                ? raw[(4u + c) * n_anchors + a]
                : raw[a * stride + (4u + c)];
            if (sc > best_sc) {
                best_sc = sc;
                best_cls = (uint32_t)c;
            }
        }
        if (best_sc < floor_t) continue;

        float cx = channels_first ? raw[a] : raw[a * stride];
        float cy = channels_first ? raw[n_anchors + a] : raw[a * stride + 1u];
        float bw = channels_first ? raw[2u * n_anchors + a] : raw[a * stride + 2u];
        float bh = channels_first ? raw[3u * n_anchors + a] : raw[a * stride + 3u];

        MangoDet d;
        memset(&d, 0, sizeof(d));
        mango_unmap_roi_box(cx, cy, bw, bh, rm, img_w, img_h, &d);
        if (d.x2 <= d.x1 + 2.0f || d.y2 <= d.y1 + 2.0f) continue;
        d.conf = best_sc;

        if (best_cls == 4u && best_sc >= 0.25f && out_male && nm < MANGO_MAX_CANDS) {
            d.kind = 100;
            d.src  = 1;
            c_male[nm++] = d;
        }
        if ((best_cls == 2u || best_cls == 6u) && best_sc >= 0.25f && out_fcheck && nf < MANGO_MAX_CANDS) {
            d.kind = (best_cls == 2u) ? 101 : 102;
            d.src  = 1;
            c_fchk[nf++] = d;
        }
        if (!out_exp || ne >= MANGO_MAX_CANDS) continue;

        if (best_cls == 2u && best_sc >= fbr_thr && (parts_mask & MANGO_PART_BREASTS)) {
            d.kind = MANGO_PART_BREASTS;
            d.src  = 1;
            c_exp[ne++] = d;
        } else if (best_cls == 11u && best_sc >= other_thr && (parts_mask & MANGO_PART_BUTTOCKS)) {
            d.kind = MANGO_PART_BUTTOCKS;
            d.src  = 2;
            c_exp[ne++] = d;
        } else if ((best_cls == 7u || best_cls == 9u) && best_sc >= other_thr && (parts_mask & MANGO_PART_CROTCH)) {
            d.kind = MANGO_PART_CROTCH;
            d.src  = 2;
            c_exp[ne++] = d;
        } else if (best_cls == 6u && best_sc >= nip_thr && (parts_mask & MANGO_PART_BREASTS)) {
            float mcx = 0.5f * (d.x1 + d.x2);
            float mcy = 0.5f * (d.y1 + d.y2);
            float min_hw = fmaxf(12.0f, fminf(img_w, img_h) * 0.018f);
            float hw = fmaxf(min_hw, (d.x2 - d.x1) * 2.45f);
            float hh = fmaxf(min_hw, (d.y2 - d.y1) * 2.45f);
            d.x1 = mango_clampf(mcx - hw, 0.0f, img_w);
            d.y1 = mango_clampf(mcy - hh, 0.0f, img_h);
            d.x2 = mango_clampf(mcx + hw, 0.0f, img_w);
            d.y2 = mango_clampf(mcy + hh, 0.0f, img_h);
            d.kind = MANGO_PART_BREASTS;
            d.src  = 1;
            c_exp[ne++] = d;
        }
    }

    if (out_exp && out_exp_cnt) {
        *out_exp_cnt = mango_nms_dets(c_exp, ne, 0.45f, 0, out_exp, MANGO_MAX_EXPLICIT);
    }
    if (out_male && out_male_cnt) {
        *out_male_cnt = mango_nms_dets(c_male, nm, 0.45f, 0, out_male, MANGO_MAX_EXPLICIT);
    }
    if (out_fcheck && out_fcheck_cnt) {
        *out_fcheck_cnt = mango_nms_dets(c_fchk, nf, 0.45f, 0, out_fcheck, MANGO_MAX_EXPLICIT);
    }
}

static inline int32_t mango_is_male_vetoed_booru(
    const MangoDet *e,
    const MangoDet *males,
    uint32_t        nm,
    const MangoDet *fchks,
    uint32_t        nf,
    const MangoDet *lows,
    uint32_t        nl,
    int32_t         page_has_nonchest
) {
    if (e->kind != MANGO_PART_BREASTS && e->kind != MANGO_PART_SIDEB) return 0;
    for (uint32_t m = 0u; m < nm; m++) {
        if (!mango_chest_matches_male(e, &males[m])) continue;
        /* Upside-down / explicit-page guard: never let a weak upright male_breast box
         * veto a high-confidence booru breast on a page with confirmed buttocks/crotch. */
        if (page_has_nonchest && e->conf >= 0.78f && males[m].conf < 0.65f) continue;
        if (nl > 0u && mango_box_has_below(e, lows, nl, 1.2f, 3.0f)) return 0;
        float ratio = page_has_nonchest ? 0.90f : 1.25f;
        for (uint32_t f = 0u; f < nf; f++) {
            if (fchks[f].kind == 101 && mango_det_iou(e, &fchks[f]) >= 0.12f &&
                fchks[f].conf >= males[m].conf * ratio) {
                return 0;
            }
            if (page_has_nonchest && fchks[f].kind == 102 && mango_det_inter(e, &fchks[f]) > 0.0f &&
                fchks[f].conf >= 0.45f && males[m].conf < 0.55f) {
                return 0;
            }
        }
        return 1;
    }
    return 0;
}

static inline int32_t mango_is_male_vetoed_nv(
    const MangoDet *e,
    const MangoDet *males,
    uint32_t        nm,
    int32_t         page_has_nonchest
) {
    if (e->kind != MANGO_PART_BREASTS) return 0;
    float mult = page_has_nonchest ? 1.15f : 0.65f;
    for (uint32_t m = 0u; m < nm; m++) {
        if (!mango_chest_matches_male(e, &males[m])) continue;
        if (males[m].conf >= e->conf * mult) return 1;
        if (!page_has_nonchest && males[m].conf >= 0.35f && e->conf < males[m].conf * 1.35f) return 1;
    }
    return 0;
}

/* marco_balloon_v8n_480: single class 0 == balloon */
static inline uint32_t mango_parse_marco_balloon(
    const float             *raw,
    uint64_t                 d1,
    uint64_t                 d2,
    const FastLetterboxMeta *lb,
    float                    img_w,
    float                    img_h,
    float                    conf_thresh,
    MangoDet                *out_dets,
    uint32_t                 max_dets
) {
    int channels_first = (d1 <= 100u && d2 > d1);
    uint64_t n_anchors = channels_first ? d2 : d1;
    uint64_t stride    = channels_first ? d1 : d2;
    if (stride < 5u || n_anchors == 0u || lb->scale <= 1e-6f) return 0u;

    float inv_scale = 1.0f / lb->scale;
    MangoDet cands[MANGO_MAX_CANDS];
    uint32_t n_cands = 0u;

    for (uint64_t a = 0u; a < n_anchors; a++) {
        float sc = channels_first ? raw[4u * n_anchors + a] : raw[a * stride + 4u];
        if (sc < conf_thresh) continue;

        float cx = channels_first ? raw[a] : raw[a * stride];
        float cy = channels_first ? raw[n_anchors + a] : raw[a * stride + 1u];
        float bw = channels_first ? raw[2u * n_anchors + a] : raw[a * stride + 2u];
        float bh = channels_first ? raw[3u * n_anchors + a] : raw[a * stride + 3u];

        float x1 = mango_clampf((cx - bw * 0.5f - lb->dx) * inv_scale, 0.0f, img_w);
        float y1 = mango_clampf((cy - bh * 0.5f - lb->dy) * inv_scale, 0.0f, img_h);
        float x2 = mango_clampf((cx + bw * 0.5f - lb->dx) * inv_scale, 0.0f, img_w);
        float y2 = mango_clampf((cy + bh * 0.5f - lb->dy) * inv_scale, 0.0f, img_h);
        if (x2 > x1 + 4.0f && y2 > y1 + 4.0f && n_cands < MANGO_MAX_CANDS) {
            cands[n_cands].x1   = x1;
            cands[n_cands].y1   = y1;
            cands[n_cands].x2   = x2;
            cands[n_cands].y2   = y2;
            cands[n_cands].conf = sc;
            cands[n_cands].kind = MANGO_SHIELD_KIND_BUBBLE;
            cands[n_cands].src  = 3;
            n_cands++;
        }
    }
    return mango_nms_dets(cands, n_cands, 0.45f, 1, out_dets, max_dets);
}

/* manga109_yolo11n: 0:body, 1:face, 2:frame, 3:text */
static inline uint32_t mango_parse_manga109_shields(
    const float             *raw,
    uint64_t                 d1,
    uint64_t                 d2,
    const FastLetterboxMeta *lb,
    float                    img_w,
    float                    img_h,
    float                    conf_thresh,
    int32_t                  shields_mask,
    MangoDet                *out_dets,
    uint32_t                 max_dets
) {
    int channels_first = (d1 <= 100u && d2 > d1);
    uint64_t n_anchors = channels_first ? d2 : d1;
    uint64_t stride    = channels_first ? d1 : d2;
    if (stride <= 4u || n_anchors == 0u || lb->scale <= 1e-6f) return 0u;

    uint64_t n_classes = stride - 4u;
    float inv_scale = 1.0f / lb->scale;
    MangoDet cands[MANGO_MAX_CANDS];
    uint32_t n_cands = 0u;

    for (uint64_t a = 0u; a < n_anchors; a++) {
        uint32_t best_cls = 0u;
        float best_sc = 0.0f;
        for (uint64_t c = 0u; c < n_classes; c++) {
            float sc = channels_first
                ? raw[(4u + c) * n_anchors + a]
                : raw[a * stride + (4u + c)];
            if (sc > best_sc) {
                best_sc = sc;
                best_cls = (uint32_t)c;
            }
        }
        if (best_sc < conf_thresh) continue;

        int32_t skind = -1;
        if (best_cls == 1u && (shields_mask & MANGO_SHIELD_FACES)) {
            skind = MANGO_SHIELD_KIND_FACE;
        } else if (best_cls == 3u && (shields_mask & MANGO_SHIELD_TEXT)) {
            skind = MANGO_SHIELD_KIND_TEXT;
        } else {
            continue;
        }

        float cx = channels_first ? raw[a] : raw[a * stride];
        float cy = channels_first ? raw[n_anchors + a] : raw[a * stride + 1u];
        float bw = channels_first ? raw[2u * n_anchors + a] : raw[a * stride + 2u];
        float bh = channels_first ? raw[3u * n_anchors + a] : raw[a * stride + 3u];

        float x1 = mango_clampf((cx - bw * 0.5f - lb->dx) * inv_scale, 0.0f, img_w);
        float y1 = mango_clampf((cy - bh * 0.5f - lb->dy) * inv_scale, 0.0f, img_h);
        float x2 = mango_clampf((cx + bw * 0.5f - lb->dx) * inv_scale, 0.0f, img_w);
        float y2 = mango_clampf((cy + bh * 0.5f - lb->dy) * inv_scale, 0.0f, img_h);
        if (x2 > x1 + 2.0f && y2 > y1 + 2.0f && n_cands < MANGO_MAX_CANDS) {
            cands[n_cands].x1   = x1;
            cands[n_cands].y1   = y1;
            cands[n_cands].x2   = x2;
            cands[n_cands].y2   = y2;
            cands[n_cands].conf = best_sc;
            cands[n_cands].kind = skind;
            cands[n_cands].src  = 3;
            n_cands++;
        }
    }
    return mango_nms_dets(cands, n_cands, 0.45f, 1, out_dets, max_dets);
}

/* ROI-aware marco_balloon_v8n_480 parser */
static inline uint32_t mango_parse_marco_balloon_roi(
    const float       *raw,
    uint64_t           d1,
    uint64_t           d2,
    const FastRoiMeta *rm,
    float              img_w,
    float              img_h,
    float              conf_thresh,
    MangoDet          *out_dets,
    uint32_t           max_dets
) {
    int channels_first = (d1 <= 100u && d2 > d1);
    uint64_t n_anchors = channels_first ? d2 : d1;
    uint64_t stride    = channels_first ? d1 : d2;
    if (stride < 5u || n_anchors == 0u || rm->scale <= 1e-6f) return 0u;

    MangoDet cands[MANGO_MAX_CANDS];
    uint32_t n_cands = 0u;

    for (uint64_t a = 0u; a < n_anchors; a++) {
        float sc = channels_first ? raw[4u * n_anchors + a] : raw[a * stride + 4u];
        if (sc < conf_thresh) continue;

        float cx = channels_first ? raw[a] : raw[a * stride];
        float cy = channels_first ? raw[n_anchors + a] : raw[a * stride + 1u];
        float bw = channels_first ? raw[2u * n_anchors + a] : raw[a * stride + 2u];
        float bh = channels_first ? raw[3u * n_anchors + a] : raw[a * stride + 3u];

        MangoDet d;
        memset(&d, 0, sizeof(d));
        mango_unmap_roi_box(cx, cy, bw, bh, rm, img_w, img_h, &d);
        if (d.x2 > d.x1 + 4.0f && d.y2 > d.y1 + 4.0f && n_cands < MANGO_MAX_CANDS) {
            d.conf = sc;
            d.kind = MANGO_SHIELD_KIND_BUBBLE;
            d.src  = 3;
            cands[n_cands++] = d;
        }
    }
    return mango_nms_dets(cands, n_cands, 0.45f, 1, out_dets, max_dets);
}

/* ROI-aware manga109_yolo11n parser: 0:body, 1:face, 2:frame, 3:text */
static inline uint32_t mango_parse_manga109_shields_roi(
    const float       *raw,
    uint64_t           d1,
    uint64_t           d2,
    const FastRoiMeta *rm,
    float              img_w,
    float              img_h,
    float              conf_thresh,
    int32_t            shields_mask,
    MangoDet          *out_dets,
    uint32_t           max_dets
) {
    int channels_first = (d1 <= 100u && d2 > d1);
    uint64_t n_anchors = channels_first ? d2 : d1;
    uint64_t stride    = channels_first ? d1 : d2;
    if (stride <= 4u || n_anchors == 0u || rm->scale <= 1e-6f) return 0u;

    uint64_t n_classes = stride - 4u;
    MangoDet cands[MANGO_MAX_CANDS];
    uint32_t n_cands = 0u;

    for (uint64_t a = 0u; a < n_anchors; a++) {
        uint32_t best_cls = 0u;
        float best_sc = 0.0f;
        for (uint64_t c = 0u; c < n_classes; c++) {
            float sc = channels_first
                ? raw[(4u + c) * n_anchors + a]
                : raw[a * stride + (4u + c)];
            if (sc > best_sc) {
                best_sc = sc;
                best_cls = (uint32_t)c;
            }
        }
        if (best_sc < conf_thresh) continue;

        int32_t skind = -1;
        if (best_cls == 1u && (shields_mask & MANGO_SHIELD_FACES)) {
            skind = MANGO_SHIELD_KIND_FACE;
        } else if (best_cls == 3u && (shields_mask & MANGO_SHIELD_TEXT)) {
            skind = MANGO_SHIELD_KIND_TEXT;
        } else {
            continue;
        }

        float cx = channels_first ? raw[a] : raw[a * stride];
        float cy = channels_first ? raw[n_anchors + a] : raw[a * stride + 1u];
        float bw = channels_first ? raw[2u * n_anchors + a] : raw[a * stride + 2u];
        float bh = channels_first ? raw[3u * n_anchors + a] : raw[a * stride + 3u];

        MangoDet d;
        memset(&d, 0, sizeof(d));
        mango_unmap_roi_box(cx, cy, bw, bh, rm, img_w, img_h, &d);
        if (d.x2 > d.x1 + 2.0f && d.y2 > d.y1 + 2.0f && n_cands < MANGO_MAX_CANDS) {
            d.conf = best_sc;
            d.kind = skind;
            d.src  = 3;
            cands[n_cands++] = d;
        }
    }
    return mango_nms_dets(cands, n_cands, 0.45f, 1, out_dets, max_dets);
}

/* ============================================================================
 * Complete Two-Tier ANE Inference Cascade (Fast Pass 1 + Async Deep Pass 2)
 * ============================================================================ */

typedef struct MangoCascadeResult {
    MangoDet explicit_dets[MANGO_MAX_EXPLICIT];
    uint32_t explicit_count;
    MangoDet shield_dets[MANGO_MAX_SHIELDS];
    uint32_t shield_count;
    float    gate_risk;
    float    gate_explicit;
    int32_t  gate_skipped;
    int32_t  vetoed_count;
    uint64_t infer_ms;
    uint32_t s0_us;
    uint32_t s1_us;
    uint32_t s1b_us;
    uint32_t s2_us;
    /* Context carried into optional Pass 2 (mango_run_deep_refine) */
    uint32_t roi_x;
    uint32_t roi_y;
    uint32_t roi_w;
    uint32_t roi_h;
    int32_t  p1_used_384;
    int32_t  deep_eligible;
    int32_t  deep_confirmed;
    int32_t  all_vetoed_male;
    int32_t  shields_ran;
    int32_t  has_roi_buf640;
    FastRoiMeta roi_rm640;
    MangoDet male_chests[MANGO_MAX_EXPLICIT];
    uint32_t male_chest_count;
    MangoDet fcheck_boxes[MANGO_MAX_EXPLICIT];
    uint32_t fcheck_count;
    MangoDet lower_cues[MANGO_MAX_EXPLICIT];
    uint32_t lower_cue_count;
} MangoCascadeResult;

typedef struct MangoCascadeHint {
    MangoDet verified_chests[MANGO_MAX_EXPLICIT];
    uint32_t verified_chest_count;
    int32_t  skip_shields;
    int32_t  is_fast_scroll;
    int32_t  run_deep_inline;
    uint32_t known_content_top_px;
} MangoCascadeHint;

/* Anti-hole guard (fixes Scrawl #1 0:14 across all platforms & offline Lab/CLI):
 * manga109 occasionally hallucinates a large FACE box directly over curved buttocks/breasts,
 * which would punch a transparent hole straight through an explicit blur. Keep genuine adjacent
 * character faces crisp, but filter out any FACE shield whose center lies inside a confirmed
 * explicit box (conf >= 0.45) or overlaps >= 35% of face area / >= 25% of explicit box area. */
static inline uint32_t mango_filter_hallucinated_face_shields(
    MangoDet       *sh_dets,
    uint32_t        sh_cnt,
    const MangoDet *exp_dets,
    uint32_t        exp_cnt
) {
    if (!sh_dets || sh_cnt == 0u || !exp_dets || exp_cnt == 0u) return sh_cnt;
    uint32_t dst = 0u;
    for (uint32_t s = 0u; s < sh_cnt; s++) {
        const MangoDet *sb = &sh_dets[s];
        if (sb->kind == MANGO_SHIELD_KIND_FACE && sb->x2 > sb->x1 && sb->y2 > sb->y1) {
            float cx = 0.5f * (sb->x1 + sb->x2);
            float cy = 0.5f * (sb->y1 + sb->y2);
            float fa = fmaxf(1.0f, mango_det_area(sb));
            int skip = 0;
            for (uint32_t i = 0u; i < exp_cnt; i++) {
                const MangoDet *eb = &exp_dets[i];
                if (eb->x2 <= eb->x1 || eb->y2 <= eb->y1) continue;
                if (eb->conf > 0.0f && eb->conf < 0.45f) continue;
                float inter = mango_det_inter(sb, eb);
                if (inter <= 0.0f) continue;
                float ea = fmaxf(1.0f, mango_det_area(eb));
                int center_inside = (cx >= eb->x1 && cx <= eb->x2 && cy >= eb->y1 && cy <= eb->y2) ? 1 : 0;
                if (center_inside || (inter / fa) >= 0.35f || (inter / ea) >= 0.25f) {
                    skip = 1;
                    break;
                }
            }
            if (skip) continue;
        }
        sh_dets[dst++] = sh_dets[s];
    }
    return dst;
}

/* Runs ONLY Stage 2B (faces + text) + Stage 2A (speech bubbles) on Content ROI onto `out->shield_dets`.
 * Reuses `ws->buf_640` at 0.0 ms prep whenever Pass 1 left the Content-ROI 640x640 tensor intact. */
static inline int32_t mango_run_shields_only(
    MangoModels         *models,
    MangoInferWorkspace *ws,
    const MangoConfig   *cfg,
    const uint8_t       *pixels,
    uint32_t             img_w,
    uint32_t             img_h,
    uint32_t             stride_bytes,
    int32_t              is_bgra,
    int                  have_buf_640,
    FastLetterboxMeta   *lb640_inout,
    MangoCascadeResult  *out
) {
    if (!models || !ws || !cfg || !pixels || !out || img_w == 0u || img_h == 0u) return -1;
    if (!models->ready || !ws->allocated) return -2;

    uint64_t t_s2 = mango_now_ns();
    uint32_t stride = (stride_bytes == 0u) ? (img_w * 4u) : stride_bytes;
    float wf = (float)img_w;
    float hf = (float)img_h;
    uint64_t out_len = 0u;
    int64_t d0 = 0, d1 = 0, d2 = 0;

    uint32_t srx = out->roi_x, sry = out->roi_y, srw = out->roi_w, srh = out->roi_h;
    if (srw == 0u || srh == 0u || srx + srw > img_w || sry + srh > img_h) {
        srx = 0u; sry = 0u; srw = img_w; srh = img_h;
    }

    /* ---- Stage 2B FIRST: Faces + Text (manga109_yolo11n) on Content ROI ---- */
    uint32_t sh_n = 0u;
    if ((cfg->shields_mask & (MANGO_SHIELD_TEXT | MANGO_SHIELD_FACES)) &&
        models->stage2b_manga109 != 0u && sh_n < MANGO_MAX_SHIELDS) {
        FastRoiMeta rm640;
        memset(&rm640, 0, sizeof(rm640));
        int ready = 0;
        if (out->has_roi_buf640 &&
            out->roi_rm640.rx == srx && out->roi_rm640.ry == sry &&
            out->roi_rm640.roi_w == srw && out->roi_rm640.roi_h == srh &&
            out->roi_rm640.dst_w == 640u && out->roi_rm640.dst_h == 640u &&
            out->roi_rm640.rot == 0 && out->roi_rm640.hflip == 0) {
            rm640 = out->roi_rm640;
            ready = 1;
        } else if (have_buf_640 && lb640_inout && srx == 0u && sry == 0u && srw == img_w && srh == img_h) {
            rm640.scale = lb640_inout->scale; rm640.dx = lb640_inout->dx; rm640.dy = lb640_inout->dy;
            rm640.dst_w = 640u; rm640.dst_h = 640u; rm640.nw = lb640_inout->nw; rm640.nh = lb640_inout->nh;
            rm640.rx = 0u; rm640.ry = 0u; rm640.roi_w = img_w; rm640.roi_h = img_h;
            rm640.rot = 0; rm640.hflip = 0;
            ready = 1;
        } else if (fast_prep_yolo_tent_roi_ex(
                       &ws->prep, pixels, img_w, img_h, stride, is_bgra,
                       srx, sry, srw, srh, 0, 0, 640u, 640u, 114.0f / 255.0f,
                       ws->buf_640, &rm640) == 0) {
            ready = 1;
            out->has_roi_buf640 = 1;
            out->roi_rm640 = rm640;
        }
        if (ready &&
            mango_backend_run_f32(
                models->stage2b_manga109,
                ws->buf_640, MANGO_BUF640_ELEMS,
                1, 3, 640, 640,
                ws->out_buf, MANGO_OUT_BUF_CAP,
                &out_len, &d0, &d1, &d2) == 0) {
            uint32_t added = mango_parse_manga109_shields_roi(
                ws->out_buf, (uint64_t)d1, (uint64_t)d2, &rm640, wf, hf,
                0.30f, cfg->shields_mask, out->shield_dets + sh_n, MANGO_MAX_SHIELDS - sh_n
            );
            sh_n += added;
        }
    }

    /* ---- Stage 2A SECOND: Speech Bubbles (marco_balloon_v8n_480) on Content ROI ---- */
    if ((cfg->shields_mask & MANGO_SHIELD_BUBBLES) && models->stage2a_balloon != 0u && sh_n < MANGO_MAX_SHIELDS) {
        uint32_t sz = models->stage2a_in_size;
        FastRoiMeta rm_b;
        memset(&rm_b, 0, sizeof(rm_b));
        out->has_roi_buf640 = 0; /* ws->buf_aux aliases ws->buf_640 */
        if (fast_prep_yolo_tent_roi_ex(
                &ws->prep, pixels, img_w, img_h, stride, is_bgra,
                srx, sry, srw, srh, 0, 0, sz, sz, 114.0f / 255.0f,
                ws->buf_aux, &rm_b) == 0 &&
            mango_backend_run_f32(
                models->stage2a_balloon,
                ws->buf_aux, (uint64_t)3u * (uint64_t)sz * (uint64_t)sz,
                1, 3, (int64_t)sz, (int64_t)sz,
                ws->out_buf, MANGO_OUT_BUF_CAP,
                &out_len, &d0, &d1, &d2) == 0) {
            uint32_t added = mango_parse_marco_balloon_roi(
                ws->out_buf, (uint64_t)d1, (uint64_t)d2, &rm_b, wf, hf,
                0.30f, out->shield_dets + sh_n, MANGO_MAX_SHIELDS - sh_n
            );
            sh_n += added;
        }
    }

    out->shield_count = sh_n;
    out->shields_ran  = 1;
    out->s2_us = (uint32_t)((mango_now_ns() - t_s2) / 1000uLL);
    return 0;
}

/*
 * Speech-bubble + manga109-face false-positive veto:
 *   1. 8x8 union grid over speech bubbles vetoes any box with >= 55% interior inside bubbles (conf < 0.88).
 *   2. Face-overlap veto suppresses nevermore non-chest/low-conf hallucinations on ears/noses/foreheads
 *      when >= 50% of the candidate sits inside a detected manga109 face box.
 */
static inline uint32_t mango_apply_bubble_fp_veto(
    MangoDet       *exp_dets,
    uint32_t        exp_cnt,
    const MangoDet *sh_dets,
    uint32_t        sh_cnt
) {
    if (!exp_dets || exp_cnt == 0u || !sh_dets || sh_cnt == 0u) return exp_cnt;
    uint32_t n_bub = 0u, n_face = 0u;
    for (uint32_t s = 0u; s < sh_cnt; s++) {
        if (sh_dets[s].kind == MANGO_SHIELD_KIND_BUBBLE) n_bub++;
        else if (sh_dets[s].kind == MANGO_SHIELD_KIND_FACE) n_face++;
    }
    if (n_bub == 0u && n_face == 0u) return exp_cnt;

    uint32_t dst = 0u;
    for (uint32_t i = 0u; i < exp_cnt; i++) {
        const MangoDet *e = &exp_dets[i];
        int vetoed = 0;
        if (n_bub > 0u && e->conf < 0.88f && e->x2 > e->x1 + 2.0f && e->y2 > e->y1 + 2.0f) {
            float ew = e->x2 - e->x1;
            float eh = e->y2 - e->y1;
            uint32_t covered = 0u;
            for (uint32_t gy = 0u; gy < 8u; gy++) {
                float py = e->y1 + (((float)gy + 0.5f) * 0.125f) * eh;
                for (uint32_t gx = 0u; gx < 8u; gx++) {
                    float px = e->x1 + (((float)gx + 0.5f) * 0.125f) * ew;
                    for (uint32_t s = 0u; s < sh_cnt; s++) {
                        if (sh_dets[s].kind != MANGO_SHIELD_KIND_BUBBLE) continue;
                        if (px >= sh_dets[s].x1 && px <= sh_dets[s].x2 &&
                            py >= sh_dets[s].y1 && py <= sh_dets[s].y2) {
                            covered++;
                            break;
                        }
                    }
                }
            }
            if (covered >= 35u) {
                vetoed = 1;
            }
        }
        if (!vetoed && n_face > 0u && (e->src == 2 || (e->src == 1 && e->conf < 0.72f))) {
            float ea = mango_det_area(e) + 1e-6f;
            for (uint32_t s = 0u; s < sh_cnt; s++) {
                if (sh_dets[s].kind != MANGO_SHIELD_KIND_FACE) continue;
                if (mango_det_inter(e, &sh_dets[s]) / ea >= 0.50f) {
                    vetoed = 1;
                    break;
                }
            }
        }
        if (!vetoed) {
            exp_dets[dst++] = exp_dets[i];
        }
    }
    return dst;
}

static inline int32_t mango_run_stage0_gate(
    MangoModels         *models,
    MangoInferWorkspace *ws,
    const uint8_t       *pixels,
    uint32_t             img_w,
    uint32_t             img_h,
    uint32_t             stride,
    int32_t              is_bgra,
    uint32_t             rx,
    uint32_t             ry,
    uint32_t             rw,
    uint32_t             rh,
    float               *out_risk,
    float               *out_exp
) {
    if (!models || models->stage0_gate == 0u) return -1;
    if (fast_prep_yolo_tent_roi(
            &ws->prep, pixels, img_w, img_h, stride, is_bgra,
            rx, ry, rw, rh, 0, 384u, 384u, 1.0f, ws->buf_384, NULL) != 0) {
        return -3;
    }
    uint64_t out_len = 0u;
    int64_t d0 = 0, d1 = 0, d2 = 0;
    if (mango_backend_run_f32(
            models->stage0_gate,
            ws->buf_384, MANGO_BUF384_ELEMS,
            1, 3, 384, 384,
            ws->out_buf, MANGO_OUT_BUF_CAP,
            &out_len, &d0, &d1, &d2) != 0) {
        return -3;
    }
    float probs[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
    if (models->stage0_is_v1_3cls && out_len >= 3u) {
        mango_softmax_vec(ws->out_buf, 3u, probs);
        if (out_risk) *out_risk = mango_clampf(1.0f - probs[0], 0.0f, 1.0f);
        if (out_exp)  *out_exp  = probs[2];
    } else if (out_len >= 4u) {
        mango_softmax_vec(ws->out_buf, 4u, probs);
        if (out_risk) *out_risk = mango_clampf(probs[2] + probs[3] + 0.25f * probs[1], 0.0f, 1.0f);
        if (out_exp)  *out_exp  = probs[3];
    } else if (out_len >= 3u) {
        mango_softmax_vec(ws->out_buf, 3u, probs);
        if (out_risk) *out_risk = mango_clampf(1.0f - probs[0], 0.0f, 1.0f);
        if (out_exp)  *out_exp  = probs[2];
    }
    return 0;
}

#ifdef __APPLE__
typedef struct MangoAsyncPrepCtx {
    FastPrepScratch *scratch;
    const uint8_t   *pixels;
    uint32_t         img_w;
    uint32_t         img_h;
    uint32_t         stride;
    int32_t          is_bgra;
    uint32_t         tx;
    uint32_t         ty;
    uint32_t         tw;
    uint32_t         th;
    int32_t          rot;
    int32_t          hflip;
    float           *dst_buf;
    FastRoiMeta     *dst_meta;
    int32_t          rc;
} MangoAsyncPrepCtx;

static void mango_async_prep_trampoline(void *arg) {
    MangoAsyncPrepCtx *c = (MangoAsyncPrepCtx *)arg;
    c->rc = fast_prep_yolo_tent_roi_ex(
        c->scratch, c->pixels, c->img_w, c->img_h, c->stride, c->is_bgra,
        c->tx, c->ty, c->tw, c->th, c->rot, c->hflip,
        640u, 640u, 114.0f / 255.0f, c->dst_buf, c->dst_meta
    );
}
#endif

/*
 * Pass 2: Deep Exhaustive Refinement (settled live frames & offline Lab/CLI).
 * Runs ONLY when Pass 1 confirmed explicit nudity OR Stage 0 flagged a high-risk page
 * (e.g. horizontal/arched/upside-down figures missed upright). Supports instant cancellation
 * via `cancel_flag` if the user resumes scrolling mid-refinement.
 *
 *   2.0: Upright aa24_640 on Content ROI (if Pass 1 used fast 384x640)
 *   2A:  90 deg CCW, 270 deg CW, and 180 deg rotations of aa24_640
 *   2B:  Adaptive Hybrid 3x2 (42%x58% edge cols + 44%x60% center col) + edge-col nv640 hflip
 *        on confirmed landscape ROI, or 2x2 (60%x60%) on portrait / unconfirmed ROI.
 *   On Apple Silicon, CPU NEON Tent pre-staging overlaps with ANE via double-buffered async prep.
 */
static inline int32_t mango_run_deep_refine(
    MangoModels         *models,
    MangoInferWorkspace *ws,
    const MangoConfig   *cfg,
    const uint8_t       *pixels,
    uint32_t             img_w,
    uint32_t             img_h,
    uint32_t             stride_bytes,
    int32_t              is_bgra,
    const _Atomic int32_t *cancel_flag,
    MangoCascadeResult  *inout
) {
    if (!models || !ws || !cfg || !pixels || !inout || !inout->deep_eligible) return 0;
    if (!models->ready || !ws->allocated) return -2;

    uint64_t booru640 = mango_models_ensure_booru_640(models);
    if (booru640 == 0u) return 0;

    uint64_t t_deep0 = mango_now_ns();
    uint32_t stride = (stride_bytes == 0u) ? (img_w * 4u) : stride_bytes;
    float wf = (float)img_w;
    float hf = (float)img_h;
    uint32_t rx = inout->roi_x, ry = inout->roi_y, rw = inout->roi_w, rh = inout->roi_h;
    if (rw == 0u || rh == 0u || rx + rw > img_w || ry + rh > img_h) {
        rx = 0u; ry = 0u; rw = img_w; rh = img_h;
    }
    int is_portrait = (rh >= rw) ? 1 : 0;

    MangoDet all_exp[512];
    uint32_t n_exp = 0u;
    for (uint32_t i = 0u; i < inout->explicit_count && n_exp < 512u; i++) {
        all_exp[n_exp++] = inout->explicit_dets[i];
    }

    int32_t confirmed = inout->deep_confirmed ? 1 : 0;
    int32_t has_nonchest = 0;
    for (uint32_t i = 0u; i < n_exp; i++) {
        if (all_exp[i].kind == MANGO_PART_BUTTOCKS || all_exp[i].kind == MANGO_PART_CROTCH) {
            has_nonchest = 1;
            break;
        }
    }

    /* Scale secondary thresholds smoothly with user sensitivity preset (Balanced det_thresh=0.45) */
    float delta = cfg->det_thresh - 0.45f;
    float sec_thr      = mango_clampf(0.27f + delta, 0.22f, 0.48f);
    float rot_conf_thr = mango_clampf(0.36f + delta, 0.28f, 0.54f);
    float rot_risk_thr = mango_clampf(0.48f + delta, 0.38f, 0.62f);
    float tile_conf_t  = mango_clampf(0.25f + delta, 0.22f, 0.46f);
    float tile_risk_t  = mango_clampf(0.68f + delta, 0.40f, 0.80f);
    float nv_tile_thr  = mango_clampf(0.30f + delta, 0.25f, 0.48f);
    float nv_nip_thr   = mango_clampf(0.30f + delta, 0.25f, 0.48f);

    uint64_t out_len = 0u;
    int64_t d0 = 0, d1 = 0, d2 = 0;

    /* Pass 2 overwrites ws->buf_640; invalidate any cached upright ROI tensor flag */
    inout->has_roi_buf640 = 0;

#ifdef __APPLE__
    if (!ws->buf_pipe) {
        ws->buf_pipe = (float *)malloc(MANGO_BUF640_ELEMS * sizeof(float));
    }
    int use_pipe = (ws->buf_pipe != NULL) ? 1 : 0;
    dispatch_group_t prep_grp = use_pipe ? dispatch_group_create() : NULL;
    dispatch_queue_t prep_q   = use_pipe ? dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0) : NULL;
    if (!prep_grp || !prep_q) use_pipe = 0;
    float *pbufs[2] = { ws->buf_640, use_pipe ? ws->buf_pipe : ws->buf_640 };
#else
    float *pbufs[2] = { ws->buf_640, ws->buf_640 };
#endif

    /* ---- Step 2.0 + 2A: Upright aa24_640 (if Pass 1 used 384x640) + Rotations 90 / 270 / 180 ---- */
    typedef struct { int32_t rot; int32_t is_up640; } MangoRotJob;
    MangoRotJob rjobs[4];
    int n_rjobs = 0;
    if (inout->p1_used_384) {
        rjobs[n_rjobs++] = (MangoRotJob){ 0, 1 };
    }
    rjobs[n_rjobs++] = (MangoRotJob){ 90,  0 };
    rjobs[n_rjobs++] = (MangoRotJob){ 270, 0 };
    rjobs[n_rjobs++] = (MangoRotJob){ 180, 0 };

    {
        FastRoiMeta rmetas[2];
        memset(rmetas, 0, sizeof(rmetas));
        int32_t r_ok[2] = { -1, -1 };
        int canceled = 0;
#ifdef __APPLE__
        MangoAsyncPrepCtx pctx;
        memset(&pctx, 0, sizeof(pctx));
        int inflight = 0;
        if (use_pipe && n_rjobs > 0) {
            r_ok[0] = fast_prep_yolo_tent_roi_ex(
                &ws->prep, pixels, img_w, img_h, stride, is_bgra,
                rx, ry, rw, rh, rjobs[0].rot, 0, 640u, 640u, 114.0f / 255.0f, pbufs[0], &rmetas[0]
            );
        }
#endif
        for (int ri = 0; ri < n_rjobs; ri++) {
            if (cancel_flag && atomic_load_explicit(cancel_flag, memory_order_acquire)) {
                canceled = 1;
                break;
            }
#ifdef __APPLE__
            int cur = use_pipe ? (ri & 1) : 0;
            int nxt = cur ^ 1;
            if (!use_pipe) {
                r_ok[0] = fast_prep_yolo_tent_roi_ex(
                    &ws->prep, pixels, img_w, img_h, stride, is_bgra,
                    rx, ry, rw, rh, rjobs[ri].rot, 0, 640u, 640u, 114.0f / 255.0f, pbufs[0], &rmetas[0]
                );
            } else if (ri + 1 < n_rjobs) {
                pctx.scratch  = &ws->prep_pipe;
                pctx.pixels   = pixels;
                pctx.img_w    = img_w;
                pctx.img_h    = img_h;
                pctx.stride   = stride;
                pctx.is_bgra  = is_bgra;
                pctx.tx       = rx;
                pctx.ty       = ry;
                pctx.tw       = rw;
                pctx.th       = rh;
                pctx.rot      = rjobs[ri + 1].rot;
                pctx.hflip    = 0;
                pctx.dst_buf  = pbufs[nxt];
                pctx.dst_meta = &rmetas[nxt];
                pctx.rc       = -1;
                dispatch_group_async_f(prep_grp, prep_q, &pctx, mango_async_prep_trampoline);
                inflight = 1;
            }
#else
            int cur = 0;
            r_ok[0] = fast_prep_yolo_tent_roi_ex(
                &ws->prep, pixels, img_w, img_h, stride, is_bgra,
                rx, ry, rw, rh, rjobs[ri].rot, 0, 640u, 640u, 114.0f / 255.0f, pbufs[0], &rmetas[0]
            );
#endif
            if (r_ok[cur] == 0 &&
                mango_backend_run_f32(
                    booru640, pbufs[cur], MANGO_BUF640_ELEMS, 1, 3, 640, 640,
                    ws->out_buf, MANGO_OUT_BUF_CAP, &out_len, &d0, &d1, &d2) == 0) {
                MangoDet rd[MANGO_MAX_EXPLICIT];
                float r_thr;
                if (rjobs[ri].is_up640) {
                    r_thr = confirmed ? sec_thr : cfg->det_thresh;
                } else if (rjobs[ri].rot == 180) {
                    r_thr = confirmed ? rot_conf_thr : (rot_risk_thr + 0.08f);
                } else {
                    r_thr = confirmed ? rot_conf_thr : rot_risk_thr;
                }
                uint32_t nr = mango_parse_booru_roi(
                    ws->out_buf, (uint64_t)d1, (uint64_t)d2, &rmetas[cur], wf, hf,
                    r_thr, cfg->parts_mask, rd, MANGO_MAX_EXPLICIT
                );
                for (uint32_t i = 0u; i < nr && n_exp < 512u; i++) {
                    if (!cfg->male_chest_veto ||
                        !mango_is_male_vetoed_booru(
                            &rd[i], inout->male_chests, inout->male_chest_count,
                            inout->fcheck_boxes, inout->fcheck_count,
                            inout->lower_cues, inout->lower_cue_count, has_nonchest)) {
                        all_exp[n_exp++] = rd[i];
                        if (rd[i].kind == MANGO_PART_BUTTOCKS || rd[i].kind == MANGO_PART_CROTCH) {
                            has_nonchest = 1;
                        }
                    }
                }
                if (rjobs[ri].is_up640 && !confirmed && n_exp > 0u) confirmed = 1;
            }
#ifdef __APPLE__
            if (inflight) {
                dispatch_group_wait(prep_grp, DISPATCH_TIME_FOREVER);
                r_ok[nxt] = pctx.rc;
                inflight = 0;
            }
#endif
        }
#ifdef __APPLE__
        if (inflight) {
            dispatch_group_wait(prep_grp, DISPATCH_TIME_FOREVER);
            inflight = 0;
        }
#endif
        if (canceled) {
#if defined(__APPLE__) && !(defined(__OBJC__) && __has_feature(objc_arc))
            if (prep_grp) dispatch_release(prep_grp);
#endif
            return 1;
        }
    }

    if (!confirmed && n_exp > 0u) confirmed = 1;

    /* ---- Step 2B: Adaptive Hybrid 3x2 Landscape (+ edge-col nv640 hflip) / 2x2 Portrait Tiles ---- */
    if (confirmed || (inout->gate_explicit >= 0.30f && inout->male_chest_count == 0u)) {
        int use_3x2 = (!is_portrait && confirmed) ? 1 : 0;
        int nx = use_3x2 ? 3 : 2;
        uint32_t col_x[3], col_w[3], col_h[3];
        if (use_3x2) {
            /* Hybrid 3x2: tight 42%x58% edge strips + generous 44%x60% center column */
            uint32_t ew = (uint32_t)((float)rw * 0.42f);
            uint32_t eh = (uint32_t)((float)rh * 0.58f);
            uint32_t cw = (uint32_t)((float)rw * 0.44f);
            uint32_t ch = (uint32_t)((float)rh * 0.60f);
            col_x[0] = rx;                  col_w[0] = ew; col_h[0] = eh;
            col_x[1] = rx + (rw - cw) / 2u; col_w[1] = cw; col_h[1] = ch;
            col_x[2] = rx + rw - ew;        col_w[2] = ew; col_h[2] = eh;
        } else {
            uint32_t tw = (uint32_t)((float)rw * 0.60f);
            uint32_t th = (uint32_t)((float)rh * 0.60f);
            col_x[0] = rx;           col_w[0] = tw; col_h[0] = th;
            col_x[1] = rx + rw - tw; col_w[1] = tw; col_h[1] = th;
            col_x[2] = rx;           col_w[2] = tw; col_h[2] = th;
        }

        if (col_w[0] >= 64u && col_h[0] >= 64u) {
            typedef struct {
                uint32_t tx, ty, tw, th;
                int32_t  hflip;
                int32_t  is_hf_job;
            } MangoTileJob;
            MangoTileJob jobs[12];
            int nj = 0;
            for (int xi = 0; xi < nx; xi++) {
                uint32_t tw = col_w[xi], th = col_h[xi], tx = col_x[xi];
                uint32_t tys[2] = { ry, ry + rh - th };
                int is_edge_col = (!is_portrait && (xi == 0 || xi == nx - 1));
                for (int yi = 0; yi < 2; yi++) {
                    jobs[nj++] = (MangoTileJob){ tx, tys[yi], tw, th, 0, 0 };
                    if (confirmed && is_edge_col && models->stage1b_nevermore != 0u) {
                        jobs[nj++] = (MangoTileJob){ tx, tys[yi], tw, th, 1, 1 };
                    }
                }
            }

            float t_aa_thr = confirmed ? tile_conf_t : tile_risk_t;
            FastRoiMeta pmetas[2];
            memset(pmetas, 0, sizeof(pmetas));
            int32_t p_ok[2] = { -1, -1 };
            int canceled = 0;
#ifdef __APPLE__
            MangoAsyncPrepCtx tctx;
            memset(&tctx, 0, sizeof(tctx));
            int inflight = 0;
            if (use_pipe && nj > 0) {
                p_ok[0] = fast_prep_yolo_tent_roi_ex(
                    &ws->prep, pixels, img_w, img_h, stride, is_bgra,
                    jobs[0].tx, jobs[0].ty, jobs[0].tw, jobs[0].th, 0, jobs[0].hflip,
                    640u, 640u, 114.0f / 255.0f, pbufs[0], &pmetas[0]
                );
            }
#endif
            for (int ji = 0; ji < nj; ji++) {
                if (cancel_flag && atomic_load_explicit(cancel_flag, memory_order_acquire)) {
                    canceled = 1;
                    break;
                }
#ifdef __APPLE__
                int cur = use_pipe ? (ji & 1) : 0;
                int nxt = cur ^ 1;
                if (!use_pipe) {
                    p_ok[0] = fast_prep_yolo_tent_roi_ex(
                        &ws->prep, pixels, img_w, img_h, stride, is_bgra,
                        jobs[ji].tx, jobs[ji].ty, jobs[ji].tw, jobs[ji].th, 0, jobs[ji].hflip,
                        640u, 640u, 114.0f / 255.0f, pbufs[0], &pmetas[0]
                    );
                } else if (ji + 1 < nj) {
                    tctx.scratch  = &ws->prep_pipe;
                    tctx.pixels   = pixels;
                    tctx.img_w    = img_w;
                    tctx.img_h    = img_h;
                    tctx.stride   = stride;
                    tctx.is_bgra  = is_bgra;
                    tctx.tx       = jobs[ji + 1].tx;
                    tctx.ty       = jobs[ji + 1].ty;
                    tctx.tw       = jobs[ji + 1].tw;
                    tctx.th       = jobs[ji + 1].th;
                    tctx.rot      = 0;
                    tctx.hflip    = jobs[ji + 1].hflip;
                    tctx.dst_buf  = pbufs[nxt];
                    tctx.dst_meta = &pmetas[nxt];
                    tctx.rc       = -1;
                    dispatch_group_async_f(prep_grp, prep_q, &tctx, mango_async_prep_trampoline);
                    inflight = 1;
                }
#else
                int cur = 0;
                p_ok[0] = fast_prep_yolo_tent_roi_ex(
                    &ws->prep, pixels, img_w, img_h, stride, is_bgra,
                    jobs[ji].tx, jobs[ji].ty, jobs[ji].tw, jobs[ji].th, 0, jobs[ji].hflip,
                    640u, 640u, 114.0f / 255.0f, pbufs[0], &pmetas[0]
                );
#endif
                if (p_ok[cur] == 0) {
                    const FastRoiMeta *rmt = &pmetas[cur];
                    float *cur_buf = pbufs[cur];
                    if (!jobs[ji].is_hf_job) {
                        if (mango_backend_run_f32(
                                booru640, cur_buf, MANGO_BUF640_ELEMS, 1, 3, 640, 640,
                                ws->out_buf, MANGO_OUT_BUF_CAP, &out_len, &d0, &d1, &d2) == 0) {
                            MangoDet td[MANGO_MAX_EXPLICIT];
                            uint32_t nt = mango_parse_booru_roi(
                                ws->out_buf, (uint64_t)d1, (uint64_t)d2, rmt, wf, hf,
                                t_aa_thr, cfg->parts_mask, td, MANGO_MAX_EXPLICIT
                            );

                            MangoDet tnv[MANGO_MAX_EXPLICIT];
                            MangoDet tm_tile[MANGO_MAX_EXPLICIT];
                            MangoDet tf_tile[MANGO_MAX_EXPLICIT];
                            uint32_t n_tnv = 0u, n_tmt = 0u, n_tft = 0u;
                            if (models->stage1b_nevermore != 0u && (confirmed || nt > 0u)) {
                                if (mango_backend_run_f32(
                                        models->stage1b_nevermore, cur_buf, MANGO_BUF640_ELEMS, 1, 3, 640, 640,
                                        ws->out_buf, MANGO_OUT_BUF_CAP, &out_len, &d0, &d1, &d2) == 0) {
                                    mango_parse_nevermore_all_roi(
                                        ws->out_buf, (uint64_t)d1, (uint64_t)d2, rmt, wf, hf,
                                        cfg->parts_mask, nv_tile_thr, nv_nip_thr, nv_tile_thr + 0.04f,
                                        tnv, &n_tnv, tm_tile, &n_tmt, tf_tile, &n_tft
                                    );
                                }
                            }

                            /* Combine upright males + tile males so zoomed tiles NEVER lose male context */
                            MangoDet comb_m[128];
                            uint32_t n_cm = 0u;
                            for (uint32_t m = 0u; m < inout->male_chest_count && n_cm < 128u; m++) {
                                comb_m[n_cm++] = inout->male_chests[m];
                            }
                            for (uint32_t m = 0u; m < n_tmt && n_cm < 128u; m++) {
                                comb_m[n_cm++] = tm_tile[m];
                            }

                            for (uint32_t i = 0u; i < nt && n_exp < 512u; i++) {
                                if (!cfg->male_chest_veto ||
                                    !mango_is_male_vetoed_booru(
                                        &td[i], comb_m, n_cm, tf_tile, n_tft,
                                        inout->lower_cues, inout->lower_cue_count, has_nonchest)) {
                                    all_exp[n_exp++] = td[i];
                                }
                            }
                            if (confirmed) {
                                for (uint32_t i = 0u; i < n_tnv && n_exp < 512u; i++) {
                                    if (!cfg->male_chest_veto ||
                                        !mango_is_male_vetoed_nv(&tnv[i], comb_m, n_cm, has_nonchest)) {
                                        all_exp[n_exp++] = tnv[i];
                                    }
                                }
                            }
                        }
                    } else if (models->stage1b_nevermore != 0u) {
                        /* Edge-column hflip TTA with nevermore_640 (+13ms total; fixes side-profile orientation bias) */
                        if (mango_backend_run_f32(
                                models->stage1b_nevermore, cur_buf, MANGO_BUF640_ELEMS, 1, 3, 640, 640,
                                ws->out_buf, MANGO_OUT_BUF_CAP, &out_len, &d0, &d1, &d2) == 0) {
                            MangoDet hnv[MANGO_MAX_EXPLICIT];
                            MangoDet hm[MANGO_MAX_EXPLICIT];
                            MangoDet hf_chk[MANGO_MAX_EXPLICIT];
                            uint32_t n_hnv = 0u, n_hm = 0u, n_hfc = 0u;
                            mango_parse_nevermore_all_roi(
                                ws->out_buf, (uint64_t)d1, (uint64_t)d2, rmt, wf, hf,
                                cfg->parts_mask, nv_tile_thr, nv_nip_thr, nv_tile_thr + 0.04f,
                                hnv, &n_hnv, hm, &n_hm, hf_chk, &n_hfc
                            );
                            MangoDet comb_m[128];
                            uint32_t n_cm = 0u;
                            for (uint32_t m = 0u; m < inout->male_chest_count && n_cm < 128u; m++) {
                                comb_m[n_cm++] = inout->male_chests[m];
                            }
                            for (uint32_t m = 0u; m < n_hm && n_cm < 128u; m++) {
                                comb_m[n_cm++] = hm[m];
                            }
                            for (uint32_t i = 0u; i < n_hnv && n_exp < 512u; i++) {
                                if (!cfg->male_chest_veto ||
                                    !mango_is_male_vetoed_nv(&hnv[i], comb_m, n_cm, has_nonchest)) {
                                    all_exp[n_exp++] = hnv[i];
                                }
                            }
                        }
                    }
                }
#ifdef __APPLE__
                if (inflight) {
                    dispatch_group_wait(prep_grp, DISPATCH_TIME_FOREVER);
                    p_ok[nxt] = tctx.rc;
                    inflight = 0;
                }
#endif
            }
#ifdef __APPLE__
            if (inflight) {
                dispatch_group_wait(prep_grp, DISPATCH_TIME_FOREVER);
                inflight = 0;
            }
#endif
            if (canceled) {
#if defined(__APPLE__) && !(defined(__OBJC__) && __has_feature(objc_arc))
                if (prep_grp) dispatch_release(prep_grp);
#endif
                return 1;
            }
        }
    }

#if defined(__APPLE__) && !(defined(__OBJC__) && __has_feature(objc_arc))
    if (prep_grp) dispatch_release(prep_grp);
#endif

    inout->explicit_count = mango_merge_dets(all_exp, n_exp, 0.45f, inout->explicit_dets, MANGO_MAX_EXPLICIT);

    /* Ensure shields run ONLY if Pass 1 / Phase B hasn't already run them (fixes duplicate Pass-2 shields!). */
    if (inout->explicit_count > 0u && !inout->shields_ran && cfg->shields_mask != 0) {
        (void)mango_run_shields_only(
            models, ws, cfg, pixels, img_w, img_h, stride, is_bgra, 0, NULL, inout
        );
    }
    if (inout->explicit_count > 0u && inout->shield_count > 0u) {
        uint32_t before_v = inout->explicit_count;
        inout->explicit_count = mango_apply_bubble_fp_veto(
            inout->explicit_dets, inout->explicit_count,
            inout->shield_dets, inout->shield_count
        );
        if (inout->explicit_count < before_v) {
            inout->vetoed_count += (int32_t)(before_v - inout->explicit_count);
        }
        inout->shield_count = mango_filter_hallucinated_face_shields(
            inout->shield_dets, inout->shield_count,
            inout->explicit_dets, inout->explicit_count
        );
    }

    inout->infer_ms += (mango_now_ns() - t_deep0) / 1000000uLL;
    return 0;
}

static inline int32_t mango_run_cascade_ex(
    MangoModels            *models,
    MangoInferWorkspace    *ws,
    const MangoConfig      *cfg,
    const uint8_t          *pixels,
    uint32_t                img_w,
    uint32_t                img_h,
    uint32_t                stride_bytes,
    int32_t                 is_bgra,
    const MangoCascadeHint *hint,
    MangoCascadeResult     *out
) {
    if (!models || !ws || !cfg || !pixels || !out || img_w == 0u || img_h == 0u) return -1;
    memset(out, 0, sizeof(*out));
    if (!models->ready || !ws->allocated) return -2;

    uint64_t t0 = mango_now_ns();
    uint32_t stride = (stride_bytes == 0u) ? (img_w * 4u) : stride_bytes;
    float wf = (float)img_w;
    float hf = (float)img_h;
    uint64_t out_len = 0u;
    int64_t d0 = 0, d1 = 0, d2 = 0;

    /* ---- Content ROI detection for landscape desktop/browser captures ---- */
    uint32_t rx = 0u, ry = 0u, rw = img_w, rh = img_h;
    if (img_w > img_h) {
        uint32_t known_top = hint ? hint->known_content_top_px : 0u;
        mango_detect_content_roi(pixels, img_w, img_h, stride, known_top, &rx, &ry, &rw, &rh);
    }
    out->roi_x = rx;
    out->roi_y = ry;
    out->roi_w = rw;
    out->roi_h = rh;

    int is_portrait = (rh >= rw) ? 1 : 0;
    int is_fast_scroll = (hint && hint->is_fast_scroll) ? 1 : 0;
    int gate_ran = 0;

    /* ---- Stage 0: Gatekeeper (when gate_thresh > 0, strict_seinen, or portrait) ---- */
    int need_stage0_early = (cfg->gate_thresh > 0.0f || cfg->strict_seinen || is_portrait) ? 1 : 0;
    if (need_stage0_early && models->stage0_gate != 0u) {
        if (mango_run_stage0_gate(
                models, ws, pixels, img_w, img_h, stride, is_bgra,
                rx, ry, rw, rh, &out->gate_risk, &out->gate_explicit) != 0) {
            return -3;
        }
        gate_ran = 1;
        out->s0_us = (uint32_t)((mango_now_ns() - t0) / 1000uLL);
        if (cfg->gate_thresh > 0.0f && out->gate_risk < cfg->gate_thresh) {
            out->gate_skipped = 1;
            out->infer_ms = (mango_now_ns() - t0) / 1000000uLL;
            return 0;
        }
    }

    uint64_t t_s1 = mango_now_ns();

    /* ---- Stage 1: Fast Zero-Ringing Tent Primary Detector ----
     *   - Landscape: fast aa24_384x640 (10.9 ms ANE < 1 frame!) in Pass 1; settled Pass 2 adds aa24_640!
     *   - Portrait:  aa24_640 primary + dual-aspect aa24_384x640 fallback (catches 007.jpg & 090.jpg!). */
    int have_full_buf_640 = 0;
    FastLetterboxMeta lb640_full;
    memset(&lb640_full, 0, sizeof(lb640_full));

    uint64_t booru_640 = is_portrait ? mango_models_ensure_booru_640(models) : 0u;
    uint64_t primary_h = (is_portrait && booru_640 != 0u) ? booru_640 : models->stage1_booru;
    uint32_t s1_w      = (is_portrait && booru_640 != 0u) ? 640u : models->stage1_in_w;
    uint32_t s1_h      = (is_portrait && booru_640 != 0u) ? 640u : models->stage1_in_h;
    out->p1_used_384   = (s1_h != 640u) ? 1 : 0;

    FastRoiMeta rm1;
    memset(&rm1, 0, sizeof(rm1));
    float *s1_in = (s1_w == 640u && s1_h == 640u) ? ws->buf_640 : ws->buf_aux;

    if (fast_prep_yolo_tent_roi(
            &ws->prep, pixels, img_w, img_h, stride, is_bgra,
            rx, ry, rw, rh, 0, s1_w, s1_h, 114.0f / 255.0f, s1_in, &rm1) != 0) {
        return -3;
    }
    if (s1_w == 640u && s1_h == 640u) {
        out->has_roi_buf640 = 1;
        out->roi_rm640 = rm1;
        if (rx == 0u && ry == 0u && rw == img_w && rh == img_h) {
            have_full_buf_640 = 1;
            lb640_full.scale = rm1.scale;
            lb640_full.dx    = rm1.dx;
            lb640_full.dy    = rm1.dy;
            lb640_full.dst_w = 640u;
            lb640_full.dst_h = 640u;
            lb640_full.nw    = rm1.nw;
            lb640_full.nh    = rm1.nh;
        }
    }

    if (mango_backend_run_f32(
            primary_h,
            s1_in, (uint64_t)3u * (uint64_t)s1_w * (uint64_t)s1_h,
            1, 3, (int64_t)s1_h, (int64_t)s1_w,
            ws->out_buf, MANGO_OUT_BUF_CAP,
            &out_len, &d0, &d1, &d2) != 0) {
        return -3;
    }

    MangoDet raw_exp[256];
    uint32_t n_exp = mango_parse_booru_roi(
        ws->out_buf, (uint64_t)d1, (uint64_t)d2, &rm1, wf, hf,
        cfg->det_thresh, cfg->parts_mask, raw_exp, MANGO_MAX_EXPLICIT
    );

    /* Capture secondary Pass-1 detections (>= 0.27 adjusted by preset) to merge ONLY if primary survives veto */
    MangoDet p1_sec[MANGO_MAX_EXPLICIT];
    uint32_t n_p1_sec = 0u;
    if (n_exp > 0u) {
        float sec_thr = mango_clampf(0.27f + (cfg->det_thresh - 0.45f), 0.22f, 0.48f);
        if (sec_thr < cfg->det_thresh) {
            n_p1_sec = mango_parse_booru_roi(
                ws->out_buf, (uint64_t)d1, (uint64_t)d2, &rm1, wf, hf,
                sec_thr, cfg->parts_mask, p1_sec, MANGO_MAX_EXPLICIT
            );
        }
    }

    MangoDet lower_cues[MANGO_MAX_EXPLICIT];
    uint32_t n_lower_cues = 0u;
    MangoDet hips[MANGO_MAX_EXPLICIT];
    uint32_t n_hips = 0u;
    if (n_exp > 0u || is_portrait) {
        mango_parse_booru_aux_roi(
            ws->out_buf, (uint64_t)d1, (uint64_t)d2, &rm1, wf, hf, cfg->parts_mask,
            lower_cues, MANGO_MAX_EXPLICIT, &n_lower_cues,
            is_portrait ? hips : NULL, is_portrait ? MANGO_MAX_EXPLICIT : 0u, is_portrait ? &n_hips : NULL,
            NULL, 0u, NULL
        );
    }

    /* Dual-aspect portrait fallback (aa24_640 -> aa24_384x640 when risk >= 0.25 and primary found 0) */
    if (n_exp == 0u && is_portrait && out->gate_risk >= 0.25f &&
        primary_h != models->stage1_booru && models->stage1_booru != 0u) {
        FastRoiMeta rm_fb;
        memset(&rm_fb, 0, sizeof(rm_fb));
        uint32_t fbw = models->stage1_in_w;
        uint32_t fbh = models->stage1_in_h;
        float *fb_in = (fbw == 640u && fbh == 640u) ? ws->buf_640 : ws->buf_aux;
        if (fast_prep_yolo_tent_roi(
                &ws->prep, pixels, img_w, img_h, stride, is_bgra,
                rx, ry, rw, rh, 0, fbw, fbh, 114.0f / 255.0f, fb_in, &rm_fb) == 0 &&
            mango_backend_run_f32(
                models->stage1_booru,
                fb_in, (uint64_t)3u * (uint64_t)fbw * (uint64_t)fbh,
                1, 3, (int64_t)fbh, (int64_t)fbw,
                ws->out_buf, MANGO_OUT_BUF_CAP,
                &out_len, &d0, &d1, &d2) == 0) {
            n_exp = mango_parse_booru_roi(
                ws->out_buf, (uint64_t)d1, (uint64_t)d2, &rm_fb, wf, hf,
                cfg->det_thresh, cfg->parts_mask, raw_exp, MANGO_MAX_EXPLICIT
            );
            MangoDet fb_lower[MANGO_MAX_EXPLICIT];
            uint32_t n_fb_lower = 0u;
            MangoDet fb_hips[MANGO_MAX_EXPLICIT];
            uint32_t n_fb_hips = 0u;
            MangoDet fb_soft[MANGO_MAX_EXPLICIT];
            uint32_t n_fb_soft = 0u;
            mango_parse_booru_aux_roi(
                ws->out_buf, (uint64_t)d1, (uint64_t)d2, &rm_fb, wf, hf, cfg->parts_mask,
                fb_lower, MANGO_MAX_EXPLICIT, &n_fb_lower,
                fb_hips, MANGO_MAX_EXPLICIT, &n_fb_hips,
                fb_soft, MANGO_MAX_EXPLICIT, &n_fb_soft
            );
            for (uint32_t i = 0u; i < n_fb_hips && n_hips < MANGO_MAX_EXPLICIT; i++) {
                hips[n_hips++] = fb_hips[i];
            }
            if (n_exp == 0u && n_fb_soft > 0u && n_hips > 0u) {
                for (uint32_t i = 0u; i < n_fb_soft && n_exp < MANGO_MAX_EXPLICIT; i++) {
                    if (mango_box_has_below(&fb_soft[i], hips, n_hips, 1.5f, 3.0f)) {
                        raw_exp[n_exp++] = fb_soft[i];
                    }
                }
            }
            if (n_exp > 0u) {
                memcpy(lower_cues, fb_lower, (size_t)n_fb_lower * sizeof(MangoDet));
                n_lower_cues = n_fb_lower;
            }
            have_full_buf_640 = 0; /* ws->buf_aux shares ws->buf_640! */
            out->has_roi_buf640 = 0;
        }
    }

    /* Optional strict-seinen pass on high-risk dark manga */
    if (n_exp == 0u && cfg->strict_seinen &&
        out->gate_risk >= 0.65f && out->gate_explicit >= 0.25f) {
        float relaxed = (cfg->panel_det_thresh < cfg->det_thresh)
            ? cfg->panel_det_thresh : cfg->det_thresh;
        if (relaxed > 0.25f) relaxed = 0.25f;
        n_exp = mango_parse_booru_roi(
            ws->out_buf, (uint64_t)d1, (uint64_t)d2, &rm1, wf, hf,
            relaxed, cfg->parts_mask, raw_exp, MANGO_MAX_EXPLICIT
        );
        if (n_exp == 0u) {
            n_exp = mango_parse_booru_seinen_fallback_roi(
                ws->out_buf, (uint64_t)d1, (uint64_t)d2, &rm1, wf, hf,
                raw_exp, MANGO_MAX_EXPLICIT
            );
        }
    }

    out->s1_us = (uint32_t)((mango_now_ns() - t_s1) / 1000uLL);

    /* If Pass 1 returned 0 boxes on a settled/offline landscape frame, run fast 2.3 ms Stage 0
     * to decide whether this is a high-risk page (e.g. arched figure in frame-05 -> gate_exp=0.81)! */
    if (n_exp == 0u && !gate_ran && !is_fast_scroll && models->stage0_gate != 0u) {
        uint64_t tg = mango_now_ns();
        if (mango_run_stage0_gate(
                models, ws, pixels, img_w, img_h, stride, is_bgra,
                rx, ry, rw, rh, &out->gate_risk, &out->gate_explicit) == 0) {
            gate_ran = 1;
            have_full_buf_640 = 0;
            out->has_roi_buf640 = 0;
            out->s0_us = (uint32_t)((mango_now_ns() - tg) / 1000uLL);
        }
    }

    int32_t had_p1_before_veto = (n_exp > 0u) ? 1 : 0;
    int32_t has_chest = 0, has_nonchest = 0, has_unverified_chest = 0;
    for (uint32_t i = 0u; i < n_exp; i++) {
        if (raw_exp[i].kind == MANGO_PART_BREASTS || raw_exp[i].kind == MANGO_PART_SIDEB) {
            has_chest = 1;
            int already_verified = 0;
            if (hint && hint->verified_chest_count > 0u) {
                for (uint32_t v = 0u; v < hint->verified_chest_count; v++) {
                    if (mango_det_iou(&raw_exp[i], &hint->verified_chests[v]) >= 0.30f) {
                        already_verified = 1;
                        break;
                    }
                }
            }
            if (!already_verified) has_unverified_chest = 1;
        } else {
            has_nonchest = 1;
        }
    }

    int32_t high_risk_gate = (gate_ran && out->gate_risk >= 0.55f && out->gate_explicit >= 0.22f) ? 1 : 0;

    /* ---- Stage 1B: Fixed Male-Chest Veto + Upright Nevermore Positive Fusion ---- */
    uint64_t t_s1b = mango_now_ns();
    int32_t run_nevermore = (models->stage1b_nevermore != 0u) &&
        ((cfg->male_chest_veto && has_unverified_chest) ||
         (n_exp > 0u && !is_fast_scroll) ||
         (n_exp == 0u && high_risk_gate));

    if (run_nevermore) {
        FastRoiMeta rmn;
        memset(&rmn, 0, sizeof(rmn));
        int nv_ready = 0;
        if (out->has_roi_buf640) {
            rmn = out->roi_rm640;
            nv_ready = 1;
        } else if (fast_prep_yolo_tent_roi_ex(
                       &ws->prep, pixels, img_w, img_h, stride, is_bgra,
                       rx, ry, rw, rh, 0, 0, 640u, 640u, 114.0f / 255.0f, ws->buf_640, &rmn) == 0) {
            nv_ready = 1;
            out->has_roi_buf640 = 1;
            out->roi_rm640 = rmn;
            if (rx == 0u && ry == 0u && rw == img_w && rh == img_h) {
                have_full_buf_640 = 1;
                lb640_full.scale = rmn.scale; lb640_full.dx = rmn.dx; lb640_full.dy = rmn.dy;
                lb640_full.dst_w = 640u; lb640_full.dst_h = 640u; lb640_full.nw = rmn.nw; lb640_full.nh = rmn.nh;
            } else {
                have_full_buf_640 = 0;
            }
        }
        if (nv_ready &&
            mango_backend_run_f32(
                models->stage1b_nevermore,
                ws->buf_640, MANGO_BUF640_ELEMS,
                1, 3, 640, 640,
                ws->out_buf, MANGO_OUT_BUF_CAP,
                &out_len, &d0, &d1, &d2) == 0) {
            MangoDet nv_up[MANGO_MAX_EXPLICIT];
            uint32_t n_nv_up = 0u;
            float delta = cfg->det_thresh - 0.45f;
            float unconf_fbr = (gate_ran && out->gate_explicit >= 0.70f) ? 0.45f : 0.55f;
            float fbr_t = (n_exp > 0u) ? mango_clampf(0.32f + delta, 0.25f, 0.50f) : mango_clampf(unconf_fbr + delta, 0.40f, 0.72f);
            float nip_t = (n_exp > 0u) ? mango_clampf(0.34f + delta, 0.25f, 0.52f) : mango_clampf(0.55f + delta, 0.45f, 0.72f);
            float oth_t = (n_exp > 0u) ? mango_clampf(0.34f + delta, 0.28f, 0.54f) : mango_clampf(0.68f + delta, 0.58f, 0.80f);
            mango_parse_nevermore_all_roi(
                ws->out_buf, (uint64_t)d1, (uint64_t)d2, &rmn, wf, hf,
                cfg->parts_mask, fbr_t, nip_t, oth_t,
                nv_up, &n_nv_up,
                out->male_chests, &out->male_chest_count,
                out->fcheck_boxes, &out->fcheck_count
            );

            if (cfg->male_chest_veto && out->male_chest_count > 0u && n_exp > 0u) {
                uint32_t dst = 0u;
                for (uint32_t i = 0u; i < n_exp; i++) {
                    if (mango_is_male_vetoed_booru(
                            &raw_exp[i], out->male_chests, out->male_chest_count,
                            out->fcheck_boxes, out->fcheck_count,
                            lower_cues, n_lower_cues, has_nonchest)) {
                        out->vetoed_count++;
                    } else {
                        raw_exp[dst++] = raw_exp[i];
                    }
                }
                n_exp = dst;
            }

            /* Merge Pass-1 secondary hits ONLY if >= 1 primary hit SURVIVED male-chest veto */
            if (n_exp > 0u && n_p1_sec > 0u) {
                has_nonchest = 0;
                for (uint32_t i = 0u; i < n_exp; i++) {
                    if (raw_exp[i].kind == MANGO_PART_BUTTOCKS || raw_exp[i].kind == MANGO_PART_CROTCH) has_nonchest = 1;
                }
                for (uint32_t i = 0u; i < n_p1_sec && n_exp < 256u; i++) {
                    if (!cfg->male_chest_veto ||
                        !mango_is_male_vetoed_booru(
                            &p1_sec[i], out->male_chests, out->male_chest_count,
                            out->fcheck_boxes, out->fcheck_count,
                            lower_cues, n_lower_cues, has_nonchest)) {
                        raw_exp[n_exp++] = p1_sec[i];
                    }
                }
            }

            /* Fuse positive upright nevermore detections */
            if (n_nv_up > 0u) {
                int32_t all_m_vetoed = (had_p1_before_veto && n_exp == 0u && out->male_chest_count > 0u);
                for (uint32_t i = 0u; i < n_nv_up && n_exp < 256u; i++) {
                    if (all_m_vetoed && nv_up[i].kind == MANGO_PART_BREASTS) continue;
                    if (!cfg->male_chest_veto ||
                        !mango_is_male_vetoed_nv(&nv_up[i], out->male_chests, out->male_chest_count, has_nonchest)) {
                        if (n_exp == 0u && out->male_chest_count > 0u && nv_up[i].conf < 0.78f) continue;
                        raw_exp[n_exp++] = nv_up[i];
                    }
                }
            }
        }
        out->s1b_us = (uint32_t)((mango_now_ns() - t_s1b) / 1000uLL);
    } else if (n_exp > 0u && n_p1_sec > 0u && !has_chest) {
        /* Safe non-chest explicit page mid-scroll: merge secondary hits immediately without waiting */
        for (uint32_t i = 0u; i < n_p1_sec && n_exp < 256u; i++) {
            raw_exp[n_exp++] = p1_sec[i];
        }
    }

    if (n_lower_cues > 0u) {
        uint32_t cl = (n_lower_cues < MANGO_MAX_EXPLICIT) ? n_lower_cues : MANGO_MAX_EXPLICIT;
        memcpy(out->lower_cues, lower_cues, (size_t)cl * sizeof(MangoDet));
        out->lower_cue_count = cl;
    }

    /* If Pass 1 hits were 100% vetoed as male chests, run real Stage 0 before checking deep eligibility */
    int32_t all_vetoed_male = (had_p1_before_veto && n_exp == 0u && out->male_chest_count > 0u) ? 1 : 0;
    out->all_vetoed_male = all_vetoed_male;
    if (n_exp == 0u && !gate_ran && !is_fast_scroll && models->stage0_gate != 0u) {
        if (mango_run_stage0_gate(
                models, ws, pixels, img_w, img_h, stride, is_bgra,
                rx, ry, rw, rh, &out->gate_risk, &out->gate_explicit) == 0) {
            gate_ran = 1;
            have_full_buf_640 = 0;
            out->has_roi_buf640 = 0;
        }
    }
    high_risk_gate = (gate_ran && out->gate_risk >= 0.55f && out->gate_explicit >= 0.22f) ? 1 : 0;

    /* Non-destructive cross-class Enclosing Box-Union Merge on Pass-1 detections */
    if (n_exp > 0u) {
        out->explicit_count = mango_merge_dets(
            raw_exp, n_exp, 0.45f, out->explicit_dets, MANGO_MAX_EXPLICIT
        );
    }

    /* Run Stage 2 Content-ROI shields + bubble/face FP veto + hallucinated face-shield filter */
    if (out->explicit_count > 0u && !(hint && hint->skip_shields)) {
        (void)mango_run_shields_only(
            models, ws, cfg, pixels, img_w, img_h, stride, is_bgra,
            have_full_buf_640, &lb640_full, out
        );
        uint32_t before_v = out->explicit_count;
        out->explicit_count = mango_apply_bubble_fp_veto(
            out->explicit_dets, out->explicit_count,
            out->shield_dets, out->shield_count
        );
        if (out->explicit_count < before_v) {
            out->vetoed_count += (int32_t)(before_v - out->explicit_count);
        }
        out->shield_count = mango_filter_hallucinated_face_shields(
            out->shield_dets, out->shield_count,
            out->explicit_dets, out->explicit_count
        );
    }

    out->deep_confirmed = (out->explicit_count > 0u) ? 1 : 0;
    out->deep_eligible  = (out->explicit_count > 0u ||
                           (high_risk_gate && (!all_vetoed_male || out->gate_explicit >= 0.70f))) ? 1 : 0;
    out->infer_ms = (mango_now_ns() - t0) / 1000000uLL;

    /* Synchronous callers (offline mango_run_cascade / Lab) run Deep Pass 2 inline immediately */
    if (out->deep_eligible && (!hint || hint->run_deep_inline)) {
        (void)mango_run_deep_refine(
            models, ws, cfg, pixels, img_w, img_h, stride, is_bgra, NULL, out
        );
    }

    return 0;
}

static inline int32_t mango_run_cascade(
    MangoModels         *models,
    MangoInferWorkspace *ws,
    const MangoConfig   *cfg,
    const uint8_t       *pixels,
    uint32_t             img_w,
    uint32_t             img_h,
    uint32_t             stride_bytes,
    int32_t              is_bgra,
    MangoCascadeResult  *out
) {
    return mango_run_cascade_ex(models, ws, cfg, pixels, img_w, img_h, stride_bytes, is_bgra, NULL, out);
}

#endif /* MANGO_PIPELINE_INTERNAL_H */
