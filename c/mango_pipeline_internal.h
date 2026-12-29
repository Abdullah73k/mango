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
    float          *buf_384;
    float          *buf_640;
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

static inline float mango_det_iou(const MangoDet *a, const MangoDet *b) {
    float ix1 = (a->x1 > b->x1) ? a->x1 : b->x1;
    float iy1 = (a->y1 > b->y1) ? a->y1 : b->y1;
    float ix2 = (a->x2 < b->x2) ? a->x2 : b->x2;
    float iy2 = (a->y2 < b->y2) ? a->y2 : b->y2;
    if (ix2 <= ix1 || iy2 <= iy1) return 0.0f;
    float inter  = (ix2 - ix1) * (iy2 - iy1);
    float area_a = fmaxf(0.0f, a->x2 - a->x1) * fmaxf(0.0f, a->y2 - a->y1);
    float area_b = fmaxf(0.0f, b->x2 - b->x1) * fmaxf(0.0f, b->y2 - b->y1);
    float uni    = area_a + area_b - inter;
    return (uni > 1e-6f) ? (inter / uni) : 0.0f;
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
    /* Share buf_384 & buf_aux inside buf_640 (442K <= 921K <= 1228K; stage2b runs before
     * stage2a so buf_640 is never clobbered while needed -> -5.5 MB RAM!). */
    ws->buf_640 = (float *)malloc(MANGO_BUF640_ELEMS * sizeof(float));
    ws->buf_aux = ws->buf_640;
    ws->buf_384 = ws->buf_640;
    ws->out_buf = (float *)malloc(MANGO_OUT_BUF_CAP  * sizeof(float));
    if (!ws->buf_640 || !ws->out_buf) {
        free(ws->buf_640);
        free(ws->out_buf);
        fast_prep_scratch_destroy(&ws->prep);
        memset(ws, 0, sizeof(*ws));
        return -1;
    }
    ws->allocated = 1;
    return 0;
}

static inline void mango_workspace_destroy(MangoInferWorkspace *ws) {
    if (!ws) return;
    free(ws->buf_640);
    free(ws->out_buf);
    fast_prep_scratch_destroy(&ws->prep);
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

static inline uint32_t mango_parse_booru(
    const float             *raw,
    uint64_t                 d1,
    uint64_t                 d2,
    const FastLetterboxMeta *lb,
    float                    img_w,
    float                    img_h,
    float                    conf_thresh,
    int32_t                  parts_mask,
    MangoDet                *out_dets,
    uint32_t                 max_dets
) {
    int channels_first = (d1 <= 100u && d2 > d1);
    uint64_t n_anchors = channels_first ? d2 : d1;
    uint64_t stride    = channels_first ? d1 : d2;
    if (stride <= 4u || n_anchors == 0u || lb->scale <= 1e-6f) return 0u;

    uint64_t n_classes = stride - 4u;
    float inv_scale = 1.0f / lb->scale;
    float sprd_thresh = (conf_thresh < 0.30f) ? conf_thresh : 0.30f;

    MangoDet cands[MANGO_MAX_CANDS];
    uint32_t n_cands = 0u;

    for (uint64_t a = 0u; a < n_anchors; a++) {
        /* Fast early-out: skip 99%+ of anchors without scanning non-explicit classes! */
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
            cands[n_cands].kind = part;
            n_cands++;
        }
    }
    return mango_nms_dets(cands, n_cands, 0.45f, 1, out_dets, max_dets);
}

/* Extracts anatomical auxiliary cues from Stage-1 booru output:
 *   - out_lower: nopan(6)/ass(8)/sprd(10)/vsprd(12) >= 0.15 (male-chest veto exemption)
 *   - out_hips:  hip(13) >= 0.65 (full-body confirmation for borderline chest fallback)
 *   - out_soft_chests: boob(2)/sideb(4) >= 0.35 (used only when hip-confirmed) */
static inline void mango_parse_booru_aux(
    const float             *raw,
    uint64_t                 d1,
    uint64_t                 d2,
    const FastLetterboxMeta *lb,
    float                    img_w,
    float                    img_h,
    int32_t                  parts_mask,
    MangoDet                *out_lower,
    uint32_t                 max_lower,
    uint32_t                *out_lower_cnt,
    MangoDet                *out_hips,
    uint32_t                 max_hips,
    uint32_t                *out_hips_cnt,
    MangoDet                *out_soft_chests,
    uint32_t                 max_soft_chests,
    uint32_t                *out_soft_chests_cnt
) {
    if (out_lower_cnt)       *out_lower_cnt       = 0u;
    if (out_hips_cnt)        *out_hips_cnt        = 0u;
    if (out_soft_chests_cnt) *out_soft_chests_cnt = 0u;

    int channels_first = (d1 <= 100u && d2 > d1);
    uint64_t n_anchors = channels_first ? d2 : d1;
    uint64_t stride    = channels_first ? d1 : d2;
    if (stride <= 4u || n_anchors == 0u || lb->scale <= 1e-6f) return;

    uint64_t n_classes = stride - 4u;
    float inv_scale = 1.0f / lb->scale;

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

        float x1 = mango_clampf((cx - bw * 0.5f - lb->dx) * inv_scale, 0.0f, img_w);
        float y1 = mango_clampf((cy - bh * 0.5f - lb->dy) * inv_scale, 0.0f, img_h);
        float x2 = mango_clampf((cx + bw * 0.5f - lb->dx) * inv_scale, 0.0f, img_w);
        float y2 = mango_clampf((cy + bh * 0.5f - lb->dy) * inv_scale, 0.0f, img_h);
        if (x2 <= x1 + 2.0f || y2 <= y1 + 2.0f) continue;

        if (want_low && n_low < MANGO_MAX_CANDS) {
            c_low[n_low].x1 = x1; c_low[n_low].y1 = y1;
            c_low[n_low].x2 = x2; c_low[n_low].y2 = y2;
            c_low[n_low].conf = best_sc;
            c_low[n_low].kind = (int32_t)best_cls;
            n_low++;
        }
        if (want_hip && n_hip < MANGO_MAX_CANDS) {
            c_hip[n_hip].x1 = x1; c_hip[n_hip].y1 = y1;
            c_hip[n_hip].x2 = x2; c_hip[n_hip].y2 = y2;
            c_hip[n_hip].conf = best_sc;
            c_hip[n_hip].kind = 13;
            n_hip++;
        }
        if (want_sc && n_sc < MANGO_MAX_CANDS) {
            c_sc[n_sc].x1 = x1; c_sc[n_sc].y1 = y1;
            c_sc[n_sc].x2 = x2; c_sc[n_sc].y2 = y2;
            c_sc[n_sc].conf = best_sc;
            c_sc[n_sc].kind = mango_booru_part_bit(best_cls, parts_mask);
            n_sc++;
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
static inline uint32_t mango_parse_booru_seinen_fallback(
    const float             *raw,
    uint64_t                 d1,
    uint64_t                 d2,
    const FastLetterboxMeta *lb,
    float                    img_w,
    float                    img_h,
    MangoDet                *out_dets,
    uint32_t                 max_dets
) {
    int channels_first = (d1 <= 100u && d2 > d1);
    uint64_t n_anchors = channels_first ? d2 : d1;
    uint64_t stride    = channels_first ? d1 : d2;
    if (stride <= 17u || n_anchors == 0u || lb->scale <= 1e-6f) return 0u;

    float inv_scale = 1.0f / lb->scale;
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

        float x1 = mango_clampf((cx - bw * 0.5f - lb->dx) * inv_scale, 0.0f, img_w);
        float y1 = mango_clampf((cy - bh * 0.5f - lb->dy) * inv_scale, 0.0f, img_h);
        float x2 = mango_clampf((cx + bw * 0.5f - lb->dx) * inv_scale, 0.0f, img_w);
        float y2 = mango_clampf((cy + bh * 0.5f - lb->dy) * inv_scale, 0.0f, img_h);
        if (x2 > x1 + 8.0f && y2 > y1 + 8.0f && n_cands < MANGO_MAX_CANDS) {
            cands[n_cands].x1   = x1;
            cands[n_cands].y1   = y1;
            cands[n_cands].x2   = x2;
            cands[n_cands].y2   = y2;
            cands[n_cands].conf = hit_sc;
            cands[n_cands].kind = kind;
            n_cands++;
        }
    }
    return mango_nms_dets(cands, n_cands, 0.45f, 0, out_dets, max_dets);
}

/* nevermore_v2_big_640: class 4 == male_breast_exposed (>= 0.25) */
static inline uint32_t mango_parse_nevermore_male_chest(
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
    if (stride <= 8u || n_anchors == 0u || lb->scale <= 1e-6f) return 0u;

    uint64_t n_classes = stride - 4u;
    float inv_scale = 1.0f / lb->scale;
    MangoDet cands[MANGO_MAX_CANDS];
    uint32_t n_cands = 0u;

    for (uint64_t a = 0u; a < n_anchors; a++) {
        /* Fast early-out: class 4 (male_breast_exposed) must exceed conf_thresh (skips 99.9% of anchors!) */
        float sc4 = channels_first ? raw[8u * n_anchors + a] : raw[a * stride + 8u];
        if (sc4 < conf_thresh) continue;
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
        if (best_cls != 4u || best_sc < conf_thresh) continue;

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
            cands[n_cands].kind = 4;
            n_cands++;
        }
    }
    return mango_nms_dets(cands, n_cands, 0.45f, 1, out_dets, max_dets);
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
            n_cands++;
        }
    }
    return mango_nms_dets(cands, n_cands, 0.45f, 1, out_dets, max_dets);
}

/* ============================================================================
 * Complete 5-Model ANE Inference Cascade (Shared by Track B & Offline Lab)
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
} MangoCascadeResult;

typedef struct MangoCascadeHint {
    /* Optional already-verified chest boxes (in snapshot coordinates) so we skip redundant
     * stage1b_nevermore calls on boxes that were already confirmed non-male-chest! */
    MangoDet verified_chests[MANGO_MAX_EXPLICIT];
    uint32_t verified_chest_count;
    /* When 1 (mid-scroll scan or Phase A of two-phase publish), skip Stage 2A/2B! */
    int32_t  skip_shields;
    /* When 1, scrolling fast (reserved for adaptive fast-scroll logic). */
    int32_t  is_fast_scroll;
} MangoCascadeHint;

/* Runs ONLY Stage 2A (speech bubbles) + Stage 2B (faces + text) onto `out->shield_dets`.
 * Used both at the end of mango_run_cascade_ex and as Phase B of Two-Phase Instant Publish! */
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

    FastLetterboxMeta local_lb;
    memset(&local_lb, 0, sizeof(local_lb));
    FastLetterboxMeta *lb640 = lb640_inout ? lb640_inout : &local_lb;

    /* ---- Stage 2B FIRST: Faces + Text (manga109_yolo11n, 1.76 ms pure FP16 ANE) ----
     * Runs BEFORE Stage 2A so it reuses Stage 1B's buf_640 before Stage 2A writes 480x480 into buf_640! */
    uint32_t sh_n = 0u;
    if ((cfg->shields_mask & (MANGO_SHIELD_TEXT | MANGO_SHIELD_FACES)) &&
        models->stage2b_manga109 != 0u && sh_n < MANGO_MAX_SHIELDS) {
        if (!have_buf_640) {
            if (fast_prep_yolo_letterbox(
                    &ws->prep, pixels, img_w, img_h, stride, is_bgra,
                    640u, ws->buf_640, lb640) == 0) {
                have_buf_640 = 1;
            }
        }
        if (have_buf_640 &&
            mango_backend_run_f32(
                models->stage2b_manga109,
                ws->buf_640, MANGO_BUF640_ELEMS,
                1, 3, 640, 640,
                ws->out_buf, MANGO_OUT_BUF_CAP,
                &out_len, &d0, &d1, &d2) == 0) {
            uint32_t added = mango_parse_manga109_shields(
                ws->out_buf, (uint64_t)d1, (uint64_t)d2, lb640, wf, hf,
                0.30f, cfg->shields_mask, out->shield_dets + sh_n, MANGO_MAX_SHIELDS - sh_n
            );
            sh_n += added;
        }
    }

    /* ---- Stage 2A SECOND: Speech Bubbles (marco_balloon_v8n_480, 1.56 ms pure FP16 ANE) ---- */
    if ((cfg->shields_mask & MANGO_SHIELD_BUBBLES) && models->stage2a_balloon != 0u && sh_n < MANGO_MAX_SHIELDS) {
        uint32_t sz = models->stage2a_in_size;
        FastLetterboxMeta lb_b;
        if (fast_prep_yolo_letterbox(
                &ws->prep, pixels, img_w, img_h, stride, is_bgra,
                sz, ws->buf_aux, &lb_b) == 0 &&
            mango_backend_run_f32(
                models->stage2a_balloon,
                ws->buf_aux, (uint64_t)3u * (uint64_t)sz * (uint64_t)sz,
                1, 3, (int64_t)sz, (int64_t)sz,
                ws->out_buf, MANGO_OUT_BUF_CAP,
                &out_len, &d0, &d1, &d2) == 0) {
            uint32_t added = mango_parse_marco_balloon(
                ws->out_buf, (uint64_t)d1, (uint64_t)d2, &lb_b, wf, hf,
                0.30f, out->shield_dets + sh_n, MANGO_MAX_SHIELDS - sh_n
            );
            sh_n += added;
        }
    }

    out->shield_count = sh_n;
    out->s2_us = (uint32_t)((mango_now_ns() - t_s2) / 1000uLL);
    return 0;
}

/*
 * Speech-bubble overlap false-positive veto (0 ms extra inference!):
 * Across 6,421 pages of 12 manga series, adjacent round speech bubbles mistaken for
 * breasts/crotch were the #1 non-male FP class (Spy x Family, Dandadan, Soul Eater, Grand Blue).
 * Uses an exact 8x8 union grid over Stage 2A speech bubbles to veto any box with >= 55%
 * area inside speech bubbles (and conf < 0.88), restoring 0/272 pure-SFW FP at gate=0.0!
 */
static inline uint32_t mango_apply_bubble_fp_veto(
    MangoDet       *exp_dets,
    uint32_t        exp_cnt,
    const MangoDet *sh_dets,
    uint32_t        sh_cnt
) {
    if (!exp_dets || exp_cnt == 0u || !sh_dets || sh_cnt == 0u) return exp_cnt;
    uint32_t n_bub = 0u;
    for (uint32_t s = 0u; s < sh_cnt; s++) {
        if (sh_dets[s].kind == MANGO_SHIELD_KIND_BUBBLE) n_bub++;
    }
    if (n_bub == 0u) return exp_cnt;

    uint32_t dst = 0u;
    for (uint32_t i = 0u; i < exp_cnt; i++) {
        const MangoDet *e = &exp_dets[i];
        int vetoed = 0;
        if (e->conf < 0.88f && e->x2 > e->x1 + 2.0f && e->y2 > e->y1 + 2.0f) {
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
            /* 35 / 64 = 54.7% of explicit box interior is literally inside speech bubbles */
            if (covered >= 35u) {
                vetoed = 1;
            }
        }
        if (!vetoed) {
            exp_dets[dst++] = exp_dets[i];
        }
    }
    return dst;
}

static inline int32_t mango_run_cascade_ex(
    MangoModels           *models,
    MangoInferWorkspace   *ws,
    const MangoConfig     *cfg,
    const uint8_t         *pixels,
    uint32_t               img_w,
    uint32_t               img_h,
    uint32_t               stride_bytes,
    int32_t                is_bgra,
    const MangoCascadeHint *hint,
    MangoCascadeResult    *out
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
    int is_portrait = (img_h >= img_w) ? 1 : 0;

    /* ---- Stage 0: Gatekeeper (anime_rating_mnv3_v1_384 or anime_dbrating_mnv3) ----
     * Bypass Stage 0 completely on live landscape viewports when gate_thresh <= 0.0f && !strict_seinen:
     *   - Eliminates 100% of browser #111-sidebar / dark-scene dilution misses (+33 pages in 16:10!)
     *   - Cuts live auto-appear latency by ~3-5 ms (Stage 1 FP16 ANE runs directly in ~7-9 ms!) */
    int need_stage0 = (cfg->gate_thresh > 0.0f || cfg->strict_seinen || is_portrait) ? 1 : 0;
    if (need_stage0 && models->stage0_gate != 0u) {
        if (fast_prep_imagenet_square(&ws->prep, pixels, img_w, img_h, stride, is_bgra, 384u, ws->buf_384) != 0) {
            return -3;
        }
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
            out->gate_risk     = mango_clampf(1.0f - probs[0], 0.0f, 1.0f);
            out->gate_explicit = probs[2];
        } else if (out_len >= 4u) {
            mango_softmax_vec(ws->out_buf, 4u, probs);
            out->gate_risk     = mango_clampf(probs[2] + probs[3] + 0.25f * probs[1], 0.0f, 1.0f);
            out->gate_explicit = probs[3];
        } else if (out_len >= 3u) {
            mango_softmax_vec(ws->out_buf, 3u, probs);
            out->gate_risk     = mango_clampf(1.0f - probs[0], 0.0f, 1.0f);
            out->gate_explicit = probs[2];
        }

        out->s0_us = (uint32_t)((mango_now_ns() - t0) / 1000uLL);
        if (cfg->gate_thresh > 0.0f && out->gate_risk < cfg->gate_thresh) {
            out->gate_skipped = 1;
            out->infer_ms = (mango_now_ns() - t0) / 1000000uLL;
            return 0;
        }
    } else {
        out->gate_risk = 1.0f;
        out->s0_us = 0u;
    }

    uint64_t t_s1 = mango_now_ns();

    /* ---- Stage 1: Aspect-Aware Explicit Detector ----
     *   - Live landscape viewports (img_w > img_h): primary = aa24_384x640 (7.05 ms ANE, +0 MB RAM)
     *   - Portrait / full pages (img_h >= img_w):   primary = lazy aa24_640 -> aa24_384x640 fallback
     *     (catches 100% of Soul Eater + 26/26 Berserk Ch A0 incl. 007.jpg & 090.jpg, 0/402 SFW FP!) */
    int have_buf_640 = 0;
    FastLetterboxMeta lb640;
    memset(&lb640, 0, sizeof(lb640));

    uint64_t booru_640 = is_portrait ? mango_models_ensure_booru_640(models) : 0u;
    uint64_t primary_h = (is_portrait && booru_640 != 0u) ? booru_640 : models->stage1_booru;
    uint32_t s1_w      = (is_portrait && booru_640 != 0u) ? 640u : models->stage1_in_w;
    uint32_t s1_h      = (is_portrait && booru_640 != 0u) ? 640u : models->stage1_in_h;

    FastLetterboxMeta lb1;
    memset(&lb1, 0, sizeof(lb1));
    float *s1_in = (s1_w == 640u && s1_h == 640u) ? ws->buf_640 : ws->buf_aux;

    if (fast_prep_yolo_letterbox_ex(
            &ws->prep, pixels, img_w, img_h, stride, is_bgra,
            s1_w, s1_h, 114.0f / 255.0f, s1_in, &lb1) != 0) {
        return -3;
    }
    if (s1_w == 640u && s1_h == 640u) {
        have_buf_640 = 1;
        lb640 = lb1;
    }

    if (mango_backend_run_f32(
            primary_h,
            s1_in, (uint64_t)3u * (uint64_t)s1_w * (uint64_t)s1_h,
            1, 3, (int64_t)s1_h, (int64_t)s1_w,
            ws->out_buf, MANGO_OUT_BUF_CAP,
            &out_len, &d0, &d1, &d2) != 0) {
        return -3;
    }

    MangoDet raw_exp[MANGO_MAX_EXPLICIT];
    uint32_t n_exp = mango_parse_booru(
        ws->out_buf, (uint64_t)d1, (uint64_t)d2, &lb1, wf, hf,
        cfg->det_thresh, cfg->parts_mask, raw_exp, MANGO_MAX_EXPLICIT
    );

    MangoDet lower_cues[MANGO_MAX_EXPLICIT];
    uint32_t n_lower_cues = 0u;
    MangoDet hips[MANGO_MAX_EXPLICIT];
    uint32_t n_hips = 0u;
    if (n_exp > 0u || is_portrait) {
        mango_parse_booru_aux(
            ws->out_buf, (uint64_t)d1, (uint64_t)d2, &lb1, wf, hf, cfg->parts_mask,
            lower_cues, MANGO_MAX_EXPLICIT, &n_lower_cues,
            is_portrait ? hips : NULL, is_portrait ? MANGO_MAX_EXPLICIT : 0u, is_portrait ? &n_hips : NULL,
            NULL, 0u, NULL
        );
    }

    /* Dual-aspect portrait fallback (aa24_640 -> aa24_384x640 when risk >= 0.25 and primary found 0):
     *   - Catches dark cross-hatched sprd/vsprd >= 0.30 (Berserk 007.jpg)
     *   - Catches hip-confirmed full-body chest >= 0.35 (Berserk 090.jpg) with 0/402 SFW FP! */
    if (n_exp == 0u && is_portrait && out->gate_risk >= 0.25f &&
        primary_h != models->stage1_booru && models->stage1_booru != 0u) {
        FastLetterboxMeta lb_fb;
        memset(&lb_fb, 0, sizeof(lb_fb));
        uint32_t fbw = models->stage1_in_w;
        uint32_t fbh = models->stage1_in_h;
        float *fb_in = (fbw == 640u && fbh == 640u) ? ws->buf_640 : ws->buf_aux;
        if (fast_prep_yolo_letterbox_ex(
                &ws->prep, pixels, img_w, img_h, stride, is_bgra,
                fbw, fbh, 114.0f / 255.0f, fb_in, &lb_fb) == 0 &&
            mango_backend_run_f32(
                models->stage1_booru,
                fb_in, (uint64_t)3u * (uint64_t)fbw * (uint64_t)fbh,
                1, 3, (int64_t)fbh, (int64_t)fbw,
                ws->out_buf, MANGO_OUT_BUF_CAP,
                &out_len, &d0, &d1, &d2) == 0) {
            n_exp = mango_parse_booru(
                ws->out_buf, (uint64_t)d1, (uint64_t)d2, &lb_fb, wf, hf,
                cfg->det_thresh, cfg->parts_mask, raw_exp, MANGO_MAX_EXPLICIT
            );
            MangoDet fb_lower[MANGO_MAX_EXPLICIT];
            uint32_t n_fb_lower = 0u;
            MangoDet fb_hips[MANGO_MAX_EXPLICIT];
            uint32_t n_fb_hips = 0u;
            MangoDet fb_soft[MANGO_MAX_EXPLICIT];
            uint32_t n_fb_soft = 0u;
            mango_parse_booru_aux(
                ws->out_buf, (uint64_t)d1, (uint64_t)d2, &lb_fb, wf, hf, cfg->parts_mask,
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
        }
    }

    /* Optional strict-seinen pass on high-risk dark manga (uses panel_det_thresh) */
    if (n_exp == 0u && cfg->strict_seinen &&
        out->gate_risk >= 0.65f && out->gate_explicit >= 0.25f) {
        float relaxed = (cfg->panel_det_thresh < cfg->det_thresh)
            ? cfg->panel_det_thresh : cfg->det_thresh;
        if (relaxed > 0.25f) relaxed = 0.25f;
        n_exp = mango_parse_booru(
            ws->out_buf, (uint64_t)d1, (uint64_t)d2, &lb1, wf, hf,
            relaxed, cfg->parts_mask, raw_exp, MANGO_MAX_EXPLICIT
        );
        if (n_exp == 0u) {
            n_exp = mango_parse_booru_seinen_fallback(
                ws->out_buf, (uint64_t)d1, (uint64_t)d2, &lb1, wf, hf,
                raw_exp, MANGO_MAX_EXPLICIT
            );
        }
    }

    out->s1_us = (uint32_t)((mango_now_ns() - t_s1) / 1000uLL);
    if (n_exp == 0u) {
        out->infer_ms = (mango_now_ns() - t0) / 1000000uLL;
        return 0;
    }

    uint64_t t_s1b = mango_now_ns();

    /* ---- Stage 1B: Male-Chest Veto (nevermore_v2_big_640, ONLY on unverified, non-exempt boob/sideb!) ----
     * Skip redundant nevermore runs when a chest box:
     *   (a) already matched a verified tracked chest box during scrolling, OR
     *   (b) already has an anatomical lower-body explicit cue directly underneath it (never vetoed!).
     * Saves 7-8 ms wall latency (keeps auto-appear < 1 frame!) & 100% of stage1b CPU on nude panels,
     * while ALWAYS running nevermore on shirtless-male traps (zero lower cues -> 0/402 SFW FP!). */
    int has_unverified_chest = 0;
    for (uint32_t i = 0u; i < n_exp; i++) {
        if (raw_exp[i].kind == MANGO_PART_BREASTS || raw_exp[i].kind == MANGO_PART_SIDEB) {
            if (n_lower_cues > 0u &&
                mango_box_has_below(&raw_exp[i], lower_cues, n_lower_cues, 1.2f, 3.0f)) {
                continue;
            }
            int already_verified = 0;
            if (hint && hint->verified_chest_count > 0u) {
                for (uint32_t v = 0u; v < hint->verified_chest_count; v++) {
                    if (mango_det_iou(&raw_exp[i], &hint->verified_chests[v]) >= 0.30f) {
                        already_verified = 1;
                        break;
                    }
                }
            }
            if (!already_verified) {
                has_unverified_chest = 1;
                break;
            }
        }
    }

    if (cfg->male_chest_veto && has_unverified_chest && models->stage1b_nevermore != 0u) {
        if (!have_buf_640) {
            if (fast_prep_yolo_letterbox(
                    &ws->prep, pixels, img_w, img_h, stride, is_bgra,
                    640u, ws->buf_640, &lb640) == 0) {
                have_buf_640 = 1;
            }
        }
        if (have_buf_640 &&
            mango_backend_run_f32(
                models->stage1b_nevermore,
                ws->buf_640, MANGO_BUF640_ELEMS,
                1, 3, 640, 640,
                ws->out_buf, MANGO_OUT_BUF_CAP,
                &out_len, &d0, &d1, &d2) == 0) {
            MangoDet male_boxes[MANGO_MAX_EXPLICIT];
            uint32_t n_male = mango_parse_nevermore_male_chest(
                ws->out_buf, (uint64_t)d1, (uint64_t)d2, &lb640, wf, hf,
                0.25f, male_boxes, MANGO_MAX_EXPLICIT
            );
            if (n_male > 0u) {
                uint32_t dst = 0u;
                for (uint32_t i = 0u; i < n_exp; i++) {
                    int vetoed = 0;
                    if (raw_exp[i].kind == MANGO_PART_BREASTS ||
                        raw_exp[i].kind == MANGO_PART_SIDEB) {
                        for (uint32_t m = 0u; m < n_male; m++) {
                            if (mango_det_iou(&raw_exp[i], &male_boxes[m]) >= 0.25f) {
                                if (!mango_box_has_below(&raw_exp[i], lower_cues, n_lower_cues, 1.2f, 3.0f)) {
                                    vetoed = 1;
                                }
                                break;
                            }
                        }
                    }
                    if (vetoed) {
                        out->vetoed_count++;
                    } else {
                        raw_exp[dst++] = raw_exp[i];
                    }
                }
                n_exp = dst;
            }
        }
        out->s1b_us = (uint32_t)((mango_now_ns() - t_s1b) / 1000uLL);
    }

    if (n_exp == 0u) {
        out->infer_ms = (mango_now_ns() - t0) / 1000000uLL;
        return 0;
    }

    /* Cross-class NMS on final explicit boxes so overlapping multi-label boxes don't double-paint */
    out->explicit_count = mango_nms_dets(
        raw_exp, n_exp, 0.45f, 0, out->explicit_dets, MANGO_MAX_EXPLICIT
    );

    if (hint && hint->skip_shields) {
        out->infer_ms = (mango_now_ns() - t0) / 1000000uLL;
        return 0;
    }

    (void)mango_run_shields_only(
        models, ws, cfg, pixels, img_w, img_h, stride, is_bgra,
        have_buf_640, &lb640, out
    );
    uint32_t before_bub_veto = out->explicit_count;
    out->explicit_count = mango_apply_bubble_fp_veto(
        out->explicit_dets, out->explicit_count,
        out->shield_dets, out->shield_count
    );
    if (out->explicit_count < before_bub_veto) {
        out->vetoed_count += (int32_t)(before_bub_veto - out->explicit_count);
    }
    out->infer_ms = (mango_now_ns() - t0) / 1000000uLL;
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
