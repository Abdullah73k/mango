/*
 * mango_engine_linux.c — Mango v0.3 Cross-Platform Linux Engine Implementation
 *
 * Exports 100% identical C17 ABI symbols (`nm -gU` diff == empty) as `mango_engine_macos.m`.
 * Provides real ONNX Runtime 5-model cascade (Stage 0 -> Stage 1 -> Stage 1B male-chest veto
 * -> Stage 2A bubbles + Stage 2B faces/text), real non-blocking wakeup pipe for Blood
 * `ui.app.Runner` `sh.fd(...)`, config/ignored-app tracking, and offline frame analysis.
 *
 * Linux Live Capture & Overlay Hook Points (Wayland / X11):
 *   - Screen Stream: org.freedesktop.portal.ScreenCast + PipeWire (Wayland) / XShm (X11)
 *   - Overlay:       zwlr_layer_shell_v1 OVERLAY + empty input region / X11 ARGB32 + XShape
 *   - Active App:    zwlr_foreign_toplevel_manager_v1 / _NET_ACTIVE_WINDOW WM_CLASS
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "mango_engine.h"
#include "mango_pipeline_internal.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

static pthread_mutex_t     g_lifecycle_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t     g_cfg_mu       = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t     g_models_mu    = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t     g_app_mu       = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t     g_offline_mu   = PTHREAD_MUTEX_INITIALIZER;

static _Atomic int32_t     g_started        = 0;
static _Atomic uint64_t    g_frames_scanned = 0u;
static _Atomic uint64_t    g_anes_saved     = 0u;
static _Atomic uint64_t    g_regions_total  = 0u;
static _Atomic uint64_t    g_active_regions = 0u;
static _Atomic uint64_t    g_track_us       = 0u;
static _Atomic uint64_t    g_infer_ms       = 0u;
static _Atomic int32_t     g_active_mode    = 0;
static _Atomic int32_t     g_models_ready   = 0;
static _Atomic int32_t     g_app_ignored    = 0;
static _Atomic int32_t     g_stream_running = 0;

static MangoWakePipe       g_wake_pipe;
static int32_t             g_wake_inited = 0;
static MangoConfig         g_cfg;
static int32_t             g_cfg_inited = 0;
static MangoIgnoredList    g_ignored;
static char                g_active_app_name[MANGO_APP_STR_CAP];
static char                g_active_bundle_id[MANGO_APP_STR_CAP];
static char                g_last_ext_app_name[MANGO_APP_STR_CAP];
static char                g_last_ext_bundle_id[MANGO_APP_STR_CAP];

static pthread_mutex_t     g_err_mu        = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int32_t     g_last_err_code = 0;
static char                g_last_err_msg[256];

static MangoModels         g_models;
static MangoInferWorkspace g_offline_ws;

static MangoConfig mango_linux_snapshot_config(void) {
    pthread_mutex_lock(&g_cfg_mu);
    if (!g_cfg_inited) {
        g_cfg = mango_default_config();
        g_cfg_inited = 1;
    }
    MangoConfig copy = g_cfg;
    pthread_mutex_unlock(&g_cfg_mu);
    return copy;
}

int32_t mango_engine_start(
    const char *models_dir,
    int32_t compute_mode,
    int32_t ort_threads
) {
    pthread_mutex_lock(&g_lifecycle_mu);

    if (!g_wake_inited) {
        mango_wake_pipe_init_empty(&g_wake_pipe);
        g_wake_inited = 1;
    }
    if (mango_wake_pipe_open(&g_wake_pipe) != 0) {
        pthread_mutex_unlock(&g_lifecycle_mu);
        return -1;
    }

    if (atomic_load_explicit(&g_started, memory_order_acquire)) {
        pthread_mutex_unlock(&g_lifecycle_mu);
        return mango_engine_reload_models(models_dir, compute_mode, ort_threads);
    }

    pthread_mutex_lock(&g_cfg_mu);
    if (!g_cfg_inited) {
        g_cfg = mango_default_config();
        g_cfg_inited = 1;
    }
    pthread_mutex_unlock(&g_cfg_mu);

    pthread_mutex_lock(&g_offline_mu);
    (void)mango_workspace_init(&g_offline_ws);
    pthread_mutex_unlock(&g_offline_mu);

    atomic_store_explicit(&g_frames_scanned, 0uLL, memory_order_relaxed);
    atomic_store_explicit(&g_anes_saved,     0uLL, memory_order_relaxed);
    atomic_store_explicit(&g_regions_total,  0uLL, memory_order_relaxed);
    atomic_store_explicit(&g_active_regions, 0uLL, memory_order_relaxed);
    atomic_store_explicit(&g_track_us,       0uLL, memory_order_relaxed);
    atomic_store_explicit(&g_infer_ms,       0uLL, memory_order_relaxed);
    atomic_store_explicit(&g_stream_running, 0,    memory_order_relaxed);

    /* Load models (ort_shim gracefully uses CPU EP on Linux) */
    MangoModels loaded;
    int32_t mrc = mango_models_load(models_dir, compute_mode, ort_threads, &loaded);
    pthread_mutex_lock(&g_models_mu);
    mango_models_close(&g_models);
    if (mrc == 0) {
        g_models = loaded;
        atomic_store_explicit(&g_active_mode,  loaded.active_mode, memory_order_release);
        atomic_store_explicit(&g_models_ready, 1,                  memory_order_release);
    } else {
        atomic_store_explicit(&g_active_mode,  0, memory_order_release);
        atomic_store_explicit(&g_models_ready, 0, memory_order_release);
    }
    pthread_mutex_unlock(&g_models_mu);

    atomic_store_explicit(&g_started, 1, memory_order_release);
    pthread_mutex_unlock(&g_lifecycle_mu);

    mango_wake_pipe_notify(&g_wake_pipe);
    return (mrc == 0) ? 0 : -2;
}

void mango_engine_stop(void) {
    pthread_mutex_lock(&g_lifecycle_mu);
    if (!atomic_load_explicit(&g_started, memory_order_acquire)) {
        pthread_mutex_unlock(&g_lifecycle_mu);
        return;
    }
    atomic_store_explicit(&g_started, 0, memory_order_release);
    atomic_store_explicit(&g_stream_running, 0, memory_order_release);
    atomic_store_explicit(&g_active_regions, 0uLL, memory_order_relaxed);

    pthread_mutex_lock(&g_models_mu);
    mango_models_close(&g_models);
    atomic_store_explicit(&g_models_ready, 0, memory_order_release);
    atomic_store_explicit(&g_active_mode,  0, memory_order_release);
    pthread_mutex_unlock(&g_models_mu);

    pthread_mutex_lock(&g_offline_mu);
    mango_workspace_destroy(&g_offline_ws);
    pthread_mutex_unlock(&g_offline_mu);

    if (g_wake_inited) {
        mango_wake_pipe_close(&g_wake_pipe);
    }
    pthread_mutex_unlock(&g_lifecycle_mu);
}

int32_t mango_engine_reload_models(
    const char *models_dir,
    int32_t compute_mode,
    int32_t ort_threads
) {
    MangoModels next_models;
    int32_t rc = mango_models_load(models_dir, compute_mode, ort_threads, &next_models);
    if (rc != 0) return rc;

    MangoModels prev_models;
    pthread_mutex_lock(&g_models_mu);
    prev_models = g_models;
    g_models    = next_models;
    atomic_store_explicit(&g_active_mode,  next_models.active_mode, memory_order_release);
    atomic_store_explicit(&g_models_ready, 1,                       memory_order_release);
    pthread_mutex_unlock(&g_models_mu);

    mango_models_close(&prev_models);
    if (g_wake_inited) {
        mango_wake_pipe_notify(&g_wake_pipe);
    }
    return 0;
}

int32_t mango_engine_wake_fd(void) {
    if (!g_wake_inited) return -1;
    return mango_wake_pipe_get_fd(&g_wake_pipe);
}

void mango_engine_drain_wake(void) {
    if (!g_wake_inited) return;
    mango_wake_pipe_drain(&g_wake_pipe);
}

void mango_engine_notify_wake(void) {
    if (!g_wake_inited) return;
    mango_wake_pipe_notify(&g_wake_pipe);
}

void mango_engine_configure(
    int32_t enabled,
    int32_t paused,
    int32_t display_mode,
    int32_t style_mode,
    int32_t blur_radius,
    int32_t feather_px,
    int32_t padding_px,
    int32_t mosaic_block,
    float   dim_opacity,
    int32_t debug_boxes,
    float   gate_thresh,
    float   det_thresh,
    int32_t parts_mask,
    int32_t shields_mask,
    int32_t male_chest_veto,
    int32_t scroll_tracking,
    int32_t scroll_guard,
    int32_t strict_seinen,
    int32_t cadence_ms,
    float   panel_det_thresh,
    int32_t scroll_guard_hold_ms
) {
    MangoConfig next;
    next.enabled              = enabled;
    next.paused               = paused;
    next.display_mode         = display_mode;
    next.style_mode           = style_mode;
    next.blur_radius          = blur_radius;
    next.feather_px           = feather_px;
    next.padding_px           = padding_px;
    next.mosaic_block         = mosaic_block;
    next.dim_opacity          = dim_opacity;
    next.debug_boxes          = debug_boxes;
    next.gate_thresh          = gate_thresh;
    next.det_thresh           = det_thresh;
    next.parts_mask           = parts_mask;
    next.shields_mask         = shields_mask;
    next.male_chest_veto      = male_chest_veto;
    next.scroll_tracking      = scroll_tracking;
    next.scroll_guard         = scroll_guard;
    next.strict_seinen        = strict_seinen;
    next.cadence_ms           = cadence_ms;
    next.panel_det_thresh     = panel_det_thresh;
    next.scroll_guard_hold_ms = scroll_guard_hold_ms;
    mango_sanitize_config(&next);

    pthread_mutex_lock(&g_cfg_mu);
    g_cfg = next;
    g_cfg_inited = 1;
    pthread_mutex_unlock(&g_cfg_mu);
}

void mango_engine_set_ignored_apps(const char *newline_separated_ids) {
    int32_t new_ignored = 0;
    int32_t old_ignored = 0;

    pthread_mutex_lock(&g_app_mu);
    mango_ignored_parse(&g_ignored, newline_separated_ids);
    new_ignored = mango_ignored_matches(&g_ignored, g_active_app_name, g_active_bundle_id);
    old_ignored = atomic_exchange_explicit(&g_app_ignored, new_ignored, memory_order_acq_rel);
    pthread_mutex_unlock(&g_app_mu);

    if (new_ignored != old_ignored && g_wake_inited) {
        mango_wake_pipe_notify(&g_wake_pipe);
    }
}

void mango_engine_telemetry(
    uint64_t *frames_scanned,
    uint64_t *anes_saved,
    uint64_t *regions_blurred,
    uint64_t *active_regions,
    uint64_t *track_us,
    uint64_t *infer_ms,
    int32_t  *active_mode,
    int32_t  *models_ready,
    int32_t  *app_ignored,
    int32_t  *stream_running
) {
    if (frames_scanned)  *frames_scanned  = atomic_load_explicit(&g_frames_scanned, memory_order_relaxed);
    if (anes_saved)      *anes_saved      = atomic_load_explicit(&g_anes_saved,     memory_order_relaxed);
    if (regions_blurred) *regions_blurred = atomic_load_explicit(&g_regions_total,  memory_order_relaxed);
    if (active_regions)  *active_regions  = atomic_load_explicit(&g_active_regions, memory_order_relaxed);
    if (track_us)        *track_us        = atomic_load_explicit(&g_track_us,       memory_order_relaxed);
    if (infer_ms)        *infer_ms        = atomic_load_explicit(&g_infer_ms,       memory_order_relaxed);
    if (active_mode)     *active_mode     = atomic_load_explicit(&g_active_mode,    memory_order_acquire);
    if (models_ready)    *models_ready    = atomic_load_explicit(&g_models_ready,   memory_order_acquire);
    if (app_ignored)     *app_ignored     = atomic_load_explicit(&g_app_ignored,    memory_order_acquire);
    if (stream_running)  *stream_running  = atomic_load_explicit(&g_stream_running, memory_order_acquire);
}

uint64_t mango_engine_active_app(
    char    *name_buf,
    uint64_t name_cap,
    char    *bundle_buf,
    uint64_t bundle_cap
) {
    pthread_mutex_lock(&g_app_mu);
    uint64_t n_name = name_buf   ? mango_copy_cstr(g_active_app_name,  name_buf,   name_cap)   : 0uLL;
    uint64_t n_bid  = bundle_buf ? mango_copy_cstr(g_active_bundle_id, bundle_buf, bundle_cap) : 0uLL;
    pthread_mutex_unlock(&g_app_mu);
    return bundle_buf ? n_bid : n_name;
}

uint64_t mango_engine_last_external_app(
    char    *name_buf,
    uint64_t name_cap,
    char    *bundle_buf,
    uint64_t bundle_cap
) {
    pthread_mutex_lock(&g_app_mu);
    uint64_t n_name = name_buf   ? mango_copy_cstr(g_last_ext_app_name,  name_buf,   name_cap)   : 0uLL;
    uint64_t n_bid  = bundle_buf ? mango_copy_cstr(g_last_ext_bundle_id, bundle_buf, bundle_cap) : 0uLL;
    pthread_mutex_unlock(&g_app_mu);
    return bundle_buf ? n_bid : n_name;
}

uint64_t mango_engine_last_error(
    int32_t *out_code,
    char    *buf,
    uint64_t cap
) {
    int32_t code = atomic_load_explicit(&g_last_err_code, memory_order_acquire);
    if (out_code) *out_code = code;
    if (!buf || cap == 0u) return 0uLL;
    pthread_mutex_lock(&g_err_mu);
    uint64_t n = mango_copy_cstr(g_last_err_msg, buf, cap);
    pthread_mutex_unlock(&g_err_mu);
    return n;
}

int32_t mango_engine_analyze_frame(
    const uint8_t *pixels,
    uint32_t       img_w,
    uint32_t       img_h,
    uint32_t       stride_bytes,
    int32_t        is_bgra,
    float         *out_explicit_rects,
    int32_t       *out_explicit_kinds,
    float         *out_explicit_scores,
    uint32_t       max_explicit,
    uint32_t      *out_explicit_count,
    float         *out_shield_rects,
    int32_t       *out_shield_kinds,
    uint32_t       max_shields,
    uint32_t      *out_shield_count,
    float         *out_gate_risk,
    int32_t       *out_vetoed_count
) {
    if (out_explicit_count) *out_explicit_count = 0u;
    if (out_shield_count)   *out_shield_count   = 0u;
    if (out_gate_risk)      *out_gate_risk      = 0.0f;
    if (out_vetoed_count)   *out_vetoed_count   = 0;
    if (!pixels || img_w == 0u || img_h == 0u) return -1;

    MangoConfig cfg = mango_linux_snapshot_config();
    MangoCascadeResult res;
    memset(&res, 0, sizeof(res));

    pthread_mutex_lock(&g_offline_mu);
    if (mango_workspace_init(&g_offline_ws) != 0) {
        pthread_mutex_unlock(&g_offline_mu);
        return -3;
    }

    pthread_mutex_lock(&g_models_mu);
    int32_t rc = mango_run_cascade(
        &g_models, &g_offline_ws, &cfg,
        pixels, img_w, img_h, stride_bytes, is_bgra, &res
    );
    pthread_mutex_unlock(&g_models_mu);
    pthread_mutex_unlock(&g_offline_mu);

    if (rc != 0) return rc;

    atomic_fetch_add_explicit(&g_frames_scanned, 1uLL, memory_order_relaxed);
    atomic_store_explicit(&g_infer_ms, res.infer_ms, memory_order_relaxed);
    if (res.gate_skipped) {
        atomic_fetch_add_explicit(&g_anes_saved, 1uLL, memory_order_relaxed);
    }

    uint32_t ne = (res.explicit_count < max_explicit) ? res.explicit_count : max_explicit;
    for (uint32_t i = 0u; i < ne; i++) {
        if (out_explicit_rects) {
            out_explicit_rects[i * 4u + 0u] = res.explicit_dets[i].x1;
            out_explicit_rects[i * 4u + 1u] = res.explicit_dets[i].y1;
            out_explicit_rects[i * 4u + 2u] = res.explicit_dets[i].x2;
            out_explicit_rects[i * 4u + 3u] = res.explicit_dets[i].y2;
        }
        if (out_explicit_kinds)  out_explicit_kinds[i]  = res.explicit_dets[i].kind;
        if (out_explicit_scores) out_explicit_scores[i] = res.explicit_dets[i].conf;
    }

    uint32_t ns = (res.shield_count < max_shields) ? res.shield_count : max_shields;
    for (uint32_t i = 0u; i < ns; i++) {
        if (out_shield_rects) {
            out_shield_rects[i * 4u + 0u] = res.shield_dets[i].x1;
            out_shield_rects[i * 4u + 1u] = res.shield_dets[i].y1;
            out_shield_rects[i * 4u + 2u] = res.shield_dets[i].x2;
            out_shield_rects[i * 4u + 3u] = res.shield_dets[i].y2;
        }
        if (out_shield_kinds) out_shield_kinds[i] = res.shield_dets[i].kind;
    }

    if (out_explicit_count) *out_explicit_count = res.explicit_count;
    if (out_shield_count)   *out_shield_count   = res.shield_count;
    if (out_gate_risk)      *out_gate_risk      = res.gate_risk;
    if (out_vetoed_count)   *out_vetoed_count   = res.vetoed_count;
    return 0;
}
