#ifndef MANGO_ENGINE_H
#define MANGO_ENGINE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Mango v0.3 Native Background Live-Shield Engine C17 ABI
 *
 * All exported symbols are prefixed `mango_engine_*` with flat primitive arguments
 * and output pointers so Blood (`package.blood` symbols: ["mango_engine_*"]) binds
 * directly with ZERO `std.Unsafe` and ZERO complex FFI structs.
 *
 * Architecture:
 *   - Track A (capture_q, <0.3 ms/frame):
 *       Persistent SCStream (drops idle/blank frames at 0% CPU) -> zero-copy locked
 *       CVPixelBuffer BGRA -> vDSP 1D multi-strip anchor-keyframe phase correlation ->
 *       120 Hz GPU CABackdropLayer / cached superellipse CALayer mask translation
 *       via CATransform3DMakeTranslation (0 redraws, 0 bitmap uploads).
 *   - Track B (infer_q, single-slot latest-frame coalescing, 0 backlog):
 *       Triggered only on scene_cut, |accum_dy| >= 120 px, !scroll_tracking, settle
 *       (70 ms), or initial scan. Runs NEON fast_prep -> Stage 0 anime_rating_mnv3_v1 ->
 *       Stage 1 booru_yolov11m_aa24_384x640 -> optional Stage 1B nevermore male-chest
 *       veto (only on boob/sideb hits) -> Stage 2A marco_balloon_v8n_480 +
 *       Stage 2B manga109_yolo11n -> applies Delta-Y/Delta-X inflight scroll
 *       compensation before updating the overlay.
 */

/* ---- Flat Enum Constants ---- */

enum {
    MANGO_DISPLAY_UNDER_CURSOR = 0,
    MANGO_DISPLAY_MAIN         = 1
};

enum {
    MANGO_STYLE_GAUSSIAN      = 0,
    MANGO_STYLE_FROSTED_STEAM = 1,
    MANGO_STYLE_MOSAIC        = 2,
    MANGO_STYLE_SOFT_DIM      = 3
};

enum {
    MANGO_COMPUTE_CPU        = 0,
    MANGO_COMPUTE_ANE        = 1,
    MANGO_COMPUTE_COREML_ALL = 2
};

enum {
    MANGO_PART_BREASTS  = (1 << 0),
    MANGO_PART_SIDEB    = (1 << 1),
    MANGO_PART_BUTTOCKS = (1 << 2),
    MANGO_PART_CROTCH   = (1 << 3)
};

enum {
    MANGO_SHIELD_BUBBLES = (1 << 0),
    MANGO_SHIELD_TEXT    = (1 << 1),
    MANGO_SHIELD_FACES   = (1 << 2)
};

enum {
    MANGO_SHIELD_KIND_BUBBLE = 0,
    MANGO_SHIELD_KIND_TEXT   = 1,
    MANGO_SHIELD_KIND_FACE   = 2
};

/* ---- 1. Engine Lifecycle & Model Loading ---- */

/*
 * Starts the Mango background engine:
 *   - Creates non-blocking wakeup pipe (`mango_engine_wake_fd()`).
 *   - Registers OS frontmost-app observer (zero per-frame app polling).
 *   - Loads the winning 100% ANE models from `models_dir` with graceful fallback chains:
 *       Stage 0:  anime_rating_mnv3_v1_384_static_fp16.onnx -> anime_dbrating_mnv3_*
 *       Stage 1:  booru_yolov11m_aa24_384x640_static_fp16.onnx -> aa24_640 -> aa11_*
 *       Stage 1B: nevermore_v2_big_640_static_fp16.onnx (optional male-chest veto)
 *       Stage 2A: marco_balloon_v8n_480_static_fp16.onnx (optional speech-bubble shield)
 *       Stage 2B: manga109_yolo11n_static_fp16.onnx (optional face/text shield)
 *   - Starts persistent SCStream ONLY when enabled && !paused && !app_ignored && permission.
 *
 * Returns:
 *    0  Engine started and Stage 0 + Stage 1 models loaded cleanly.
 *   -2  Engine infrastructure started (pipe + observer active), but required models
 *       could not be loaded from `models_dir` (call `mango_engine_reload_models` later).
 *   -1  Fatal initialization failure.
 */
int32_t mango_engine_start(
    const char *models_dir,
    int32_t compute_mode,
    int32_t ort_threads
);

/*
 * Stops SCStream, drains Track A / Track B workers cleanly, tears down the floating
 * overlay, unregisters OS observers, closes all ONNX sessions, and closes the wake pipe.
 * Safe to call multiple times or when not started.
 */
void mango_engine_stop(void);

/*
 * Atomically reloads all 5 ONNX sessions from `models_dir` with the new compute_mode
 * and thread count. On load failure, keeps previously active models intact.
 * Returns 0 on success, <0 on error.
 */
int32_t mango_engine_reload_models(
    const char *models_dir,
    int32_t compute_mode,
    int32_t ort_threads
);

/* ---- 2. Zero-CPU Wakeup Pipe (for Blood ui.app.Runner `sh.fd`) ---- */

/* Returns the non-blocking read-end FD of the wakeup pipe, or -1 if unavailable. */
int32_t mango_engine_wake_fd(void);

/* Drains all pending bytes from the wakeup pipe so `sh.fd` never busy-spins. */
void mango_engine_drain_wake(void);

/* Writes 1 byte (non-blocking) to the wakeup pipe (e.g. from tray clicks or state changes). */
void mango_engine_notify_wake(void);

/* ---- 3. Live Configuration & Ignored Apps (Flat Primitives) ---- */

/*
 * Updates all runtime engine settings atomically. Reconciles SCStream immediately:
 * when `!enabled || paused || app_ignored || !has_screen_permission`, stops SCStream
 * and clears the overlay for 0.0% idle CPU.
 */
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
);

/*
 * Sets the newline-separated list of ignored application bundle IDs or localized names.
 * Pass NULL or "" to clear the ignored list. Immediately reconciles capture/overlay state.
 */
void mango_engine_set_ignored_apps(const char *newline_separated_ids);

/* ---- 4. Atomic Telemetry & Cached Frontmost App ---- */

/*
 * Reads current engine counters and state flags atomically. Any pointer may be NULL.
 */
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
);

/*
 * Copies the observer-cached frontmost application name and/or bundle ID (zero polling).
 * Returns byte length written to `bundle_buf` (or `name_buf` if `bundle_buf` is NULL).
 */
uint64_t mango_engine_active_app(
    char    *name_buf,
    uint64_t name_cap,
    char    *bundle_buf,
    uint64_t bundle_cap
);

/*
 * Copies the last observed non-Mango application name and/or bundle ID (zero polling).
 * Useful for "Ignore Last App" so users ignore Safari/Brave instead of Mango itself.
 * Returns byte length written to `bundle_buf` (or `name_buf` if `bundle_buf` is NULL).
 */
uint64_t mango_engine_last_external_app(
    char    *name_buf,
    uint64_t name_cap,
    char    *bundle_buf,
    uint64_t bundle_cap
);

/*
 * Reads the most recent SCStream / engine error code and concise message.
 * Writes error code into *out_code (when non-NULL) and message into buf (when non-NULL).
 * Returns byte length written to buf (0 when no active error).
 */
uint64_t mango_engine_last_error(
    int32_t *out_code,
    char    *buf,
    uint64_t cap
);

/* ---- 5. Synchronous Offline Pipeline Entry Point (Lab & Verification) ---- */

/*
 * Executes the exact Mango Track B 5-model cascade (Stage 0 -> Stage 1 -> Stage 1B
 * male-chest veto -> Stage 2A bubbles + Stage 2B faces/text) synchronously on a
 * caller-supplied 8-bit 4-channel image (RGBA8 when is_bgra == 0, BGRA8 when != 0).
 * Pass stride_bytes == 0 for tightly packed img_w * 4.
 *
 * Output coordinates are top-left image pixels [x1, y1, x2, y2].
 * Returns 0 on success, -1 on invalid args, -2 if required models are not loaded,
 * -3 on inference error.
 */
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
);

#ifdef __cplusplus
}
#endif

#endif /* MANGO_ENGINE_H */
