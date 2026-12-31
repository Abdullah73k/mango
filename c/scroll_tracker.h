#ifndef MANGO_SCROLL_TRACKER_H
#define MANGO_SCROLL_TRACKER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SCROLL_MAX_EXPLICIT_BOXES 64u
#define SCROLL_MAX_SHIELD_BOXES   128u
#define SCROLL_MAX_WORLD_BOXES    256u
#define SCROLL_RING_SIZE          128u /* Power of 2 */

typedef enum ScrollTriggerReason {
    SCROLL_TRIGGER_NONE         = 0,
    SCROLL_TRIGGER_INIT         = 1,
    SCROLL_TRIGGER_DISPLACEMENT = 2,
    SCROLL_TRIGGER_SCENE_CUT    = 3,
    SCROLL_TRIGGER_SETTLE       = 4
} ScrollTriggerReason;

typedef enum ScrollApplyMode {
    SCROLL_APPLY_ADDITIVE                = 0, /* Merge/add only; NEVER delete existing boxes (Phase 1 when Phase 2 follows) */
    SCROLL_APPLY_MIDSCROLL_FULL          = 1, /* Mid-scroll shallow Pass 1 + shields; NEVER drops verified_deep boxes */
    SCROLL_APPLY_MIDSCROLL_NOSHIELD      = 2, /* Mid-scroll shallow Pass 1, shields skipped (preserve translated shields) */
    SCROLL_APPLY_SETTLE_DEEP             = 3, /* Complete uncancelled Deep Pass 2 + shields: marks verified_deep=1 & reconciles */
    SCROLL_APPLY_SETTLE_DEEP_NOSHIELD    = 4, /* Complete uncancelled Deep Pass 2 / safe-gate clear, shields skipped */
    SCROLL_APPLY_SETTLE_SHALLOW          = 5, /* Settle Pass 1 without Deep Pass 2 (low-risk page): prunes unverified shallow boxes */
    SCROLL_APPLY_SETTLE_SHALLOW_NOSHIELD = 6  /* Same as 5, shields skipped */
} ScrollApplyMode;

typedef struct ScrollBox {
    float   x1;
    float   y1;
    float   x2;
    float   y2;
    float   conf;
    int32_t kind;
    int32_t grace_left;    /* Internal hysteresis counter */
    int32_t verified_deep; /* 1 if confirmed by full Deep Pass 2 (never dropped by shallow Pass 1!) */
} ScrollBox;

typedef struct ScrollWorldBox {
    float    wx1;           /* World-space x1 = screen_x1 - cum_dx */
    float    wy1;           /* World-space y1 = screen_y1 - cum_dy */
    float    wx2;           /* World-space x2 = screen_x2 - cum_dx */
    float    wy2;           /* World-space y2 = screen_y2 - cum_dy */
    float    conf;
    int32_t  kind;
    int32_t  verified_deep; /* 1 if confirmed by full Deep Pass 2 */
    int32_t  seen_count;    /* Number of scans confirming this region */
    int32_t  deep_miss_cnt; /* Consecutive full Deep Pass 2 misses while fully in interior */
    uint64_t last_seen_seq;
} ScrollWorldBox;

typedef struct ScrollEstimate {
    float   anchor_dx;      /* Shift from anchor keyframe (px; scrolling down -> negative dy) */
    float   anchor_dy;
    float   frame_dx;       /* Incremental shift since previous estimated frame */
    float   frame_dy;
    float   confidence;     /* [0.0, 1.0] */
    float   verify_ratio;   /* 256-pt shifted SAD / unshifted SAD (lower = better match) */
    float   mean_sad_shift; /* Mean absolute pixel error (0..255) at estimated shift */
    float   median_psr;     /* Median peak-to-sidelobe ratio across inlier strips */
    float   dirty_ratio;    /* Fraction of strip rows changed vs anchor */
    int32_t inlier_strips;  /* Number of strips agreeing within +-3 px */
    int32_t scene_cut;      /* 1 if confirmed cut / jump / correlation collapse */
    int32_t need_reanchor;  /* 1 if displacement > 40% of viewport */
    uint32_t chrome_top_px; /* Dynamically detected static top chrome height (px) */
    uint32_t chrome_bot_px; /* Dynamically detected static bottom chrome height (px) */
} ScrollEstimate;

typedef struct ScrollTrackerConfig {
    float    trigger_dy_px;     /* Accumulated vertical shift triggering ONNX (default 36 px) */
    float    trigger_dx_px;     /* Accumulated horizontal shift triggering ONNX (default 48 px) */
    double   settle_ms;         /* Stationary time before full-frame settle scan (default 65 ms) */
    float    offscreen_margin;  /* Hysteresis margin before dropping exited boxes (default 32 px) */
    float    lead_pad_gain_s;   /* Velocity-adaptive leading-edge pad gain in seconds (default 0.016) */
    float    lead_pad_max_px;   /* Max asymmetric leading-edge pad (default 14 px) */
    int32_t  grace_frames;      /* Missed-detection grace frames before clearing active box (default 3) */
    float    iou_merge_thresh;  /* IoU threshold for box association (default 0.30) */
    float    ema_new_weight;    /* EMA weight for newly confirmed detections (default 0.75) */
} ScrollTrackerConfig;

typedef struct ScrollRingEntry {
    uint64_t frame_seq;
    float    cum_dx;
    float    cum_dy;
    uint32_t cut_epoch;
    int32_t  valid;
} ScrollRingEntry;

typedef struct ScrollBoxState {
    ScrollTrackerConfig cfg;
    ScrollBox explicit_boxes[SCROLL_MAX_EXPLICIT_BOXES];
    uint32_t  explicit_count;
    ScrollBox shield_boxes[SCROLL_MAX_SHIELD_BOXES];
    uint32_t  shield_count;

    /* World-space persistent blur memory (cleared ONLY on scene_cut / init) */
    ScrollWorldBox world_boxes[SCROLL_MAX_WORLD_BOXES];
    uint32_t       world_count;
    int32_t        rehydrated_on_frame; /* 1 if last scroll_state_on_frame re-entered >=1 world box */

    float     cum_dx;
    float     cum_dy;
    float     accum_dx_since_scan;
    float     accum_dy_since_scan;
    float     last_deep_settle_dx;
    float     last_deep_settle_dy;
    int32_t   has_settled_deep;
    uint64_t  last_frame_seq;

    float     vx_px_s;
    float     vy_px_s;
    float     ax_px_s2;
    float     ay_px_s2;
    int32_t   fast_cut_grace;

    double    last_frame_ms;
    double    last_motion_ms;
    int32_t   has_scanned_once;
    int32_t   dirty_since_settle;
    uint32_t  cut_epoch;
    float     content_top_px;   /* Learned fixed top chrome boundary (never blur navbar) */
    float     content_bot_px;   /* Learned fixed bottom chrome height */
    uint32_t  chrome_top_streak;
    uint32_t  chrome_bot_streak;

    ScrollRingEntry ring[SCROLL_RING_SIZE];
} ScrollBoxState;

/* Opaque low-level phase-correlation engine (zero per-frame heap allocations). */
typedef struct ScrollTracker ScrollTracker;

/* Returns sensible default configuration matching Mango blueprints. */
ScrollTrackerConfig scroll_tracker_default_config(void);

/* Allocate / destroy phase-correlation tracker (pre-allocates vDSP FFTSetup & scratch). */
ScrollTracker *scroll_tracker_create(void);
void           scroll_tracker_destroy(ScrollTracker *t);

/* Returns 1 if compiled with Apple Accelerate vDSP FFT, 0 if portable radix-2 C FFT. */
int32_t scroll_tracker_has_vdsp(void);

/*
 * Set or refresh the anchor keyframe from an 8-bit 4-channel frame (BGRA or RGBA).
 * Computes and caches the 5 vertical strip FFTs and a compact luma verification map.
 * Pass stride_bytes == 0 for tightly packed w * 4.
 * Returns 0 on success, <0 on error.
 */
int32_t scroll_tracker_set_anchor(
    ScrollTracker *t,
    const uint8_t *pixels,
    uint32_t       w,
    uint32_t       h,
    uint32_t       stride_bytes,
    int32_t        is_bgra
);

/*
 * Estimate scroll displacement relative to the current anchor keyframe (<0.4 ms on Apple Silicon).
 * Excludes outer 8% horizontal margins, dynamically masks static browser chrome/navbars,
 * votes across 5 vertical strips with PSR-weighted median, computes horizontal dx,
 * and verifies with 256-pt shifted-SAD check.
 * Returns 0 on success, <0 on error.
 */
int32_t scroll_tracker_estimate(
    ScrollTracker  *t,
    const uint8_t  *pixels,
    uint32_t        w,
    uint32_t        h,
    uint32_t        stride_bytes,
    int32_t         is_bgra,
    ScrollEstimate *out_est
);

/* ============================================================================
 * High-Level Box State Machine (Rigid Shift + Lead Pad + Delta-Y Inflight)
 * ============================================================================ */

void scroll_state_init(ScrollBoxState *st, const ScrollTrackerConfig *cfg);

/*
 * Advance active boxes for frame_seq at timestamp now_ms using ScrollEstimate.
 * Handles rigid (dx, dy) translation, velocity estimation, offscreen hysteresis,
 * clean scene-cut reset, ring-buffer recording, and ONNX trigger evaluation.
 */
ScrollTriggerReason scroll_state_on_frame(
    ScrollBoxState       *st,
    uint64_t              frame_seq,
    double                now_ms,
    float                 img_w,
    float                 img_h,
    const ScrollEstimate *est
);

/* Mark that an ONNX scan was dispatched for the current accumulated scroll offset. */
void scroll_state_mark_scan_dispatched(ScrollBoxState *st, ScrollTriggerReason reason);

/* Returns 1 if at least one active explicit box is deep-verified on the current cut_epoch. */
int32_t scroll_state_has_active_deep_boxes(const ScrollBoxState *st);

/*
 * Returns 1 if the current viewport genuinely needs a post-scroll settle scan
 * (suppresses pointless redundant settle scans after tiny < 16 px micro-scrolls
 * when a Deep Pass 2 already settled at nearly the same position).
 */
int32_t scroll_state_needs_settle_scan(const ScrollBoxState *st);

/*
 * Merge asynchronously completed ANE ONNX detections from snapshot_frame_seq into live boxes.
 * Automatically discards stale results if cut_epoch changed, otherwise applies exact
 * (cum_now - cum_snapshot) Delta-Y/Delta-X inflight latency compensation + IoU EMA merge +
 * hysteresis grace frames.
 * Returns 1 if applied, 0 if discarded as stale across a scene cut.
 */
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
);

/*
 * Export current boxes ready for rendering, with velocity-adaptive leading-edge pad applied
 * asymmetrically along the active scroll direction and clamped to [0..img_w, 0..img_h].
 */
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
);

#ifdef __cplusplus
}
#endif

#endif /* MANGO_SCROLL_TRACKER_H */
