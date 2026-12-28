#ifndef MANGO_FAST_PREP_H
#define MANGO_FAST_PREP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Reusable scratch workspace for zero-allocation steady-state preprocessing and ROI blur.
 * Thread-confined: one FastPrepScratch per inference/render worker thread.
 */
typedef struct FastPrepScratch {
    uint8_t *resize_buf;
    size_t   resize_cap;
    void    *vimage_temp;
    size_t   vimage_temp_cap;
    uint8_t *blur_tmp;
    size_t   blur_tmp_cap;
    uint8_t *blur_tmp2;
    size_t   blur_tmp2_cap;
} FastPrepScratch;

typedef struct FastLetterboxMeta {
    float    scale;
    float    dx;
    float    dy;
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t nw;
    uint32_t nh;
} FastLetterboxMeta;

/* Initialize / release scratch workspace. Safe to call destroy multiple times. */
void fast_prep_scratch_init(FastPrepScratch *scratch);
void fast_prep_scratch_destroy(FastPrepScratch *scratch);

/*
 * Square white-padded NCHW FP32 [0, 1] preprocessor for Stage 0 gatekeeper (e.g. 384x384).
 * Accepts RGBA8 (is_bgra == 0) or BGRA8 (is_bgra != 0) with arbitrary row stride
 * (pass src_stride_bytes == 0 for tightly packed src_w * 4).
 * Uses Accelerate vImageScale_ARGB8888 + ARM64 NEON deinterleave on macOS,
 * with a portable C17 box-area fallback on Linux/non-Apple.
 * Returns 0 on success, <0 on invalid args or allocation error.
 */
int32_t fast_prep_imagenet_square(
    FastPrepScratch *scratch,
    const uint8_t   *src,
    uint32_t         src_w,
    uint32_t         src_h,
    uint32_t         src_stride_bytes,
    int32_t          is_bgra,
    uint32_t         dst_size,
    float           *out_nchw
);

/*
 * Aspect-preserving letterbox NCHW FP32 [0, 1] preprocessor for YOLO detectors.
 * Supports square (640x640, 480x480) and rectangular (384x640, 640x384) targets.
 * Fast path: exact 2x2 downscale uses fused ARM64 NEON with ZERO intermediate buffer
 * (bit-exact with preprocess.blood box-area average).
 * General path: vImageScale_ARGB8888 + ARM64 NEON deinterleave on macOS,
 * portable C17 box-area fallback on Linux/non-Apple.
 * Returns 0 on success, <0 on error.
 */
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
);

/* Convenience square YOLO letterbox with standard 114/255 gray pad. */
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
);

/*
 * Fast ROI Gaussian-approximation blur via Accelerate vImageBoxConvolve_ARGB8888 on macOS
 * (portable sliding-window separable box blur on Linux/non-Apple).
 * Works identically on RGBA8 and BGRA8 (all 4 channels convolved independently).
 *
 * Parameters:
 *   roi_x, roi_y, roi_w, roi_h: tight sub-rect inside [0..src_w, 0..src_h].
 *   radius: Gaussian-equivalent radius (converted to odd box kernel matching blur.blood).
 *   passes: 1..3 (3 = Gaussian approx matching blur.blood; 1..2 = ultra-fast live ROI blur).
 *   dst_roi: output buffer of size >= roi_h * dst_stride_bytes (pass 0 for roi_w * 4).
 * Returns 0 on success, <0 on error.
 */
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
);

/*
 * Returns 1 if compiled with Apple Accelerate/NEON acceleration, 0 if portable C fallback.
 */
int32_t fast_prep_has_apple_accel(void);

#ifdef __cplusplus
}
#endif

#endif /* MANGO_FAST_PREP_H */
