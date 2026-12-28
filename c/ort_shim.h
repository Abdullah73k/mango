#ifndef MANGO_ORT_SHIM_H
#define MANGO_ORT_SHIM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Compute modes for ort_shim_open_ex:
 *   0 = CPU only (CPUExecutionProvider)
 *   1 = CoreML ANE (MLProgram + CPUAndNeuralEngine + FastPrediction)
 *   2 = CoreML All (MLProgram + ALL + FastPrediction)
 */
uint64_t ort_shim_open(const char *model_path, int32_t intra_threads);

uint64_t ort_shim_open_ex(
    const char *model_path,
    int32_t intra_threads,
    int32_t compute_mode,
    const char *cache_dir
);

int32_t ort_shim_active_mode(uint64_t handle);

void ort_shim_close(uint64_t handle);

int32_t ort_shim_run_f32(
    uint64_t handle,
    const float *in_data,
    uint64_t in_len,
    int64_t d0,
    int64_t d1,
    int64_t d2,
    int64_t d3,
    float *out_data,
    uint64_t out_cap,
    uint64_t *out_len,
    int64_t *out_d0,
    int64_t *out_d1,
    int64_t *out_d2
);

int32_t ort_shim_run_ogkalu(
    uint64_t handle,
    const float *img_data,
    uint64_t img_len,
    int64_t orig_w,
    int64_t orig_h,
    int64_t *out_labels,
    float *out_boxes,
    float *out_scores,
    uint64_t max_dets,
    uint64_t *out_count
);

#ifdef __cplusplus
}
#endif

#endif /* MANGO_ORT_SHIM_H */
