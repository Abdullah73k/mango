#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <errno.h>
#include <onnxruntime/onnxruntime_c_api.h>

/*
 * Compute modes for ort_shim_open_ex:
 *   0 = CPU only (CPUExecutionProvider)
 *   1 = CoreML ANE (MLProgram + CPUAndNeuralEngine + FastPrediction)
 *   2 = CoreML All (MLProgram + ALL + FastPrediction)
 *
 * Pair compute_mode 1 or 2 with static-shape FP16 ONNX models (keep_io_types=True)
 * for 1-partition 100% Apple Neural Engine dispatch on Apple Silicon (M5: ~1.2ms gate,
 * ~8.3ms booru_s_aa11, ~4.1ms manga109_yolo).
 */
typedef struct {
    const OrtApi *api;
    OrtEnv *env;
    OrtSessionOptions *opts;
    OrtSession *session;
    OrtAllocator *alloc;
    OrtMemoryInfo *mem_info;
    char *in_name;
    char *out_name;
    int32_t active_mode;
} OrtShimSession;

static const OrtApi *get_ort_api(void) {
    const OrtApiBase *base = OrtGetApiBase();
    if (!base) return NULL;
    return base->GetApi(ORT_API_VERSION);
}

static void release_status(const OrtApi *api, OrtStatus *st) {
    if (st) api->ReleaseStatus(st);
}

static void ensure_dir_recursive(const char *path) {
    if (!path || !path[0]) return;
    size_t len = strlen(path);
    if (len >= 1024) return;
    char buf[1024];
    memcpy(buf, path, len + 1);
    for (size_t i = 1; i < len; i++) {
        if (buf[i] == '/') {
            buf[i] = '\0';
            (void)mkdir(buf, 0755);
            buf[i] = '/';
        }
    }
    (void)mkdir(buf, 0755);
}

static OrtSessionOptions *build_session_options(
    const OrtApi *api,
    int32_t intra_threads,
    int32_t compute_mode,
    const char *cache_dir,
    int32_t *out_active_mode
) {
    OrtSessionOptions *opts = NULL;
    OrtStatus *st = api->CreateSessionOptions(&opts);
    if (st || !opts) {
        release_status(api, st);
        return NULL;
    }

    if (intra_threads > 0) {
        st = api->SetIntraOpNumThreads(opts, intra_threads);
        if (st) release_status(api, st);
    }
    st = api->SetInterOpNumThreads(opts, 1);
    if (st) release_status(api, st);

    st = api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
    if (st) release_status(api, st);

    int32_t mode = 0;
    if (compute_mode == 1 || compute_mode == 2) {
        const char *keys[4];
        const char *vals[4];
        size_t n_opts = 0;

        keys[n_opts] = "ModelFormat";
        vals[n_opts] = "MLProgram";
        n_opts++;

        keys[n_opts] = "MLComputeUnits";
        vals[n_opts] = (compute_mode == 2) ? "ALL" : "CPUAndNeuralEngine";
        n_opts++;

        keys[n_opts] = "SpecializationStrategy";
        vals[n_opts] = "FastPrediction";
        n_opts++;

        if (cache_dir && cache_dir[0] != '\0') {
            ensure_dir_recursive(cache_dir);
            keys[n_opts] = "ModelCacheDirectory";
            vals[n_opts] = cache_dir;
            n_opts++;
        }

        st = api->SessionOptionsAppendExecutionProvider(opts, "CoreML", keys, vals, n_opts);
        if (st) {
            /* Graceful fallback to CPU EP if CoreML EP is unavailable */
            release_status(api, st);
            mode = 0;
        } else {
            mode = compute_mode;
        }
    }

    if (out_active_mode) *out_active_mode = mode;
    return opts;
}

uint64_t ort_shim_open_ex(
    const char *model_path,
    int32_t intra_threads,
    int32_t compute_mode,
    const char *cache_dir
) {
    if (!model_path) return 0;
    const OrtApi *api = get_ort_api();
    if (!api) return 0;

    OrtShimSession *s = (OrtShimSession *)calloc(1, sizeof(OrtShimSession));
    if (!s) return 0;
    s->api = api;

    OrtStatus *st = api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "noramlmanga", &s->env);
    if (st) { release_status(api, st); free(s); return 0; }

    s->opts = build_session_options(api, intra_threads, compute_mode, cache_dir, &s->active_mode);
    if (!s->opts) {
        api->ReleaseEnv(s->env);
        free(s);
        return 0;
    }

    st = api->CreateSession(s->env, model_path, s->opts, &s->session);
    if (st && s->active_mode != 0) {
        /* If CoreML session creation fails on an incompatible model, fall back to clean CPU EP */
        release_status(api, st);
        api->ReleaseSessionOptions(s->opts);
        s->opts = build_session_options(api, intra_threads, 0, NULL, &s->active_mode);
        if (!s->opts) {
            api->ReleaseEnv(s->env);
            free(s);
            return 0;
        }
        st = api->CreateSession(s->env, model_path, s->opts, &s->session);
    }
    if (st) {
        release_status(api, st);
        api->ReleaseSessionOptions(s->opts);
        api->ReleaseEnv(s->env);
        free(s);
        return 0;
    }

    st = api->GetAllocatorWithDefaultOptions(&s->alloc);
    if (st) {
        release_status(api, st);
        api->ReleaseSession(s->session);
        api->ReleaseSessionOptions(s->opts);
        api->ReleaseEnv(s->env);
        free(s);
        return 0;
    }

    st = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &s->mem_info);
    if (st) {
        release_status(api, st);
        api->ReleaseSession(s->session);
        api->ReleaseSessionOptions(s->opts);
        api->ReleaseEnv(s->env);
        free(s);
        return 0;
    }

    /* Cache single-input/output names once to avoid per-inference allocations */
    st = api->SessionGetInputName(s->session, 0, s->alloc, &s->in_name);
    if (st) { release_status(api, st); s->in_name = NULL; }
    st = api->SessionGetOutputName(s->session, 0, s->alloc, &s->out_name);
    if (st) { release_status(api, st); s->out_name = NULL; }

    return (uint64_t)(uintptr_t)s;
}

uint64_t ort_shim_open(const char *model_path, int32_t intra_threads) {
    return ort_shim_open_ex(model_path, intra_threads, 0, NULL);
}

int32_t ort_shim_active_mode(uint64_t handle) {
    if (handle == 0) return -1;
    OrtShimSession *s = (OrtShimSession *)(uintptr_t)handle;
    return s->active_mode;
}

void ort_shim_close(uint64_t handle) {
    if (handle == 0) return;
    OrtShimSession *s = (OrtShimSession *)(uintptr_t)handle;
    const OrtApi *api = s->api;
    if (s->alloc && s->in_name) (void)api->AllocatorFree(s->alloc, s->in_name);
    if (s->alloc && s->out_name) (void)api->AllocatorFree(s->alloc, s->out_name);
    if (s->mem_info) api->ReleaseMemoryInfo(s->mem_info);
    if (s->session) api->ReleaseSession(s->session);
    if (s->opts) api->ReleaseSessionOptions(s->opts);
    if (s->env) api->ReleaseEnv(s->env);
    free(s);
}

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
) {
    if (!handle || !in_data || !out_data || !out_len || !out_d0 || !out_d1 || !out_d2) return -1;
    OrtShimSession *s = (OrtShimSession *)(uintptr_t)handle;
    const OrtApi *api = s->api;
    if (!s->in_name || !s->out_name) return -2;

    int64_t shape[4] = { d0, d1, d2, d3 };
    OrtValue *in_tensor = NULL;
    OrtStatus *st = api->CreateTensorWithDataAsOrtValue(
        s->mem_info,
        (void *)in_data,
        (size_t)(in_len * sizeof(float)),
        shape,
        4,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        &in_tensor
    );
    if (st) {
        release_status(api, st);
        return -4;
    }

    const char *in_names[1] = { s->in_name };
    const char *out_names[1] = { s->out_name };
    OrtValue *out_tensor = NULL;
    st = api->Run(s->session, NULL, in_names, (const OrtValue *const *)&in_tensor, 1, out_names, 1, &out_tensor);
    api->ReleaseValue(in_tensor);
    if (st || !out_tensor) {
        release_status(api, st);
        return -5;
    }

    OrtTensorTypeAndShapeInfo *info = NULL;
    st = api->GetTensorTypeAndShape(out_tensor, &info);
    if (st) { release_status(api, st); api->ReleaseValue(out_tensor); return -6; }

    size_t elem_count = 0;
    size_t dims_count = 0;
    (void)api->GetTensorShapeElementCount(info, &elem_count);
    (void)api->GetDimensionsCount(info, &dims_count);

    int64_t dims[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    if (dims_count > 8) dims_count = 8;
    if (dims_count > 0) {
        (void)api->GetDimensions(info, dims, dims_count);
    }
    api->ReleaseTensorTypeAndShapeInfo(info);

    *out_d0 = dims[0];
    *out_d1 = dims[1];
    *out_d2 = dims[2];

    if ((uint64_t)elem_count > out_cap) {
        api->ReleaseValue(out_tensor);
        return -7;
    }

    float *raw_out = NULL;
    st = api->GetTensorMutableData(out_tensor, (void **)&raw_out);
    if (st || !raw_out) {
        release_status(api, st);
        api->ReleaseValue(out_tensor);
        return -8;
    }

    memcpy(out_data, raw_out, elem_count * sizeof(float));
    *out_len = (uint64_t)elem_count;
    api->ReleaseValue(out_tensor);
    return 0;
}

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
) {
    if (!handle || !img_data || !out_labels || !out_boxes || !out_scores || !out_count) return -1;
    OrtShimSession *s = (OrtShimSession *)(uintptr_t)handle;
    const OrtApi *api = s->api;

    int64_t img_shape[4] = { 1, 3, 640, 640 };
    int64_t sz_shape[2] = { 1, 2 };
    int64_t orig_sz[2] = { orig_w, orig_h };

    OrtValue *t_img = NULL;
    OrtValue *t_sz = NULL;
    OrtStatus *st = api->CreateTensorWithDataAsOrtValue(
        s->mem_info, (void *)img_data, (size_t)(img_len * sizeof(float)),
        img_shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &t_img
    );
    if (st) { release_status(api, st); return -2; }

    st = api->CreateTensorWithDataAsOrtValue(
        s->mem_info, (void *)orig_sz, sizeof(orig_sz),
        sz_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &t_sz
    );
    if (st) { release_status(api, st); api->ReleaseValue(t_img); return -3; }

    const char *in_names[2] = { "images", "orig_target_sizes" };
    const OrtValue *inputs[2] = { t_img, t_sz };
    const char *out_names[3] = { "labels", "boxes", "scores" };
    OrtValue *outputs[3] = { NULL, NULL, NULL };

    st = api->Run(s->session, NULL, in_names, inputs, 2, out_names, 3, outputs);
    api->ReleaseValue(t_img);
    api->ReleaseValue(t_sz);
    if (st || !outputs[0] || !outputs[1] || !outputs[2]) {
        release_status(api, st);
        for (int i = 0; i < 3; i++) if (outputs[i]) api->ReleaseValue(outputs[i]);
        return -4;
    }

    OrtTensorTypeAndShapeInfo *info = NULL;
    size_t n_scores = 0;
    st = api->GetTensorTypeAndShape(outputs[2], &info);
    if (!st && info) {
        (void)api->GetTensorShapeElementCount(info, &n_scores);
        api->ReleaseTensorTypeAndShapeInfo(info);
    }
    if (st) release_status(api, st);

    uint64_t n = (uint64_t)n_scores;
    if (n > max_dets) n = max_dets;

    int64_t *raw_labels = NULL;
    float *raw_boxes = NULL;
    float *raw_scores = NULL;
    st = api->GetTensorMutableData(outputs[0], (void **)&raw_labels);
    if (!st) st = api->GetTensorMutableData(outputs[1], (void **)&raw_boxes);
    if (!st) st = api->GetTensorMutableData(outputs[2], (void **)&raw_scores);
    if (st || !raw_labels || !raw_boxes || !raw_scores) {
        release_status(api, st);
        for (int i = 0; i < 3; i++) api->ReleaseValue(outputs[i]);
        return -5;
    }

    memcpy(out_labels, raw_labels, (size_t)(n * sizeof(int64_t)));
    memcpy(out_boxes, raw_boxes, (size_t)(n * 4 * sizeof(float)));
    memcpy(out_scores, raw_scores, (size_t)(n * sizeof(float)));
    *out_count = n;

    for (int i = 0; i < 3; i++) api->ReleaseValue(outputs[i]);
    return 0;
}
