#if !defined(_WIN32) && !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "ort_shim.h"

#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <direct.h>
#else
#  include <pthread.h>
#  include <sys/stat.h>
#endif

#if defined(__has_include)
#  if __has_include(<onnxruntime/onnxruntime_c_api.h>)
#    include <onnxruntime/onnxruntime_c_api.h>
#  else
#    include <onnxruntime_c_api.h>
#  endif
#else
#  include <onnxruntime_c_api.h>
#endif

/*
 * Mango ONNX Runtime C Shim (v0.3)
 *
 * Uses ONE shared OrtEnv guarded by a pthread_mutex_t + refcount so opening
 * all 5 Mango ANE sessions (Stage 0 gatekeeper, Stage 1 booru explicit,
 * Stage 1B nevermore male-chest veto, Stage 2A marco balloon, Stage 2B manga109)
 * shares a single ORT environment instead of spinning up 5 separate envs/pools.
 *
 * Compute modes for ort_shim_open_ex:
 *   0 = CPU only (CPUExecutionProvider)
 *   1 = CoreML ANE (MLProgram + CPUAndNeuralEngine + FastPrediction)
 *   2 = CoreML All (MLProgram + ALL + FastPrediction)
 */

typedef struct {
    const OrtApi      *api;
    OrtEnv            *env;      /* Borrowed refcounted pointer to shared OrtEnv */
    OrtSessionOptions *opts;
    OrtSession        *session;
    OrtAllocator      *alloc;
    OrtMemoryInfo     *mem_info;
    char              *in_name;
    char              *out_name;
    int32_t            active_mode;
} OrtShimSession;

#ifdef _WIN32
static SRWLOCK         g_env_mu     = SRWLOCK_INIT;
#define ORT_ENV_LOCK()   AcquireSRWLockExclusive(&g_env_mu)
#define ORT_ENV_UNLOCK() ReleaseSRWLockExclusive(&g_env_mu)
#else
static pthread_mutex_t g_env_mu     = PTHREAD_MUTEX_INITIALIZER;
#define ORT_ENV_LOCK()   pthread_mutex_lock(&g_env_mu)
#define ORT_ENV_UNLOCK() pthread_mutex_unlock(&g_env_mu)
#endif
static OrtEnv         *g_shared_env = NULL;
static uint64_t        g_env_refs   = 0u;

static const OrtApi *get_ort_api(void) {
    const OrtApiBase *base = OrtGetApiBase();
    if (!base) return NULL;
    return base->GetApi(ORT_API_VERSION);
}

static void release_status(const OrtApi *api, OrtStatus *st) {
    if (st && api) api->ReleaseStatus(st);
}

static OrtEnv *acquire_shared_env(const OrtApi *api) {
    if (!api) return NULL;
    ORT_ENV_LOCK();
    if (!g_shared_env) {
        OrtEnv *created = NULL;
        OrtStatus *st = api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "mango", &created);
        if (st || !created) {
            release_status(api, st);
            ORT_ENV_UNLOCK();
            return NULL;
        }
        g_shared_env = created;
        g_env_refs = 0u;
    }
    g_env_refs++;
    OrtEnv *env = g_shared_env;
    ORT_ENV_UNLOCK();
    return env;
}

static void release_shared_env(const OrtApi *api) {
    if (!api) return;
    ORT_ENV_LOCK();
    if (g_env_refs > 0u) {
        g_env_refs--;
        if (g_env_refs == 0u && g_shared_env) {
            api->ReleaseEnv(g_shared_env);
            g_shared_env = NULL;
        }
    }
    ORT_ENV_UNLOCK();
}

static void ensure_dir_recursive(const char *path) {
    if (!path || !path[0]) return;
    size_t len = strlen(path);
    if (len >= 1024u) return;
    char buf[1024];
    memcpy(buf, path, len + 1u);
    for (size_t i = 1u; i < len; i++) {
        if (buf[i] == '/' || buf[i] == '\\') {
            char saved = buf[i];
            buf[i] = '\0';
#ifdef _WIN32
            (void)_mkdir(buf);
#else
            (void)mkdir(buf, 0755);
#endif
            buf[i] = saved;
        }
    }
#ifdef _WIN32
    (void)_mkdir(buf);
#else
    (void)mkdir(buf, 0755);
#endif
}

static OrtStatus *ort_create_session_utf8(
    const OrtApi *api,
    const OrtEnv *env,
    const char *model_path,
    const OrtSessionOptions *opts,
    OrtSession **out_session
) {
#ifdef _WIN32
    wchar_t wpath[1024];
    int wn = MultiByteToWideChar(CP_UTF8, 0, model_path, -1, wpath, 1024);
    if (wn <= 0) {
        return api->CreateStatus(ORT_INVALID_ARGUMENT, "invalid UTF-8 model path");
    }
    return api->CreateSession(env, wpath, opts, out_session);
#else
    return api->CreateSession(env, model_path, opts, out_session);
#endif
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

    st = api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
    if (st) release_status(api, st);

    int32_t mode = 0;
    if (compute_mode == 1 || compute_mode == 2) {
        const char *keys[4];
        const char *vals[4];
        size_t n_opts = 0u;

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
            /* Graceful fallback to CPU EP if CoreML EP is unavailable (e.g. Linux) */
            release_status(api, st);
            mode = 0;
        } else {
            mode = compute_mode;
        }
    }

    int32_t eff_intra = (mode == 1 || mode == 2) ? 1 : intra_threads;
    if (eff_intra > 0) {
        st = api->SetIntraOpNumThreads(opts, eff_intra);
        if (st) release_status(api, st);
    }
    st = api->SetInterOpNumThreads(opts, 1);
    if (st) release_status(api, st);

    /* Kill ORT CPU spin-wait in both CoreML ANE and CPU modes */
    st = api->AddSessionConfigEntry(opts, "session.intra_op.allow_spinning", "0");
    if (st) release_status(api, st);
    st = api->AddSessionConfigEntry(opts, "session.inter_op.allow_spinning", "0");
    if (st) release_status(api, st);

    if (mode == 1 || mode == 2) {
        /* Prevent ORT from hoarding unused CPU arena memory per CoreML session */
        st = api->DisableCpuMemArena(opts);
        if (st) release_status(api, st);
        st = api->DisableMemPattern(opts);
        if (st) release_status(api, st);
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
    if (!model_path || model_path[0] == '\0') return 0u;
    const OrtApi *api = get_ort_api();
    if (!api) return 0u;

    OrtShimSession *s = (OrtShimSession *)calloc(1u, sizeof(OrtShimSession));
    if (!s) return 0u;
    s->api = api;

    s->env = acquire_shared_env(api);
    if (!s->env) {
        free(s);
        return 0u;
    }

    s->opts = build_session_options(api, intra_threads, compute_mode, cache_dir, &s->active_mode);
    if (!s->opts) {
        release_shared_env(api);
        free(s);
        return 0u;
    }

    OrtStatus *st = ort_create_session_utf8(api, s->env, model_path, s->opts, &s->session);
    if (st && s->active_mode != 0) {
        /* If CoreML session creation fails on an incompatible model, fall back to clean CPU EP */
        release_status(api, st);
        api->ReleaseSessionOptions(s->opts);
        s->opts = build_session_options(api, intra_threads, 0, NULL, &s->active_mode);
        if (!s->opts) {
            release_shared_env(api);
            free(s);
            return 0u;
        }
        st = ort_create_session_utf8(api, s->env, model_path, s->opts, &s->session);
    }
    if (st || !s->session) {
        release_status(api, st);
        api->ReleaseSessionOptions(s->opts);
        release_shared_env(api);
        free(s);
        return 0u;
    }

    st = api->GetAllocatorWithDefaultOptions(&s->alloc);
    if (st || !s->alloc) {
        release_status(api, st);
        api->ReleaseSession(s->session);
        api->ReleaseSessionOptions(s->opts);
        release_shared_env(api);
        free(s);
        return 0u;
    }

    st = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &s->mem_info);
    if (st || !s->mem_info) {
        release_status(api, st);
        api->ReleaseSession(s->session);
        api->ReleaseSessionOptions(s->opts);
        release_shared_env(api);
        free(s);
        return 0u;
    }

    /* Cache single-input/output names once to avoid per-inference allocations */
    st = api->SessionGetInputName(s->session, 0u, s->alloc, &s->in_name);
    if (st) {
        release_status(api, st);
        s->in_name = NULL;
    }
    st = api->SessionGetOutputName(s->session, 0u, s->alloc, &s->out_name);
    if (st) {
        release_status(api, st);
        s->out_name = NULL;
    }

    return (uint64_t)(uintptr_t)s;
}

uint64_t ort_shim_open(const char *model_path, int32_t intra_threads) {
    return ort_shim_open_ex(model_path, intra_threads, 0, NULL);
}

int32_t ort_shim_active_mode(uint64_t handle) {
    if (handle == 0u) return -1;
    OrtShimSession *s = (OrtShimSession *)(uintptr_t)handle;
    return s->active_mode;
}

void ort_shim_close(uint64_t handle) {
    if (handle == 0u) return;
    OrtShimSession *s = (OrtShimSession *)(uintptr_t)handle;
    const OrtApi *api = s->api;
    if (s->alloc && s->in_name)  (void)api->AllocatorFree(s->alloc, s->in_name);
    if (s->alloc && s->out_name) (void)api->AllocatorFree(s->alloc, s->out_name);
    if (s->mem_info) api->ReleaseMemoryInfo(s->mem_info);
    if (s->session)  api->ReleaseSession(s->session);
    if (s->opts)     api->ReleaseSessionOptions(s->opts);
    if (s->env)      release_shared_env(api);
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
        (void *)(uintptr_t)in_data,
        (size_t)(in_len * sizeof(float)),
        shape,
        4u,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        &in_tensor
    );
    if (st || !in_tensor) {
        release_status(api, st);
        return -4;
    }

    const char *in_names[1]  = { s->in_name };
    const char *out_names[1] = { s->out_name };
    OrtValue *out_tensor = NULL;
    st = api->Run(
        s->session, NULL, in_names, (const OrtValue *const *)&in_tensor,
        1u, out_names, 1u, &out_tensor
    );
    api->ReleaseValue(in_tensor);
    if (st || !out_tensor) {
        release_status(api, st);
        return -5;
    }

    OrtTensorTypeAndShapeInfo *info = NULL;
    st = api->GetTensorTypeAndShape(out_tensor, &info);
    if (st || !info) {
        release_status(api, st);
        api->ReleaseValue(out_tensor);
        return -6;
    }

    size_t elem_count = 0u;
    size_t dims_count = 0u;
    (void)api->GetTensorShapeElementCount(info, &elem_count);
    (void)api->GetDimensionsCount(info, &dims_count);

    int64_t dims[8] = { 1, 1, 1, 1, 1, 1, 1, 1 };
    if (dims_count > 8u) dims_count = 8u;
    if (dims_count > 0u) {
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
    int64_t sz_shape[2]  = { 1, 2 };
    int64_t orig_sz[2]   = { orig_w, orig_h };

    OrtValue *t_img = NULL;
    OrtValue *t_sz  = NULL;
    OrtStatus *st = api->CreateTensorWithDataAsOrtValue(
        s->mem_info, (void *)(uintptr_t)img_data, (size_t)(img_len * sizeof(float)),
        img_shape, 4u, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &t_img
    );
    if (st || !t_img) {
        release_status(api, st);
        return -2;
    }

    st = api->CreateTensorWithDataAsOrtValue(
        s->mem_info, (void *)orig_sz, sizeof(orig_sz),
        sz_shape, 2u, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &t_sz
    );
    if (st || !t_sz) {
        release_status(api, st);
        api->ReleaseValue(t_img);
        return -3;
    }

    const char *in_names[2]   = { "images", "orig_target_sizes" };
    const OrtValue *inputs[2] = { t_img, t_sz };
    const char *out_names[3]  = { "labels", "boxes", "scores" };
    OrtValue *outputs[3]      = { NULL, NULL, NULL };

    st = api->Run(s->session, NULL, in_names, inputs, 2u, out_names, 3u, outputs);
    api->ReleaseValue(t_img);
    api->ReleaseValue(t_sz);
    if (st || !outputs[0] || !outputs[1] || !outputs[2]) {
        release_status(api, st);
        for (int i = 0; i < 3; i++) {
            if (outputs[i]) api->ReleaseValue(outputs[i]);
        }
        return -4;
    }

    OrtTensorTypeAndShapeInfo *info = NULL;
    size_t n_scores = 0u;
    st = api->GetTensorTypeAndShape(outputs[2], &info);
    if (!st && info) {
        (void)api->GetTensorShapeElementCount(info, &n_scores);
        api->ReleaseTensorTypeAndShapeInfo(info);
    }
    if (st) release_status(api, st);

    uint64_t n = (uint64_t)n_scores;
    if (n > max_dets) n = max_dets;

    int64_t *raw_labels = NULL;
    float   *raw_boxes  = NULL;
    float   *raw_scores = NULL;
    st = api->GetTensorMutableData(outputs[0], (void **)&raw_labels);
    if (!st) st = api->GetTensorMutableData(outputs[1], (void **)&raw_boxes);
    if (!st) st = api->GetTensorMutableData(outputs[2], (void **)&raw_scores);
    if (st || !raw_labels || !raw_boxes || !raw_scores) {
        release_status(api, st);
        for (int i = 0; i < 3; i++) api->ReleaseValue(outputs[i]);
        return -5;
    }

    memcpy(out_labels, raw_labels, (size_t)(n * sizeof(int64_t)));
    memcpy(out_boxes,  raw_boxes,  (size_t)(n * 4u * sizeof(float)));
    memcpy(out_scores, raw_scores, (size_t)(n * sizeof(float)));
    *out_count = n;

    for (int i = 0; i < 3; i++) api->ReleaseValue(outputs[i]);
    return 0;
}
