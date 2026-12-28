/*
 * mango_engine_macos.m — Mango v0.3 Native macOS Background Live-Shield Engine
 *
 * Requirements:
 *   - Compile with: -fobjc-arc -std=c17 -O2 -Wall -Wextra -Werror -Wdeprecated-declarations
 *   - Frameworks: AppKit, CoreGraphics, ScreenCaptureKit, CoreMedia, CoreVideo,
 *                 QuartzCore, Accelerate, Foundation
 *
 * Integration contract with Blood pkg/ui/mac/shell_mac.m:
 *   - NEVER calls [NSApp setDelegate:], [NSApp setMainMenu:], or [NSApp run].
 *   - Exposes a non-blocking wakeup pipe (`mango_engine_wake_fd`) so Blood's
 *     `ui.app.Runner` sleeps at 0.0% CPU via `sh.fd(...)` with zero polling timers.
 *   - All internal ObjC classes use hidden visibility so `nm -gU` exports ONLY
 *     the exact `mango_engine_*` C17 ABI symbols matching `mango_engine_linux.c`.
 */

#if !__has_feature(objc_arc)
#error "mango_engine_macos.m must be compiled with -fobjc-arc"
#endif

#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <QuartzCore/QuartzCore.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>
#import <objc/message.h>

#include <math.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "mango_engine.h"
#include "ort_shim.h"

/* ============================================================================
 * Direct Native CoreML MLModel Backend (-65 MB Malloc RAM, 2.6x Less Stage0 CPU)
 * ============================================================================
 * Loads Apple's compiled `.mlmodelc` directly from coreml_cache (auto-compiling
 * once via ORT if a fresh Mac has an empty cache, then immediately releasing ORT's
 * ~65 MB ONNX protobuf copy!). Preallocates MLMultiArray input & outputBackings
 * for 0 B/frame steady-state churn. Gracefully falls back to ORT for CPU mode.
 */

typedef struct MangoModelHandle {
    int32_t      is_coreml;
    int32_t      active_mode;
    uint64_t     ort_handle;
    void        *ml_model;     /* CFBridgingRetain(MLModel *) */
    void        *in_name;      /* CFBridgingRetain(NSString *) */
    void        *out_name;     /* CFBridgingRetain(NSString *) */
    void        *in_shape;     /* CFBridgingRetain(NSArray<NSNumber *> *) */
    void        *in_strides;   /* CFBridgingRetain(NSArray<NSNumber *> *) */
    void        *out_shape;    /* CFBridgingRetain(NSArray<NSNumber *> *) */
    void        *out_strides;  /* CFBridgingRetain(NSArray<NSNumber *> *) */
    /* Cached zero-copy MLMultiArray views directly wrapping caller's workspace float buffers
     * (-18.1 MB Malloc Large RAM AND eliminates 100% of 3-5 MB per-inference memcpy!). */
    const float *cached_in_ptr;
    float       *cached_out_ptr;
    void        *in_arr;       /* CFBridgingRetain(MLMultiArray *) */
    void        *out_arr;      /* CFBridgingRetain(MLMultiArray *) */
    void        *feat_prov;    /* CFBridgingRetain(MLDictionaryFeatureProvider *) */
    void        *pred_opts;    /* CFBridgingRetain(MLPredictionOptions *) */
    int64_t      in_d0, in_d1, in_d2, in_d3;
    int64_t      out_d0, out_d1, out_d2;
    uint64_t     out_elems;
} MangoModelHandle;

static NSArray<NSNumber *> *mango_contiguous_strides(NSArray<NSNumber *> *shape) {
    NSUInteger n = shape.count;
    NSMutableArray<NSNumber *> *st = [NSMutableArray arrayWithCapacity:n];
    for (NSUInteger i = 0; i < n; i++) [st addObject:@(1)];
    int64_t stride = 1;
    for (NSInteger i = (NSInteger)n - 1; i >= 0; i--) {
        st[(NSUInteger)i] = @(stride);
        stride *= shape[(NSUInteger)i].longLongValue;
    }
    return st;
}

/*
 * Eliminates ONNX Runtime CoreML EP's fp32 upsample_nearest_neighbor graph splits in model.mil.
 * ORT wraps YOLO's two FPN Resize ops in cast(fp16->fp32) -> upsample -> cast(fp32->fp16),
 * forcing ANE<->CPU round-trips that inflate CPU 10.7x (13.2ms -> 1.24ms), wall 2x (31ms -> 16ms),
 * and RAM 2.9x (114MB -> 40MB). Rewriting them to native ios18 fp16 upsample_nearest_neighbor
 * runs the entire model as a single unbroken ANE graph with bit-exact accuracy (434/434 verified).
 */
static NSString *mango_prepare_ane_fp16_mlmodelc(NSString *origMlcPath) {
    if (!origMlcPath) return nil;
    NSFileManager *fm = [NSFileManager defaultManager];
    NSString *parent = [origMlcPath stringByDeletingLastPathComponent];
    NSString *fusedPath = [parent stringByAppendingPathComponent:@"compiled_model_ane_fp16.mlmodelc"];
    BOOL isDir = NO;
    if ([fm fileExistsAtPath:fusedPath isDirectory:&isDir] && isDir) {
        return fusedPath;
    }

    NSString *origMilPath = [origMlcPath stringByAppendingPathComponent:@"model.mil"];
    NSError *err = nil;
    NSString *mil = [NSString stringWithContentsOfFile:origMilPath encoding:NSUTF8StringEncoding error:&err];
    if (!mil || ![mil containsString:@"upsample_nearest_neighbor"]) {
        return origMlcPath;
    }

    NSString *pattern =
        @"[ \\t]*string \\w+ = const\\(\\)\\[[^\\]]+val = string\\(\"fp32\"\\)\\];\\n"
        @"[ \\t]*tensor<fp32, \\[[^\\]]+\\]> (\\w+) = cast\\(dtype = \\w+, x = (\\w+)\\)\\[[^\\]]+\\];\\n"
        @"([ \\t]*fp32 (\\w+) = const\\(\\)\\[[^\\]]+\\];\\n)"
        @"([ \\t]*fp32 (\\w+) = const\\(\\)\\[[^\\]]+\\];\\n)"
        @"[ \\t]*tensor<fp32, (\\[[^\\]]+\\])> (\\w+) = upsample_nearest_neighbor\\(scale_factor_height = \\4, scale_factor_width = \\6, x = \\1\\)(\\[[^\\]]+\\]);\\n"
        @"[ \\t]*string \\w+ = const\\(\\)\\[[^\\]]+val = string\\(\"fp16\"\\)\\];\\n"
        @"[ \\t]*tensor<fp16, \\7> (\\w+) = cast\\(dtype = \\w+, x = \\8\\)\\[[^\\]]+\\];\\n";

    NSRegularExpression *rx = [NSRegularExpression regularExpressionWithPattern:pattern options:0 error:&err];
    if (!rx) return origMlcPath;

    NSUInteger matches = [rx numberOfMatchesInString:mil options:0 range:NSMakeRange(0, mil.length)];
    if (matches == 0u) return origMlcPath;

    NSString *fusedMil = [rx stringByReplacingMatchesInString:mil
                                                      options:0
                                                        range:NSMakeRange(0, mil.length)
                                                 withTemplate:@"$3$5            tensor<fp16, $7> $10 = upsample_nearest_neighbor(scale_factor_height = $4, scale_factor_width = $6, x = $2)$9;\n"];

    NSString *tmpPath = [parent stringByAppendingPathComponent:
        [NSString stringWithFormat:@"compiled_model_ane_fp16.tmp.%d", (int)getpid()]];
    [fm removeItemAtPath:tmpPath error:nil];
    if (![fm copyItemAtPath:origMlcPath toPath:tmpPath error:&err]) {
        return origMlcPath;
    }
    NSString *tmpMilPath = [tmpPath stringByAppendingPathComponent:@"model.mil"];
    if (![fusedMil writeToFile:tmpMilPath atomically:YES encoding:NSUTF8StringEncoding error:&err]) {
        [fm removeItemAtPath:tmpPath error:nil];
        return origMlcPath;
    }
    if (![fm moveItemAtPath:tmpPath toPath:fusedPath error:&err]) {
        [fm removeItemAtPath:tmpPath error:nil];
        if ([fm fileExistsAtPath:fusedPath isDirectory:&isDir] && isDir) {
            return fusedPath;
        }
        return origMlcPath;
    }
    return fusedPath;
}

static NSString *mango_find_compiled_mlmodelc(const char *cache_dir) {
    if (!cache_dir || !cache_dir[0]) return nil;
    NSString *base = [NSString stringWithUTF8String:cache_dir];
    NSFileManager *fm = [NSFileManager defaultManager];
    NSArray<NSString *> *subs = [fm contentsOfDirectoryAtPath:base error:nil];
    for (NSString *sub in subs) {
        NSString *cand = [[base stringByAppendingPathComponent:sub]
            stringByAppendingPathComponent:@"0_dynamic_mlprogram/model/compiled_model.mlmodelc"];
        BOOL isDir = NO;
        if ([fm fileExistsAtPath:cand isDirectory:&isDir] && isDir) {
            return mango_prepare_ane_fp16_mlmodelc(cand);
        }
    }
    return nil;
}

static uint64_t mango_backend_open(
    const char *onnx_path,
    const char *cache_dir,
    int32_t     compute_mode,
    int32_t     ort_threads
) {
    @autoreleasepool {
        if ((compute_mode == MANGO_COMPUTE_ANE || compute_mode == MANGO_COMPUTE_COREML_ALL) &&
            cache_dir && cache_dir[0]) {
            NSString *mlcPath = mango_find_compiled_mlmodelc(cache_dir);
            if (!mlcPath) {
                /* First-run auto-compile via ORT CoreML EP, then immediately drop ORT's Malloc copy */
                uint64_t tmp = ort_shim_open_ex(onnx_path, 1, compute_mode, cache_dir);
                if (tmp != 0u) {
                    ort_shim_close(tmp);
                    mlcPath = mango_find_compiled_mlmodelc(cache_dir);
                }
            }
            if (mlcPath) {
                NSError *err = nil;
                MLModelConfiguration *mcfg = [[MLModelConfiguration alloc] init];
                mcfg.computeUnits = (compute_mode == MANGO_COMPUTE_COREML_ALL)
                    ? MLComputeUnitsAll : MLComputeUnitsCPUAndNeuralEngine;
                NSURL *url = [NSURL fileURLWithPath:mlcPath isDirectory:YES];
                MLModel *ml = [MLModel modelWithContentsOfURL:url configuration:mcfg error:&err];
                if (ml) {
                    NSString *inName  = ml.modelDescription.inputDescriptionsByName.allKeys.firstObject;
                    NSString *outName = ml.modelDescription.outputDescriptionsByName.allKeys.firstObject;
                    MLFeatureDescription *inDesc  = inName  ? ml.modelDescription.inputDescriptionsByName[inName]   : nil;
                    MLFeatureDescription *outDesc = outName ? ml.modelDescription.outputDescriptionsByName[outName] : nil;
                    if (inName && outName &&
                        inDesc.multiArrayConstraint.dataType == MLMultiArrayDataTypeFloat32 &&
                        outDesc.multiArrayConstraint.dataType == MLMultiArrayDataTypeFloat32) {
                        NSArray<NSNumber *> *inShape  = inDesc.multiArrayConstraint.shape;
                        NSArray<NSNumber *> *outShape = outDesc.multiArrayConstraint.shape;
                        if (inShape.count == 4 && outShape.count >= 2 && outShape.count <= 3) {
                            NSArray<NSNumber *> *inStrides  = mango_contiguous_strides(inShape);
                            NSArray<NSNumber *> *outStrides = mango_contiguous_strides(outShape);
                            MangoModelHandle *mh = (MangoModelHandle *)calloc(1u, sizeof(MangoModelHandle));
                            if (mh) {
                                mh->is_coreml   = 1;
                                mh->active_mode = compute_mode;
                                mh->ml_model    = (void *)CFBridgingRetain(ml);
                                mh->in_name     = (void *)CFBridgingRetain(inName);
                                mh->out_name    = (void *)CFBridgingRetain(outName);
                                mh->in_shape    = (void *)CFBridgingRetain(inShape);
                                mh->in_strides  = (void *)CFBridgingRetain(inStrides);
                                mh->out_shape   = (void *)CFBridgingRetain(outShape);
                                mh->out_strides = (void *)CFBridgingRetain(outStrides);
                                mh->in_d0       = inShape[0].longLongValue;
                                mh->in_d1       = inShape[1].longLongValue;
                                mh->in_d2       = inShape[2].longLongValue;
                                mh->in_d3       = inShape[3].longLongValue;
                                mh->out_d0      = outShape[0].longLongValue;
                                mh->out_d1      = outShape[1].longLongValue;
                                mh->out_d2      = (outShape.count >= 3) ? outShape[2].longLongValue : 1;
                                mh->out_elems   = (uint64_t)(mh->out_d0 * mh->out_d1 * mh->out_d2);
                                return (uint64_t)(uintptr_t)mh;
                            }
                        }
                    }
                }
            }
        }

        /* Graceful fallback to ONNX Runtime (CPU mode or incompatible model) */
        uint64_t oh = ort_shim_open_ex(onnx_path, ort_threads, compute_mode, cache_dir);
        if (oh == 0u) return 0u;
        MangoModelHandle *mh = (MangoModelHandle *)calloc(1u, sizeof(MangoModelHandle));
        if (!mh) {
            ort_shim_close(oh);
            return 0u;
        }
        mh->is_coreml   = 0;
        mh->ort_handle  = oh;
        mh->active_mode = ort_shim_active_mode(oh);
        return (uint64_t)(uintptr_t)mh;
    }
}

static void mango_backend_close(uint64_t h) {
    if (h == 0u) return;
    @autoreleasepool {
        MangoModelHandle *mh = (MangoModelHandle *)(uintptr_t)h;
        if (mh->is_coreml) {
            if (mh->pred_opts)   CFRelease(mh->pred_opts);
            if (mh->feat_prov)   CFRelease(mh->feat_prov);
            if (mh->out_arr)     CFRelease(mh->out_arr);
            if (mh->in_arr)      CFRelease(mh->in_arr);
            if (mh->out_strides) CFRelease(mh->out_strides);
            if (mh->out_shape)   CFRelease(mh->out_shape);
            if (mh->in_strides)  CFRelease(mh->in_strides);
            if (mh->in_shape)    CFRelease(mh->in_shape);
            if (mh->out_name)    CFRelease(mh->out_name);
            if (mh->in_name)     CFRelease(mh->in_name);
            if (mh->ml_model)    CFRelease(mh->ml_model);
        } else if (mh->ort_handle) {
            ort_shim_close(mh->ort_handle);
        }
        free(mh);
    }
}

static int32_t mango_backend_active_mode(uint64_t h) {
    if (h == 0u) return -1;
    MangoModelHandle *mh = (MangoModelHandle *)(uintptr_t)h;
    return mh->active_mode;
}

static int32_t mango_backend_run_f32(
    uint64_t h,
    const float *in_data,
    uint64_t in_len,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    float *out_data,
    uint64_t out_cap,
    uint64_t *out_len,
    int64_t *out_d0, int64_t *out_d1, int64_t *out_d2
) {
    if (h == 0u || !in_data || !out_data || !out_len || !out_d0 || !out_d1 || !out_d2) return -1;
    MangoModelHandle *mh = (MangoModelHandle *)(uintptr_t)h;
    if (!mh->is_coreml) {
        return ort_shim_run_f32(
            mh->ort_handle, in_data, in_len, d0, d1, d2, d3,
            out_data, out_cap, out_len, out_d0, out_d1, out_d2
        );
    }
    if (d0 != mh->in_d0 || d1 != mh->in_d1 || d2 != mh->in_d2 || d3 != mh->in_d3 ||
        mh->out_elems > out_cap ||
        in_len < (uint64_t)(d0 * d1 * d2 * d3)) {
        return -7;
    }
    @autoreleasepool {
        NSError *err = nil;
        MLModel *ml = (__bridge MLModel *)mh->ml_model;
        if (mh->cached_in_ptr != in_data || !mh->feat_prov) {
            NSString *inName = (__bridge NSString *)mh->in_name;
            NSArray<NSNumber *> *inShape   = (__bridge NSArray<NSNumber *> *)mh->in_shape;
            NSArray<NSNumber *> *inStrides = (__bridge NSArray<NSNumber *> *)mh->in_strides;
            MLMultiArray *inArr = [[MLMultiArray alloc]
                initWithDataPointer:(void *)(uintptr_t)in_data
                              shape:inShape
                           dataType:MLMultiArrayDataTypeFloat32
                            strides:inStrides
                        deallocator:^(void *bytes) { (void)bytes; }
                              error:&err];
            MLDictionaryFeatureProvider *fp = inArr
                ? [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{inName: inArr} error:&err]
                : nil;
            if (!inArr || !fp) return -4;
            if (mh->feat_prov) CFRelease(mh->feat_prov);
            if (mh->in_arr)    CFRelease(mh->in_arr);
            mh->in_arr        = (void *)CFBridgingRetain(inArr);
            mh->feat_prov     = (void *)CFBridgingRetain(fp);
            mh->cached_in_ptr = in_data;
        }
        if (mh->cached_out_ptr != out_data || !mh->pred_opts) {
            NSString *outName = (__bridge NSString *)mh->out_name;
            NSArray<NSNumber *> *outShape   = (__bridge NSArray<NSNumber *> *)mh->out_shape;
            NSArray<NSNumber *> *outStrides = (__bridge NSArray<NSNumber *> *)mh->out_strides;
            MLMultiArray *outArr = [[MLMultiArray alloc]
                initWithDataPointer:(void *)out_data
                              shape:outShape
                           dataType:MLMultiArrayDataTypeFloat32
                            strides:outStrides
                        deallocator:^(void *bytes) { (void)bytes; }
                              error:&err];
            if (!outArr) return -4;
            MLPredictionOptions *opts = [[MLPredictionOptions alloc] init];
            opts.outputBackings = @{outName: outArr};
            if (mh->pred_opts) CFRelease(mh->pred_opts);
            if (mh->out_arr)   CFRelease(mh->out_arr);
            mh->out_arr        = (void *)CFBridgingRetain(outArr);
            mh->pred_opts      = (void *)CFBridgingRetain(opts);
            mh->cached_out_ptr = out_data;
        }

        MLDictionaryFeatureProvider *fp = (__bridge MLDictionaryFeatureProvider *)mh->feat_prov;
        MLPredictionOptions *opts       = (__bridge MLPredictionOptions *)mh->pred_opts;
        id<MLFeatureProvider> res = [ml predictionFromFeatures:fp options:opts error:&err];
        if (!res || err) return -5;

        *out_len = mh->out_elems;
        *out_d0  = mh->out_d0;
        *out_d1  = mh->out_d1;
        *out_d2  = mh->out_d2;
        return 0;
    }
}

#define MANGO_USE_COREML_DIRECT 1
#include "mango_pipeline_internal.h"
#include "scroll_tracker.h"

/* ============================================================================
 * Main-Thread Dispatch Helpers (Track A/B NEVER sync to main -> zero deadlocks)
 * ============================================================================ */

static void mango_run_main_sync(dispatch_block_t block) {
    if (!block) return;
    if ([NSThread isMainThread]) {
        block();
    } else {
        dispatch_sync(dispatch_get_main_queue(), block);
    }
}

static void mango_run_main_async(dispatch_block_t block) {
    if (!block) return;
    if ([NSThread isMainThread]) {
        block();
    } else {
        dispatch_async(dispatch_get_main_queue(), block);
    }
}

static float mango_smoothstepf(float e0, float e1, float x) {
    if (e1 <= e0) return (x < e0) ? 0.0f : 1.0f;
    float t = mango_clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

/* ============================================================================
 * Cached Feathered Superellipse / Oval Masks & Cached Overlay Alpha Mask Baker
 * ============================================================================ */

static CGImageRef mango_make_gray_mask(float p_exp, float inner_r, float outer_r) {
    const size_t N = 128u;
    uint8_t *buf = (uint8_t *)malloc(N * N);
    if (!buf) return NULL;
    for (size_t y = 0u; y < N; y++) {
        float ny = ((((float)y + 0.5f) / (float)N) * 2.0f - 1.0f) * outer_r;
        float ay = fabsf(ny);
        for (size_t x = 0u; x < N; x++) {
            float nx = ((((float)x + 0.5f) / (float)N) * 2.0f - 1.0f) * outer_r;
            float ax = fabsf(nx);
            float d = (p_exp == 2.0f)
                ? sqrtf(ax * ax + ay * ay)
                : cbrtf(ax * ax * ax + ay * ay * ay);
            float a = 1.0f - mango_smoothstepf(inner_r, outer_r, d);
            buf[y * N + x] = (uint8_t)lrintf(mango_clampf(a, 0.0f, 1.0f) * 255.0f);
        }
    }
    CFDataRef data = CFDataCreate(kCFAllocatorDefault, buf, (CFIndex)(N * N));
    free(buf);
    if (!data) return NULL;
    CGDataProviderRef prov = CGDataProviderCreateWithCFData(data);
    CFRelease(data);
    if (!prov) return NULL;
    CGColorSpaceRef gray = CGColorSpaceCreateDeviceGray();
    CGImageRef img = CGImageCreate(
        N, N, 8u, 8u, N, gray, (CGBitmapInfo)kCGImageAlphaNone,
        prov, NULL, true, kCGRenderingIntentDefault
    );
    CGColorSpaceRelease(gray);
    CGDataProviderRelease(prov);
    return img;
}

static CGImageRef mango_region_mask_img(void) {
    static CGImageRef s_mask = NULL;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        s_mask = mango_make_gray_mask(3.0f, 0.78f, 1.15f);
    });
    return s_mask;
}

static CGImageRef mango_bubble_mask_img(void) {
    static CGImageRef s_mask = NULL;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        s_mask = mango_make_gray_mask(3.0f, 0.88f, 1.06f);
    });
    return s_mask;
}

static CGImageRef mango_face_mask_img(void) {
    static CGImageRef s_mask = NULL;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        s_mask = mango_make_gray_mask(2.0f, 0.82f, 1.05f);
    });
    return s_mask;
}

static CGRect mango_expanded_patch_rect(
    const ScrollBox *b,
    float padding_px,
    float feather_px,
    float sx,
    float sy
) {
    float x1 = b->x1 - padding_px;
    float y1 = b->y1 - padding_px;
    float x2 = b->x2 + padding_px;
    float y2 = b->y2 + padding_px;
    float cx = 0.5f * (x1 + x2);
    float cy = 0.5f * (y1 + y2);
    float feather_scale = 1.0f + mango_clampf(feather_px / 80.0f, 0.0f, 0.35f);
    float rx = fmaxf(8.0f, (x2 - x1) * 0.54f) * feather_scale;
    float ry = fmaxf(8.0f, (y2 - y1) * 0.54f) * feather_scale;
    return CGRectMake(
        (CGFloat)((cx - rx) * sx),
        (CGFloat)((cy - ry) * sy),
        (CGFloat)(rx * 2.0f * sx),
        (CGFloat)(ry * 2.0f * sy)
    );
}

/*
 * Bakes ONE lightweight half-resolution kCGImageAlphaOnly mask bitmap (~256 KB at 1280x800)
 * containing all feathered p=3 superellipse explicit patches with DestinationOut cutouts for
 * speech bubbles, dialogue text, and character faces.
 *
 * Rendered ONCE per detection update; every subsequent 120 Hz scroll frame translates this
 * mask via CATransform3DMakeTranslation(dx, dy, 0) with ZERO redraws and ZERO uploads!
 */
/* Double-buffered persistent alpha mask scratch (owned serially by g_capture_q; avoids CGImage CoW) */
static uint8_t *g_mask_scratch[2]     = { NULL, NULL };
static size_t   g_mask_scratch_cap[2] = { 0u, 0u };
static uint32_t g_mask_scratch_idx    = 0u;

/* Optional zero-overhead benchmark trace (MANGO_BENCH_TRACE JSONL) */
static pthread_mutex_t  g_trace_mu      = PTHREAD_MUTEX_INITIALIZER;
static FILE            *g_trace_fp      = NULL;
static _Atomic int32_t  g_trace_enabled = 0;

/* Shared vsync-locked scroll sync state (os_unfair_lock, zero main_q flooding) */
typedef struct MangoScrollSyncState {
    double   sample_time_s;
    float    meas_cum_dx;
    float    meas_cum_dy;
    float    mask_base_dx;
    float    mask_base_dy;
    float    vel_x;
    float    vel_y;
    float    acc_x;
    float    acc_y;
    uint32_t img_w;
    uint32_t img_h;
    uint32_t active_regions;
    uint64_t mask_gen;
    int32_t  dirty;
} MangoScrollSyncState;

static os_unfair_lock       g_sync_lock = OS_UNFAIR_LOCK_INIT;
static MangoScrollSyncState g_sync_state;
static _Atomic int32_t      g_dl_active = 0;

/* Anti-App-Nap activity token: held ONLY while actively scrolling or DisplayLink running (0% idle CPU!) */
static pthread_mutex_t      g_act_mu         = PTHREAD_MUTEX_INITIALIZER;
static id<NSObject>         g_perf_token     = nil;
static _Atomic int32_t      g_scroll_active  = 0;
static _Atomic uint64_t     g_scroll_act_gen = 0u;

static void mango_reconcile_perf_activity(void) {
    BOOL need = (atomic_load_explicit(&g_dl_active, memory_order_acquire) != 0 ||
                 atomic_load_explicit(&g_scroll_active, memory_order_acquire) != 0);
    pthread_mutex_lock(&g_act_mu);
    if (need && !g_perf_token) {
        g_perf_token = [[NSProcessInfo processInfo]
            beginActivityWithOptions:(NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical)
                              reason:@"Mango live scroll-locked shield"];
    } else if (!need && g_perf_token) {
        id<NSObject> tok = g_perf_token;
        g_perf_token = nil;
        [[NSProcessInfo processInfo] endActivity:tok];
    }
    pthread_mutex_unlock(&g_act_mu);
}

static void mango_bump_scroll_activity(void) {
    uint64_t gen = atomic_fetch_add_explicit(&g_scroll_act_gen, 1uLL, memory_order_acq_rel) + 1uLL;
    int32_t prev = atomic_exchange_explicit(&g_scroll_active, 1, memory_order_acq_rel);
    if (!prev) {
        mango_reconcile_perf_activity();
    }
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 350 * NSEC_PER_MSEC),
                   dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        if (atomic_load_explicit(&g_scroll_act_gen, memory_order_acquire) == gen) {
            atomic_store_explicit(&g_scroll_active, 0, memory_order_release);
            mango_reconcile_perf_activity();
        }
    });
}

static void mango_clear_perf_activity(void) {
    atomic_fetch_add_explicit(&g_scroll_act_gen, 1uLL, memory_order_acq_rel);
    atomic_store_explicit(&g_scroll_active, 0, memory_order_release);
    atomic_store_explicit(&g_dl_active, 0, memory_order_release);
    mango_reconcile_perf_activity();
}

static void mango_trace_frame(
    double t_s, double pts_s, uint64_t track_us,
    float cum_dy, float vy, float conf,
    int32_t cut, int32_t trigger, uint64_t active
) {
    if (!atomic_load_explicit(&g_trace_enabled, memory_order_relaxed)) return;
    pthread_mutex_lock(&g_trace_mu);
    if (g_trace_fp) {
        fprintf(g_trace_fp,
                "{\"ev\":\"frame\",\"t_s\":%.6f,\"pts_s\":%.6f,\"track_us\":%llu,"
                "\"cum_dy\":%.2f,\"vy\":%.2f,\"conf\":%.3f,\"cut\":%d,\"trigger\":%d,\"active\":%llu}\n",
                t_s, pts_s, (unsigned long long)track_us,
                cum_dy, vy, conf, cut, trigger, (unsigned long long)active);
    }
    pthread_mutex_unlock(&g_trace_mu);
}

static void mango_trace_infer(
    double t_s, double snap_pts_s, uint64_t infer_ms, double e2e_ms,
    uint32_t exp_cnt, uint32_t sh_cnt, int32_t gate_skip, float inflight_dy,
    uint32_t s0_us, uint32_t s1_us, uint32_t s1b_us, uint32_t s2_us
) {
    if (!atomic_load_explicit(&g_trace_enabled, memory_order_relaxed)) return;
    pthread_mutex_lock(&g_trace_mu);
    if (g_trace_fp) {
        fprintf(g_trace_fp,
                "{\"ev\":\"infer\",\"t_s\":%.6f,\"snap_pts_s\":%.6f,\"infer_ms\":%llu,"
                "\"e2e_ms\":%.2f,\"exp\":%u,\"sh\":%u,\"gate_skip\":%d,\"inflight_dy\":%.2f,"
                "\"s0_ms\":%.2f,\"s1_ms\":%.2f,\"s1b_ms\":%.2f,\"s2_ms\":%.2f}\n",
                t_s, snap_pts_s, (unsigned long long)infer_ms,
                e2e_ms, exp_cnt, sh_cnt, gate_skip, inflight_dy,
                s0_us * 1e-3, s1_us * 1e-3, s1b_us * 1e-3, s2_us * 1e-3);
    }
    pthread_mutex_unlock(&g_trace_mu);
}

static void mango_trace_vsync(
    double t_s, double target_s, uint64_t main_us,
    float meas_dy, float pred_dy, float disp_dy, uint32_t active
) {
    if (!atomic_load_explicit(&g_trace_enabled, memory_order_relaxed)) return;
    pthread_mutex_lock(&g_trace_mu);
    if (g_trace_fp) {
        fprintf(g_trace_fp,
                "{\"ev\":\"vsync\",\"t_s\":%.6f,\"target_s\":%.6f,\"main_us\":%llu,"
                "\"meas_dy\":%.2f,\"pred_dy\":%.2f,\"disp_dy\":%.2f,\"active\":%u}\n",
                t_s, target_s, (unsigned long long)main_us,
                meas_dy, pred_dy, disp_dy, active);
    }
    pthread_mutex_unlock(&g_trace_mu);
}

static CGImageRef mango_bake_alpha_mask(
    uint32_t img_w,
    uint32_t img_h,
    const ScrollBox *regions,
    uint32_t region_count,
    const ScrollBox *shields,
    uint32_t shield_count,
    float padding_px,
    float feather_px
) {
    if (img_w == 0u || img_h == 0u || region_count == 0u || !regions) return NULL;
    uint32_t mw = (img_w + 1u) / 2u;
    uint32_t mh = (img_h + 1u) / 2u;
    if (mw < 16u) mw = 16u;
    if (mh < 16u) mh = 16u;

    size_t needed = (size_t)mw * (size_t)mh;
    uint32_t slot = g_mask_scratch_idx & 1u;
    g_mask_scratch_idx ^= 1u;
    if (!g_mask_scratch[slot] || g_mask_scratch_cap[slot] < needed) {
        uint8_t *nb = (uint8_t *)malloc(needed);
        if (!nb) return NULL;
        free(g_mask_scratch[slot]);
        g_mask_scratch[slot] = nb;
        g_mask_scratch_cap[slot] = needed;
    }
    memset(g_mask_scratch[slot], 0, needed);

    CGContextRef ctx = CGBitmapContextCreate(
        g_mask_scratch[slot], (size_t)mw, (size_t)mh, 8u, (size_t)mw, NULL, (CGBitmapInfo)kCGImageAlphaOnly
    );
    if (!ctx) return NULL;

    /* Flip to top-left origin matching image pixels and flipped CALayer */
    CGContextTranslateCTM(ctx, 0.0, (CGFloat)mh);
    CGContextScaleCTM(ctx, 1.0, -1.0);
    CGContextClearRect(ctx, CGRectMake(0.0, 0.0, (CGFloat)mw, (CGFloat)mh));

    float sx = (float)mw / (float)img_w;
    float sy = (float)mh / (float)img_h;
    CGImageRef regMask = mango_region_mask_img();
    CGImageRef bubMask = mango_bubble_mask_img();
    CGImageRef facMask = mango_face_mask_img();

    /* 1. Paint opaque feathered superellipse patches */
    CGContextSetAlpha(ctx, 1.0);
    for (uint32_t i = 0u; i < region_count; i++) {
        if (regions[i].x2 <= regions[i].x1 || regions[i].y2 <= regions[i].y1) continue;
        CGRect pr = mango_expanded_patch_rect(&regions[i], padding_px, feather_px, sx, sy);
        CGContextSaveGState(ctx);
        if (regMask) {
            CGContextClipToMask(ctx, pr, regMask);
        } else {
            CGContextClipToRect(ctx, pr);
        }
        CGContextFillRect(ctx, pr);
        CGContextRestoreGState(ctx);
    }

    /* 2. Punch out keep-clear shields (speech bubbles, text, faces) via DestinationOut */
    if (shield_count > 0u && shields) {
        CGContextSaveGState(ctx);
        CGContextSetBlendMode(ctx, kCGBlendModeDestinationOut);
        for (uint32_t s = 0u; s < shield_count; s++) {
            const ScrollBox *sb = &shields[s];
            if (sb->x2 <= sb->x1 || sb->y2 <= sb->y1) continue;
            if (sb->kind == MANGO_SHIELD_KIND_BUBBLE) {
                float cx = 0.5f * (sb->x1 + sb->x2);
                float cy = 0.5f * (sb->y1 + sb->y2);
                float rx = fmaxf(6.0f, (sb->x2 - sb->x1) * 0.50f + 4.0f) * 1.06f;
                float ry = fmaxf(6.0f, (sb->y2 - sb->y1) * 0.50f + 4.0f) * 1.06f;
                CGRect br = CGRectMake((CGFloat)((cx - rx) * sx), (CGFloat)((cy - ry) * sy),
                                       (CGFloat)(rx * 2.0f * sx), (CGFloat)(ry * 2.0f * sy));
                CGContextSaveGState(ctx);
                if (bubMask) {
                    CGContextClipToMask(ctx, br, bubMask);
                    CGContextFillRect(ctx, br);
                } else {
                    CGContextFillEllipseInRect(ctx, br);
                }
                CGContextRestoreGState(ctx);
            } else if (sb->kind == MANGO_SHIELD_KIND_FACE) {
                float cx = 0.5f * (sb->x1 + sb->x2);
                float cy = 0.5f * (sb->y1 + sb->y2);
                float rx = fmaxf(6.0f, (sb->x2 - sb->x1) * 0.44f) * 1.05f;
                float ry = fmaxf(6.0f, (sb->y2 - sb->y1) * 0.44f) * 1.05f;
                CGRect fr = CGRectMake((CGFloat)((cx - rx) * sx), (CGFloat)((cy - ry) * sy),
                                       (CGFloat)(rx * 2.0f * sx), (CGFloat)(ry * 2.0f * sy));
                CGContextSaveGState(ctx);
                if (facMask) {
                    CGContextClipToMask(ctx, fr, facMask);
                    CGContextFillRect(ctx, fr);
                } else {
                    CGContextFillEllipseInRect(ctx, fr);
                }
                CGContextRestoreGState(ctx);
            } else {
                /* MANGO_SHIELD_KIND_TEXT: padded rounded rect */
                float pad = 6.0f;
                CGRect tr = CGRectMake(
                    (CGFloat)((sb->x1 - pad) * sx),
                    (CGFloat)((sb->y1 - pad) * sy),
                    (CGFloat)(((sb->x2 - sb->x1) + pad * 2.0f) * sx),
                    (CGFloat)(((sb->y2 - sb->y1) + pad * 2.0f) * sy)
                );
                CGFloat rad = fmin(4.0, 0.25 * fmin(tr.size.width, tr.size.height));
                CGPathRef path = CGPathCreateWithRoundedRect(tr, rad, rad, NULL);
                if (path) {
                    CGContextAddPath(ctx, path);
                    CGContextFillPath(ctx);
                    CGPathRelease(path);
                }
            }
        }
        CGContextRestoreGState(ctx);
    }

    CGImageRef maskImg = CGBitmapContextCreateImage(ctx);
    CGContextRelease(ctx);
    return maskImg;
}

/* Optional lightweight debug box overlay baked once per detection update */
static CGImageRef mango_bake_debug_image(
    uint32_t img_w,
    uint32_t img_h,
    const ScrollBox *regions,
    uint32_t region_count,
    const ScrollBox *shields,
    uint32_t shield_count
) {
    if (img_w == 0u || img_h == 0u) return NULL;
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    CGBitmapInfo bi = (CGBitmapInfo)(kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    CGContextRef ctx = CGBitmapContextCreate(
        NULL, (size_t)img_w, (size_t)img_h, 8u, (size_t)img_w * 4u, cs, bi
    );
    CGColorSpaceRelease(cs);
    if (!ctx) return NULL;

    CGContextTranslateCTM(ctx, 0.0, (CGFloat)img_h);
    CGContextScaleCTM(ctx, 1.0, -1.0);
    CGContextClearRect(ctx, CGRectMake(0.0, 0.0, (CGFloat)img_w, (CGFloat)img_h));

    CGContextSetLineWidth(ctx, 2.0);
    const CGFloat dash[2] = { 6.0, 4.0 };
    CGContextSetLineDash(ctx, 0.0, dash, 2u);
    CGContextSetRGBStrokeColor(ctx, 1.0, 0.24, 0.34, 0.92);
    for (uint32_t i = 0u; i < region_count; i++) {
        CGRect r = CGRectMake(
            (CGFloat)regions[i].x1, (CGFloat)regions[i].y1,
            (CGFloat)(regions[i].x2 - regions[i].x1),
            (CGFloat)(regions[i].y2 - regions[i].y1)
        );
        CGContextStrokeRect(ctx, r);
    }

    CGContextSetLineDash(ctx, 0.0, NULL, 0u);
    for (uint32_t s = 0u; s < shield_count; s++) {
        CGRect r = CGRectMake(
            (CGFloat)shields[s].x1, (CGFloat)shields[s].y1,
            (CGFloat)(shields[s].x2 - shields[s].x1),
            (CGFloat)(shields[s].y2 - shields[s].y1)
        );
        if (shields[s].kind == MANGO_SHIELD_KIND_BUBBLE) {
            CGContextSetRGBStrokeColor(ctx, 0.10, 0.85, 0.95, 0.90);
            CGContextStrokeEllipseInRect(ctx, r);
        } else if (shields[s].kind == MANGO_SHIELD_KIND_FACE) {
            CGContextSetRGBStrokeColor(ctx, 1.0, 0.78, 0.15, 0.90);
            CGContextStrokeEllipseInRect(ctx, r);
        } else {
            CGContextSetRGBStrokeColor(ctx, 0.20, 0.92, 0.45, 0.90);
            CGContextStrokeRect(ctx, r);
        }
    }

    CGImageRef dbg = CGBitmapContextCreateImage(ctx);
    CGContextRelease(ctx);
    return dbg;
}

/*
 * Fast Pixel Mosaic (<0.05 ms): crops ONLY the tiny explicit bounding boxes from BGRA
 * at 1/mosaic_block resolution directly into a tiny CGImage rendered with kCAFilterNearest.
 */
static CGImageRef mango_make_mosaic_roi_cgimage(
    const uint8_t *bgra,
    uint32_t img_w,
    uint32_t img_h,
    uint32_t stride,
    CGRect roi_px,
    int32_t mosaic_block
) {
    if (!bgra || img_w == 0u || img_h == 0u) return NULL;
    int32_t x0 = (int32_t)floor(roi_px.origin.x);
    int32_t y0 = (int32_t)floor(roi_px.origin.y);
    int32_t x1 = (int32_t)ceil(roi_px.origin.x + roi_px.size.width);
    int32_t y1 = (int32_t)ceil(roi_px.origin.y + roi_px.size.height);
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > (int32_t)img_w) x1 = (int32_t)img_w;
    if (y1 > (int32_t)img_h) y1 = (int32_t)img_h;
    if (x1 <= x0 || y1 <= y0) return NULL;

    uint32_t rw = (uint32_t)(x1 - x0);
    uint32_t rh = (uint32_t)(y1 - y0);
    uint32_t blk = (uint32_t)mango_clampi(mosaic_block, 4, 48);
    uint32_t mw = (rw + blk - 1u) / blk;
    uint32_t mh = (rh + blk - 1u) / blk;
    if (mw < 2u) mw = 2u;
    if (mh < 2u) mh = 2u;
    if (mw > 128u) mw = 128u;
    if (mh > 128u) mh = 128u;

    size_t out_bytes = (size_t)mw * (size_t)mh * 4u;
    uint8_t *pix = (uint8_t *)malloc(out_bytes);
    if (!pix) return NULL;

    for (uint32_t my = 0u; my < mh; my++) {
        uint32_t sy0 = (uint32_t)y0 + (my * rh) / mh;
        uint32_t sy1 = (uint32_t)y0 + ((my + 1u) * rh) / mh;
        if (sy1 <= sy0) sy1 = sy0 + 1u;
        if (sy1 > (uint32_t)y1) sy1 = (uint32_t)y1;
        /* Subsample stride 2 inside each block for ultra-fast averaging */
        uint32_t ystep = ((sy1 - sy0) > 4u) ? 2u : 1u;

        for (uint32_t mx = 0u; mx < mw; mx++) {
            uint32_t sx0 = (uint32_t)x0 + (mx * rw) / mw;
            uint32_t sx1 = (uint32_t)x0 + ((mx + 1u) * rw) / mw;
            if (sx1 <= sx0) sx1 = sx0 + 1u;
            if (sx1 > (uint32_t)x1) sx1 = (uint32_t)x1;
            uint32_t xstep = ((sx1 - sx0) > 4u) ? 2u : 1u;

            uint32_t sb = 0u, sg = 0u, sr = 0u, cnt = 0u;
            for (uint32_t sy = sy0; sy < sy1; sy += ystep) {
                const uint8_t *row = bgra + (size_t)sy * (size_t)stride;
                for (uint32_t sx = sx0; sx < sx1; sx += xstep) {
                    const uint8_t *p = row + (size_t)sx * 4u;
                    sb += p[0];
                    sg += p[1];
                    sr += p[2];
                    cnt++;
                }
            }
            if (cnt == 0u) cnt = 1u;
            uint8_t *dp = pix + ((size_t)my * (size_t)mw + (size_t)mx) * 4u;
            dp[0] = (uint8_t)(sb / cnt);
            dp[1] = (uint8_t)(sg / cnt);
            dp[2] = (uint8_t)(sr / cnt);
            dp[3] = 255u;
        }
    }

    CFDataRef data = CFDataCreate(kCFAllocatorDefault, pix, (CFIndex)out_bytes);
    free(pix);
    if (!data) return NULL;
    CGDataProviderRef prov = CGDataProviderCreateWithCFData(data);
    CFRelease(data);
    if (!prov) return NULL;
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    CGBitmapInfo bi = (CGBitmapInfo)(kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little);
    CGImageRef img = CGImageCreate(
        (size_t)mw, (size_t)mh, 8u, 32u, (size_t)mw * 4u,
        cs, bi, prov, NULL, false, kCGRenderingIntentDefault
    );
    CGColorSpaceRelease(cs);
    CGDataProviderRelease(prov);
    return img;
}

/* ============================================================================
 * Live GPU Overlay Window & CABackdropLayer Controller (Hidden ObjC Visibility)
 * ============================================================================ */

__attribute__((visibility("hidden")))
@interface MangoMosaicPatch : NSObject {
@public
    CGRect     _rectNorm; /* [0..1] normalized coordinates in full viewport */
    CGImageRef _image;
}
@end

@implementation MangoMosaicPatch
- (void)dealloc {
    if (_image) CGImageRelease(_image);
}
@end

__attribute__((visibility("hidden")))
@interface MangoOverlayRenderPayload : NSObject {
@public
    uint64_t          _engineGen;
    CGDirectDisplayID _displayID;
    uint32_t          _imgW;
    uint32_t          _imgH;
    uint32_t          _regionCount;
    float             _contentTopRatio;
    float             _contentBotRatio;
    int32_t           _styleMode;
    int32_t           _blurRadius;
    float             _dimOpacity;
    int32_t           _debugBoxes;
    CGImageRef        _maskImage;
    CGImageRef        _debugImage;
    NSArray<MangoMosaicPatch *> *_mosaicPatches;
}
@end

@implementation MangoOverlayRenderPayload
- (void)dealloc {
    if (_maskImage)  CGImageRelease(_maskImage);
    if (_debugImage) CGImageRelease(_debugImage);
}
@end

__attribute__((visibility("hidden")))
@interface MangoOverlayWindow : NSWindow
@end

@implementation MangoOverlayWindow
- (BOOL)canBecomeKeyWindow  { return NO; }
- (BOOL)canBecomeMainWindow { return NO; }
@end

__attribute__((visibility("hidden")))
@interface MangoOverlayView : NSView
@end

@implementation MangoOverlayView
- (BOOL)isFlipped { return YES; }
- (BOOL)isOpaque  { return NO; }
- (NSView *)hitTest:(NSPoint)point {
    (void)point;
    return nil;
}
@end

__attribute__((visibility("hidden")))
@interface MangoOverlayController : NSObject {
@public
    MangoOverlayWindow  *_window;
    MangoOverlayView    *_rootView;
    CALayer             *_clipLayer;
    CALayer             *_backdropHostLayer;
    CALayer             *_backdropLayer;
    NSVisualEffectView  *_fallbackVEV;
    CALayer             *_tintLayer;
    CALayer             *_backdropMaskLayer;
    CALayer             *_fallbackMaskLayer;
    CALayer             *_mosaicHostLayer;
    CALayer             *_mosaicMaskLayer;
    NSMutableArray<CALayer *> *_mosaicPool;
    CALayer             *_debugLayer;

    BOOL                 _hasCABackdropLayer;
    BOOL                 _hasRealGaussianCAFilter;
    id                   _gaussianFilter;
    int32_t              _activeStyle;
    float                _lastBlurRadius;
    float                _contentTopPt;
    float                _contentBotPt;
    CGSize               _viewSize;

    CADisplayLink       *_displayLink;
    float                _dispCumDx;
    float                _dispCumDy;
    CGFloat              _lastCommitDxPt;
    CGFloat              _lastCommitDyPt;
    BOOL                 _hasCommittedTransform;
    double               _lastLinkTime;
    uint64_t             _lastAppliedMaskGen;
    double               _idleSinceTime;
}
- (void)ensureWindowForDisplay:(CGDirectDisplayID)dispID;
- (void)applyPayload:(MangoOverlayRenderPayload *)payload;
- (void)wakeDisplayLink;
- (void)pauseDisplayLink;
- (void)clearOverlay;
- (void)shutdownOverlay;
@end

static NSScreen *mango_screen_for_display_id(CGDirectDisplayID disp_id) {
    if (disp_id != 0) {
        for (NSScreen *scr in [NSScreen screens]) {
            NSNumber *num = scr.deviceDescription[@"NSScreenNumber"];
            if (num && (CGDirectDisplayID)[num unsignedIntValue] == disp_id) {
                return scr;
            }
        }
    }
    return [NSScreen mainScreen] ?: [[NSScreen screens] firstObject];
}

@implementation MangoOverlayController

- (instancetype)init {
    self = [super init];
    if (!self) return nil;
    _mosaicPool = [NSMutableArray arrayWithCapacity:MANGO_MAX_EXPLICIT];
    _activeStyle = MANGO_STYLE_GAUSSIAN;
    _lastBlurRadius = -1.0f;
    return self;
}

- (void)setupLayersForSize:(CGSize)sz {
    _viewSize = sz;
    CGRect full = CGRectMake(0.0, 0.0, sz.width, sz.height);

    if (!_clipLayer) {
        _clipLayer = [CALayer layer];
        _clipLayer.geometryFlipped = YES;
        _clipLayer.masksToBounds = YES;
        _clipLayer.contentsScale = 1.0;
        _clipLayer.frame = full;
        [_rootView.layer addSublayer:_clipLayer];

        Class bdlCls = NSClassFromString(@"CABackdropLayer");
        Class cafCls = NSClassFromString(@"CAFilter");
        SEL filterWithTypeSel = NSSelectorFromString(@"filterWithType:");
        SEL inputKeysSel      = NSSelectorFromString(@"inputKeys");

        _hasCABackdropLayer = (bdlCls != Nil);
        _hasRealGaussianCAFilter = NO;

        if (_hasCABackdropLayer && cafCls && [cafCls respondsToSelector:filterWithTypeSel]) {
            id (*msgFilter)(id, SEL, NSString *) = (id (*)(id, SEL, NSString *))objc_msgSend;
            id blurFilter = msgFilter(cafCls, filterWithTypeSel, @"gaussianBlur");
            if (blurFilter && [blurFilter respondsToSelector:inputKeysSel]) {
                id (*msgKeys)(id, SEL) = (id (*)(id, SEL))objc_msgSend;
                NSArray *keys = msgKeys(blurFilter, inputKeysSel);
                if ([keys isKindOfClass:[NSArray class]] && [keys containsObject:@"inputRadius"]) {
                    _hasRealGaussianCAFilter = YES;
                    [blurFilter setValue:@(22.0f) forKey:@"inputRadius"];
                    [blurFilter setValue:@YES forKey:@"inputNormalizeEdges"];
                    _gaussianFilter = blurFilter;
                }
            }
        }

        _backdropHostLayer = [CALayer layer];
        _backdropHostLayer.geometryFlipped = YES;
        _backdropHostLayer.contentsScale = 1.0;
        _backdropHostLayer.frame = full;

        if (_hasCABackdropLayer && _hasRealGaussianCAFilter) {
            CALayer *bdl = (CALayer *)[[bdlCls alloc] init];
            bdl.frame = full;
            bdl.contentsScale = 1.0;
            if ([bdl respondsToSelector:NSSelectorFromString(@"setWindowServerAware:")]) {
                [bdl setValue:@YES forKey:@"windowServerAware"];
            }
            if ([bdl respondsToSelector:NSSelectorFromString(@"setScale:")]) {
                [bdl setValue:@(0.25) forKey:@"scale"];
            }
            if ([bdl respondsToSelector:NSSelectorFromString(@"setGroupName:")]) {
                [bdl setValue:@"mango.shield.live" forKey:@"groupName"];
            }
            bdl.filters = @[_gaussianFilter];
            _backdropLayer = bdl;
            [_backdropHostLayer addSublayer:_backdropLayer];
        } else {
            /* Graceful fallback to NSVisualEffectView if CABackdropLayer is ever absent */
            NSVisualEffectView *vev = [[NSVisualEffectView alloc] initWithFrame:NSRectFromCGRect(full)];
            vev.blendingMode = NSVisualEffectBlendingModeBehindWindow;
            vev.material = NSVisualEffectMaterialHUDWindow;
            vev.state = NSVisualEffectStateActive;
            vev.wantsLayer = YES;
            vev.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
            vev.hidden = YES;
            [_rootView addSubview:vev];
            _fallbackVEV = vev;
        }

        _tintLayer = [CALayer layer];
        _tintLayer.frame = full;
        _tintLayer.contentsScale = 1.0;
        _tintLayer.hidden = YES;
        [_backdropHostLayer addSublayer:_tintLayer];

        _backdropMaskLayer = [CALayer layer];
        _backdropMaskLayer.frame = full;
        _backdropMaskLayer.contentsScale = 1.0;
        _backdropMaskLayer.contentsGravity = kCAGravityResize;
        _backdropHostLayer.mask = _backdropMaskLayer;
        if (_fallbackVEV && _fallbackVEV.layer) {
            _fallbackMaskLayer = [CALayer layer];
            _fallbackMaskLayer.frame = full;
            _fallbackMaskLayer.contentsScale = 1.0;
            _fallbackMaskLayer.contentsGravity = kCAGravityResize;
            _fallbackVEV.layer.mask = _fallbackMaskLayer;
        }
        _backdropHostLayer.hidden = YES;
        [_clipLayer addSublayer:_backdropHostLayer];

        _mosaicHostLayer = [CALayer layer];
        _mosaicHostLayer.geometryFlipped = YES;
        _mosaicHostLayer.contentsScale = 1.0;
        _mosaicHostLayer.frame = full;
        _mosaicHostLayer.hidden = YES;

        _mosaicMaskLayer = [CALayer layer];
        _mosaicMaskLayer.frame = full;
        _mosaicMaskLayer.contentsScale = 1.0;
        _mosaicMaskLayer.contentsGravity = kCAGravityResize;
        _mosaicHostLayer.mask = _mosaicMaskLayer;

        for (uint32_t i = 0u; i < MANGO_MAX_EXPLICIT; i++) {
            CALayer *pl = [CALayer layer];
            pl.magnificationFilter = kCAFilterNearest;
            pl.minificationFilter  = kCAFilterNearest;
            pl.hidden = YES;
            [_mosaicHostLayer addSublayer:pl];
            [_mosaicPool addObject:pl];
        }
        [_clipLayer addSublayer:_mosaicHostLayer];

        _debugLayer = [CALayer layer];
        _debugLayer.frame = full;
        _debugLayer.contentsGravity = kCAGravityResize;
        _debugLayer.hidden = YES;
        [_clipLayer addSublayer:_debugLayer];
    } else {
        CGRect clipFrame = CGRectMake(
            0.0, (CGFloat)_contentTopPt,
            sz.width, fmax(1.0, sz.height - (CGFloat)_contentTopPt - (CGFloat)_contentBotPt)
        );
        CGRect hostFrame = CGRectMake(0.0, -(CGFloat)_contentTopPt, sz.width, sz.height);
        _clipLayer.frame = clipFrame;
        _backdropHostLayer.frame = hostFrame;
        if (_backdropLayer) _backdropLayer.frame = full;
        if (_fallbackVEV) _fallbackVEV.frame = NSRectFromCGRect(full);
        _tintLayer.frame = full;
        _backdropMaskLayer.frame = full;
        if (_fallbackMaskLayer) _fallbackMaskLayer.frame = full;
        _mosaicHostLayer.frame = hostFrame;
        _mosaicMaskLayer.frame = full;
        _debugLayer.frame = hostFrame;
    }
}

- (void)ensureWindowForDisplay:(CGDirectDisplayID)dispID {
    if (!NSApp) {
        (void)[NSApplication sharedApplication];
    }
    NSScreen *screen = mango_screen_for_display_id(dispID);
    NSRect frame = screen ? screen.frame : NSMakeRect(0.0, 0.0, 1280.0, 800.0);

    if (!_window) {
        MangoOverlayWindow *win = [[MangoOverlayWindow alloc]
            initWithContentRect:frame
                      styleMask:NSWindowStyleMaskBorderless
                        backing:NSBackingStoreBuffered
                          defer:NO];
        win.opaque = NO;
        win.backgroundColor = [NSColor clearColor];
        win.hasShadow = NO;
        win.ignoresMouseEvents = YES;
        win.hidesOnDeactivate = NO;
        win.releasedWhenClosed = NO;
        win.animationBehavior = NSWindowAnimationBehaviorNone;
        win.level = NSStatusWindowLevel + 1;
        win.collectionBehavior =
            NSWindowCollectionBehaviorCanJoinAllSpaces |
            NSWindowCollectionBehaviorStationary |
            NSWindowCollectionBehaviorFullScreenAuxiliary |
            NSWindowCollectionBehaviorIgnoresCycle;
        win.sharingType = NSWindowSharingNone;

        MangoOverlayView *view = [[MangoOverlayView alloc]
            initWithFrame:NSMakeRect(0.0, 0.0, frame.size.width, frame.size.height)];
        view.wantsLayer = YES;
        view.layer.backgroundColor = CGColorGetConstantColor(kCGColorClear);
        view.layer.geometryFlipped = YES;
        view.layer.contentsScale = 1.0;
        view.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

        win.contentView = view;
        _window = win;
        _rootView = view;
        [self setupLayersForSize:NSSizeToCGSize(frame.size)];
    } else if (!NSEqualRects(_window.frame, frame)) {
        [_window setFrame:frame display:NO];
        _rootView.frame = NSMakeRect(0.0, 0.0, frame.size.width, frame.size.height);
        [self setupLayersForSize:NSSizeToCGSize(frame.size)];
    }

    if (!_displayLink && _window) {
        if (@available(macOS 14.0, *)) {
            _displayLink = [_window displayLinkWithTarget:self selector:@selector(onOverlayDisplayLink:)];
            if (_displayLink) {
                _displayLink.preferredFrameRateRange = CAFrameRateRangeMake(60.0f, 120.0f, 120.0f);
                _displayLink.paused = YES;
                [_displayLink addToRunLoop:[NSRunLoop mainRunLoop] forMode:NSRunLoopCommonModes];
            }
        }
    }
}

- (void)applyLayerTransformDxPt:(CGFloat)dxPt dyPt:(CGFloat)dyPt {
    CATransform3D t = CATransform3DMakeTranslation(dxPt, dyPt, 0.0);
    if (_activeStyle == MANGO_STYLE_MOSAIC) {
        _mosaicHostLayer.transform = t;
    } else {
        _backdropMaskLayer.transform = t;
        if (_fallbackMaskLayer) _fallbackMaskLayer.transform = t;
    }
    if (_debugLayer && !_debugLayer.hidden) {
        _debugLayer.transform = t;
    }
}

- (void)wakeDisplayLink {
    if (!_displayLink || !_window || !_window.isVisible) return;
    atomic_store_explicit(&g_dl_active, 1, memory_order_release);
    mango_reconcile_perf_activity();
    if (_displayLink.paused) {
        _lastLinkTime = 0.0;
        _idleSinceTime = 0.0;
        _displayLink.paused = NO;
    }
}

- (void)pauseDisplayLink {
    if (_displayLink && !_displayLink.paused) {
        _displayLink.paused = YES;
    }
    atomic_store_explicit(&g_dl_active, 0, memory_order_release);
    mango_reconcile_perf_activity();
}

- (void)onOverlayDisplayLink:(CADisplayLink *)link {
    uint64_t t_start = mango_now_ns();

    os_unfair_lock_lock(&g_sync_lock);
    MangoScrollSyncState state = g_sync_state;
    g_sync_state.dirty = 0;
    os_unfair_lock_unlock(&g_sync_lock);

    if (!_window || !_window.isVisible || state.active_regions == 0u ||
        state.img_w == 0u || state.img_h == 0u) {
        [self pauseDisplayLink];
        return;
    }

    double now = CACurrentMediaTime();
    double target = link.targetTimestamp;
    if (!isfinite(target) || target <= now) {
        target = now + 0.016667;
    }
    double frame_dt = (_lastLinkTime > 0.0 && now > _lastLinkTime) ? (now - _lastLinkTime) : 0.016667;
    if (frame_dt < 0.001) frame_dt = 0.001;
    if (frame_dt > 0.050) frame_dt = 0.050;
    _lastLinkTime = now;

    double age = (state.sample_time_s > 0.0) ? (now - state.sample_time_s) : 0.0;
    if (age < 0.0) age = 0.0;
    double lead = (state.sample_time_s > 0.0) ? (target - state.sample_time_s) : 0.0;
    if (lead < 0.0) lead = 0.0;
    /* Cap extrapolation lead cleanly to prevent double-extrapolation overshoot on a late SCStream frame */
    if (lead > 0.022) lead = 0.022;

    float vx = state.vel_x;
    float vy = state.vel_y;
    float ax = state.acc_x;
    float ay = state.acc_y;
    float pred_dx = state.meas_cum_dx;
    float pred_dy = state.meas_cum_dy;

    /* Anti-overshoot / zero rubber-banding velocity+acceleration prediction */
    if (age > 0.028) {
        float decay = expf(-(float)((age - 0.022) / 0.012));
        vx *= decay;
        vy *= decay;
        pred_dx += vx * (float)lead;
        pred_dy += vy * (float)lead;
    } else {
        float lf = (float)lead;
        float dvx = ax * lf;
        if ((vx > 0.0f && vx + dvx < 0.0f) || (vx < 0.0f && vx + dvx > 0.0f)) dvx = -vx;
        float dvy = ay * lf;
        if ((vy > 0.0f && vy + dvy < 0.0f) || (vy < 0.0f && vy + dvy > 0.0f)) dvy = -vy;
        pred_dx += vx * lf + 0.5f * dvx * lf;
        pred_dy += vy * lf + 0.5f * dvy * lf;
    }

    if (_lastAppliedMaskGen != state.mask_gen) {
        _dispCumDx = pred_dx;
        _dispCumDy = pred_dy;
        _lastAppliedMaskGen = state.mask_gen;
    } else {
        /* Zero-phase Alpha-Beta feedforward: advance by v*dt (zero steady-state velocity lag!),
         * smooth tiny micro-jitter (0.15..6 px), and snap instantly on flick impulse onsets (> 6 px). */
        _dispCumDx += vx * (float)frame_dt;
        _dispCumDy += vy * (float)frame_dt;
        float ex = pred_dx - _dispCumDx;
        float ey = pred_dy - _dispCumDy;
        if (fabsf(ex) > 6.0f || fabsf(ex) < 0.15f) _dispCumDx = pred_dx;
        else _dispCumDx += ex * 0.82f;
        if (fabsf(ey) > 6.0f || fabsf(ey) < 0.15f) _dispCumDy = pred_dy;
        else _dispCumDy += ey * 0.82f;
    }

    CGFloat dxPt = (CGFloat)((_dispCumDx - state.mask_base_dx) / (float)state.img_w) * _viewSize.width;
    CGFloat dyPt = (CGFloat)((_dispCumDy - state.mask_base_dy) / (float)state.img_h) * _viewSize.height;

    if (!_hasCommittedTransform ||
        fabs(dxPt - _lastCommitDxPt) >= 0.15 ||
        fabs(dyPt - _lastCommitDyPt) >= 0.15) {
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        [self applyLayerTransformDxPt:dxPt dyPt:dyPt];
        [CATransaction commit];
        _lastCommitDxPt = dxPt;
        _lastCommitDyPt = dyPt;
        _hasCommittedTransform = YES;
    }

    uint64_t main_us = (mango_now_ns() - t_start) / 1000uLL;
    mango_trace_vsync(now, target, main_us, state.meas_cum_dy, pred_dy, _dispCumDy, state.active_regions);

    /* Auto-pause DisplayLink when page is still -> TRUE 0.00% CPU at rest */
    if (age > 0.12 &&
        fabsf(vx) < 2.0f && fabsf(vy) < 2.0f &&
        fabsf(_dispCumDy - state.meas_cum_dy) < 0.15f &&
        fabsf(_dispCumDx - state.meas_cum_dx) < 0.15f) {
        [self pauseDisplayLink];
    }
}

- (void)applyPayload:(MangoOverlayRenderPayload *)payload {
    if (!payload || payload->_regionCount == 0u || !payload->_maskImage) {
        [self clearOverlay];
        return;
    }
    [self ensureWindowForDisplay:payload->_displayID];
    if (!_window || !_clipLayer) return;

    os_unfair_lock_lock(&g_sync_lock);
    MangoScrollSyncState state = g_sync_state;
    os_unfair_lock_unlock(&g_sync_lock);

    [CATransaction begin];
    [CATransaction setDisableActions:YES];

    CGSize sz = NSSizeToCGSize(_rootView.bounds.size);
    _contentTopPt = payload->_contentTopRatio * (float)sz.height;
    _contentBotPt = payload->_contentBotRatio * (float)sz.height;
    [self setupLayersForSize:sz];

    _activeStyle = payload->_styleMode;

    if (payload->_styleMode == MANGO_STYLE_MOSAIC) {
        _backdropHostLayer.hidden = YES;
        if (_fallbackVEV) _fallbackVEV.hidden = YES;

        _mosaicMaskLayer.contents = (__bridge id)payload->_maskImage;
        _mosaicHostLayer.hidden = NO;

        NSUInteger nPatches = payload->_mosaicPatches.count;
        NSUInteger maxPool = _mosaicPool.count;
        if (nPatches > maxPool) nPatches = maxPool;

        for (NSUInteger i = 0u; i < nPatches; i++) {
            MangoMosaicPatch *mp = payload->_mosaicPatches[i];
            CALayer *pl = _mosaicPool[i];
            pl.frame = CGRectMake(
                mp->_rectNorm.origin.x * sz.width,
                mp->_rectNorm.origin.y * sz.height,
                mp->_rectNorm.size.width * sz.width,
                mp->_rectNorm.size.height * sz.height
            );
            pl.contents = (__bridge id)mp->_image;
            pl.hidden = NO;
        }
        for (NSUInteger i = nPatches; i < maxPool; i++) {
            CALayer *pl = _mosaicPool[i];
            if (!pl.hidden) {
                pl.hidden = YES;
                pl.contents = nil;
            }
        }
    } else {
        _mosaicHostLayer.hidden = YES;
        _backdropMaskLayer.contents = (__bridge id)payload->_maskImage;
        if (_fallbackMaskLayer) {
            _fallbackMaskLayer.contents = (__bridge id)payload->_maskImage;
        }

        float effRadius = (float)payload->_blurRadius;
        if (payload->_styleMode == MANGO_STYLE_FROSTED_STEAM) {
            effRadius = fmaxf(6.0f, (float)payload->_blurRadius * 0.75f);
            CGColorRef steamCol = CGColorCreateSRGB(0.965, 0.970, 0.988, 0.78);
            _tintLayer.backgroundColor = steamCol;
            if (steamCol) CGColorRelease(steamCol);
            _tintLayer.hidden = NO;
        } else if (payload->_styleMode == MANGO_STYLE_SOFT_DIM) {
            effRadius = 8.0f;
            CGColorRef dimCol = CGColorCreateSRGB(0.085, 0.090, 0.108, (CGFloat)payload->_dimOpacity);
            _tintLayer.backgroundColor = dimCol;
            if (dimCol) CGColorRelease(dimCol);
            _tintLayer.hidden = NO;
        } else {
            _tintLayer.hidden = YES;
        }

        if (_backdropLayer && _hasRealGaussianCAFilter && _gaussianFilter) {
            if (fabsf(effRadius - _lastBlurRadius) > 0.25f) {
                [_gaussianFilter setValue:@(effRadius) forKey:@"inputRadius"];
                _backdropLayer.filters = @[_gaussianFilter];
                _lastBlurRadius = effRadius;
            }
            _backdropHostLayer.hidden = NO;
        } else if (_fallbackVEV) {
            _fallbackVEV.hidden = NO;
            _backdropHostLayer.hidden = _tintLayer.hidden;
        }
    }

    if (payload->_debugBoxes && payload->_debugImage) {
        _debugLayer.contents = (__bridge id)payload->_debugImage;
        _debugLayer.hidden = NO;
    } else {
        _debugLayer.hidden = YES;
        _debugLayer.contents = nil;
    }

    /* Snap to latest measured residual immediately so new masks NEVER jump 1 frame mid-scroll */
    _dispCumDx = state.meas_cum_dx;
    _dispCumDy = state.meas_cum_dy;
    _lastAppliedMaskGen = state.mask_gen;
    CGFloat dxPt = 0.0;
    CGFloat dyPt = 0.0;
    if (payload->_imgW > 0u && payload->_imgH > 0u) {
        dxPt = (CGFloat)((_dispCumDx - state.mask_base_dx) / (float)payload->_imgW) * sz.width;
        dyPt = (CGFloat)((_dispCumDy - state.mask_base_dy) / (float)payload->_imgH) * sz.height;
    }
    [self applyLayerTransformDxPt:dxPt dyPt:dyPt];
    _lastCommitDxPt = dxPt;
    _lastCommitDyPt = dyPt;
    _hasCommittedTransform = YES;

    [CATransaction commit];

    if (!_window.isVisible) {
        [_window orderFrontRegardless];
    }
    if (fabsf(state.vel_x) > 2.0f || fabsf(state.vel_y) > 2.0f) {
        [self wakeDisplayLink];
    }
}

- (void)clearOverlay {
    [self pauseDisplayLink];
    if (!_window) return;
    [CATransaction begin];
    [CATransaction setDisableActions:YES];
    if (_backdropHostLayer) _backdropHostLayer.hidden = YES;
    if (_fallbackVEV)       _fallbackVEV.hidden = YES;
    if (_mosaicHostLayer)   _mosaicHostLayer.hidden = YES;
    if (_debugLayer)        _debugLayer.hidden = YES;
    [CATransaction commit];
    if (_window.isVisible) {
        [_window orderOut:nil];
    }
}

- (void)shutdownOverlay {
    [self pauseDisplayLink];
    if (_displayLink) {
        [_displayLink invalidate];
        _displayLink = nil;
    }
    if (_window) {
        [self clearOverlay];
        [_window close];
    }
    _debugLayer = nil;
    _mosaicPool = [NSMutableArray array];
    _mosaicMaskLayer = nil;
    _mosaicHostLayer = nil;
    _fallbackMaskLayer = nil;
    _backdropMaskLayer = nil;
    _tintLayer = nil;
    _fallbackVEV = nil;
    _backdropLayer = nil;
    _backdropHostLayer = nil;
    _clipLayer = nil;
    _rootView = nil;
    _window = nil;
    _gaussianFilter = nil;
    _lastBlurRadius = -1.0f;
}

@end

/* ============================================================================
 * Engine Global State (Track A capture_q + Track B infer_q + SCStream)
 * ============================================================================ */

typedef struct MangoFrameSlot {
    CVPixelBufferRef  pb;
    uint32_t          w;
    uint32_t          h;
    uint32_t          stride;
    uint64_t          frame_seq;
    uint32_t          cut_epoch;
    int32_t           is_full_scan;
    CGDirectDisplayID display_id;
    double            pts_s;
    uint64_t          snap_t_ns;
    MangoCascadeHint  hint;
} MangoFrameSlot;

static pthread_mutex_t     g_lifecycle_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t     g_cfg_mu       = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t     g_models_mu    = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t     g_app_mu       = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t     g_slot_mu      = PTHREAD_MUTEX_INITIALIZER;

static _Atomic int32_t     g_started        = 0;
static _Atomic uint64_t    g_engine_gen     = 0u;
static _Atomic uint64_t    g_stream_gen     = 0u;

/* Atomic telemetry counters */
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

/* Sleep / Wake / Session Lock state */
static _Atomic int32_t     g_system_asleep = 0;
static _Atomic int32_t     g_screen_locked = 0;

/* SCStream error surfacing & exponential backoff retry */
static pthread_mutex_t     g_err_mu         = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int32_t     g_last_err_code  = 0;
static char                g_last_err_msg[256];
static _Atomic int32_t     g_retry_attempts = 0;
static _Atomic uint64_t    g_retry_gen      = 0u;
static _Atomic uint64_t    g_reconfig_gen   = 0u;
static int32_t             g_display_cb_registered = 0;

static MangoModels         g_models;
static MangoInferWorkspace g_infer_ws;
static MangoInferWorkspace g_offline_ws;
static pthread_mutex_t     g_offline_mu = PTHREAD_MUTEX_INITIALIZER;

/* Track A owned (only touched on g_capture_q) */
static dispatch_queue_t    g_capture_q = nil;
static dispatch_queue_t    g_infer_q   = nil;
static dispatch_queue_t    g_reconfig_q = nil;
static ScrollTracker      *g_tracker   = NULL;
static ScrollBoxState      g_box_state;
static uint64_t            g_frame_seq = 0u;
static float               g_mask_base_cum_dx = 0.0f;
static float               g_mask_base_cum_dy = 0.0f;
static ScrollBox           g_baked_boxes[SCROLL_MAX_EXPLICIT_BOXES];
static uint32_t            g_baked_count = 0u;
static uint32_t            g_baked_shield_count = 0u;
static uint32_t            g_baked_style_sig = 0u;
static double              g_last_shield_scan_ms = 0.0;
static uint32_t            g_last_frame_w = 0u;
static uint32_t            g_last_frame_h = 0u;
static double              g_last_sample_time_s = 0.0;
static double              g_zero_active_since_ms = 0.0;
static _Atomic int32_t     g_stream_live_ms = 16;

/* Single-slot latest-frame coalescing (zero-copy CVPixelBuffer swap under g_slot_mu) */
static MangoFrameSlot      g_pending_slot;
static MangoFrameSlot      g_worker_slot;
static int32_t             g_has_pending_slot = 0;
static int32_t             g_worker_scheduled = 0;
static _Atomic int32_t     g_worker_busy      = 0;

/* Overlay & Workspace / Distributed Observers & SCStream */
static MangoOverlayController *g_overlay = nil;
static id                      g_workspace_observer = nil;
static NSMutableArray         *g_ws_observers = nil;
static NSMutableArray         *g_dist_observers = nil;
static SCStream               *g_sc_stream = nil;
static CGDirectDisplayID       g_stream_display_id = 0;
static int32_t                 g_stream_cadence_ms = 16;

/* Forward declarations */
static void mango_reconcile_stream(void);
static void mango_reconcile_stream_ex(int32_t force_restart);
static void mango_set_stream_live_rate(int32_t target_ms);
static void mango_set_error(int32_t code, const char *msg);
static void mango_clear_error(void);
static void mango_schedule_retry(uint64_t expected_egen, int32_t err_code);
static CGDirectDisplayID mango_pick_display_id(int32_t display_mode);
static void mango_submit_overlay_update(
    uint32_t img_w,
    uint32_t img_h,
    CGDirectDisplayID disp_id,
    const uint8_t *bgra_for_mosaic,
    uint32_t bgra_stride,
    const MangoConfig *cfg
);

static MangoConfig mango_snapshot_config(void) {
    pthread_mutex_lock(&g_cfg_mu);
    if (!g_cfg_inited) {
        g_cfg = mango_default_config();
        g_cfg_inited = 1;
    }
    MangoConfig copy = g_cfg;
    pthread_mutex_unlock(&g_cfg_mu);
    return copy;
}

static void mango_release_slot(MangoFrameSlot *s) {
    if (s->pb) {
        CVPixelBufferRelease(s->pb);
        s->pb = NULL;
    }
}

/* ============================================================================
 * Track B: Single-Slot Latest-Frame Async ANE Inference Worker
 * ============================================================================ */

static void mango_run_infer_worker(uint64_t expected_gen) {
    for (;;) {
        @autoreleasepool {
            if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != expected_gen ||
                !atomic_load_explicit(&g_started, memory_order_acquire)) {
                pthread_mutex_lock(&g_slot_mu);
                mango_release_slot(&g_worker_slot);
                g_has_pending_slot = 0;
                g_worker_scheduled = 0;
                atomic_store_explicit(&g_worker_busy, 0, memory_order_release);
                pthread_mutex_unlock(&g_slot_mu);
                return;
            }

            /* O(1) zero-copy CVPixelBuffer swap under g_slot_mu */
            pthread_mutex_lock(&g_slot_mu);
            if (!g_has_pending_slot) {
                g_worker_scheduled = 0;
                atomic_store_explicit(&g_worker_busy, 0, memory_order_release);
                pthread_mutex_unlock(&g_slot_mu);
                return;
            }
            MangoFrameSlot tmp = g_worker_slot;
            g_worker_slot      = g_pending_slot;
            g_pending_slot     = tmp;
            g_has_pending_slot = 0;
            pthread_mutex_unlock(&g_slot_mu);

            CVPixelBufferRef w_pb = g_worker_slot.pb;
            if (!w_pb || g_worker_slot.w == 0u || g_worker_slot.h == 0u) {
                mango_release_slot(&g_worker_slot);
                continue;
            }

            MangoConfig cfg = mango_snapshot_config();
            if (!cfg.enabled || cfg.paused ||
                atomic_load_explicit(&g_app_ignored, memory_order_acquire)) {
                mango_release_slot(&g_worker_slot);
                continue;
            }

            if (CVPixelBufferLockBaseAddress(w_pb, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
                mango_release_slot(&g_worker_slot);
                continue;
            }

            const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddress(w_pb);
            uint32_t snap_w      = g_worker_slot.w;
            uint32_t snap_h      = g_worker_slot.h;
            uint32_t snap_stride = g_worker_slot.stride;
            uint64_t snap_seq    = g_worker_slot.frame_seq;
            uint32_t snap_epoch  = g_worker_slot.cut_epoch;
            int32_t  snap_full   = g_worker_slot.is_full_scan;
            CGDirectDisplayID disp = g_worker_slot.display_id;
            double   snap_pts_s  = g_worker_slot.pts_s;
            uint64_t snap_t_ns   = g_worker_slot.snap_t_ns;
            MangoCascadeHint snap_hint = g_worker_slot.hint;

            MangoCascadeResult res;
            memset(&res, 0, sizeof(res));
            int32_t rc = -1;
            NSData *mosaicFrame = nil;

            /* Two-Phase Instant Publish when explicit regions first enter an unblurred view:
             *   Phase A (~8-13 ms < 1 frame): Stage 0 + Stage 1 (+ Stage 1B male veto) -> publish blur IMMEDIATELY!
             *   Phase B (+3.3 ms on same locked CVPixelBuffer): Stage 2A + 2B -> carve speech bubbles/faces! */
            int32_t do_two_phase = (atomic_load_explicit(&g_active_regions, memory_order_relaxed) == 0uLL &&
                                    !snap_hint.skip_shields && cfg.shields_mask != 0) ? 1 : 0;
            MangoCascadeHint phase_a_hint = snap_hint;
            if (do_two_phase) phase_a_hint.skip_shields = 1;

            if (base) {
                pthread_mutex_lock(&g_models_mu);
                rc = mango_run_cascade_ex(
                    &g_models, &g_infer_ws, &cfg,
                    base, snap_w, snap_h, snap_stride,
                    1 /* BGRA */, &phase_a_hint, &res
                );
                pthread_mutex_unlock(&g_models_mu);

                /* For Mosaic mode, snapshot BGRA ONLY when style==MOSAIC && n_exp>0 */
                if (rc == 0 && cfg.style_mode == MANGO_STYLE_MOSAIC && res.explicit_count > 0u) {
                    mosaicFrame = [NSData dataWithBytes:base
                                                 length:(NSUInteger)snap_h * (NSUInteger)snap_stride];
                }
            }

            if (rc != 0) {
                CVPixelBufferUnlockBaseAddress(w_pb, kCVPixelBufferLock_ReadOnly);
                mango_release_slot(&g_worker_slot);
                continue;
            }

            atomic_store_explicit(&g_infer_ms, res.infer_ms, memory_order_relaxed);
            if (res.gate_skipped) {
                atomic_fetch_add_explicit(&g_anes_saved, 1uLL, memory_order_relaxed);
            }

            /* Convert MangoDet -> ScrollBox arrays for Track A delta-inflight merge */
            ScrollBox new_exp[SCROLL_MAX_EXPLICIT_BOXES];
            uint32_t n_exp = (res.explicit_count < SCROLL_MAX_EXPLICIT_BOXES)
                ? res.explicit_count : SCROLL_MAX_EXPLICIT_BOXES;
            for (uint32_t i = 0u; i < n_exp; i++) {
                new_exp[i].x1 = res.explicit_dets[i].x1;
                new_exp[i].y1 = res.explicit_dets[i].y1;
                new_exp[i].x2 = res.explicit_dets[i].x2;
                new_exp[i].y2 = res.explicit_dets[i].y2;
                new_exp[i].conf = res.explicit_dets[i].conf;
                new_exp[i].kind = res.explicit_dets[i].kind;
                new_exp[i].grace_left = 0;
            }

            ScrollBox new_sh[SCROLL_MAX_SHIELD_BOXES];
            uint32_t n_sh = (res.shield_count < SCROLL_MAX_SHIELD_BOXES)
                ? res.shield_count : SCROLL_MAX_SHIELD_BOXES;
            for (uint32_t i = 0u; i < n_sh; i++) {
                new_sh[i].x1 = res.shield_dets[i].x1;
                new_sh[i].y1 = res.shield_dets[i].y1;
                new_sh[i].x2 = res.shield_dets[i].x2;
                new_sh[i].y2 = res.shield_dets[i].y2;
                new_sh[i].conf = res.shield_dets[i].conf;
                new_sh[i].kind = res.shield_dets[i].kind;
                new_sh[i].grace_left = 0;
            }

            NSData *expData = (n_exp > 0u) ? [NSData dataWithBytes:new_exp length:n_exp * sizeof(ScrollBox)] : nil;
            NSData *shData  = (n_sh  > 0u) ? [NSData dataWithBytes:new_sh  length:n_sh  * sizeof(ScrollBox)] : nil;
            uint64_t infer_ms = res.infer_ms;
            int32_t  gate_skip = res.gate_skipped;
            int32_t  shields_skipped = phase_a_hint.skip_shields;
            uint32_t s0_us = res.s0_us, s1_us = res.s1_us, s1b_us = res.s1b_us, s2_us = res.s2_us;

            dispatch_queue_t cq = g_capture_q;
            if (!cq) {
                CVPixelBufferUnlockBaseAddress(w_pb, kCVPixelBufferLock_ReadOnly);
                mango_release_slot(&g_worker_slot);
                continue;
            }

            dispatch_async(cq, ^{
                if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != expected_gen) return;
                MangoConfig cur_cfg = mango_snapshot_config();
                if (!cur_cfg.enabled || cur_cfg.paused ||
                    atomic_load_explicit(&g_app_ignored, memory_order_acquire)) {
                    return;
                }

                /* is_full_scan=2 means "full explicit scan, but shields were skipped -> keep translated shields!" */
                int32_t full_flag = shields_skipped ? 2 : snap_full;
                float inf_dx = 0.0f, inf_dy = 0.0f;
                int32_t applied = scroll_state_apply_async_detections(
                    &g_box_state,
                    snap_seq,
                    snap_epoch,
                    (float)snap_w,
                    (float)snap_h,
                    expData ? (const ScrollBox *)expData.bytes : NULL,
                    n_exp,
                    shData ? (const ScrollBox *)shData.bytes : NULL,
                    n_sh,
                    full_flag,
                    &inf_dx,
                    &inf_dy
                );

                double e2e_ms = (double)(mango_now_ns() - snap_t_ns) * 1e-6;
                mango_trace_infer(CACurrentMediaTime(), snap_pts_s, infer_ms, e2e_ms,
                                  n_exp, n_sh, gate_skip, inf_dy, s0_us, s1_us, s1b_us, s2_us);

                if (!applied) return; /* Discarded stale pre-cut detection */

                if (!shields_skipped && n_exp > 0u) {
                    g_last_shield_scan_ms = mango_now_ms();
                }

                mango_submit_overlay_update(
                    snap_w, snap_h, disp,
                    mosaicFrame ? (const uint8_t *)mosaicFrame.bytes : NULL,
                    snap_stride,
                    &cur_cfg
                );
            });

            /* Phase B: Immediately carve speech bubbles/faces (+3.3 ms) on the SAME locked frame! */
            if (do_two_phase && n_exp > 0u && base &&
                atomic_load_explicit(&g_engine_gen, memory_order_acquire) == expected_gen) {
                pthread_mutex_lock(&g_models_mu);
                int32_t s2_rc = mango_run_shields_only(
                    &g_models, &g_infer_ws, &cfg,
                    base, snap_w, snap_h, snap_stride, 1 /* BGRA */,
                    0, NULL, &res
                );
                pthread_mutex_unlock(&g_models_mu);
                if (s2_rc == 0 && res.shield_count > 0u) {
                    uint32_t b_sh = (res.shield_count < SCROLL_MAX_SHIELD_BOXES)
                        ? res.shield_count : SCROLL_MAX_SHIELD_BOXES;
                    for (uint32_t i = 0u; i < b_sh; i++) {
                        new_sh[i].x1 = res.shield_dets[i].x1;
                        new_sh[i].y1 = res.shield_dets[i].y1;
                        new_sh[i].x2 = res.shield_dets[i].x2;
                        new_sh[i].y2 = res.shield_dets[i].y2;
                        new_sh[i].conf = res.shield_dets[i].conf;
                        new_sh[i].kind = res.shield_dets[i].kind;
                        new_sh[i].grace_left = 0;
                    }
                    NSData *shDataB = [NSData dataWithBytes:new_sh length:b_sh * sizeof(ScrollBox)];
                    dispatch_async(cq, ^{
                        if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != expected_gen) return;
                        MangoConfig cur_cfg = mango_snapshot_config();
                        if (!cur_cfg.enabled || cur_cfg.paused ||
                            atomic_load_explicit(&g_app_ignored, memory_order_acquire)) {
                            return;
                        }
                        float inf_dx = 0.0f, inf_dy = 0.0f;
                        int32_t applied = scroll_state_apply_async_detections(
                            &g_box_state, snap_seq, snap_epoch, (float)snap_w, (float)snap_h,
                            expData ? (const ScrollBox *)expData.bytes : NULL, n_exp,
                            (const ScrollBox *)shDataB.bytes, b_sh,
                            1 /* full shields */, &inf_dx, &inf_dy
                        );
                        if (!applied) return;
                        g_last_shield_scan_ms = mango_now_ms();
                        mango_submit_overlay_update(
                            snap_w, snap_h, disp,
                            mosaicFrame ? (const uint8_t *)mosaicFrame.bytes : NULL,
                            snap_stride, &cur_cfg
                        );
                    });
                }
            }

            CVPixelBufferUnlockBaseAddress(w_pb, kCVPixelBufferLock_ReadOnly);
            mango_release_slot(&g_worker_slot);
        }
    }
}

static void mango_submit_overlay_update(
    uint32_t img_w,
    uint32_t img_h,
    CGDirectDisplayID disp_id,
    const uint8_t *bgra_for_mosaic,
    uint32_t bgra_stride,
    const MangoConfig *cfg
) {
    ScrollBox r_exp[SCROLL_MAX_EXPLICIT_BOXES];
    ScrollBox r_sh[SCROLL_MAX_SHIELD_BOXES];
    uint32_t n_exp = 0u, n_sh = 0u;
    scroll_state_get_render_boxes(
        &g_box_state, (float)img_w, (float)img_h,
        r_exp, SCROLL_MAX_EXPLICIT_BOXES, &n_exp,
        r_sh, SCROLL_MAX_SHIELD_BOXES, &n_sh
    );

    uint64_t prev_active = atomic_exchange_explicit(&g_active_regions, (uint64_t)n_exp, memory_order_acq_rel);
    if ((uint64_t)n_exp > prev_active) {
        atomic_fetch_add_explicit(&g_regions_total, (uint64_t)n_exp - prev_active, memory_order_relaxed);
    }
    if (prev_active != (uint64_t)n_exp) {
        mango_wake_pipe_notify(&g_wake_pipe);
    }

    uint64_t gen = atomic_load_explicit(&g_engine_gen, memory_order_acquire);

    if (n_exp == 0u) {
        g_baked_count = 0u;
        g_baked_shield_count = 0u;
        os_unfair_lock_lock(&g_sync_lock);
        g_sync_state.active_regions = 0u;
        g_sync_state.dirty = 0;
        os_unfair_lock_unlock(&g_sync_lock);
        mango_run_main_async(^{
            if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != gen) return;
            [g_overlay clearOverlay];
        });
        return;
    }

    /* Active explicit blur on screen -> ensure full 60 Hz SCStream lock immediately! */
    g_zero_active_since_ms = 0.0;
    mango_set_stream_live_rate(cfg->cadence_ms);

    uint32_t style_sig =
        ((uint32_t)(cfg->style_mode & 0xF)) |
        ((uint32_t)(cfg->blur_radius & 0x7F) << 4u) |
        ((uint32_t)(cfg->feather_px & 0x3F) << 11u) |
        ((uint32_t)((cfg->padding_px + 32) & 0x7F) << 17u) |
        ((uint32_t)(cfg->debug_boxes & 1) << 24u) |
        ((uint32_t)((int32_t)lrintf(cfg->dim_opacity * 100.0f) & 0x7F) << 25u);

    /* Skip redundant GPU mask re-bake & main-thread applyPayload when existing translated mask
     * already matches every active box within 8 px -> 0 dropped Brave frames, <0.3 ms main thread! */
    int need_rebake = 1;
    if (g_baked_count == n_exp && g_baked_style_sig == style_sig &&
        cfg->style_mode != MANGO_STYLE_MOSAIC && g_baked_shield_count == n_sh) {
        float shift_dx = g_box_state.cum_dx - g_mask_base_cum_dx;
        float shift_dy = g_box_state.cum_dy - g_mask_base_cum_dy;
        /* Only reuse existing mask while its translation stays inside the viewport cleanly */
        if (fabsf(shift_dx) < (float)img_w * 0.25f && fabsf(shift_dy) < (float)img_h * 0.25f) {
            int all_close = 1;
            for (uint32_t i = 0u; i < n_exp; i++) {
                int matched = 0;
                for (uint32_t j = 0u; j < g_baked_count; j++) {
                    float bx1 = g_baked_boxes[j].x1 + shift_dx;
                    float by1 = g_baked_boxes[j].y1 + shift_dy;
                    float bx2 = g_baked_boxes[j].x2 + shift_dx;
                    float by2 = g_baked_boxes[j].y2 + shift_dy;
                    if (fabsf(r_exp[i].x1 - bx1) <= 8.0f && fabsf(r_exp[i].y1 - by1) <= 8.0f &&
                        fabsf(r_exp[i].x2 - bx2) <= 8.0f && fabsf(r_exp[i].y2 - by2) <= 8.0f) {
                        matched = 1;
                        break;
                    }
                }
                if (!matched) { all_close = 0; break; }
            }
            if (all_close) need_rebake = 0;
        }
    }

    if (!need_rebake) {
        os_unfair_lock_lock(&g_sync_lock);
        g_sync_state.active_regions = n_exp;
        os_unfair_lock_unlock(&g_sync_lock);
        return;
    }

    g_mask_base_cum_dx = g_box_state.cum_dx;
    g_mask_base_cum_dy = g_box_state.cum_dy;
    memcpy(g_baked_boxes, r_exp, (size_t)n_exp * sizeof(ScrollBox));
    g_baked_count = n_exp;
    g_baked_shield_count = n_sh;
    g_baked_style_sig = style_sig;

    /* Update shared DisplayLink sync state with fresh mask baseline */
    os_unfair_lock_lock(&g_sync_lock);
    if (g_last_sample_time_s > g_sync_state.sample_time_s) {
        g_sync_state.sample_time_s = g_last_sample_time_s;
    }
    g_sync_state.meas_cum_dx    = g_box_state.cum_dx;
    g_sync_state.meas_cum_dy    = g_box_state.cum_dy;
    g_sync_state.mask_base_dx   = g_mask_base_cum_dx;
    g_sync_state.mask_base_dy   = g_mask_base_cum_dy;
    g_sync_state.vel_x          = g_box_state.vx_px_s;
    g_sync_state.vel_y          = g_box_state.vy_px_s;
    g_sync_state.acc_x          = g_box_state.ax_px_s2;
    g_sync_state.acc_y          = g_box_state.ay_px_s2;
    g_sync_state.img_w          = img_w;
    g_sync_state.img_h          = img_h;
    g_sync_state.active_regions = n_exp;
    g_sync_state.mask_gen++;
    g_sync_state.dirty          = 1;
    os_unfair_lock_unlock(&g_sync_lock);

    /* Bake mask ONCE on capture_q (off main thread!) so main_q only commits the layer */
    CGImageRef maskImg = mango_bake_alpha_mask(
        img_w, img_h, r_exp, n_exp, r_sh, n_sh,
        (float)cfg->padding_px, (float)cfg->feather_px
    );
    if (!maskImg) return;

    CGImageRef dbgImg = cfg->debug_boxes
        ? mango_bake_debug_image(img_w, img_h, r_exp, n_exp, r_sh, n_sh)
        : NULL;

    NSMutableArray<MangoMosaicPatch *> *patches = nil;
    if (cfg->style_mode == MANGO_STYLE_MOSAIC && bgra_for_mosaic) {
        patches = [NSMutableArray arrayWithCapacity:n_exp];
        float invW = 1.0f / (float)img_w;
        float invH = 1.0f / (float)img_h;
        for (uint32_t i = 0u; i < n_exp; i++) {
            CGRect pr = mango_expanded_patch_rect(
                &r_exp[i], (float)cfg->padding_px, (float)cfg->feather_px, 1.0f, 1.0f
            );
            CGImageRef mimg = mango_make_mosaic_roi_cgimage(
                bgra_for_mosaic, img_w, img_h, bgra_stride, pr, cfg->mosaic_block
            );
            if (mimg) {
                MangoMosaicPatch *mp = [[MangoMosaicPatch alloc] init];
                mp->_image = mimg;
                mp->_rectNorm = CGRectMake(
                    fmax(0.0, pr.origin.x) * (CGFloat)invW,
                    fmax(0.0, pr.origin.y) * (CGFloat)invH,
                    fmin((CGFloat)img_w - fmax(0.0, pr.origin.x), pr.size.width) * (CGFloat)invW,
                    fmin((CGFloat)img_h - fmax(0.0, pr.origin.y), pr.size.height) * (CGFloat)invH
                );
                [patches addObject:mp];
            }
        }
    }

    MangoOverlayRenderPayload *payload = [[MangoOverlayRenderPayload alloc] init];
    payload->_engineGen       = gen;
    payload->_displayID       = disp_id;
    payload->_imgW            = img_w;
    payload->_imgH            = img_h;
    payload->_regionCount     = n_exp;
    payload->_contentTopRatio = (img_h > 0u) ? (g_box_state.content_top_px / (float)img_h) : 0.0f;
    payload->_contentBotRatio = (img_h > 0u) ? (g_box_state.content_bot_px / (float)img_h) : 0.0f;
    payload->_styleMode       = cfg->style_mode;
    payload->_blurRadius      = cfg->blur_radius;
    payload->_dimOpacity      = cfg->dim_opacity;
    payload->_debugBoxes      = cfg->debug_boxes;
    payload->_maskImage       = maskImg;
    payload->_debugImage      = dbgImg;
    payload->_mosaicPatches   = patches;

    mango_run_main_async(^{
        if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != payload->_engineGen) return;
        [g_overlay applyPayload:payload];
    });
}

/* ============================================================================
 * Track A: Persistent SCStream Output Delegate (<0.3 ms/frame)
 * ============================================================================ */

__attribute__((visibility("hidden")))
@interface MangoStreamDelegate : NSObject <SCStreamDelegate, SCStreamOutput>
@property (nonatomic, assign) uint64_t streamGen;
@property (nonatomic, assign) CGDirectDisplayID displayID;
@end

@implementation MangoStreamDelegate

- (void)stream:(SCStream *)stream
didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
        ofType:(SCStreamOutputType)type {
    @autoreleasepool {
        (void)stream;
        if (type != SCStreamOutputTypeScreen || !sampleBuffer || !CMSampleBufferIsValid(sampleBuffer)) {
            return;
        }
        if (atomic_load_explicit(&g_stream_gen, memory_order_acquire) != self.streamGen ||
            !atomic_load_explicit(&g_started, memory_order_acquire)) {
            return;
        }

        /* Immediately drop Idle / Blank / Suspended / Stopped frames -> 0% CPU when screen is static! */
        CFArrayRef attArr = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, false);
        if (!attArr || CFArrayGetCount(attArr) == 0) return;
        CFTypeRef first = CFArrayGetValueAtIndex(attArr, 0);
        if (CFGetTypeID(first) != CFDictionaryGetTypeID()) return;
        NSDictionary *att = (__bridge NSDictionary *)first;
        NSNumber *statusNum = att[SCStreamFrameInfoStatus];
        if (![statusNum isKindOfClass:[NSNumber class]]) return;
        SCFrameStatus status = (SCFrameStatus)statusNum.integerValue;
        if (status == SCFrameStatusIdle || status == SCFrameStatusBlank ||
            status == SCFrameStatusSuspended || status == SCFrameStatusStopped) {
            return;
        }

        MangoConfig cfg = mango_snapshot_config();
        if (!cfg.enabled || cfg.paused ||
            atomic_load_explicit(&g_app_ignored, memory_order_acquire) ||
            atomic_load_explicit(&g_system_asleep, memory_order_acquire) ||
            atomic_load_explicit(&g_screen_locked, memory_order_acquire) ||
            !atomic_load_explicit(&g_models_ready, memory_order_acquire)) {
            return;
        }

        if (atomic_load_explicit(&g_last_err_code, memory_order_relaxed) != 0) {
            mango_clear_error();
        }
        if (atomic_load_explicit(&g_retry_attempts, memory_order_relaxed) != 0) {
            atomic_store_explicit(&g_retry_attempts, 0, memory_order_relaxed);
        }

        /* True adaptive SCStream frame rate (zero wasted ScreenCaptureKit IPC/IOSurface traps!):
         *   - Safe SFW pages (active == 0 for > 700 ms): drop SCStream itself to 30 Hz (33 ms),
         *     cutting scrolling CPU on real manga chapters to ~3.5-3.9% (<= 5% target!).
         *   - Active blur (active > 0): runs at full 60 Hz (16 ms) for 0.40 pt scroll lock! */
        if (g_box_state.explicit_count == 0u) {
            double now_r = mango_now_ms();
            if (g_zero_active_since_ms <= 0.0) {
                g_zero_active_since_ms = now_r;
            } else if ((now_r - g_zero_active_since_ms) >= 700.0 && cfg.cadence_ms < 33) {
                mango_set_stream_live_rate(33);
            }
        } else {
            g_zero_active_since_ms = 0.0;
        }

        CVPixelBufferRef pb = CMSampleBufferGetImageBuffer(sampleBuffer);
        if (!pb || CVPixelBufferGetPixelFormatType(pb) != kCVPixelFormatType_32BGRA) return;
        if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return;

        uint64_t t_track0 = mango_now_ns();
        double now_media = CACurrentMediaTime();
        double sample_time_s = now_media;
        CMTime pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer);
        if (CMTIME_IS_NUMERIC(pts)) {
            double pts_s = CMTimeGetSeconds(pts);
            if (isfinite(pts_s) && fabs(pts_s - now_media) <= 0.25) {
                sample_time_s = pts_s;
            }
        }
        g_last_sample_time_s = sample_time_s;

        const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddress(pb);
        uint32_t w   = (uint32_t)CVPixelBufferGetWidth(pb);
        uint32_t h   = (uint32_t)CVPixelBufferGetHeight(pb);
        uint32_t bpr = (uint32_t)CVPixelBufferGetBytesPerRow(pb);

        if (!base || w < 32u || h < 32u) {
            CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
            return;
        }

        g_last_frame_w = w;
        g_last_frame_h = h;
        uint64_t seq = ++g_frame_seq;
        atomic_fetch_add_explicit(&g_frames_scanned, 1uLL, memory_order_relaxed);

        ScrollTriggerReason reason = SCROLL_TRIGGER_NONE;
        int32_t did_scroll_shift = 0;
        float tr_conf = 0.0f;
        int32_t tr_cut = 0;

        if (cfg.scroll_tracking && g_tracker && w <= 2048u && h <= 2048u) {
            ScrollEstimate est;
            if (scroll_tracker_estimate(g_tracker, base, w, h, bpr, 1, &est) == 0) {
                /* Confidence scroll gate: 0.60 normal, 0.55 during high-speed flicks
                 * to eliminate false scene-cuts during 600-2600 px/s scrolling. */
                float conf_floor = (fabsf(g_box_state.vy_px_s) > 300.0f) ? 0.55f : 0.60f;
                if (!est.scene_cut && est.confidence < conf_floor) {
                    est.scene_cut = 1;
                    est.frame_dx = 0.0f;
                    est.frame_dy = 0.0f;
                    est.need_reanchor = 1;
                }
                tr_conf = est.confidence;
                tr_cut  = est.scene_cut;

                /* Two-tier adaptive scan spacing (<= 5% CPU + 1-frame auto-appear!):
                 *   - Safe page (active == 0): watch every 56 cap-px (~86 pt, 0.15 ms Stage-0 CPU!)
                 *     so any entering explicit panel triggers Stage-1 immediately (< 1 frame!).
                 *   - Active blur glued at 60/120 Hz (active > 0): re-confirm every 175 cap-px
                 *     plus instant settle scan when scrolling slows/stops. */
                g_box_state.cfg.trigger_dy_px = (g_box_state.explicit_count == 0u) ? 56.0f : 175.0f;
                g_box_state.cfg.trigger_dx_px = 72.0f;
                if (!cfg.scroll_guard) {
                    g_box_state.cfg.settle_ms       = 65.0;
                    g_box_state.cfg.lead_pad_max_px = 0.0f;
                } else {
                    g_box_state.cfg.settle_ms       = (double)mango_clampi(cfg.scroll_guard_hold_ms, 50, 800);
                    g_box_state.cfg.lead_pad_max_px = 14.0f;
                }

                /* Never flash-unblur during high-speed flicks: defer cut for up to 2 frames & scan */
                int32_t deferred_fast_cut = 0;
                if (est.scene_cut) {
                    if (cfg.scroll_guard &&
                        g_box_state.explicit_count > 0u &&
                        fabsf(g_box_state.vy_px_s) > 300.0f &&
                        g_box_state.fast_cut_grace < 2) {
                        g_box_state.fast_cut_grace++;
                        deferred_fast_cut = 1;
                        reason = SCROLL_TRIGGER_SCENE_CUT;
                    } else {
                        g_box_state.fast_cut_grace = 0;
                    }
                } else {
                    g_box_state.fast_cut_grace = 0;
                }

                if (deferred_fast_cut) {
                    ScrollRingEntry *slot = &g_box_state.ring[seq & (SCROLL_RING_SIZE - 1u)];
                    slot->frame_seq = seq;
                    slot->cum_dx    = g_box_state.cum_dx;
                    slot->cum_dy    = g_box_state.cum_dy;
                    slot->cut_epoch = g_box_state.cut_epoch;
                    slot->valid     = 1;
                    g_box_state.last_frame_ms = mango_now_ms();
                    if (est.need_reanchor) {
                        (void)scroll_tracker_set_anchor(g_tracker, base, w, h, bpr, 1);
                    }
                } else {
                    reason = scroll_state_on_frame(&g_box_state, seq, mango_now_ms(), (float)w, (float)h, &est);

                    if (est.need_reanchor) {
                        (void)scroll_tracker_set_anchor(g_tracker, base, w, h, bpr, 1);
                    }

                    if (est.scene_cut) {
                        g_baked_count = 0u;
                        g_baked_shield_count = 0u;
                        uint64_t prev_a = atomic_exchange_explicit(&g_active_regions, 0uLL, memory_order_acq_rel);
                        if (prev_a != 0uLL) mango_wake_pipe_notify(&g_wake_pipe);
                        os_unfair_lock_lock(&g_sync_lock);
                        g_sync_state.active_regions = 0u;
                        g_sync_state.vel_x = 0.0f;
                        g_sync_state.vel_y = 0.0f;
                        g_sync_state.acc_x = 0.0f;
                        g_sync_state.acc_y = 0.0f;
                        g_sync_state.dirty = 0;
                        os_unfair_lock_unlock(&g_sync_lock);
                        uint64_t gen = atomic_load_explicit(&g_engine_gen, memory_order_acquire);
                        mango_run_main_async(^{
                            if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != gen) return;
                            [g_overlay clearOverlay];
                        });
                    } else if (est.confidence >= conf_floor) {
                        int32_t moved = (fabsf(est.frame_dx) >= 0.25f || fabsf(est.frame_dy) >= 0.25f) ? 1 : 0;
                        if (moved) {
                            /* Prevent App Nap / E-core ANE throttling while actively scrolling */
                            mango_bump_scroll_activity();
                        }
                        if (g_box_state.explicit_count > 0u) {
                            /* Update shared DisplayLink state lock-free of main_q! */
                            os_unfair_lock_lock(&g_sync_lock);
                            g_sync_state.sample_time_s  = sample_time_s;
                            g_sync_state.meas_cum_dx    = g_box_state.cum_dx;
                            g_sync_state.meas_cum_dy    = g_box_state.cum_dy;
                            g_sync_state.mask_base_dx   = g_mask_base_cum_dx;
                            g_sync_state.mask_base_dy   = g_mask_base_cum_dy;
                            g_sync_state.vel_x          = g_box_state.vx_px_s;
                            g_sync_state.vel_y          = g_box_state.vy_px_s;
                            g_sync_state.acc_x          = g_box_state.ax_px_s2;
                            g_sync_state.acc_y          = g_box_state.ay_px_s2;
                            g_sync_state.img_w          = w;
                            g_sync_state.img_h          = h;
                            g_sync_state.active_regions = g_box_state.explicit_count;
                            g_sync_state.dirty          = 1;
                            os_unfair_lock_unlock(&g_sync_lock);

                            /* Wake DisplayLink ONLY if it is currently paused -> zero main_q spam */
                            if (atomic_load_explicit(&g_dl_active, memory_order_acquire) == 0 &&
                                (moved || fabsf(g_box_state.vy_px_s) > 2.0f || fabsf(g_box_state.vx_px_s) > 2.0f)) {
                                uint64_t gen = atomic_load_explicit(&g_engine_gen, memory_order_acquire);
                                mango_run_main_async(^{
                                    if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != gen) return;
                                    [g_overlay wakeDisplayLink];
                                });
                            }
                            if (moved) did_scroll_shift = 1;
                        }
                    }
                }
            } else {
                reason = SCROLL_TRIGGER_INIT;
            }
        } else {
            /* Scroll tracking disabled: every non-idle frame triggers coalesced Track B */
            reason = SCROLL_TRIGGER_INIT;
            ScrollRingEntry *slot = &g_box_state.ring[seq & (SCROLL_RING_SIZE - 1u)];
            slot->frame_seq = seq;
            slot->cum_dx    = g_box_state.cum_dx;
            slot->cum_dy    = g_box_state.cum_dy;
            slot->cut_epoch = g_box_state.cut_epoch;
            slot->valid     = 1;
        }

        uint64_t track_elapsed_us = (mango_now_ns() - t_track0) / 1000uLL;
        atomic_store_explicit(&g_track_us, track_elapsed_us, memory_order_relaxed);
        CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);

        mango_trace_frame(now_media, sample_time_s, track_elapsed_us,
                          g_box_state.cum_dy, g_box_state.vy_px_s, tr_conf,
                          tr_cut, (int32_t)reason,
                          atomic_load_explicit(&g_active_regions, memory_order_relaxed));

        if (reason != SCROLL_TRIGGER_NONE) {
            scroll_state_mark_scan_dispatched(&g_box_state, reason);

            /* Build cascade hint from currently verified tracked chest boxes so Track B
             * skips redundant nevermore & shield models mid-scroll (13.3 ms < 1 frame!). */
            MangoCascadeHint hint;
            memset(&hint, 0, sizeof(hint));
            uint32_t vc = 0u;
            for (uint32_t i = 0u; i < g_box_state.explicit_count && vc < MANGO_MAX_EXPLICIT; i++) {
                if (g_box_state.explicit_boxes[i].kind == MANGO_PART_BREASTS ||
                    g_box_state.explicit_boxes[i].kind == MANGO_PART_SIDEB) {
                    hint.verified_chests[vc].x1   = g_box_state.explicit_boxes[i].x1;
                    hint.verified_chests[vc].y1   = g_box_state.explicit_boxes[i].y1;
                    hint.verified_chests[vc].x2   = g_box_state.explicit_boxes[i].x2;
                    hint.verified_chests[vc].y2   = g_box_state.explicit_boxes[i].y2;
                    hint.verified_chests[vc].conf = g_box_state.explicit_boxes[i].conf;
                    hint.verified_chests[vc].kind = g_box_state.explicit_boxes[i].kind;
                    vc++;
                }
            }
            hint.verified_chest_count = vc;
            double now_ms = mango_now_ms();
            int scrolling_fast = (fabsf(g_box_state.vy_px_s) > 150.0f) ? 1 : 0;
            hint.is_fast_scroll = scrolling_fast;
            /* Skip Stage 2A/2B mid-scroll if we already have live translated shields from < 450 ms ago
             * or on high-speed flicks (> 500 cap-px/s); settle scan always runs full Stage 2! */
            if (reason == SCROLL_TRIGGER_DISPLACEMENT &&
                (fabsf(g_box_state.vy_px_s) > 450.0f ||
                 (scrolling_fast && g_box_state.shield_count > 0u &&
                  (now_ms - g_last_shield_scan_ms) < 450.0))) {
                hint.skip_shields = 1;
            }

            /* Zero-copy CVPixelBufferRef retain into single pending slot (0 MB/s copy churn!) */
            uint64_t expected_gen = atomic_load_explicit(&g_engine_gen, memory_order_acquire);
            int should_dispatch = 0;

            pthread_mutex_lock(&g_slot_mu);
            mango_release_slot(&g_pending_slot);
            g_pending_slot.pb           = CVPixelBufferRetain(pb);
            g_pending_slot.w            = w;
            g_pending_slot.h            = h;
            g_pending_slot.stride       = bpr;
            g_pending_slot.frame_seq    = seq;
            g_pending_slot.cut_epoch    = g_box_state.cut_epoch;
            g_pending_slot.is_full_scan = 1;
            g_pending_slot.display_id   = self.displayID;
            g_pending_slot.pts_s        = sample_time_s;
            g_pending_slot.snap_t_ns    = t_track0;
            g_pending_slot.hint         = hint;
            g_has_pending_slot          = 1;
            if (!g_worker_scheduled) {
                g_worker_scheduled = 1;
                atomic_store_explicit(&g_worker_busy, 1, memory_order_release);
                should_dispatch = 1;
            }
            pthread_mutex_unlock(&g_slot_mu);

            if (should_dispatch && g_infer_q) {
                dispatch_async(g_infer_q, ^{
                    mango_run_infer_worker(expected_gen);
                });
            }
        } else if (did_scroll_shift || cfg.scroll_tracking) {
            atomic_fetch_add_explicit(&g_anes_saved, 1uLL, memory_order_relaxed);
        }
    }
}

- (void)stream:(SCStream *)stream didStopWithError:(NSError *)error {
    (void)stream;
    if (atomic_load_explicit(&g_stream_gen, memory_order_acquire) != self.streamGen) return;
    int32_t was_running = atomic_exchange_explicit(&g_stream_running, 0, memory_order_acq_rel);
    atomic_store_explicit(&g_active_regions, 0uLL, memory_order_relaxed);
    uint64_t gen = atomic_load_explicit(&g_engine_gen, memory_order_acquire);
    mango_run_main_async(^{
        if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != gen) return;
        [g_overlay clearOverlay];
    });

    int32_t err_code = error ? (int32_t)error.code : -1;
    const char *err_desc = (error && error.localizedDescription.UTF8String)
        ? error.localizedDescription.UTF8String
        : "SCStream stopped with error";
    if (error) {
        mango_set_error(err_code, err_desc);
    }
    if (was_running || error) {
        mango_wake_pipe_notify(&g_wake_pipe);
    }
    if (error && !atomic_load_explicit(&g_system_asleep, memory_order_acquire) &&
        !atomic_load_explicit(&g_screen_locked, memory_order_acquire)) {
        mango_schedule_retry(gen, err_code);
    }
}

@end

static MangoStreamDelegate *g_stream_delegate = nil;

/* ============================================================================
 * Error Surfacing & Exponential Backoff Retry
 * ============================================================================ */

static void mango_set_error(int32_t code, const char *msg) {
    pthread_mutex_lock(&g_err_mu);
    atomic_store_explicit(&g_last_err_code, code, memory_order_release);
    (void)mango_copy_cstr(msg ? msg : "unknown error", g_last_err_msg, sizeof(g_last_err_msg));
    pthread_mutex_unlock(&g_err_mu);
}

static void mango_clear_error(void) {
    pthread_mutex_lock(&g_err_mu);
    int32_t prev = atomic_exchange_explicit(&g_last_err_code, 0, memory_order_acq_rel);
    g_last_err_msg[0] = '\0';
    pthread_mutex_unlock(&g_err_mu);
    if (prev != 0 && g_wake_inited) {
        mango_wake_pipe_notify(&g_wake_pipe);
    }
}

static void mango_schedule_retry(uint64_t expected_egen, int32_t err_code) {
    /* Terminal user-declined (-3801): never spin-retry */
    if (err_code == -3801) return;

    int32_t attempt = atomic_fetch_add_explicit(&g_retry_attempts, 1, memory_order_acq_rel);
    if (attempt >= 5) return;

    static const int64_t kBackoffMs[5] = { 500, 1000, 2000, 5000, 5000 };
    int64_t delay_ms = kBackoffMs[attempt];
    uint64_t rgen = atomic_fetch_add_explicit(&g_retry_gen, 1uLL, memory_order_acq_rel) + 1uLL;

    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, delay_ms * NSEC_PER_MSEC),
                   dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != expected_egen) return;
        if (atomic_load_explicit(&g_retry_gen, memory_order_acquire) != rgen) return;
        if (!atomic_load_explicit(&g_started, memory_order_acquire)) return;
        if (atomic_load_explicit(&g_system_asleep, memory_order_acquire) ||
            atomic_load_explicit(&g_screen_locked, memory_order_acquire)) {
            return;
        }
        mango_reconcile_stream_ex(1);
    });
}

/* ============================================================================
 * Display Hotplug Callback (300 ms debounced, generation-fenced)
 * ============================================================================ */

static void mango_display_reconfig_cb(
    CGDirectDisplayID display,
    CGDisplayChangeSummaryFlags flags,
    void *userInfo
) {
    (void)display;
    (void)userInfo;
    if (flags & kCGDisplayBeginConfigurationFlag) return;
    if (!atomic_load_explicit(&g_started, memory_order_acquire)) return;

    uint64_t rgen = atomic_fetch_add_explicit(&g_reconfig_gen, 1uLL, memory_order_acq_rel) + 1uLL;
    uint64_t egen = atomic_load_explicit(&g_engine_gen, memory_order_acquire);
    dispatch_queue_t q = g_reconfig_q ?: dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 300 * NSEC_PER_MSEC), q, ^{
        if (atomic_load_explicit(&g_reconfig_gen, memory_order_acquire) != rgen) return;
        if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != egen) return;
        if (!atomic_load_explicit(&g_started, memory_order_acquire)) return;
        mango_reconcile_stream_ex(1);
    });
}

/* ============================================================================
 * SCStream Start / Stop / Reconcile (0.0% Idle CPU When Disabled/Paused/Ignored)
 * ============================================================================ */

static CGDirectDisplayID mango_pick_display_id(int32_t display_mode) {
    CGDirectDisplayID main_id = CGMainDisplayID();
    if (display_mode == MANGO_DISPLAY_MAIN) return main_id;

    CGEventRef ev = CGEventCreate(NULL);
    if (ev) {
        CGPoint loc = CGEventGetLocation(ev);
        CFRelease(ev);
        CGDirectDisplayID displays[16];
        uint32_t count = 0u;
        if (CGGetDisplaysWithPoint(loc, 16u, displays, &count) == kCGErrorSuccess && count > 0u) {
            return displays[0];
        }
    }
    return main_id;
}

static int32_t mango_effective_cadence_ms(CGDirectDisplayID disp_id, int32_t requested_ms) {
    int32_t ms = mango_clampi(requested_ms, 8, 1000);
    if (ms < 16) {
        double hz = 60.0;
        CGDisplayModeRef mode = CGDisplayCopyDisplayMode(disp_id);
        if (mode) {
            double r = CGDisplayModeGetRefreshRate(mode);
            CGDisplayModeRelease(mode);
            if (r > 1.0) hz = r;
        }
        return (hz >= 90.0) ? 8 : 16;
    }
    return ms;
}

static SCStreamConfiguration *mango_make_stream_cfg(CGDirectDisplayID disp_id, int32_t cadence_ms) {
    CGRect bounds = CGDisplayBounds(disp_id);
    double tw = (bounds.size.width  > 0.0) ? round(bounds.size.width)  : 1280.0;
    double th = (bounds.size.height > 0.0) ? round(bounds.size.height) : 800.0;
    const double max_dim = 960.0;
    double m = (tw > th) ? tw : th;
    if (m > max_dim) {
        double r = max_dim / m;
        tw = round(tw * r);
        th = round(th * r);
    }
    size_t w = (tw >= 64.0) ? (size_t)tw : 64u;
    size_t h = (th >= 64.0) ? (size_t)th : 64u;
    /* Keep even dimensions for clean SIMD 2x2 downscale */
    w &= ~(size_t)1u;
    h &= ~(size_t)1u;

    int32_t eff_ms = mango_effective_cadence_ms(disp_id, cadence_ms);
    SCStreamConfiguration *sc = [[SCStreamConfiguration alloc] init];
    sc.width        = w;
    sc.height       = h;
    sc.pixelFormat  = kCVPixelFormatType_32BGRA;
    sc.colorSpaceName = kCGColorSpaceSRGB;
    sc.queueDepth   = 2;
    sc.showsCursor  = NO;
    sc.capturesAudio = NO;
    sc.scalesToFit  = YES;
    sc.minimumFrameInterval = CMTimeMake((int64_t)eff_ms, 1000);
    if (@available(macOS 14.0, *)) {
        sc.preservesAspectRatio = YES;
        sc.captureResolution    = SCCaptureResolutionNominal;
        sc.shouldBeOpaque       = YES;
    }
    if (@available(macOS 15.0, *)) {
        sc.showMouseClicks     = NO;
        sc.captureDynamicRange = SCCaptureDynamicRangeSDR;
        sc.captureMicrophone   = NO;
    }
    return sc;
}

static void mango_stop_stream_locked(void) {
    atomic_fetch_add_explicit(&g_stream_gen, 1uLL, memory_order_acq_rel);
    SCStream *old = g_sc_stream;
    g_sc_stream = nil;
    g_stream_delegate = nil;
    g_stream_display_id = 0;

    int32_t was_running = atomic_exchange_explicit(&g_stream_running, 0, memory_order_acq_rel);
    atomic_store_explicit(&g_active_regions, 0uLL, memory_order_relaxed);

    if (old) {
        [old stopCaptureWithCompletionHandler:^(NSError * _Nullable err) {
            (void)err;
        }];
    }

    uint64_t gen = atomic_load_explicit(&g_engine_gen, memory_order_acquire);
    mango_run_main_async(^{
        if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != gen) return;
        [g_overlay clearOverlay];
    });

    if (was_running) {
        mango_wake_pipe_notify(&g_wake_pipe);
    }
}

static void mango_set_stream_live_rate(int32_t target_ms) {
    int32_t clamped = mango_clampi(target_ms, 8, 1000);
    if (atomic_load_explicit(&g_stream_live_ms, memory_order_acquire) == clamped) return;
    if (!atomic_load_explicit(&g_stream_running, memory_order_acquire)) return;
    dispatch_queue_t q = g_reconfig_q ?: dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
    dispatch_async(q, ^{
        SCStream *st = nil;
        CGDirectDisplayID disp = 0;
        pthread_mutex_lock(&g_lifecycle_mu);
        if (g_sc_stream && g_stream_display_id != 0 &&
            atomic_load_explicit(&g_stream_live_ms, memory_order_acquire) != clamped) {
            st = g_sc_stream;
            disp = g_stream_display_id;
            atomic_store_explicit(&g_stream_live_ms, clamped, memory_order_release);
        }
        pthread_mutex_unlock(&g_lifecycle_mu);
        if (st && disp != 0) {
            SCStreamConfiguration *newCfg = mango_make_stream_cfg(disp, clamped);
            [st updateConfiguration:newCfg completionHandler:^(NSError * _Nullable err) {
                (void)err;
            }];
        }
    });
}

static void mango_reconcile_stream(void) {
    mango_reconcile_stream_ex(0);
}

static void mango_reconcile_stream_ex(int32_t force_restart) {
    pthread_mutex_lock(&g_lifecycle_mu);
    if (!atomic_load_explicit(&g_started, memory_order_acquire)) {
        pthread_mutex_unlock(&g_lifecycle_mu);
        return;
    }

    MangoConfig cfg = mango_snapshot_config();
    int32_t ignored = atomic_load_explicit(&g_app_ignored, memory_order_acquire);
    int32_t ready   = atomic_load_explicit(&g_models_ready, memory_order_acquire);
    int32_t asleep  = atomic_load_explicit(&g_system_asleep, memory_order_acquire);
    int32_t locked  = atomic_load_explicit(&g_screen_locked, memory_order_acquire);
    int32_t perm    = CGPreflightScreenCaptureAccess() ? 1 : 0;
    int32_t should_run = (cfg.enabled && !cfg.paused && !ignored && ready && perm && !asleep && !locked) ? 1 : 0;

    if (!should_run) {
        atomic_fetch_add_explicit(&g_retry_gen, 1uLL, memory_order_acq_rel);
        mango_stop_stream_locked();
        pthread_mutex_unlock(&g_lifecycle_mu);
        return;
    }

    CGDirectDisplayID target_disp = mango_pick_display_id(cfg.display_mode);

    /* If already running on the same display, hot-update cadence without restarting stream */
    if (!force_restart && g_sc_stream && g_stream_display_id == target_disp) {
        if (g_stream_cadence_ms != cfg.cadence_ms) {
            g_stream_cadence_ms = cfg.cadence_ms;
            atomic_store_explicit(&g_stream_live_ms, cfg.cadence_ms, memory_order_release);
            SCStreamConfiguration *newCfg = mango_make_stream_cfg(target_disp, cfg.cadence_ms);
            [g_sc_stream updateConfiguration:newCfg completionHandler:^(NSError * _Nullable err) {
                (void)err;
            }];
        }
        pthread_mutex_unlock(&g_lifecycle_mu);
        return;
    }

    /* Restart cleanly on new display / reconfigured topology */
    if (g_sc_stream) {
        mango_stop_stream_locked();
    }

    uint64_t sgen = atomic_fetch_add_explicit(&g_stream_gen, 1uLL, memory_order_acq_rel) + 1uLL;
    uint64_t egen = atomic_load_explicit(&g_engine_gen, memory_order_acquire);
    int32_t cadence_ms = cfg.cadence_ms;
    g_stream_display_id = target_disp;
    g_stream_cadence_ms = cadence_ms;
    atomic_store_explicit(&g_stream_live_ms, cadence_ms, memory_order_release);
    pthread_mutex_unlock(&g_lifecycle_mu);

    [SCShareableContent getShareableContentExcludingDesktopWindows:NO
                                               onScreenWindowsOnly:YES
                                                 completionHandler:^(SCShareableContent * _Nullable sc,
                                                                     NSError * _Nullable err) {
        if (atomic_load_explicit(&g_stream_gen, memory_order_acquire) != sgen ||
            atomic_load_explicit(&g_engine_gen, memory_order_acquire) != egen) {
            return;
        }
        if (err || !sc) {
            int32_t code = err ? (int32_t)err.code : -1;
            const char *msg = (err && err.localizedDescription.UTF8String)
                ? err.localizedDescription.UTF8String
                : "getShareableContent failed";
            mango_set_error(code, msg);
            mango_wake_pipe_notify(&g_wake_pipe);
            mango_schedule_retry(egen, code);
            return;
        }

        SCDisplay *matched = nil;
        for (SCDisplay *d in sc.displays) {
            if (d.displayID == target_disp) {
                matched = d;
                break;
            }
        }
        if (!matched) matched = sc.displays.firstObject;
        if (!matched) {
            mango_set_error(-2, "no shareable display available");
            mango_wake_pipe_notify(&g_wake_pipe);
            mango_schedule_retry(egen, -2);
            return;
        }

        /* Exclude our own PID (overlay + Blood dashboard) for zero feedback loop */
        pid_t self_pid = getpid();
        NSMutableArray<SCRunningApplication *> *excluded = [NSMutableArray arrayWithCapacity:1];
        for (SCRunningApplication *app in sc.applications) {
            if (app.processID == self_pid) {
                [excluded addObject:app];
            }
        }

        SCContentFilter *filter = [[SCContentFilter alloc] initWithDisplay:matched
                                                     excludingApplications:excluded
                                                          exceptingWindows:@[]];
        if (!filter) {
            mango_set_error(-3, "failed to create SCContentFilter");
            mango_wake_pipe_notify(&g_wake_pipe);
            return;
        }

        SCStreamConfiguration *scCfg = mango_make_stream_cfg(matched.displayID, cadence_ms);
        MangoStreamDelegate *del = [[MangoStreamDelegate alloc] init];
        del.streamGen = sgen;
        del.displayID = matched.displayID;

        SCStream *stream = [[SCStream alloc] initWithFilter:filter
                                              configuration:scCfg
                                                   delegate:del];
        if (!stream) {
            mango_set_error(-4, "failed to create SCStream");
            mango_wake_pipe_notify(&g_wake_pipe);
            return;
        }

        NSError *addErr = nil;
        if (![stream addStreamOutput:del
                                type:SCStreamOutputTypeScreen
                  sampleHandlerQueue:g_capture_q
                               error:&addErr]) {
            int32_t code = addErr ? (int32_t)addErr.code : -5;
            const char *msg = (addErr && addErr.localizedDescription.UTF8String)
                ? addErr.localizedDescription.UTF8String
                : "addStreamOutput failed";
            mango_set_error(code, msg);
            mango_wake_pipe_notify(&g_wake_pipe);
            mango_schedule_retry(egen, code);
            return;
        }

        pthread_mutex_lock(&g_lifecycle_mu);
        if (atomic_load_explicit(&g_stream_gen, memory_order_acquire) != sgen ||
            atomic_load_explicit(&g_engine_gen, memory_order_acquire) != egen) {
            pthread_mutex_unlock(&g_lifecycle_mu);
            return;
        }
        g_sc_stream = stream;
        g_stream_delegate = del;
        g_stream_display_id = matched.displayID;
        pthread_mutex_unlock(&g_lifecycle_mu);

        [stream startCaptureWithCompletionHandler:^(NSError * _Nullable startErr) {
            if (atomic_load_explicit(&g_stream_gen, memory_order_acquire) != sgen) {
                if (!startErr) {
                    [stream stopCaptureWithCompletionHandler:^(NSError * _Nullable e2) { (void)e2; }];
                }
                return;
            }
            if (!startErr) {
                atomic_store_explicit(&g_stream_running, 1, memory_order_release);
                mango_clear_error();
                atomic_store_explicit(&g_retry_attempts, 0, memory_order_relaxed);
                mango_wake_pipe_notify(&g_wake_pipe);
            } else {
                pthread_mutex_lock(&g_lifecycle_mu);
                if (g_sc_stream == stream) {
                    g_sc_stream = nil;
                    g_stream_delegate = nil;
                }
                pthread_mutex_unlock(&g_lifecycle_mu);
                atomic_store_explicit(&g_stream_running, 0, memory_order_release);
                int32_t code = (int32_t)startErr.code;
                const char *msg = startErr.localizedDescription.UTF8String ?: "startCapture failed";
                mango_set_error(code, msg);
                mango_wake_pipe_notify(&g_wake_pipe);
                mango_schedule_retry(egen, code);
            }
        }];
    }];
}

/* ============================================================================
 * NSWorkspaceDidActivateApplicationNotification (Zero Per-Frame App Polling)
 * ============================================================================ */

static void mango_update_active_app(NSRunningApplication *app) {
    NSString *name = app ? app.localizedName : nil;
    NSString *bid  = app ? app.bundleIdentifier : nil;

    int32_t new_ignored = 0;
    int32_t old_ignored = 0;

    pthread_mutex_lock(&g_app_mu);
    (void)mango_copy_cstr(name ? name.UTF8String : "", g_active_app_name, sizeof(g_active_app_name));
    (void)mango_copy_cstr(bid  ? bid.UTF8String  : "", g_active_bundle_id, sizeof(g_active_bundle_id));
    if (bid && bid.length > 0u &&
        ![bid isEqualToString:@"com.abdullah.mango"] &&
        ![bid isEqualToString:@"com.abdullah.noramlmanga"]) {
        (void)mango_copy_cstr(name ? name.UTF8String : "", g_last_ext_app_name, sizeof(g_last_ext_app_name));
        (void)mango_copy_cstr(bid.UTF8String, g_last_ext_bundle_id, sizeof(g_last_ext_bundle_id));
    }
    new_ignored = mango_ignored_matches(&g_ignored, g_active_app_name, g_active_bundle_id);
    old_ignored = atomic_exchange_explicit(&g_app_ignored, new_ignored, memory_order_acq_rel);
    pthread_mutex_unlock(&g_app_mu);

    MangoConfig cfg = mango_snapshot_config();
    int32_t disp_switched = 0;
    if (cfg.display_mode == MANGO_DISPLAY_UNDER_CURSOR &&
        g_stream_display_id != 0 &&
        mango_pick_display_id(MANGO_DISPLAY_UNDER_CURSOR) != g_stream_display_id) {
        disp_switched = 1;
    }

    if (new_ignored != old_ignored || disp_switched) {
        mango_reconcile_stream();
        mango_wake_pipe_notify(&g_wake_pipe);
    }
}

/* ============================================================================
 * Public C17 ABI Implementation (100% Parity with mango_engine_linux.c)
 * ============================================================================ */

int32_t mango_engine_start(
    const char *models_dir,
    int32_t compute_mode,
    int32_t ort_threads
) {
    @autoreleasepool {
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

        atomic_fetch_add_explicit(&g_engine_gen, 1uLL, memory_order_acq_rel);

        pthread_mutex_lock(&g_cfg_mu);
        if (!g_cfg_inited) {
            g_cfg = mango_default_config();
            g_cfg_inited = 1;
        }
        pthread_mutex_unlock(&g_cfg_mu);

        if (mango_workspace_init(&g_infer_ws) != 0) {
            pthread_mutex_unlock(&g_lifecycle_mu);
            return -1;
        }

        /* g_offline_ws is initialized lazily inside mango_engine_analyze_frame (-14 MB RAM) */

        const char *trace_path = getenv("MANGO_BENCH_TRACE");
        if (trace_path && trace_path[0] != '\0') {
            pthread_mutex_lock(&g_trace_mu);
            if (!g_trace_fp) {
                g_trace_fp = fopen(trace_path, "a");
                if (g_trace_fp) {
                    (void)setvbuf(g_trace_fp, NULL, _IOFBF, 65536u);
                    atomic_store_explicit(&g_trace_enabled, 1, memory_order_release);
                }
            }
            pthread_mutex_unlock(&g_trace_mu);
        }

        g_tracker = scroll_tracker_create();
        ScrollTrackerConfig sc_cfg = scroll_tracker_default_config();
        sc_cfg.trigger_dy_px = 36.0f;
        sc_cfg.trigger_dx_px = 48.0f;
        sc_cfg.settle_ms     = 65.0;
        scroll_state_init(&g_box_state, &sc_cfg);
        g_frame_seq = 0u;
        g_mask_base_cum_dx = 0.0f;
        g_mask_base_cum_dy = 0.0f;
        g_last_sample_time_s = 0.0;
        atomic_store_explicit(&g_worker_busy, 0, memory_order_release);
        atomic_store_explicit(&g_dl_active,   0, memory_order_release);
        os_unfair_lock_lock(&g_sync_lock);
        memset(&g_sync_state, 0, sizeof(g_sync_state));
        os_unfair_lock_unlock(&g_sync_lock);

        dispatch_queue_attr_t capAttr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0
        );
        dispatch_queue_attr_t infAttr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0
        );
        g_capture_q  = dispatch_queue_create("com.abdullah.mango.capture_q", capAttr);
        g_infer_q    = dispatch_queue_create("com.abdullah.mango.infer_q", infAttr);
        g_reconfig_q = dispatch_queue_create("com.abdullah.mango.reconfig_q", DISPATCH_QUEUE_SERIAL);

        g_overlay = [[MangoOverlayController alloc] init];

        /* Reset telemetry & resilience state */
        atomic_store_explicit(&g_frames_scanned, 0uLL, memory_order_relaxed);
        atomic_store_explicit(&g_anes_saved,     0uLL, memory_order_relaxed);
        atomic_store_explicit(&g_regions_total,  0uLL, memory_order_relaxed);
        atomic_store_explicit(&g_active_regions, 0uLL, memory_order_relaxed);
        atomic_store_explicit(&g_track_us,       0uLL, memory_order_relaxed);
        atomic_store_explicit(&g_infer_ms,       0uLL, memory_order_relaxed);
        atomic_store_explicit(&g_stream_running, 0,    memory_order_relaxed);
        atomic_store_explicit(&g_system_asleep,  0,    memory_order_relaxed);
        atomic_store_explicit(&g_screen_locked,  0,    memory_order_relaxed);
        atomic_store_explicit(&g_retry_attempts, 0,    memory_order_relaxed);
        mango_clear_error();

        /* Register zero-polling NSWorkspace frontmost-app & sleep/wake observers */
        NSWorkspace *ws = [NSWorkspace sharedWorkspace];
        NSNotificationCenter *wnc = ws.notificationCenter;
        g_workspace_observer = [wnc
            addObserverForName:NSWorkspaceDidActivateApplicationNotification
                        object:nil
                         queue:nil
                    usingBlock:^(NSNotification *note) {
                        NSRunningApplication *app = note.userInfo[NSWorkspaceApplicationKey];
                        mango_update_active_app(app);
                    }];
        g_ws_observers = [NSMutableArray arrayWithCapacity:4];
        [g_ws_observers addObject:[wnc
            addObserverForName:NSWorkspaceWillSleepNotification
                        object:nil
                         queue:nil
                    usingBlock:^(NSNotification *note) {
                        (void)note;
                        atomic_store_explicit(&g_system_asleep, 1, memory_order_release);
                        mango_reconcile_stream();
                    }]];
        [g_ws_observers addObject:[wnc
            addObserverForName:NSWorkspaceScreensDidSleepNotification
                        object:nil
                         queue:nil
                    usingBlock:^(NSNotification *note) {
                        (void)note;
                        atomic_store_explicit(&g_system_asleep, 1, memory_order_release);
                        mango_reconcile_stream();
                    }]];
        [g_ws_observers addObject:[wnc
            addObserverForName:NSWorkspaceDidWakeNotification
                        object:nil
                         queue:nil
                    usingBlock:^(NSNotification *note) {
                        (void)note;
                        atomic_store_explicit(&g_system_asleep, 0, memory_order_release);
                        atomic_store_explicit(&g_retry_attempts, 0, memory_order_relaxed);
                        mango_reconcile_stream_ex(1);
                    }]];
        [g_ws_observers addObject:[wnc
            addObserverForName:NSWorkspaceScreensDidWakeNotification
                        object:nil
                         queue:nil
                    usingBlock:^(NSNotification *note) {
                        (void)note;
                        atomic_store_explicit(&g_system_asleep, 0, memory_order_release);
                        atomic_store_explicit(&g_retry_attempts, 0, memory_order_relaxed);
                        mango_reconcile_stream_ex(1);
                    }]];

        /* Register session lock/unlock distributed observers */
        NSDistributedNotificationCenter *dnc = [NSDistributedNotificationCenter defaultCenter];
        g_dist_observers = [NSMutableArray arrayWithCapacity:2];
        [g_dist_observers addObject:[dnc
            addObserverForName:@"com.apple.screenIsLocked"
                        object:nil
                         queue:nil
                    usingBlock:^(NSNotification *note) {
                        (void)note;
                        atomic_store_explicit(&g_screen_locked, 1, memory_order_release);
                        mango_reconcile_stream();
                    }]];
        [g_dist_observers addObject:[dnc
            addObserverForName:@"com.apple.screenIsUnlocked"
                        object:nil
                         queue:nil
                    usingBlock:^(NSNotification *note) {
                        (void)note;
                        atomic_store_explicit(&g_screen_locked, 0, memory_order_release);
                        atomic_store_explicit(&g_retry_attempts, 0, memory_order_relaxed);
                        mango_reconcile_stream_ex(1);
                    }]];

        /* Register display hotplug callback */
        if (!g_display_cb_registered) {
            if (CGDisplayRegisterReconfigurationCallback(mango_display_reconfig_cb, NULL) == kCGErrorSuccess) {
                g_display_cb_registered = 1;
            }
        }

        mango_update_active_app(ws.frontmostApplication);

        /* Load all 5 winning static FP16 ANE models (shared OrtEnv via ort_shim_open_ex) */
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
        uint64_t warmup_gen = atomic_load_explicit(&g_engine_gen, memory_order_acquire);
        dispatch_queue_t wq = g_infer_q;
        MangoOverlayController *ov_warm = g_overlay;
        pthread_mutex_unlock(&g_lifecycle_mu);

        /* Pre-create hidden 1x overlay window once so first blur never stalls WindowServer! */
        mango_run_main_async(^{
            if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != warmup_gen) return;
            [ov_warm ensureWindowForDisplay:CGMainDisplayID()];
        });

        /* Pre-warm all 5 ANE models once in background so page #1 runs in 13 ms (zero cold stall, 0 MB growth!) */
        if (mrc == 0 && wq) {
            dispatch_async(wq, ^{
                @autoreleasepool {
                    if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != warmup_gen) return;
                    pthread_mutex_lock(&g_models_mu);
                    if (g_models.ready && g_infer_ws.allocated) {
                        memset(g_infer_ws.buf_640, 0, MANGO_BUF640_ELEMS * sizeof(float));
                        uint64_t ol = 0u;
                        int64_t d0 = 0, d1 = 0, d2 = 0;
                        if (g_models.stage0_gate) {
                            (void)mango_backend_run_f32(g_models.stage0_gate, g_infer_ws.buf_384, MANGO_BUF384_ELEMS,
                                                        1, 3, 384, 384, g_infer_ws.out_buf, MANGO_OUT_BUF_CAP, &ol, &d0, &d1, &d2);
                        }
                        if (g_models.stage1_booru) {
                            uint32_t w1 = g_models.stage1_in_w, h1 = g_models.stage1_in_h;
                            float *b1 = (w1 == 640u && h1 == 640u) ? g_infer_ws.buf_640 : g_infer_ws.buf_aux;
                            (void)mango_backend_run_f32(g_models.stage1_booru, b1, (uint64_t)3u * w1 * h1,
                                                        1, 3, (int64_t)h1, (int64_t)w1, g_infer_ws.out_buf, MANGO_OUT_BUF_CAP, &ol, &d0, &d1, &d2);
                        }
                        if (g_models.stage1b_nevermore) {
                            (void)mango_backend_run_f32(g_models.stage1b_nevermore, g_infer_ws.buf_640, MANGO_BUF640_ELEMS,
                                                        1, 3, 640, 640, g_infer_ws.out_buf, MANGO_OUT_BUF_CAP, &ol, &d0, &d1, &d2);
                        }
                        if (g_models.stage2a_balloon) {
                            uint32_t sz = g_models.stage2a_in_size;
                            (void)mango_backend_run_f32(g_models.stage2a_balloon, g_infer_ws.buf_aux, (uint64_t)3u * sz * sz,
                                                        1, 3, (int64_t)sz, (int64_t)sz, g_infer_ws.out_buf, MANGO_OUT_BUF_CAP, &ol, &d0, &d1, &d2);
                        }
                        if (g_models.stage2b_manga109) {
                            (void)mango_backend_run_f32(g_models.stage2b_manga109, g_infer_ws.buf_640, MANGO_BUF640_ELEMS,
                                                        1, 3, 640, 640, g_infer_ws.out_buf, MANGO_OUT_BUF_CAP, &ol, &d0, &d1, &d2);
                        }
                    }
                    pthread_mutex_unlock(&g_models_mu);
                }
            });
        }

        mango_reconcile_stream();
        mango_wake_pipe_notify(&g_wake_pipe);
        return (mrc == 0) ? 0 : -2;
    }
}

void mango_engine_stop(void) {
    @autoreleasepool {
        pthread_mutex_lock(&g_lifecycle_mu);
        if (!atomic_load_explicit(&g_started, memory_order_acquire)) {
            pthread_mutex_unlock(&g_lifecycle_mu);
            return;
        }

        atomic_store_explicit(&g_started, 0, memory_order_release);
        atomic_fetch_add_explicit(&g_engine_gen, 1uLL, memory_order_acq_rel);
        atomic_fetch_add_explicit(&g_retry_gen, 1uLL, memory_order_acq_rel);
        atomic_fetch_add_explicit(&g_reconfig_gen, 1uLL, memory_order_acq_rel);

        mango_stop_stream_locked();

        if (g_display_cb_registered) {
            (void)CGDisplayRemoveReconfigurationCallback(mango_display_reconfig_cb, NULL);
            g_display_cb_registered = 0;
        }
        NSNotificationCenter *wnc = [NSWorkspace sharedWorkspace].notificationCenter;
        if (g_workspace_observer) {
            [wnc removeObserver:g_workspace_observer];
            g_workspace_observer = nil;
        }
        if (g_ws_observers) {
            for (id obs in g_ws_observers) {
                [wnc removeObserver:obs];
            }
            g_ws_observers = nil;
        }
        if (g_dist_observers) {
            NSDistributedNotificationCenter *dnc = [NSDistributedNotificationCenter defaultCenter];
            for (id obs in g_dist_observers) {
                [dnc removeObserver:obs];
            }
            g_dist_observers = nil;
        }

        dispatch_queue_t cq = g_capture_q;
        dispatch_queue_t iq = g_infer_q;
        pthread_mutex_unlock(&g_lifecycle_mu);

        /* Drain serial queues safely (neither queue ever syncs to main -> deadlock-free).
         * Second capture_q sync drains any final async result block posted by infer_q. */
        if (cq) dispatch_sync(cq, ^{});
        if (iq) dispatch_sync(iq, ^{});
        if (cq) dispatch_sync(cq, ^{});

        MangoOverlayController *ov = g_overlay;
        mango_run_main_sync(^{
            [ov shutdownOverlay];
        });

        pthread_mutex_lock(&g_lifecycle_mu);
        g_overlay = nil;
        g_capture_q = nil;
        g_infer_q = nil;
        g_reconfig_q = nil;

        if (g_tracker) {
            scroll_tracker_destroy(g_tracker);
            g_tracker = NULL;
        }

        pthread_mutex_lock(&g_slot_mu);
        mango_release_slot(&g_pending_slot);
        mango_release_slot(&g_worker_slot);
        memset(&g_pending_slot, 0, sizeof(g_pending_slot));
        memset(&g_worker_slot,  0, sizeof(g_worker_slot));
        g_has_pending_slot = 0;
        g_worker_scheduled = 0;
        atomic_store_explicit(&g_worker_busy, 0, memory_order_release);
        pthread_mutex_unlock(&g_slot_mu);

        for (uint32_t i = 0u; i < 2u; i++) {
            free(g_mask_scratch[i]);
            g_mask_scratch[i] = NULL;
            g_mask_scratch_cap[i] = 0u;
        }
        g_mask_scratch_idx = 0u;

        os_unfair_lock_lock(&g_sync_lock);
        memset(&g_sync_state, 0, sizeof(g_sync_state));
        os_unfair_lock_unlock(&g_sync_lock);
        atomic_store_explicit(&g_dl_active, 0, memory_order_release);
        mango_clear_perf_activity();
        g_baked_count = 0u;
        g_baked_shield_count = 0u;
        g_baked_style_sig = 0u;
        g_last_shield_scan_ms = 0.0;

        pthread_mutex_lock(&g_trace_mu);
        atomic_store_explicit(&g_trace_enabled, 0, memory_order_release);
        if (g_trace_fp) {
            fflush(g_trace_fp);
            fclose(g_trace_fp);
            g_trace_fp = NULL;
        }
        pthread_mutex_unlock(&g_trace_mu);

        pthread_mutex_lock(&g_models_mu);
        mango_models_close(&g_models);
        mango_workspace_destroy(&g_infer_ws);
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
}

int32_t mango_engine_reload_models(
    const char *models_dir,
    int32_t compute_mode,
    int32_t ort_threads
) {
    @autoreleasepool {
        MangoModels next_models;
        int32_t rc = mango_models_load(models_dir, compute_mode, ort_threads, &next_models);
        if (rc != 0) {
            return rc;
        }

        MangoModels prev_models;
        pthread_mutex_lock(&g_models_mu);
        prev_models = g_models;
        g_models    = next_models;
        atomic_store_explicit(&g_active_mode,  next_models.active_mode, memory_order_release);
        atomic_store_explicit(&g_models_ready, 1,                       memory_order_release);
        pthread_mutex_unlock(&g_models_mu);

        mango_models_close(&prev_models);
        mango_reconcile_stream();
        if (g_wake_inited) {
            mango_wake_pipe_notify(&g_wake_pipe);
        }
        return 0;
    }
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

    int32_t style_changed = 0;
    pthread_mutex_lock(&g_cfg_mu);
    if (g_cfg_inited) {
        if (g_cfg.style_mode  != next.style_mode  ||
            g_cfg.blur_radius != next.blur_radius ||
            g_cfg.feather_px  != next.feather_px  ||
            g_cfg.padding_px  != next.padding_px  ||
            g_cfg.mosaic_block != next.mosaic_block ||
            fabsf(g_cfg.dim_opacity - next.dim_opacity) > 0.005f ||
            g_cfg.debug_boxes != next.debug_boxes) {
            style_changed = 1;
        }
    }
    g_cfg = next;
    g_cfg_inited = 1;
    pthread_mutex_unlock(&g_cfg_mu);

    mango_reconcile_stream();

    /* Re-render active overlay immediately when visual style changes while active */
    if (style_changed && next.enabled && !next.paused &&
        atomic_load_explicit(&g_started, memory_order_acquire) &&
        atomic_load_explicit(&g_active_regions, memory_order_acquire) > 0uLL &&
        g_capture_q) {
        uint64_t gen = atomic_load_explicit(&g_engine_gen, memory_order_acquire);
        CGDirectDisplayID disp = mango_pick_display_id(next.display_mode);
        dispatch_async(g_capture_q, ^{
            if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != gen) return;
            if (g_last_frame_w > 0u && g_last_frame_h > 0u && g_box_state.explicit_count > 0u) {
                g_baked_count = 0u; /* Force mask re-bake on style change */
                MangoConfig cur = mango_snapshot_config();
                mango_submit_overlay_update(g_last_frame_w, g_last_frame_h, disp, NULL, 0u, &cur);
            }
        });
    }
}

void mango_engine_set_ignored_apps(const char *newline_separated_ids) {
    int32_t new_ignored = 0;
    int32_t old_ignored = 0;

    pthread_mutex_lock(&g_app_mu);
    mango_ignored_parse(&g_ignored, newline_separated_ids);
    new_ignored = mango_ignored_matches(&g_ignored, g_active_app_name, g_active_bundle_id);
    old_ignored = atomic_exchange_explicit(&g_app_ignored, new_ignored, memory_order_acq_rel);
    pthread_mutex_unlock(&g_app_mu);

    if (new_ignored != old_ignored) {
        mango_reconcile_stream();
        if (g_wake_inited) {
            mango_wake_pipe_notify(&g_wake_pipe);
        }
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

    MangoConfig cfg = mango_snapshot_config();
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
