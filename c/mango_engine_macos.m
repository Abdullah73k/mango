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
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <QuartzCore/QuartzCore.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>
#import <objc/message.h>

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "mango_engine.h"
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

    CGContextRef ctx = CGBitmapContextCreate(
        NULL, (size_t)mw, (size_t)mh, 8u, (size_t)mw, NULL, (CGBitmapInfo)kCGImageAlphaOnly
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
}
- (void)ensureWindowForDisplay:(CGDirectDisplayID)dispID;
- (void)applyPayload:(MangoOverlayRenderPayload *)payload;
- (void)translateMaskByNormDx:(float)ndx normDy:(float)ndy;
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
        _backdropHostLayer.frame = full;

        if (_hasCABackdropLayer && _hasRealGaussianCAFilter) {
            CALayer *bdl = (CALayer *)[[bdlCls alloc] init];
            bdl.frame = full;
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
        _tintLayer.hidden = YES;
        [_backdropHostLayer addSublayer:_tintLayer];

        _backdropMaskLayer = [CALayer layer];
        _backdropMaskLayer.frame = full;
        _backdropMaskLayer.contentsGravity = kCAGravityResize;
        if (_fallbackVEV && _fallbackVEV.layer) {
            _fallbackVEV.layer.mask = _backdropMaskLayer;
        } else {
            _backdropHostLayer.mask = _backdropMaskLayer;
        }
        _backdropHostLayer.hidden = YES;
        [_clipLayer addSublayer:_backdropHostLayer];

        _mosaicHostLayer = [CALayer layer];
        _mosaicHostLayer.geometryFlipped = YES;
        _mosaicHostLayer.frame = full;
        _mosaicHostLayer.hidden = YES;

        _mosaicMaskLayer = [CALayer layer];
        _mosaicMaskLayer.frame = full;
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
}

- (void)applyPayload:(MangoOverlayRenderPayload *)payload {
    if (!payload || payload->_regionCount == 0u || !payload->_maskImage) {
        [self clearOverlay];
        return;
    }
    [self ensureWindowForDisplay:payload->_displayID];
    if (!_window || !_clipLayer) return;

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
        _mosaicHostLayer.transform = CATransform3DIdentity;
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
        _backdropMaskLayer.transform = CATransform3DIdentity;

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
        _debugLayer.transform = CATransform3DIdentity;
        _debugLayer.hidden = NO;
    } else {
        _debugLayer.hidden = YES;
        _debugLayer.contents = nil;
    }

    [CATransaction commit];

    if (!_window.isVisible) {
        [_window orderFrontRegardless];
    }
}

/* 120 Hz zero-redraw scroll lock-on (0.02 ms, 0 bytes uploaded!) */
- (void)translateMaskByNormDx:(float)ndx normDy:(float)ndy {
    if (!_window || !_window.isVisible) return;
    CGFloat dxPt = (CGFloat)ndx * _viewSize.width;
    CGFloat dyPt = (CGFloat)ndy * _viewSize.height;
    CATransform3D t = CATransform3DMakeTranslation(dxPt, dyPt, 0.0);

    [CATransaction begin];
    [CATransaction setDisableActions:YES];
    if (_activeStyle == MANGO_STYLE_MOSAIC) {
        _mosaicHostLayer.transform = t;
    } else {
        _backdropMaskLayer.transform = t;
    }
    if (_debugLayer && !_debugLayer.hidden) {
        _debugLayer.transform = t;
    }
    [CATransaction commit];
}

- (void)clearOverlay {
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
    if (_window) {
        [self clearOverlay];
        [_window close];
    }
    _debugLayer = nil;
    _mosaicPool = [NSMutableArray array];
    _mosaicMaskLayer = nil;
    _mosaicHostLayer = nil;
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
    uint8_t *bgra;
    size_t   cap;
    uint32_t w;
    uint32_t h;
    uint32_t stride;
    uint64_t frame_seq;
    uint32_t cut_epoch;
    int32_t  is_full_scan;
    CGDirectDisplayID display_id;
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

static MangoModels         g_models;
static MangoInferWorkspace g_infer_ws;
static MangoInferWorkspace g_offline_ws;
static pthread_mutex_t     g_offline_mu = PTHREAD_MUTEX_INITIALIZER;

/* Track A owned (only touched on g_capture_q) */
static dispatch_queue_t    g_capture_q = nil;
static dispatch_queue_t    g_infer_q   = nil;
static ScrollTracker      *g_tracker   = NULL;
static ScrollBoxState      g_box_state;
static uint64_t            g_frame_seq = 0u;
static float               g_mask_base_cum_dx = 0.0f;
static float               g_mask_base_cum_dy = 0.0f;
static uint32_t            g_last_frame_w = 0u;
static uint32_t            g_last_frame_h = 0u;

/* Single-slot latest-frame coalescing (double-buffered zero-copy swap under g_slot_mu) */
static MangoFrameSlot      g_pending_slot;
static MangoFrameSlot      g_worker_slot;
static int32_t             g_has_pending_slot = 0;
static int32_t             g_worker_scheduled = 0;

/* Overlay & Workspace Observer & SCStream */
static MangoOverlayController *g_overlay = nil;
static id                      g_workspace_observer = nil;
static SCStream               *g_sc_stream = nil;
static CGDirectDisplayID       g_stream_display_id = 0;
static int32_t                 g_stream_cadence_ms = 16;

/* Forward declarations */
static void mango_reconcile_stream(void);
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

static void mango_ensure_slot_cap(MangoFrameSlot *s, size_t needed) {
    if (s->bgra && s->cap >= needed) return;
    size_t alloc_sz = (needed + 4095u) & ~(size_t)4095u;
    uint8_t *nb = (uint8_t *)malloc(alloc_sz);
    if (!nb) return;
    free(s->bgra);
    s->bgra = nb;
    s->cap  = alloc_sz;
}

/* ============================================================================
 * Track B: Single-Slot Latest-Frame Async ANE Inference Worker
 * ============================================================================ */

static void mango_run_infer_worker(uint64_t expected_gen) {
    for (;;) {
        if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != expected_gen ||
            !atomic_load_explicit(&g_started, memory_order_acquire)) {
            pthread_mutex_lock(&g_slot_mu);
            g_has_pending_slot = 0;
            g_worker_scheduled = 0;
            pthread_mutex_unlock(&g_slot_mu);
            return;
        }

        /* O(1) double-buffer swap under g_slot_mu -> ZERO frame copy on worker pop */
        pthread_mutex_lock(&g_slot_mu);
        if (!g_has_pending_slot) {
            g_worker_scheduled = 0;
            pthread_mutex_unlock(&g_slot_mu);
            return;
        }
        MangoFrameSlot tmp = g_worker_slot;
        g_worker_slot      = g_pending_slot;
        g_pending_slot     = tmp;
        g_has_pending_slot = 0;
        pthread_mutex_unlock(&g_slot_mu);

        if (!g_worker_slot.bgra || g_worker_slot.w == 0u || g_worker_slot.h == 0u) {
            continue;
        }

        MangoConfig cfg = mango_snapshot_config();
        if (!cfg.enabled || cfg.paused ||
            atomic_load_explicit(&g_app_ignored, memory_order_acquire)) {
            continue;
        }

        MangoCascadeResult res;
        memset(&res, 0, sizeof(res));

        pthread_mutex_lock(&g_models_mu);
        int32_t rc = mango_run_cascade(
            &g_models, &g_infer_ws, &cfg,
            g_worker_slot.bgra, g_worker_slot.w, g_worker_slot.h, g_worker_slot.stride,
            1 /* BGRA */, &res
        );
        pthread_mutex_unlock(&g_models_mu);

        if (rc != 0) continue;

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

        /* Copy arrays for async block onto capture_q (or stack-copy via NSData) */
        NSData *expData = (n_exp > 0u) ? [NSData dataWithBytes:new_exp length:n_exp * sizeof(ScrollBox)] : nil;
        NSData *shData  = (n_sh  > 0u) ? [NSData dataWithBytes:new_sh  length:n_sh  * sizeof(ScrollBox)] : nil;

        /* For Mosaic mode, snapshot BGRA only when style==MOSAIC && n_exp>0 */
        NSData *mosaicFrame = nil;
        if (cfg.style_mode == MANGO_STYLE_MOSAIC && n_exp > 0u) {
            mosaicFrame = [NSData dataWithBytes:g_worker_slot.bgra
                                         length:(NSUInteger)g_worker_slot.h * (NSUInteger)g_worker_slot.stride];
        }

        uint64_t snap_seq       = g_worker_slot.frame_seq;
        uint32_t snap_epoch     = g_worker_slot.cut_epoch;
        uint32_t snap_w         = g_worker_slot.w;
        uint32_t snap_h         = g_worker_slot.h;
        uint32_t snap_stride    = g_worker_slot.stride;
        int32_t  snap_full      = g_worker_slot.is_full_scan;
        CGDirectDisplayID disp  = g_worker_slot.display_id;

        dispatch_queue_t cq = g_capture_q;
        if (!cq) continue;

        dispatch_async(cq, ^{
            if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != expected_gen) return;
            MangoConfig cur_cfg = mango_snapshot_config();
            if (!cur_cfg.enabled || cur_cfg.paused ||
                atomic_load_explicit(&g_app_ignored, memory_order_acquire)) {
                return;
            }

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
                snap_full,
                &inf_dx,
                &inf_dy
            );
            if (!applied) return; /* Discarded stale pre-cut detection */

            g_mask_base_cum_dx = g_box_state.cum_dx;
            g_mask_base_cum_dy = g_box_state.cum_dy;

            mango_submit_overlay_update(
                snap_w, snap_h, disp,
                mosaicFrame ? (const uint8_t *)mosaicFrame.bytes : NULL,
                snap_stride,
                &cur_cfg
            );
        });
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
    if (n_exp > 0u) {
        atomic_fetch_add_explicit(&g_regions_total, (uint64_t)n_exp, memory_order_relaxed);
    }
    if (prev_active != (uint64_t)n_exp) {
        mango_wake_pipe_notify(&g_wake_pipe);
    }

    uint64_t gen = atomic_load_explicit(&g_engine_gen, memory_order_acquire);

    if (n_exp == 0u) {
        mango_run_main_async(^{
            if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != gen) return;
            [g_overlay clearOverlay];
        });
        return;
    }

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
        !atomic_load_explicit(&g_models_ready, memory_order_acquire)) {
        return;
    }

    CVPixelBufferRef pb = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!pb || CVPixelBufferGetPixelFormatType(pb) != kCVPixelFormatType_32BGRA) return;
    if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return;

    uint64_t t_track0 = mango_now_ns();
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

    if (cfg.scroll_tracking && g_tracker && w <= 2048u && h <= 2048u) {
        ScrollEstimate est;
        if (scroll_tracker_estimate(g_tracker, base, w, h, bpr, 1, &est) == 0) {
            /* Enforce 0.72 high-confidence scroll shift gate per Mango v0.3 spec */
            if (!est.scene_cut && est.confidence < 0.72f) {
                est.scene_cut = 1;
                est.frame_dx = 0.0f;
                est.frame_dy = 0.0f;
                est.need_reanchor = 1;
            }

            g_box_state.cfg.trigger_dy_px = 120.0f;
            g_box_state.cfg.trigger_dx_px = 120.0f;
            g_box_state.cfg.settle_ms     = 70.0;
            if (!cfg.scroll_guard) {
                g_box_state.cfg.lead_pad_max_px = 0.0f;
            } else {
                g_box_state.cfg.lead_pad_max_px = 12.0f;
            }

            reason = scroll_state_on_frame(&g_box_state, seq, mango_now_ms(), (float)w, (float)h, &est);

            if (est.need_reanchor) {
                (void)scroll_tracker_set_anchor(g_tracker, base, w, h, bpr, 1);
            }

            if (est.scene_cut) {
                uint64_t prev_a = atomic_exchange_explicit(&g_active_regions, 0uLL, memory_order_acq_rel);
                if (prev_a != 0uLL) mango_wake_pipe_notify(&g_wake_pipe);
                uint64_t gen = atomic_load_explicit(&g_engine_gen, memory_order_acquire);
                mango_run_main_async(^{
                    if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != gen) return;
                    [g_overlay clearOverlay];
                });
            } else if (est.confidence >= 0.72f &&
                       (fabsf(est.frame_dx) >= 0.25f || fabsf(est.frame_dy) >= 0.25f) &&
                       g_box_state.explicit_count > 0u) {
                /* 120 Hz zero-redraw GPU mask translation! */
                float ndx = (g_box_state.cum_dx - g_mask_base_cum_dx) / (float)w;
                float ndy = (g_box_state.cum_dy - g_mask_base_cum_dy) / (float)h;
                uint64_t gen = atomic_load_explicit(&g_engine_gen, memory_order_acquire);
                mango_run_main_async(^{
                    if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != gen) return;
                    [g_overlay translateMaskByNormDx:ndx normDy:ndy];
                });
                did_scroll_shift = 1;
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

    if (reason != SCROLL_TRIGGER_NONE) {
        scroll_state_mark_scan_dispatched(&g_box_state, reason);

        /* Snapshot BGRA into single pending slot (overwrites stale unconsumed slot -> 0 backlog!) */
        uint32_t packed_stride = w * 4u;
        size_t bytes = (size_t)h * (size_t)packed_stride;
        uint64_t expected_gen = atomic_load_explicit(&g_engine_gen, memory_order_acquire);
        int should_dispatch = 0;

        pthread_mutex_lock(&g_slot_mu);
        mango_ensure_slot_cap(&g_pending_slot, bytes);
        if (g_pending_slot.bgra && g_pending_slot.cap >= bytes) {
            if (bpr == packed_stride) {
                memcpy(g_pending_slot.bgra, base, bytes);
            } else {
                for (uint32_t y = 0u; y < h; y++) {
                    memcpy(g_pending_slot.bgra + (size_t)y * (size_t)packed_stride,
                           base + (size_t)y * (size_t)bpr,
                           (size_t)packed_stride);
                }
            }
            g_pending_slot.w            = w;
            g_pending_slot.h            = h;
            g_pending_slot.stride       = packed_stride;
            g_pending_slot.frame_seq    = seq;
            g_pending_slot.cut_epoch    = g_box_state.cut_epoch;
            g_pending_slot.is_full_scan = 1;
            g_pending_slot.display_id   = self.displayID;
            g_has_pending_slot          = 1;
            if (!g_worker_scheduled) {
                g_worker_scheduled = 1;
                should_dispatch = 1;
            }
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

    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
}

- (void)stream:(SCStream *)stream didStopWithError:(NSError *)error {
    (void)stream;
    (void)error;
    if (atomic_load_explicit(&g_stream_gen, memory_order_acquire) != self.streamGen) return;
    int32_t was_running = atomic_exchange_explicit(&g_stream_running, 0, memory_order_acq_rel);
    atomic_store_explicit(&g_active_regions, 0uLL, memory_order_relaxed);
    uint64_t gen = atomic_load_explicit(&g_engine_gen, memory_order_acquire);
    mango_run_main_async(^{
        if (atomic_load_explicit(&g_engine_gen, memory_order_acquire) != gen) return;
        [g_overlay clearOverlay];
    });
    if (was_running) {
        mango_wake_pipe_notify(&g_wake_pipe);
    }
}

@end

static MangoStreamDelegate *g_stream_delegate = nil;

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

static SCStreamConfiguration *mango_make_stream_cfg(CGDirectDisplayID disp_id, int32_t cadence_ms) {
    CGRect bounds = CGDisplayBounds(disp_id);
    double tw = (bounds.size.width  > 0.0) ? round(bounds.size.width)  : 1280.0;
    double th = (bounds.size.height > 0.0) ? round(bounds.size.height) : 800.0;
    const double max_dim = 1600.0;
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

    SCStreamConfiguration *sc = [[SCStreamConfiguration alloc] init];
    sc.width        = w;
    sc.height       = h;
    sc.pixelFormat  = kCVPixelFormatType_32BGRA;
    sc.colorSpaceName = kCGColorSpaceSRGB;
    sc.queueDepth   = 3;
    sc.showsCursor  = NO;
    sc.capturesAudio = NO;
    sc.scalesToFit  = YES;
    sc.minimumFrameInterval = CMTimeMake((int64_t)mango_clampi(cadence_ms, 8, 1000), 1000);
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

static void mango_reconcile_stream(void) {
    pthread_mutex_lock(&g_lifecycle_mu);
    if (!atomic_load_explicit(&g_started, memory_order_acquire)) {
        pthread_mutex_unlock(&g_lifecycle_mu);
        return;
    }

    MangoConfig cfg = mango_snapshot_config();
    int32_t ignored = atomic_load_explicit(&g_app_ignored, memory_order_acquire);
    int32_t ready   = atomic_load_explicit(&g_models_ready, memory_order_acquire);
    int32_t perm    = CGPreflightScreenCaptureAccess() ? 1 : 0;
    int32_t should_run = (cfg.enabled && !cfg.paused && !ignored && ready && perm) ? 1 : 0;

    if (!should_run) {
        mango_stop_stream_locked();
        pthread_mutex_unlock(&g_lifecycle_mu);
        return;
    }

    CGDirectDisplayID target_disp = mango_pick_display_id(cfg.display_mode);

    /* If already running on the same display, hot-update cadence without restarting stream */
    if (g_sc_stream && g_stream_display_id == target_disp) {
        if (g_stream_cadence_ms != cfg.cadence_ms) {
            g_stream_cadence_ms = cfg.cadence_ms;
            SCStreamConfiguration *newCfg = mango_make_stream_cfg(target_disp, cfg.cadence_ms);
            [g_sc_stream updateConfiguration:newCfg completionHandler:^(NSError * _Nullable err) {
                (void)err;
            }];
        }
        pthread_mutex_unlock(&g_lifecycle_mu);
        return;
    }

    /* Restart cleanly on new display */
    if (g_sc_stream) {
        mango_stop_stream_locked();
    }

    uint64_t sgen = atomic_fetch_add_explicit(&g_stream_gen, 1uLL, memory_order_acq_rel) + 1uLL;
    uint64_t egen = atomic_load_explicit(&g_engine_gen, memory_order_acquire);
    int32_t cadence_ms = cfg.cadence_ms;
    g_stream_display_id = target_disp;
    g_stream_cadence_ms = cadence_ms;
    pthread_mutex_unlock(&g_lifecycle_mu);

    [SCShareableContent getShareableContentExcludingDesktopWindows:NO
                                               onScreenWindowsOnly:YES
                                                 completionHandler:^(SCShareableContent * _Nullable sc,
                                                                     NSError * _Nullable err) {
        if (err || !sc) return;
        if (atomic_load_explicit(&g_stream_gen, memory_order_acquire) != sgen ||
            atomic_load_explicit(&g_engine_gen, memory_order_acquire) != egen) {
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
        if (!matched) return;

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
        if (!filter) return;

        SCStreamConfiguration *scCfg = mango_make_stream_cfg(matched.displayID, cadence_ms);
        MangoStreamDelegate *del = [[MangoStreamDelegate alloc] init];
        del.streamGen = sgen;
        del.displayID = matched.displayID;

        SCStream *stream = [[SCStream alloc] initWithFilter:filter
                                              configuration:scCfg
                                                   delegate:del];
        if (!stream) return;

        NSError *addErr = nil;
        if (![stream addStreamOutput:del
                                type:SCStreamOutputTypeScreen
                  sampleHandlerQueue:g_capture_q
                               error:&addErr]) {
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
                mango_wake_pipe_notify(&g_wake_pipe);
            } else {
                pthread_mutex_lock(&g_lifecycle_mu);
                if (g_sc_stream == stream) {
                    g_sc_stream = nil;
                    g_stream_delegate = nil;
                }
                pthread_mutex_unlock(&g_lifecycle_mu);
                atomic_store_explicit(&g_stream_running, 0, memory_order_release);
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
    new_ignored = mango_ignored_matches(&g_ignored, g_active_app_name, g_active_bundle_id);
    old_ignored = atomic_exchange_explicit(&g_app_ignored, new_ignored, memory_order_acq_rel);
    pthread_mutex_unlock(&g_app_mu);

    if (new_ignored != old_ignored) {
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

        pthread_mutex_lock(&g_offline_mu);
        (void)mango_workspace_init(&g_offline_ws);
        pthread_mutex_unlock(&g_offline_mu);

        g_tracker = scroll_tracker_create();
        ScrollTrackerConfig sc_cfg = scroll_tracker_default_config();
        sc_cfg.trigger_dy_px = 120.0f;
        sc_cfg.trigger_dx_px = 120.0f;
        sc_cfg.settle_ms     = 70.0;
        scroll_state_init(&g_box_state, &sc_cfg);
        g_frame_seq = 0u;
        g_mask_base_cum_dx = 0.0f;
        g_mask_base_cum_dy = 0.0f;

        dispatch_queue_attr_t capAttr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0
        );
        dispatch_queue_attr_t infAttr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0
        );
        g_capture_q = dispatch_queue_create("com.abdullah.mango.capture_q", capAttr);
        g_infer_q   = dispatch_queue_create("com.abdullah.mango.infer_q", infAttr);

        g_overlay = [[MangoOverlayController alloc] init];

        /* Reset telemetry counters */
        atomic_store_explicit(&g_frames_scanned, 0uLL, memory_order_relaxed);
        atomic_store_explicit(&g_anes_saved,     0uLL, memory_order_relaxed);
        atomic_store_explicit(&g_regions_total,  0uLL, memory_order_relaxed);
        atomic_store_explicit(&g_active_regions, 0uLL, memory_order_relaxed);
        atomic_store_explicit(&g_track_us,       0uLL, memory_order_relaxed);
        atomic_store_explicit(&g_infer_ms,       0uLL, memory_order_relaxed);
        atomic_store_explicit(&g_stream_running, 0,    memory_order_relaxed);

        /* Register zero-polling NSWorkspace frontmost-app observer & snapshot current app */
        NSWorkspace *ws = [NSWorkspace sharedWorkspace];
        g_workspace_observer = [ws.notificationCenter
            addObserverForName:NSWorkspaceDidActivateApplicationNotification
                        object:nil
                         queue:nil
                    usingBlock:^(NSNotification *note) {
                        NSRunningApplication *app = note.userInfo[NSWorkspaceApplicationKey];
                        mango_update_active_app(app);
                    }];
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
        pthread_mutex_unlock(&g_lifecycle_mu);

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

        mango_stop_stream_locked();

        if (g_workspace_observer) {
            [[NSWorkspace sharedWorkspace].notificationCenter removeObserver:g_workspace_observer];
            g_workspace_observer = nil;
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

        if (g_tracker) {
            scroll_tracker_destroy(g_tracker);
            g_tracker = NULL;
        }

        pthread_mutex_lock(&g_slot_mu);
        free(g_pending_slot.bgra);
        free(g_worker_slot.bgra);
        memset(&g_pending_slot, 0, sizeof(g_pending_slot));
        memset(&g_worker_slot,  0, sizeof(g_worker_slot));
        g_has_pending_slot = 0;
        g_worker_scheduled = 0;
        pthread_mutex_unlock(&g_slot_mu);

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
    int32_t cadence_ms
) {
    MangoConfig next;
    next.enabled         = enabled;
    next.paused          = paused;
    next.display_mode    = display_mode;
    next.style_mode      = style_mode;
    next.blur_radius     = blur_radius;
    next.feather_px      = feather_px;
    next.padding_px      = padding_px;
    next.mosaic_block    = mosaic_block;
    next.dim_opacity     = dim_opacity;
    next.debug_boxes     = debug_boxes;
    next.gate_thresh     = gate_thresh;
    next.det_thresh      = det_thresh;
    next.parts_mask      = parts_mask;
    next.shields_mask    = shields_mask;
    next.male_chest_veto = male_chest_veto;
    next.scroll_tracking = scroll_tracking;
    next.scroll_guard    = scroll_guard;
    next.strict_seinen   = strict_seinen;
    next.cadence_ms      = cadence_ms;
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
                g_mask_base_cum_dx = g_box_state.cum_dx;
                g_mask_base_cum_dy = g_box_state.cum_dy;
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
