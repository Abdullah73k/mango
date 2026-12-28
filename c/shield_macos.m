/*
 * shield_macos.m — Native macOS Screen Shield, Click-Through Overlay & Menu Bar Tray
 *
 * Requirements:
 *   - Compile with: -fobjc-arc -std=c17
 *   - Frameworks: AppKit, CoreGraphics, ScreenCaptureKit, CoreImage, QuartzCore, Foundation
 *
 * Integration contract with Blood pkg/ui/mac/shell_mac.m:
 *   - NEVER calls [NSApp setDelegate:], [NSApp setMainMenu:], or [NSApp run].
 *   - Posts an NSEventTypeApplicationDefined wakeup event when tray actions arrive so Blood's
 *     nextEventMatchingMask: poll loop wakes immediately.
 *   - Uses ScreenCaptureKit (SCShareableContent + SCScreenshotManager, macOS 14/15/26/27+)
 *     with excludingApplications:[selfApp] AND NSWindowSharingNone on the overlay window to
 *     guarantee ZERO self-capture feedback loops and ZERO deprecated CGWindowListCreateImage calls.
 */

#if !__has_feature(objc_arc)
#error "shield_macos.m must be compiled with -fobjc-arc"
#endif

#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreImage/CoreImage.h>
#import <Foundation/Foundation.h>
#import <QuartzCore/QuartzCore.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>
#import <objc/runtime.h>

#include <mach-o/dyld.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "shield.h"
#include "mango_engine.h"

/* ============================================================================
 * Helpers: Main-Thread Dispatch & Wakeup
 * ============================================================================ */

static void shield_run_main_sync(dispatch_block_t block) {
    if (!block) return;
    if ([NSThread isMainThread]) {
        block();
    } else {
        dispatch_sync(dispatch_get_main_queue(), block);
    }
}

static void shield_run_main_async(dispatch_block_t block) {
    if (!block) return;
    if ([NSThread isMainThread]) {
        block();
    } else {
        dispatch_async(dispatch_get_main_queue(), block);
    }
}

/* Wakes Blood pkg/ui's AppKit nextEventMatchingMask: pump immediately without touching delegate. */
static void shield_post_appkit_wakeup(void) {
    shield_run_main_async(^{
        if (!NSApp) return;
        NSEvent *wake = [NSEvent otherEventWithType:NSEventTypeApplicationDefined
                                           location:NSZeroPoint
                                      modifierFlags:0
                                          timestamp:0
                                       windowNumber:0
                                            context:nil
                                            subtype:0
                                              data1:0
                                              data2:0];
        if (wake) {
            [NSApp postEvent:wake atStart:NO];
        }
    });
}

static uint64_t shield_copy_nsstring_utf8(NSString *str, char *buf, uint64_t cap) {
    if (!buf || cap == 0) return 0;
    buf[0] = '\0';
    if (!str || str.length == 0) return 0;
    const char *utf8 = str.UTF8String;
    if (!utf8) return 0;
    size_t len = strlen(utf8);
    if (len >= (size_t)cap) {
        len = (size_t)cap - 1u;
        /* Avoid splitting a multi-byte UTF-8 sequence */
        while (len > 0 && (((unsigned char)utf8[len]) & 0xC0u) == 0x80u) {
            len--;
        }
    }
    memcpy(buf, utf8, len);
    buf[len] = '\0';
    return (uint64_t)len;
}

static float shield_clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static float shield_smoothstep(float e0, float e1, float x) {
    if (e1 <= e0) return (x < e0) ? 0.0f : 1.0f;
    float t = shield_clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

/* ============================================================================
 * 1. Permissions, Active App & Launch-at-Login
 * ============================================================================ */

int32_t shield_has_screen_permission(void) {
    return CGPreflightScreenCaptureAccess() ? 1 : 0;
}

int32_t shield_request_screen_permission(void) {
    return CGRequestScreenCaptureAccess() ? 1 : 0;
}

int32_t shield_open_screen_settings(void) {
    __block BOOL ok = NO;
    shield_run_main_sync(^{
        @autoreleasepool {
            NSURL *url = [NSURL URLWithString:
                @"x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"];
            if (url) {
                ok = [[NSWorkspace sharedWorkspace] openURL:url];
            }
        }
    });
    return ok ? 0 : -1;
}

uint64_t shield_active_app_name(char *buf, uint64_t cap) {
    if (!buf || cap == 0) return 0;
    __block NSString *name = nil;
    @autoreleasepool {
        NSRunningApplication *front = [[NSWorkspace sharedWorkspace] frontmostApplication];
        name = front.localizedName;
    }
    return shield_copy_nsstring_utf8(name, buf, cap);
}

uint64_t shield_active_app_bundle_id(char *buf, uint64_t cap) {
    if (!buf || cap == 0) return 0;
    __block NSString *bid = nil;
    @autoreleasepool {
        NSRunningApplication *front = [[NSWorkspace sharedWorkspace] frontmostApplication];
        bid = front.bundleIdentifier;
    }
    return shield_copy_nsstring_utf8(bid, buf, cap);
}

static NSString *const kShieldLaunchAgentLabel = @"com.abdullah.mango";

static NSString *shield_launch_agent_plist_path(void) {
    NSString *home = NSHomeDirectory();
    return [home stringByAppendingPathComponent:
        @"Library/LaunchAgents/com.abdullah.mango.plist"];
}

static NSString *shield_resolve_exec_path(const char *override_path) {
    if (override_path && override_path[0] != '\0') {
        return [NSString stringWithUTF8String:override_path];
    }
    NSString *bundleExec = [[NSBundle mainBundle] executablePath];
    if (bundleExec && bundleExec.length > 0) {
        return bundleExec;
    }
    uint32_t sz = 0;
    (void)_NSGetExecutablePath(NULL, &sz);
    if (sz > 0) {
        char *tmp = (char *)malloc((size_t)sz + 1u);
        if (tmp) {
            NSString *resolved = nil;
            if (_NSGetExecutablePath(tmp, &sz) == 0) {
                tmp[sz] = '\0';
                char real_buf[PATH_MAX];
                if (realpath(tmp, real_buf) != NULL) {
                    resolved = [NSString stringWithUTF8String:real_buf];
                } else {
                    resolved = [NSString stringWithUTF8String:tmp];
                }
            }
            free(tmp);
            if (resolved) return resolved;
        }
    }
    return nil;
}

int32_t shield_set_launch_at_login(int32_t enabled, const char *app_exec_path) {
    @autoreleasepool {
        NSString *plistPath = shield_launch_agent_plist_path();
        NSFileManager *fm = [NSFileManager defaultManager];

        if (!enabled) {
            if (![fm fileExistsAtPath:plistPath]) {
                return 0;
            }
            NSError *rmErr = nil;
            BOOL removed = [fm removeItemAtPath:plistPath error:&rmErr];
            return removed ? 0 : -2;
        }

        NSString *execPath = shield_resolve_exec_path(app_exec_path);
        if (!execPath || execPath.length == 0) {
            return -1;
        }

        NSString *dir = [plistPath stringByDeletingLastPathComponent];
        NSError *dirErr = nil;
        if (![fm createDirectoryAtPath:dir
           withIntermediateDirectories:YES
                            attributes:nil
                                 error:&dirErr]) {
            return -3;
        }

        NSDictionary *plist = @{
            @"Label": kShieldLaunchAgentLabel,
            @"ProgramArguments": @[execPath],
            @"RunAtLoad": @YES,
            @"KeepAlive": @NO,
            @"ProcessType": @"Interactive",
            @"LimitLoadToSessionType": @"Aqua"
        };

        NSError *serErr = nil;
        NSData *xmlData = [NSPropertyListSerialization
            dataWithPropertyList:plist
                          format:NSPropertyListXMLFormat_v1_0
                         options:0
                           error:&serErr];
        if (!xmlData) {
            return -4;
        }

        NSError *writeErr = nil;
        BOOL wrote = [xmlData writeToFile:plistPath
                                  options:NSDataWritingAtomic
                                    error:&writeErr];
        return wrote ? 0 : -5;
    }
}

int32_t shield_get_launch_at_login(void) {
    @autoreleasepool {
        NSString *plistPath = shield_launch_agent_plist_path();
        if (![[NSFileManager defaultManager] fileExistsAtPath:plistPath]) {
            return 0;
        }
        NSData *data = [NSData dataWithContentsOfFile:plistPath];
        if (!data) return 0;
        id obj = [NSPropertyListSerialization propertyListWithData:data
                                                           options:NSPropertyListImmutable
                                                            format:NULL
                                                             error:NULL];
        if (![obj isKindOfClass:[NSDictionary class]]) return 0;
        NSDictionary *dict = (NSDictionary *)obj;
        NSNumber *runAtLoad = dict[@"RunAtLoad"];
        return (runAtLoad && [runAtLoad boolValue]) ? 1 : 0;
    }
}

/* ============================================================================
 * 2. macOS Menu Bar Tray (NSStatusItem) + Atomic Lock-Free Action Queue
 * ============================================================================ */

#define SHIELD_ACTION_Q_CAP 32u /* Power of 2 */

static _Atomic uint32_t g_action_q[SHIELD_ACTION_Q_CAP];
static _Atomic uint32_t g_action_head = 0u;
static _Atomic uint32_t g_action_tail = 0u;
static _Atomic int32_t  g_app_shutting_down = 0;
static BOOL             g_app_hooks_installed = NO;

static void shield_action_push(int32_t action) {
    if (action <= SHIELD_ACTION_NONE) return;
    uint32_t tail = atomic_load_explicit(&g_action_tail, memory_order_relaxed);
    uint32_t head = atomic_load_explicit(&g_action_head, memory_order_acquire);
    if ((uint32_t)(tail - head) >= SHIELD_ACTION_Q_CAP) {
        /* Queue full: drop oldest rather than losing newest Quit/Toggle */
        (void)atomic_compare_exchange_strong_explicit(
            &g_action_head, &head, head + 1u, memory_order_acq_rel, memory_order_relaxed);
    }
    atomic_store_explicit(&g_action_q[tail & (SHIELD_ACTION_Q_CAP - 1u)],
                          (uint32_t)action,
                          memory_order_release);
    atomic_store_explicit(&g_action_tail, tail + 1u, memory_order_release);
    shield_post_appkit_wakeup();
    mango_engine_notify_wake();
}

int32_t shield_tray_poll_action(void) {
    for (;;) {
        uint32_t head = atomic_load_explicit(&g_action_head, memory_order_acquire);
        uint32_t tail = atomic_load_explicit(&g_action_tail, memory_order_acquire);
        if (head == tail) return SHIELD_ACTION_NONE;
        uint32_t val = atomic_load_explicit(&g_action_q[head & (SHIELD_ACTION_Q_CAP - 1u)],
                                            memory_order_relaxed);
        if (atomic_compare_exchange_weak_explicit(
                &g_action_head, &head, head + 1u, memory_order_acq_rel, memory_order_relaxed)) {
            return (int32_t)val;
        }
    }
}

@interface ShieldTrayController : NSObject
@property (nonatomic, strong) NSStatusItem *statusItem;
@property (nonatomic, strong) NSMenu *menu;
@property (nonatomic, strong) NSMenuItem *statusSummaryItem;
@property (nonatomic, strong) NSMenuItem *toggleItem;
@property (nonatomic, strong) NSMenuItem *pauseItem;
@property (nonatomic, strong) NSMenuItem *openItem;
@property (nonatomic, strong) NSMenuItem *quitItem;
@end

@implementation ShieldTrayController

- (void)onOpenWindow:(id)sender {
    (void)sender;
    shield_action_push(SHIELD_ACTION_OPEN_WINDOW);
}

- (void)onToggleProtection:(id)sender {
    (void)sender;
    shield_action_push(SHIELD_ACTION_TOGGLE_PROTECTION);
}

- (void)onPause5m:(id)sender {
    (void)sender;
    shield_action_push(SHIELD_ACTION_PAUSE_5M);
}

- (void)onQuit:(id)sender {
    (void)sender;
    shield_action_push(SHIELD_ACTION_QUIT);
}

- (void)applyStateActive:(BOOL)active paused:(BOOL)paused regionsCount:(uint64_t)regionsCount {
    NSStatusBarButton *btn = self.statusItem.button;
    if (btn) {
        NSString *symbolName = @"shield.lefthalf.filled";
        NSString *desc = @"Mango Shield Off";
        if (paused) {
            symbolName = @"eye.slash";
            desc = @"Mango Shield Paused";
        } else if (active) {
            symbolName = @"eye.slash.fill";
            desc = @"Mango Shield Active";
        }

        NSString *iconName = (active && !paused) ? @"menubar-active@2x" : @"menubar-idle@2x";
        NSString *iconPath = [[NSBundle mainBundle] pathForResource:iconName
                                                             ofType:@"png"
                                                        inDirectory:@"icons"];
        if (!iconPath) {
            NSString *fallback = [NSHomeDirectory() stringByAppendingPathComponent:
                [NSString stringWithFormat:@".cache/mango/icons/%@.png", iconName]];
            if ([[NSFileManager defaultManager] fileExistsAtPath:fallback]) {
                iconPath = fallback;
            }
        }
        NSImage *img = iconPath ? [[NSImage alloc] initWithContentsOfFile:iconPath] : nil;
        if (img) {
            img.size = NSMakeSize(18.0, 18.0);
        } else {
            img = [NSImage imageWithSystemSymbolName:symbolName
                            accessibilityDescription:desc];
        }
        if (!img) {
            img = [NSImage imageWithSystemSymbolName:@"shield.lefthalf.filled"
                            accessibilityDescription:desc];
        }
        if (img) {
            img.template = YES;
            btn.image = img;
            btn.title = @"";
        } else {
            btn.title = active ? @"MG" : @"mg";
        }

        if (paused) {
            btn.toolTip = @"Mango — Paused";
        } else if (active && regionsCount > 0) {
            btn.toolTip = [NSString stringWithFormat:@"Mango — Active (%llu shielded)",
                           (unsigned long long)regionsCount];
        } else if (active) {
            btn.toolTip = @"Mango — Active";
        } else {
            btn.toolTip = @"Mango — Inactive";
        }
    }

    if (self.statusSummaryItem) {
        if (paused) {
            self.statusSummaryItem.title = @"Status: Paused (5 min)";
        } else if (active && regionsCount > 0) {
            self.statusSummaryItem.title = [NSString stringWithFormat:
                @"Status: Protecting (%llu active regions)", (unsigned long long)regionsCount];
        } else if (active) {
            self.statusSummaryItem.title = @"Status: Protecting Screen";
        } else {
            self.statusSummaryItem.title = @"Status: Protection Off";
        }
    }

    if (self.toggleItem) {
        self.toggleItem.title = (active && !paused) ? @"Disable Protection" : @"Enable Protection";
        self.toggleItem.state = (active && !paused) ? NSControlStateValueOn : NSControlStateValueOff;
    }

    if (self.pauseItem) {
        self.pauseItem.title = paused ? @"Resume Now" : @"Pause for 5 Minutes";
    }
}

@end

static ShieldTrayController *g_tray = nil;

int32_t shield_tray_init(void) {
    __block int32_t rc = 0;
    shield_run_main_sync(^{
        @autoreleasepool {
            if (g_tray) {
                rc = 0;
                return;
            }
            /* Ensure NSApplication exists WITHOUT touching NSApp.delegate or NSApp.mainMenu
             * so Blood's pkg/ui/mac/shell_mac.m owns UiAppDelegate and menus cleanly. */
            if (!NSApp) {
                (void)[NSApplication sharedApplication];
            }

            ShieldTrayController *ctrl = [[ShieldTrayController alloc] init];
            NSStatusItem *item = [[NSStatusBar systemStatusBar]
                statusItemWithLength:NSVariableStatusItemLength];
            if (!item) {
                rc = -1;
                return;
            }

            NSMenu *menu = [[NSMenu alloc] initWithTitle:@"Mango"];
            menu.autoenablesItems = NO;

            NSMenuItem *summary = [[NSMenuItem alloc] initWithTitle:@"Status: Starting..."
                                                             action:nil
                                                      keyEquivalent:@""];
            summary.enabled = NO;

            NSMenuItem *openItem = [[NSMenuItem alloc] initWithTitle:@"Open Mango..."
                                                              action:@selector(onOpenWindow:)
                                                       keyEquivalent:@""];
            openItem.target = ctrl;

            NSMenuItem *toggleItem = [[NSMenuItem alloc] initWithTitle:@"Enable Protection"
                                                                action:@selector(onToggleProtection:)
                                                         keyEquivalent:@""];
            toggleItem.target = ctrl;

            NSMenuItem *pauseItem = [[NSMenuItem alloc] initWithTitle:@"Pause for 5 Minutes"
                                                               action:@selector(onPause5m:)
                                                        keyEquivalent:@""];
            pauseItem.target = ctrl;

            NSMenuItem *quitItem = [[NSMenuItem alloc] initWithTitle:@"Quit Mango"
                                                              action:@selector(onQuit:)
                                                       keyEquivalent:@""];
            quitItem.target = ctrl;

            [menu addItem:summary];
            [menu addItem:[NSMenuItem separatorItem]];
            [menu addItem:openItem];
            [menu addItem:toggleItem];
            [menu addItem:pauseItem];
            [menu addItem:[NSMenuItem separatorItem]];
            [menu addItem:quitItem];

            item.menu = menu;
            item.visible = YES;
            ctrl.statusItem = item;
            ctrl.menu = menu;
            ctrl.statusSummaryItem = summary;
            ctrl.openItem = openItem;
            ctrl.toggleItem = toggleItem;
            ctrl.pauseItem = pauseItem;
            ctrl.quitItem = quitItem;

            [ctrl applyStateActive:NO paused:NO regionsCount:0];
            g_tray = ctrl;
            rc = 0;
        }
    });
    return rc;
}

void shield_tray_set_state(int32_t active, int32_t paused, uint64_t regions_count) {
    BOOL bActive = (active != 0);
    BOOL bPaused = (paused != 0);
    shield_run_main_async(^{
        @autoreleasepool {
            if (!g_tray) return;
            [g_tray applyStateActive:bActive paused:bPaused regionsCount:regions_count];
        }
    });
}

void shield_tray_shutdown(void) {
    atomic_store_explicit(&g_app_shutting_down, 1, memory_order_release);
    shield_run_main_sync(^{
        @autoreleasepool {
            if (g_tray) {
                if (g_tray.statusItem) {
                    [[NSStatusBar systemStatusBar] removeStatusItem:g_tray.statusItem];
                    g_tray.statusItem = nil;
                }
                g_tray.menu = nil;
                g_tray = nil;
            }
        }
    });
}

int32_t shield_set_dock_visible(int32_t visible) {
    __block int32_t rc = 0;
    shield_run_main_sync(^{
        @autoreleasepool {
            if (!NSApp) {
                (void)[NSApplication sharedApplication];
            }
            NSApplicationActivationPolicy policy = visible
                ? NSApplicationActivationPolicyRegular
                : NSApplicationActivationPolicyAccessory;
            rc = [NSApp setActivationPolicy:policy] ? 0 : -1;
        }
    });
    return rc;
}

void shield_activate_app(void) {
    shield_run_main_async(^{
        @autoreleasepool {
            if (!NSApp) return;
            [NSApp unhide:nil];
            if (@available(macOS 14.0, *)) {
                [NSApp activate];
            } else {
                [NSApp unhide:nil];
            }
            for (NSWindow *win in [NSApp windows]) {
                if (!win) continue;
                if (win.level != NSNormalWindowLevel) continue;
                if (win.ignoresMouseEvents) continue;
                if (!win.canBecomeMainWindow) continue;
                if (win.title.length == 0) continue;
                if (win.isMiniaturized) {
                    [win deminiaturize:nil];
                }
                [win makeKeyAndOrderFront:nil];
            }
        }
    });
}

/* Blood pkg/ui/app/runner.blood routes EV_QUIT(UI_QUIT_APP) to sh.on_close (hiding instead
 * of quitting in menu-bar background mode) and drops UI_EV_REOPEN (Dock/Spotlight click does
 * nothing when hidden). Hook the host's UiAppDelegate methods after Runner initializes NSApp
 * so Cmd+Q, Dock Quit, and kAEQuitApplication always quit cleanly, while Dock/Spotlight reopen
 * always brings the Mango window back immediately. Red X / Cmd+W remain on the window delegate. */
static BOOL mango_hook_should_handle_reopen(id self, SEL _cmd, NSApplication *sender, BOOL flag) {
    (void)self;
    (void)_cmd;
    (void)sender;
    (void)flag;
    shield_action_push(SHIELD_ACTION_OPEN_WINDOW);
    return YES;
}

static void mango_hook_cmd_quit(id self, SEL _cmd, id sender) {
    (void)self;
    (void)_cmd;
    (void)sender;
    shield_action_push(SHIELD_ACTION_QUIT);
}

static NSApplicationTerminateReply mango_hook_should_terminate(id self, SEL _cmd, NSApplication *sender) {
    (void)self;
    (void)_cmd;
    (void)sender;
    if (atomic_load_explicit(&g_app_shutting_down, memory_order_acquire)) {
        return NSTerminateNow;
    }
    shield_action_push(SHIELD_ACTION_QUIT);
    return NSTerminateCancel;
}

static void mango_hook_handle_quit_ae(
    id self,
    SEL _cmd,
    NSAppleEventDescriptor *event,
    NSAppleEventDescriptor *replyEvent
) {
    (void)self;
    (void)_cmd;
    (void)event;
    (void)replyEvent;
    shield_action_push(SHIELD_ACTION_QUIT);
}

int32_t shield_install_app_hooks(void) {
    __block int32_t rc = 0;
    shield_run_main_sync(^{
        @autoreleasepool {
            atomic_store_explicit(&g_app_shutting_down, 0, memory_order_release);
            if (g_app_hooks_installed) {
                rc = 0;
                return;
            }
            if (!NSApp || !NSApp.delegate) {
                rc = -1;
                return;
            }
            Class cls = [NSApp.delegate class];
            if (!cls) {
                rc = -1;
                return;
            }

            Method m_reopen = class_getInstanceMethod(
                cls, @selector(applicationShouldHandleReopen:hasVisibleWindows:));
            if (m_reopen) {
                method_setImplementation(m_reopen, (IMP)mango_hook_should_handle_reopen);
            }
            Method m_cmd_quit = class_getInstanceMethod(cls, @selector(cmdQuit:));
            if (m_cmd_quit) {
                method_setImplementation(m_cmd_quit, (IMP)mango_hook_cmd_quit);
            }
            Method m_term = class_getInstanceMethod(cls, @selector(applicationShouldTerminate:));
            if (m_term) {
                method_setImplementation(m_term, (IMP)mango_hook_should_terminate);
            }
            Method m_quit_ae = class_getInstanceMethod(
                cls, @selector(handleQuitAppleEvent:withReplyEvent:));
            if (m_quit_ae) {
                method_setImplementation(m_quit_ae, (IMP)mango_hook_handle_quit_ae);
            }

            g_app_hooks_installed = YES;
            rc = 0;
        }
    });
    return rc;
}

/* ============================================================================
 * 3. Live Screen Capture via ScreenCaptureKit (macOS 14 / 15 / 26 / 27+)
 * ============================================================================ */

static _Atomic uint32_t g_last_captured_display_id = 0u;

/* Cached SCShareableContent filter to avoid repeating XPC enumeration every frame (~2s TTL). */
static dispatch_queue_t shield_capture_cache_queue(void) {
    static dispatch_queue_t q = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        q = dispatch_queue_create("com.abdullah.noramlmanga.shield.capture_cache",
                                  DISPATCH_QUEUE_SERIAL);
    });
    return q;
}

static SCContentFilter *g_cached_filter = nil;
static CGDirectDisplayID g_cached_display_id = 0;
static CFAbsoluteTime g_cached_filter_ts = 0.0;

static CGDirectDisplayID shield_pick_target_display(uint32_t display_mode) {
    CGDirectDisplayID main_id = CGMainDisplayID();
    if (display_mode == SHIELD_DISPLAY_MAIN) {
        return main_id;
    }

    /* Find display under mouse cursor using thread-safe CoreGraphics event query */
    CGEventRef ev = CGEventCreate(NULL);
    if (ev) {
        CGPoint loc = CGEventGetLocation(ev);
        CFRelease(ev);
        CGDirectDisplayID displays[16];
        uint32_t count = 0;
        if (CGGetDisplaysWithPoint(loc, 16, displays, &count) == kCGErrorSuccess && count > 0) {
            return displays[0];
        }
    }
    return main_id;
}

static float shield_display_backing_scale(CGDirectDisplayID disp_id) {
    CGRect bounds = CGDisplayBounds(disp_id);
    if (bounds.size.width <= 0.0) return 1.0f;
    CGDisplayModeRef mode = CGDisplayCopyDisplayMode(disp_id);
    if (!mode) return 1.0f;
    size_t px_w = CGDisplayModeGetPixelWidth(mode);
    CGDisplayModeRelease(mode);
    if (px_w == 0) return 1.0f;
    float scale = (float)((double)px_w / (double)bounds.size.width);
    return (scale >= 0.5f && scale <= 4.0f) ? scale : 1.0f;
}

static SCContentFilter *shield_get_or_build_filter(CGDirectDisplayID target_id) API_AVAILABLE(macos(14.0)) {
    __block SCContentFilter *filter = nil;
    CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();

    dispatch_sync(shield_capture_cache_queue(), ^{
        if (g_cached_filter && g_cached_display_id == target_id && (now - g_cached_filter_ts) < 2.0) {
            filter = g_cached_filter;
        }
    });
    if (filter) return filter;

    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block SCShareableContent *content = nil;

    [SCShareableContent getShareableContentExcludingDesktopWindows:NO
                                               onScreenWindowsOnly:YES
                                                 completionHandler:^(SCShareableContent * _Nullable sc,
                                                                     NSError * _Nullable err) {
        if (!err && sc) {
            content = sc;
        }
        dispatch_semaphore_signal(sem);
    }];

    if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 1500 * NSEC_PER_MSEC)) != 0) {
        return nil;
    }
    if (!content) return nil;

    SCDisplay *matchedDisplay = nil;
    for (SCDisplay *d in content.displays) {
        if (d.displayID == target_id) {
            matchedDisplay = d;
            break;
        }
    }
    if (!matchedDisplay) {
        matchedDisplay = content.displays.firstObject;
    }
    if (!matchedDisplay) return nil;

    /* Exclude our own process (both overlay window and Blood dashboard window) for zero feedback! */
    pid_t self_pid = getpid();
    NSMutableArray<SCRunningApplication *> *excludedApps = [NSMutableArray arrayWithCapacity:1];
    for (SCRunningApplication *app in content.applications) {
        if (app.processID == self_pid) {
            [excludedApps addObject:app];
        }
    }

    filter = [[SCContentFilter alloc] initWithDisplay:matchedDisplay
                                excludingApplications:excludedApps
                                     exceptingWindows:@[]];

    if (filter) {
        CFAbsoluteTime ts = CFAbsoluteTimeGetCurrent();
        dispatch_sync(shield_capture_cache_queue(), ^{
            g_cached_filter = filter;
            g_cached_display_id = target_id;
            g_cached_filter_ts = ts;
        });
    }
    return filter;
}

static void shield_invalidate_capture_cache(void) {
    dispatch_sync(shield_capture_cache_queue(), ^{
        g_cached_filter = nil;
        g_cached_display_id = 0;
        g_cached_filter_ts = 0.0;
    });
}

int32_t shield_capture_display(
    uint32_t display_mode,
    uint32_t max_dim,
    uint8_t *out_rgba,
    uint64_t out_cap,
    float *out_disp_x,
    float *out_disp_y,
    float *out_disp_w,
    float *out_disp_h,
    uint32_t *out_img_w,
    uint32_t *out_img_h,
    float *out_scale
) {
    if (!out_rgba || !out_disp_x || !out_disp_y || !out_disp_w || !out_disp_h ||
        !out_img_w || !out_img_h || !out_scale) {
        return -1;
    }

    if (!CGPreflightScreenCaptureAccess()) {
        return -2;
    }

    if (@available(macOS 14.0, *)) {
        @autoreleasepool {
            CGDirectDisplayID disp_id = shield_pick_target_display(display_mode);
            CGRect bounds = CGDisplayBounds(disp_id);
            if (bounds.size.width <= 0.0 || bounds.size.height <= 0.0) {
                return -4;
            }
            float scale = shield_display_backing_scale(disp_id);

            /* Compute target pixel size: default 1x logical points, clamped to max_dim if set */
            double tw = round(bounds.size.width);
            double th = round(bounds.size.height);
            if (max_dim > 0) {
                double m = (tw > th) ? tw : th;
                if (m > (double)max_dim) {
                    double ratio = (double)max_dim / m;
                    tw = round(tw * ratio);
                    th = round(th * ratio);
                }
            }
            uint32_t target_w = (tw >= 1.0) ? (uint32_t)tw : 1u;
            uint32_t target_h = (th >= 1.0) ? (uint32_t)th : 1u;

            *out_disp_x = (float)bounds.origin.x;
            *out_disp_y = (float)bounds.origin.y;
            *out_disp_w = (float)bounds.size.width;
            *out_disp_h = (float)bounds.size.height;
            *out_img_w  = target_w;
            *out_img_h  = target_h;
            *out_scale  = scale;

            uint64_t required = (uint64_t)target_w * (uint64_t)target_h * 4uLL;
            if (out_cap < required) {
                return -3;
            }

            SCContentFilter *filter = shield_get_or_build_filter(disp_id);
            if (!filter) {
                return -4;
            }

            SCStreamConfiguration *cfg = [[SCStreamConfiguration alloc] init];
            cfg.width = (size_t)target_w;
            cfg.height = (size_t)target_h;
            cfg.showsCursor = NO;
            cfg.scalesToFit = YES;
            cfg.pixelFormat = kCVPixelFormatType_32BGRA;
            cfg.captureResolution = SCCaptureResolutionNominal;

            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            __block CGImageRef captured = NULL;
            __block BOOL hadError = NO;

            [SCScreenshotManager captureImageWithFilter:filter
                                          configuration:cfg
                                      completionHandler:^(CGImageRef _Nullable image,
                                                          NSError * _Nullable error) {
                if (image && !error) {
                    captured = CGImageRetain(image);
                } else {
                    hadError = YES;
                }
                dispatch_semaphore_signal(sem);
            }];

            if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 1500 * NSEC_PER_MSEC)) != 0) {
                shield_invalidate_capture_cache();
                return -4;
            }

            if (hadError || !captured) {
                if (captured) CGImageRelease(captured);
                shield_invalidate_capture_cache();
                return -4;
            }

            /* Blit captured CGImage directly into caller's sRGB RGBA8 buffer (top-left origin). */
            CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            if (!cs) {
                cs = CGColorSpaceCreateDeviceRGB();
            }
            CGBitmapInfo bi = (CGBitmapInfo)(kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
            CGContextRef ctx = CGBitmapContextCreate(
                out_rgba,
                (size_t)target_w,
                (size_t)target_h,
                8u,
                (size_t)target_w * 4u,
                cs,
                bi
            );
            CGColorSpaceRelease(cs);

            if (!ctx) {
                CGImageRelease(captured);
                return -4;
            }

            CGContextSetInterpolationQuality(ctx, kCGInterpolationLow);
            CGContextDrawImage(ctx, CGRectMake(0.0, 0.0, (CGFloat)target_w, (CGFloat)target_h), captured);
            CGContextRelease(ctx);
            CGImageRelease(captured);

            atomic_store_explicit(&g_last_captured_display_id, (uint32_t)disp_id, memory_order_release);
            return 0;
        }
    }
    return -5;
}

/* ============================================================================
 * 4. Click-Through, Capture-Invisible Floating Blur Overlay
 * ============================================================================ */

/* Precomputed 128x128 8-bit DeviceGray masks for hardware-interpolated feathered shapes.
 * In Quartz2D CGContextClipToMask with DeviceGray+kCGImageAlphaNone:
 *   255 (white) = keep / opaque paint
 *     0 (black) = clip out / transparent
 */
static CGImageRef shield_make_feathered_mask(float p_exp, float inner_r, float outer_r) {
    const size_t N = 128u;
    uint8_t *buf = (uint8_t *)malloc(N * N);
    if (!buf) return NULL;

    for (size_t y = 0; y < N; y++) {
        float ny = ((((float)y + 0.5f) / (float)N) * 2.0f - 1.0f) * outer_r;
        float ay = fabsf(ny);
        for (size_t x = 0; x < N; x++) {
            float nx = ((((float)x + 0.5f) / (float)N) * 2.0f - 1.0f) * outer_r;
            float ax = fabsf(nx);
            float d = (p_exp == 2.0f)
                ? sqrtf(ax * ax + ay * ay)
                : cbrtf(ax * ax * ax + ay * ay * ay);
            float a = 1.0f - shield_smoothstep(inner_r, outer_r, d);
            int v = (int)lrintf(shield_clampf(a, 0.0f, 1.0f) * 255.0f);
            buf[y * N + x] = (uint8_t)v;
        }
    }

    CFDataRef data = CFDataCreate(kCFAllocatorDefault, buf, (CFIndex)(N * N));
    free(buf);
    if (!data) return NULL;

    CGDataProviderRef provider = CGDataProviderCreateWithCFData(data);
    CFRelease(data);
    if (!provider) return NULL;

    CGColorSpaceRef gray = CGColorSpaceCreateDeviceGray();
    CGImageRef img = CGImageCreate(
        N, N, 8u, 8u, N,
        gray,
        (CGBitmapInfo)kCGImageAlphaNone,
        provider,
        NULL,
        true,
        kCGRenderingIntentDefault
    );
    CGColorSpaceRelease(gray);
    CGDataProviderRelease(provider);
    return img;
}

static CGImageRef shield_region_superellipse_mask(void) {
    static CGImageRef mask = NULL;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        /* Exact match to blur.blood: p=3 superellipse, core <= 0.78, feathered out to 1.15 */
        mask = shield_make_feathered_mask(3.0f, 0.78f, 1.15f);
    });
    return mask;
}

static CGImageRef shield_bubble_oval_mask(void) {
    static CGImageRef mask = NULL;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        /* Exact match to blur.blood: p=3 bubble shield, core <= 0.88, feathered to 1.06 */
        mask = shield_make_feathered_mask(3.0f, 0.88f, 1.06f);
    });
    return mask;
}

static CGImageRef shield_face_ellipse_mask(void) {
    static CGImageRef mask = NULL;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        /* Exact match to blur.blood: p=2 face ellipse, core <= 0.82, feathered to 1.05 */
        mask = shield_make_feathered_mask(2.0f, 0.82f, 1.05f);
    });
    return mask;
}

static CGImageRef shield_create_cgimage_from_rgba(const uint8_t *rgba, uint32_t w, uint32_t h) {
    if (!rgba || w == 0 || h == 0) return NULL;
    size_t byte_len = (size_t)w * (size_t)h * 4u;
    CFDataRef data = CFDataCreate(kCFAllocatorDefault, rgba, (CFIndex)byte_len);
    if (!data) return NULL;
    CGDataProviderRef provider = CGDataProviderCreateWithCFData(data);
    CFRelease(data);
    if (!provider) return NULL;

    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    CGBitmapInfo bi = (CGBitmapInfo)(kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    CGImageRef img = CGImageCreate(
        (size_t)w, (size_t)h, 8u, 32u, (size_t)w * 4u,
        cs, bi, provider, NULL, true, kCGRenderingIntentDefault
    );
    CGColorSpaceRelease(cs);
    CGDataProviderRelease(provider);
    return img;
}

/* Creates a downsampled CGImage (~12px blocks in view space) for crisp mosaic rendering. */
static CGImageRef shield_create_mosaic_cgimage(CGImageRef src, uint32_t w, uint32_t h) {
    if (!src || w == 0 || h == 0) return NULL;
    uint32_t mw = w / 14u;
    uint32_t mh = h / 14u;
    if (mw < 4u) mw = 4u;
    if (mh < 4u) mh = 4u;

    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    CGBitmapInfo bi = (CGBitmapInfo)(kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    CGContextRef ctx = CGBitmapContextCreate(NULL, mw, mh, 8u, (size_t)mw * 4u, cs, bi);
    CGColorSpaceRelease(cs);
    if (!ctx) return NULL;

    CGContextSetInterpolationQuality(ctx, kCGInterpolationMedium);
    CGContextDrawImage(ctx, CGRectMake(0.0, 0.0, (CGFloat)mw, (CGFloat)mh), src);
    CGImageRef small = CGBitmapContextCreateImage(ctx);
    CGContextRelease(ctx);
    return small;
}

/* Draws a CGImage right-side-up inside a flipped (top-left origin) Quartz context. */
static void shield_draw_image_flipped(CGContextRef ctx, CGRect dstRect, CGImageRef img) {
    if (!ctx || !img) return;
    CGContextSaveGState(ctx);
    CGContextTranslateCTM(ctx, 0.0, dstRect.origin.y * 2.0 + dstRect.size.height);
    CGContextScaleCTM(ctx, 1.0, -1.0);
    CGContextDrawImage(ctx, dstRect, img);
    CGContextRestoreGState(ctx);
}

static CGRect shield_expanded_region_rect(float x1, float y1, float x2, float y2, float sx, float sy) {
    float cx = (x1 + x2) * 0.5f;
    float cy = (y1 + y2) * 0.5f;
    float rx = fmaxf(8.0f, (x2 - x1) * 0.54f) * 1.15f;
    float ry = fmaxf(8.0f, (y2 - y1) * 0.54f) * 1.15f;
    return CGRectMake(
        (CGFloat)((cx - rx) * sx),
        (CGFloat)((cy - ry) * sy),
        (CGFloat)(rx * 2.0f * sx),
        (CGFloat)(ry * 2.0f * sy)
    );
}

/* Core shared renderer used by BOTH ShieldOverlayView (-drawRect:) AND shield_overlay_render_offscreen.
 * Expects ctx to be in flipped top-left origin coordinates of size dstSize. */
static void shield_draw_overlay_into_context(
    CGContextRef ctx,
    CGSize dstSize,
    CGImageRef blurredImg,
    CGImageRef mosaicImg,
    uint32_t imgW,
    uint32_t imgH,
    const float *regionRects,
    uint32_t regionCount,
    const float *shieldRects,
    const int32_t *shieldKinds,
    uint32_t shieldCount,
    int32_t styleMode,
    int32_t showDebug,
    float opacity
) {
    if (!ctx || dstSize.width <= 0.0 || dstSize.height <= 0.0) return;
    if (imgW == 0 || imgH == 0 || regionCount == 0 || !regionRects) return;

    float sx = (float)(dstSize.width / (CGFloat)imgW);
    float sy = (float)(dstSize.height / (CGFloat)imgH);
    float alpha = shield_clampf(opacity, 0.0f, 1.0f);

    /* Compute tight union bounding box of all regions so macOS only composites active pixels. */
    CGRect unionRect = CGRectNull;
    for (uint32_t i = 0; i < regionCount; i++) {
        float x1 = regionRects[i * 4u + 0u];
        float y1 = regionRects[i * 4u + 1u];
        float x2 = regionRects[i * 4u + 2u];
        float y2 = regionRects[i * 4u + 3u];
        if (x2 <= x1 || y2 <= y1) continue;
        CGRect er = shield_expanded_region_rect(x1, y1, x2, y2, sx, sy);
        unionRect = CGRectUnion(unionRect, er);
    }
    CGRect fullRect = CGRectMake(0.0, 0.0, dstSize.width, dstSize.height);
    unionRect = CGRectIntersection(CGRectIntegral(unionRect), fullRect);
    if (CGRectIsEmpty(unionRect) || CGRectIsNull(unionRect)) return;

    CGImageRef regionMask = shield_region_superellipse_mask();
    CGImageRef bubbleMask = shield_bubble_oval_mask();
    CGImageRef faceMask   = shield_face_ellipse_mask();

    /* Begin tightly-bounded transparency layer so shield punch-outs (DestinationOut)
     * erase ONLY our blur patches and leave the rest of the window 100% transparent. */
    CGContextSaveGState(ctx);
    CGContextSetAlpha(ctx, (CGFloat)alpha);
    CGContextBeginTransparencyLayerWithRect(ctx, unionRect, NULL);

    for (uint32_t i = 0; i < regionCount; i++) {
        float x1 = regionRects[i * 4u + 0u];
        float y1 = regionRects[i * 4u + 1u];
        float x2 = regionRects[i * 4u + 2u];
        float y2 = regionRects[i * 4u + 3u];
        if (x2 <= x1 || y2 <= y1) continue;

        CGRect patchRect = shield_expanded_region_rect(x1, y1, x2, y2, sx, sy);

        CGContextSaveGState(ctx);
        if (regionMask) {
            CGContextClipToMask(ctx, patchRect, regionMask);
        } else {
            CGContextClipToRect(ctx, patchRect);
        }

        if (styleMode == SHIELD_STYLE_BLUR && blurredImg) {
            CGContextSetInterpolationQuality(ctx, kCGInterpolationMedium);
            shield_draw_image_flipped(ctx, fullRect, blurredImg);
        } else if (styleMode == SHIELD_STYLE_MOSAIC && mosaicImg) {
            CGContextSetInterpolationQuality(ctx, kCGInterpolationNone);
            shield_draw_image_flipped(ctx, fullRect, mosaicImg);
        } else if (styleMode == SHIELD_STYLE_SOFT_DIM) {
            /* Dark charcoal veil matching dark-mode manga readers */
            CGContextSetRGBFillColor(ctx, 0.095, 0.098, 0.115, 0.94);
            CGContextFillRect(ctx, patchRect);
        } else {
            /* SHIELD_STYLE_FROSTED_STEAM (also graceful fallback if blurredImg == NULL) */
            if (blurredImg) {
                CGContextSetInterpolationQuality(ctx, kCGInterpolationMedium);
                shield_draw_image_flipped(ctx, fullRect, blurredImg);
            }
            CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            if (!cs) cs = CGColorSpaceCreateDeviceRGB();
            const CGFloat comps[8] = {
                0.985, 0.985, 0.992, blurredImg ? 0.86 : 0.96,
                0.935, 0.942, 0.960, blurredImg ? 0.62 : 0.88
            };
            const CGFloat locs[2] = { 0.0, 1.0 };
            CGGradientRef grad = CGGradientCreateWithColorComponents(cs, comps, locs, 2u);
            if (grad) {
                CGPoint center = CGPointMake(CGRectGetMidX(patchRect), CGRectGetMidY(patchRect));
                CGFloat rad = 0.55 * fmax(patchRect.size.width, patchRect.size.height);
                CGContextDrawRadialGradient(ctx, grad, center, 0.0, center, rad,
                                            kCGGradientDrawsAfterEndLocation);
                CGGradientRelease(grad);
            }
            CGColorSpaceRelease(cs);
        }

        CGContextRestoreGState(ctx);
    }

    /* Subtract keep-clear shields (speech bubbles, text boxes, character faces) via DestinationOut! */
    if (shieldCount > 0 && shieldRects) {
        CGContextSaveGState(ctx);
        CGContextSetBlendMode(ctx, kCGBlendModeDestinationOut);
        CGContextSetRGBFillColor(ctx, 0.0, 0.0, 0.0, 1.0);

        for (uint32_t s = 0; s < shieldCount; s++) {
            float x1 = shieldRects[s * 4u + 0u];
            float y1 = shieldRects[s * 4u + 1u];
            float x2 = shieldRects[s * 4u + 2u];
            float y2 = shieldRects[s * 4u + 3u];
            if (x2 <= x1 || y2 <= y1) continue;

            int32_t kind = shieldKinds ? shieldKinds[s] : SHIELD_KIND_BUBBLE;
            if (kind == SHIELD_KIND_BUBBLE) {
                float cx = (x1 + x2) * 0.5f;
                float cy = (y1 + y2) * 0.5f;
                float rx = fmaxf(6.0f, (x2 - x1) * 0.50f + 4.0f) * 1.06f;
                float ry = fmaxf(6.0f, (y2 - y1) * 0.50f + 4.0f) * 1.06f;
                CGRect br = CGRectMake((CGFloat)((cx - rx) * sx),
                                       (CGFloat)((cy - ry) * sy),
                                       (CGFloat)(rx * 2.0f * sx),
                                       (CGFloat)(ry * 2.0f * sy));
                if (!CGRectIntersectsRect(br, unionRect)) continue;
                CGContextSaveGState(ctx);
                if (bubbleMask) {
                    CGContextClipToMask(ctx, br, bubbleMask);
                    CGContextFillRect(ctx, br);
                } else {
                    CGContextFillEllipseInRect(ctx, br);
                }
                CGContextRestoreGState(ctx);
            } else if (kind == SHIELD_KIND_FACE) {
                float cx = (x1 + x2) * 0.5f;
                float cy = (y1 + y2) * 0.5f;
                float rx = fmaxf(6.0f, (x2 - x1) * 0.44f) * 1.05f;
                float ry = fmaxf(6.0f, (y2 - y1) * 0.44f) * 1.05f;
                CGRect fr = CGRectMake((CGFloat)((cx - rx) * sx),
                                       (CGFloat)((cy - ry) * sy),
                                       (CGFloat)(rx * 2.0f * sx),
                                       (CGFloat)(ry * 2.0f * sy));
                if (!CGRectIntersectsRect(fr, unionRect)) continue;
                CGContextSaveGState(ctx);
                if (faceMask) {
                    CGContextClipToMask(ctx, fr, faceMask);
                    CGContextFillRect(ctx, fr);
                } else {
                    CGContextFillEllipseInRect(ctx, fr);
                }
                CGContextRestoreGState(ctx);
            } else {
                /* SHIELD_KIND_TEXT: padded rounded rect punched cleanly out with soft feather */
                float pad = 6.0f;
                CGRect tr = CGRectMake((CGFloat)((x1 - pad) * sx),
                                       (CGFloat)((y1 - pad) * sy),
                                       (CGFloat)(((x2 - x1) + pad * 2.0f) * sx),
                                       (CGFloat)(((y2 - y1) + pad * 2.0f) * sy));
                if (!CGRectIntersectsRect(CGRectInset(tr, -8.0, -8.0), unionRect)) continue;
                CGFloat rad = fmin(6.0, 0.25 * fmin(tr.size.width, tr.size.height));
                CGPathRef path = CGPathCreateWithRoundedRect(tr, rad, rad, NULL);
                if (path) {
                    CGContextSaveGState(ctx);
                    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
                    const CGFloat sc[4] = { 0.0, 0.0, 0.0, 1.0 };
                    CGColorRef shadowCol = CGColorCreate(cs, sc);
                    CGContextSetShadowWithColor(ctx, CGSizeZero, 4.0, shadowCol);
                    CGContextAddPath(ctx, path);
                    CGContextFillPath(ctx);
                    CGColorRelease(shadowCol);
                    CGColorSpaceRelease(cs);
                    CGContextRestoreGState(ctx);
                    CGPathRelease(path);
                }
            }
        }
        CGContextRestoreGState(ctx);
    }

    CGContextEndTransparencyLayer(ctx);
    CGContextRestoreGState(ctx);

    /* Optional crisp diagnostic outlines (rendered outside transparency layer so always readable). */
    if (showDebug) {
        CGContextSaveGState(ctx);
        CGContextSetLineWidth(ctx, 2.0);
        const CGFloat dash[2] = { 6.0, 4.0 };
        CGContextSetLineDash(ctx, 0.0, dash, 2u);
        CGContextSetRGBStrokeColor(ctx, 1.0, 0.25, 0.35, 0.92);
        for (uint32_t i = 0; i < regionCount; i++) {
            float x1 = regionRects[i * 4u + 0u];
            float y1 = regionRects[i * 4u + 1u];
            float x2 = regionRects[i * 4u + 2u];
            float y2 = regionRects[i * 4u + 3u];
            if (x2 <= x1 || y2 <= y1) continue;
            CGRect r = CGRectMake((CGFloat)(x1 * sx), (CGFloat)(y1 * sy),
                                  (CGFloat)((x2 - x1) * sx), (CGFloat)((y2 - y1) * sy));
            CGContextStrokeRect(ctx, r);
        }

        CGContextSetLineDash(ctx, 0.0, NULL, 0u);
        for (uint32_t s = 0; s < shieldCount && shieldRects; s++) {
            float x1 = shieldRects[s * 4u + 0u];
            float y1 = shieldRects[s * 4u + 1u];
            float x2 = shieldRects[s * 4u + 2u];
            float y2 = shieldRects[s * 4u + 3u];
            if (x2 <= x1 || y2 <= y1) continue;
            int32_t kind = shieldKinds ? shieldKinds[s] : SHIELD_KIND_BUBBLE;
            CGRect r = CGRectMake((CGFloat)(x1 * sx), (CGFloat)(y1 * sy),
                                  (CGFloat)((x2 - x1) * sx), (CGFloat)((y2 - y1) * sy));
            if (kind == SHIELD_KIND_BUBBLE) {
                CGContextSetRGBStrokeColor(ctx, 0.10, 0.85, 0.95, 0.90);
                CGContextStrokeEllipseInRect(ctx, r);
            } else if (kind == SHIELD_KIND_FACE) {
                CGContextSetRGBStrokeColor(ctx, 1.0, 0.78, 0.15, 0.90);
                CGContextStrokeEllipseInRect(ctx, r);
            } else {
                CGContextSetRGBStrokeColor(ctx, 0.20, 0.92, 0.45, 0.90);
                CGContextStrokeRect(ctx, r);
            }
        }
        CGContextRestoreGState(ctx);
    }
}

/* Immutable snapshot owned by ShieldOverlayView (ARC cleans up all buffers & CGImages). */
@interface ShieldOverlaySnapshot : NSObject {
@public
    CGImageRef _blurredImg;
    CGImageRef _mosaicImg;
    uint32_t   _imgW;
    uint32_t   _imgH;
    float     *_regionRects;
    uint32_t   _regionCount;
    float     *_shieldRects;
    int32_t   *_shieldKinds;
    uint32_t   _shieldCount;
    int32_t    _styleMode;
    int32_t    _showDebug;
    float      _opacity;
}
@end

@implementation ShieldOverlaySnapshot
- (void)dealloc {
    if (_blurredImg) CGImageRelease(_blurredImg);
    if (_mosaicImg)  CGImageRelease(_mosaicImg);
    free(_regionRects);
    free(_shieldRects);
    free(_shieldKinds);
}
@end

@interface ShieldOverlayView : NSView
@property (nonatomic, strong) ShieldOverlaySnapshot *snapshot;
@end

@implementation ShieldOverlayView

- (BOOL)isFlipped {
    return YES;
}

- (BOOL)isOpaque {
    return NO;
}

- (NSView *)hitTest:(NSPoint)point {
    (void)point;
    return nil; /* Extra click-through guard */
}

- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    CGContextRef ctx = [[NSGraphicsContext currentContext] CGContext];
    if (!ctx) return;

    CGContextClearRect(ctx, NSRectToCGRect(self.bounds));

    ShieldOverlaySnapshot *snap = self.snapshot;
    if (!snap || snap->_regionCount == 0) return;

    shield_draw_overlay_into_context(
        ctx,
        NSSizeToCGSize(self.bounds.size),
        snap->_blurredImg,
        snap->_mosaicImg,
        snap->_imgW,
        snap->_imgH,
        snap->_regionRects,
        snap->_regionCount,
        snap->_shieldRects,
        snap->_shieldKinds,
        snap->_shieldCount,
        snap->_styleMode,
        snap->_showDebug,
        snap->_opacity
    );
}

@end

@interface ShieldOverlayWindow : NSWindow
@end

@implementation ShieldOverlayWindow
- (BOOL)canBecomeKeyWindow { return NO; }
- (BOOL)canBecomeMainWindow { return NO; }
@end

static ShieldOverlayWindow *g_overlay_win = nil;
static ShieldOverlayView   *g_overlay_view = nil;

static NSScreen *shield_screen_for_display_id(CGDirectDisplayID disp_id) {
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

static void shield_ensure_overlay_window_on_main(CGDirectDisplayID disp_id) {
    if (!NSApp) {
        (void)[NSApplication sharedApplication];
    }
    NSScreen *screen = shield_screen_for_display_id(disp_id);
    NSRect frame = screen ? screen.frame : NSMakeRect(0.0, 0.0, 1280.0, 800.0);

    if (!g_overlay_win) {
        ShieldOverlayWindow *win = [[ShieldOverlayWindow alloc]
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
        /* Capture-invisible: macOS window server excludes this window from all screen captures! */
        win.sharingType = NSWindowSharingNone;

        ShieldOverlayView *view = [[ShieldOverlayView alloc]
            initWithFrame:NSMakeRect(0.0, 0.0, frame.size.width, frame.size.height)];
        view.wantsLayer = YES;
        view.layer.backgroundColor = CGColorGetConstantColor(kCGColorClear);
        view.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

        win.contentView = view;
        g_overlay_win = win;
        g_overlay_view = view;
    } else if (!NSEqualRects(g_overlay_win.frame, frame)) {
        [g_overlay_win setFrame:frame display:NO];
        g_overlay_view.frame = NSMakeRect(0.0, 0.0, frame.size.width, frame.size.height);
    }
}

int32_t shield_overlay_update(
    const uint8_t *blurred_rgba,
    uint32_t img_w,
    uint32_t img_h,
    const float *region_rects,
    uint32_t region_count,
    const float *shield_rects,
    const int32_t *shield_kinds,
    uint32_t shield_count,
    int32_t style_mode,
    int32_t show_debug,
    float opacity
) {
    if (region_count == 0 || !region_rects || img_w == 0 || img_h == 0) {
        shield_overlay_clear();
        return 0;
    }

    @autoreleasepool {
        /* Copy all caller buffers immediately so caller can free/reuse buffers right after return. */
        ShieldOverlaySnapshot *snap = [[ShieldOverlaySnapshot alloc] init];
        snap->_imgW = img_w;
        snap->_imgH = img_h;
        snap->_regionCount = region_count;
        snap->_shieldCount = (shield_rects && shield_count > 0) ? shield_count : 0u;
        snap->_styleMode = style_mode;
        snap->_showDebug = show_debug;
        snap->_opacity = shield_clampf(opacity, 0.0f, 1.0f);

        size_t reg_bytes = (size_t)region_count * 4u * sizeof(float);
        snap->_regionRects = (float *)malloc(reg_bytes);
        if (!snap->_regionRects) return -1;
        memcpy(snap->_regionRects, region_rects, reg_bytes);

        if (snap->_shieldCount > 0) {
            size_t sh_bytes = (size_t)snap->_shieldCount * 4u * sizeof(float);
            snap->_shieldRects = (float *)malloc(sh_bytes);
            if (!snap->_shieldRects) return -1;
            memcpy(snap->_shieldRects, shield_rects, sh_bytes);

            if (shield_kinds) {
                size_t sk_bytes = (size_t)snap->_shieldCount * sizeof(int32_t);
                snap->_shieldKinds = (int32_t *)malloc(sk_bytes);
                if (!snap->_shieldKinds) return -1;
                memcpy(snap->_shieldKinds, shield_kinds, sk_bytes);
            }
        }

        if (blurred_rgba) {
            snap->_blurredImg = shield_create_cgimage_from_rgba(blurred_rgba, img_w, img_h);
            if (style_mode == SHIELD_STYLE_MOSAIC && snap->_blurredImg) {
                snap->_mosaicImg = shield_create_mosaic_cgimage(snap->_blurredImg, img_w, img_h);
            }
        }

        CGDirectDisplayID disp_id = (CGDirectDisplayID)atomic_load_explicit(
            &g_last_captured_display_id, memory_order_acquire);

        shield_run_main_async(^{
            @autoreleasepool {
                shield_ensure_overlay_window_on_main(disp_id);
                if (!g_overlay_win || !g_overlay_view) return;
                g_overlay_view.snapshot = snap;
                [g_overlay_view setNeedsDisplay:YES];
                if (!g_overlay_win.isVisible) {
                    [g_overlay_win orderFrontRegardless];
                }
            }
        });
        return 0;
    }
}

void shield_overlay_clear(void) {
    shield_run_main_async(^{
        @autoreleasepool {
            if (g_overlay_view) {
                g_overlay_view.snapshot = nil;
                [g_overlay_view setNeedsDisplay:YES];
            }
            if (g_overlay_win && g_overlay_win.isVisible) {
                [g_overlay_win orderOut:nil];
            }
        }
    });
}

void shield_overlay_shutdown(void) {
    shield_invalidate_capture_cache();
    shield_run_main_sync(^{
        @autoreleasepool {
            if (g_overlay_view) {
                g_overlay_view.snapshot = nil;
            }
            if (g_overlay_win) {
                [g_overlay_win orderOut:nil];
                [g_overlay_win close];
                g_overlay_win = nil;
            }
            g_overlay_view = nil;
        }
    });
}

int32_t shield_overlay_render_offscreen(
    const uint8_t *blurred_rgba,
    uint32_t img_w,
    uint32_t img_h,
    const float *region_rects,
    uint32_t region_count,
    const float *shield_rects,
    const int32_t *shield_kinds,
    uint32_t shield_count,
    int32_t style_mode,
    int32_t show_debug,
    float opacity,
    uint8_t *out_overlay_rgba,
    uint64_t out_cap
) {
    if (!out_overlay_rgba || img_w == 0 || img_h == 0) return -1;
    uint64_t required = (uint64_t)img_w * (uint64_t)img_h * 4uLL;
    if (out_cap < required) return -3;

    memset(out_overlay_rgba, 0, (size_t)required);
    if (region_count == 0 || !region_rects) return 0;

    @autoreleasepool {
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (!cs) cs = CGColorSpaceCreateDeviceRGB();
        CGBitmapInfo bi = (CGBitmapInfo)(kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
        CGContextRef ctx = CGBitmapContextCreate(
            out_overlay_rgba,
            (size_t)img_w,
            (size_t)img_h,
            8u,
            (size_t)img_w * 4u,
            cs,
            bi
        );
        CGColorSpaceRelease(cs);
        if (!ctx) return -4;

        /* Flip CTM to match ShieldOverlayView (-isFlipped == YES, top-left origin). */
        CGContextTranslateCTM(ctx, 0.0, (CGFloat)img_h);
        CGContextScaleCTM(ctx, 1.0, -1.0);

        CGImageRef blurImg = blurred_rgba
            ? shield_create_cgimage_from_rgba(blurred_rgba, img_w, img_h) : NULL;
        CGImageRef mosImg = (style_mode == SHIELD_STYLE_MOSAIC && blurImg)
            ? shield_create_mosaic_cgimage(blurImg, img_w, img_h) : NULL;

        shield_draw_overlay_into_context(
            ctx,
            CGSizeMake((CGFloat)img_w, (CGFloat)img_h),
            blurImg,
            mosImg,
            img_w,
            img_h,
            region_rects,
            region_count,
            shield_rects,
            shield_kinds,
            shield_count,
            style_mode,
            show_debug,
            opacity
        );

        if (mosImg)  CGImageRelease(mosImg);
        if (blurImg) CGImageRelease(blurImg);
        CGContextRelease(ctx);
        return 0;
    }
}
