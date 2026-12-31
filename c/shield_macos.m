/*
 * shield_macos.m — Native macOS Permissions, Recovery, Single-Instance IPC & Menu Bar Tray
 *
 * Requirements:
 *   - Compile with: -fobjc-arc -std=c17
 *   - Frameworks: AppKit, CoreGraphics, Foundation
 *
 * Integration contract with Blood pkg/ui/mac/shell_mac.m:
 *   - NEVER calls [NSApp setDelegate:], [NSApp setMainMenu:], or [NSApp run].
 *   - Posts an NSEventTypeApplicationDefined wakeup event when tray/IPC/focus actions arrive
 *     so Blood's nextEventMatchingMask: poll loop wakes immediately.
 */

#if !__has_feature(objc_arc)
#error "shield_macos.m must be compiled with -fobjc-arc"
#endif

#import <AppKit/AppKit.h>
#import <CoreFoundation/CoreFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import <objc/runtime.h>

#include <crt_externs.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include "shield.h"
#include "mango_engine.h"

/* ============================================================================
 * Helpers: Main-Thread Dispatch, Wakeup, Paths & String Safety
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
    if (!buf || cap == 0u) return 0u;
    buf[0] = '\0';
    if (!str || str.length == 0u) return 0u;
    const char *utf8 = str.UTF8String;
    if (!utf8) return 0u;
    size_t len = strlen(utf8);
    if (len >= (size_t)cap) {
        len = (size_t)cap - 1u;
        while (len > 0u && (((unsigned char)utf8[len]) & 0xC0u) == 0x80u) {
            len--;
        }
    }
    memcpy(buf, utf8, len);
    buf[len] = '\0';
    return (uint64_t)len;
}

static uint64_t shield_copy_cstr(const char *src, char *buf, uint64_t cap) {
    if (!buf || cap == 0u) return 0u;
    buf[0] = '\0';
    if (!src || src[0] == '\0') return 0u;
    size_t len = strlen(src);
    if (len >= (size_t)cap) {
        len = (size_t)cap - 1u;
        while (len > 0u && (((unsigned char)src[len]) & 0xC0u) == 0x80u) {
            len--;
        }
    }
    memcpy(buf, src, len);
    buf[len] = '\0';
    return (uint64_t)len;
}

static NSString *shield_resolve_exec_path(const char *override_path) {
    if (override_path && override_path[0] != '\0') {
        return [NSString stringWithUTF8String:override_path];
    }
    NSString *bundleExec = [[NSBundle mainBundle] executablePath];
    if (bundleExec && bundleExec.length > 0u) {
        return bundleExec;
    }
    uint32_t sz = 0u;
    (void)_NSGetExecutablePath(NULL, &sz);
    if (sz > 0u) {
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

static int shield_config_dir_path(char *out, size_t out_cap) {
    const char *xdg = getenv("XDG_CONFIG_HOME");
    const char *home = getenv("HOME");
    int n = 0;
    if (xdg && xdg[0] != '\0') {
        n = snprintf(out, out_cap, "%s/mango", xdg);
    } else if (home && home[0] != '\0') {
        n = snprintf(out, out_cap, "%s/.config/mango", home);
    } else {
        return -1;
    }
    return (n > 0 && (size_t)n < out_cap) ? 0 : -1;
}

static int shield_ensure_config_dir(char *out, size_t out_cap) {
    if (shield_config_dir_path(out, out_cap) != 0) return -1;
    char tmp[PATH_MAX];
    size_t len = strlen(out);
    if (len == 0u || len >= sizeof(tmp)) return -1;
    memcpy(tmp, out, len + 1u);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            (void)mkdir(tmp, 0755);
            *p = '/';
        }
    }
    if (mkdir(out, 0700) != 0 && errno != EEXIST) {
        return -1;
    }
    (void)chmod(out, 0700);
    return 0;
}

static void shield_action_push(int32_t action);

/* ============================================================================
 * 1. Hex / Isocast 3-State Screen Recording Permission Probe & Recovery
 * ============================================================================ */

typedef int (*shield_tcc_preflight_fn)(CFStringRef service, CFDictionaryRef options);
typedef int (*shield_setdisclaim_fn)(posix_spawnattr_t *attrs, int disclaim);

static int shield_tcc_screen_capture_granted(void) {
    static shield_tcc_preflight_fn s_preflight = NULL;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        void *handle = dlopen(
            "/System/Library/PrivateFrameworks/TCC.framework/Versions/A/TCC",
            RTLD_LAZY
        );
        if (handle) {
            void *sym = dlsym(handle, "TCCAccessPreflight");
            if (sym) {
                memcpy(&s_preflight, &sym, sizeof(s_preflight));
            }
        }
    });
    if (!s_preflight) return -1;
    return (s_preflight(CFSTR("kTCCServiceScreenCapture"), NULL) == 0) ? 1 : 0;
}

int32_t shield_probe_screen_access_cli(void) {
    int granted = CGPreflightScreenCaptureAccess() ? 1 : 0;
    if (!granted) {
        if (shield_tcc_screen_capture_granted() == 1) {
            granted = 1;
        }
    }
    return 0x40 | (granted ? 1 : 0);
}

static int shield_spawn_disclaimed_probe(void) {
    @autoreleasepool {
        NSString *bundlePath = [[NSBundle mainBundle] bundlePath];
        if (!bundlePath || ![bundlePath hasSuffix:@".app"]) {
            return 0;
        }
        NSString *execPath = shield_resolve_exec_path(NULL);
        if (!execPath || execPath.length == 0u) {
            return 0;
        }
        const char *exec_c = execPath.UTF8String;
        if (!exec_c || exec_c[0] == '\0') {
            return 0;
        }

        posix_spawnattr_t attrs;
        if (posix_spawnattr_init(&attrs) != 0) {
            return 0;
        }
        (void)posix_spawnattr_setflags(&attrs, POSIX_SPAWN_CLOEXEC_DEFAULT);

        void *sd_sym = dlsym(RTLD_DEFAULT, "responsibility_spawnattrs_setdisclaim");
        if (sd_sym) {
            shield_setdisclaim_fn setdisclaim = NULL;
            memcpy(&setdisclaim, &sd_sym, sizeof(setdisclaim));
            if (setdisclaim) {
                (void)setdisclaim(&attrs, 1);
            }
        }

        posix_spawn_file_actions_t fa;
        if (posix_spawn_file_actions_init(&fa) != 0) {
            posix_spawnattr_destroy(&attrs);
            return 0;
        }
        (void)posix_spawn_file_actions_addopen(&fa, STDIN_FILENO,  "/dev/null", O_RDONLY, 0);
        (void)posix_spawn_file_actions_addopen(&fa, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
        (void)posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0);

        char arg0[PATH_MAX];
        (void)shield_copy_cstr(exec_c, arg0, sizeof(arg0));
        char arg1[] = "--probe-screen-access";
        char *argv[] = { arg0, arg1, NULL };

        pid_t pid = -1;
        int rc = posix_spawn(&pid, exec_c, &fa, &attrs, argv, *_NSGetEnviron());
        posix_spawn_file_actions_destroy(&fa);
        posix_spawnattr_destroy(&attrs);
        if (rc != 0 || pid <= 0) {
            return 0;
        }

        int status = 0;
        int exited = 0;
        for (int i = 0; i < 200; i++) { /* Up to 2.0s */
            pid_t w = waitpid(pid, &status, WNOHANG);
            if (w == pid) {
                exited = 1;
                break;
            }
            if (w < 0) {
                if (errno == EINTR) continue;
                break;
            }
            usleep(10000);
        }
        if (!exited) {
            (void)kill(pid, SIGKILL);
            (void)waitpid(pid, &status, 0);
            return 0;
        }
        if (WIFEXITED(status)) {
            int code = WEXITSTATUS(status);
            if ((code & 0xF0) == 0x40 && (code & 0x01) == 1) {
                return 1;
            }
        }
        return 0;
    }
}

int32_t shield_probe_screen_permission(void) {
    /* Fast path: granted in current process */
    if (CGPreflightScreenCaptureAccess()) {
        return SHIELD_PERM_ALLOWED;
    }
    /* Live TCC check bypassing stale process cache */
    if (shield_tcc_screen_capture_granted() == 1) {
        return SHIELD_PERM_NEEDS_RESTART;
    }
    /* Disclaimed self-probe inside .app bundles (Isocast standard) */
    if (shield_spawn_disclaimed_probe() == 1) {
        return SHIELD_PERM_NEEDS_RESTART;
    }
    return SHIELD_PERM_OFF;
}

int32_t shield_has_screen_permission(void) {
    return CGPreflightScreenCaptureAccess() ? 1 : 0;
}

int32_t shield_request_screen_permission(void) {
    return CGRequestScreenCaptureAccess() ? 1 : 0;
}

static BOOL shield_open_screen_settings_once(void) {
    NSURL *primary = [NSURL URLWithString:
        @"x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?Privacy_ScreenCapture"];
    if (primary && [[NSWorkspace sharedWorkspace] openURL:primary]) {
        return YES;
    }
    NSURL *fallback = [NSURL URLWithString:
        @"x-apple.preference.security?Privacy_ScreenCapture"];
    if (fallback && [[NSWorkspace sharedWorkspace] openURL:fallback]) {
        return YES;
    }
    return NO;
}

int32_t shield_open_screen_settings(void) {
    __block BOOL ok = NO;
    shield_run_main_sync(^{
        @autoreleasepool {
            ok = shield_open_screen_settings_once();
        }
    });
    /* Hex cold-launch System Settings workaround: re-send deep link at +0.35s and +1.2s */
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(350 * NSEC_PER_MSEC)),
                   dispatch_get_main_queue(), ^{
        @autoreleasepool {
            (void)shield_open_screen_settings_once();
        }
    });
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(1200 * NSEC_PER_MSEC)),
                   dispatch_get_main_queue(), ^{
        @autoreleasepool {
            (void)shield_open_screen_settings_once();
        }
    });
    return ok ? 0 : -1;
}

static void shield_run_tccutil_reset(const char *bundle_id) {
    if (!bundle_id || !bundle_id[0]) return;
    char tcc_path[] = "/usr/bin/tccutil";
    char cmd_reset[] = "reset";
    char svc[] = "ScreenCapture";
    char bid_buf[256];
    (void)shield_copy_cstr(bundle_id, bid_buf, sizeof(bid_buf));
    char *argv[] = { tcc_path, cmd_reset, svc, bid_buf, NULL };

    posix_spawnattr_t attrs;
    posix_spawn_file_actions_t fa;
    if (posix_spawnattr_init(&attrs) != 0) return;
    (void)posix_spawnattr_setflags(&attrs, POSIX_SPAWN_CLOEXEC_DEFAULT);
    if (posix_spawn_file_actions_init(&fa) != 0) {
        posix_spawnattr_destroy(&attrs);
        return;
    }
    (void)posix_spawn_file_actions_addopen(&fa, STDIN_FILENO,  "/dev/null", O_RDONLY, 0);
    (void)posix_spawn_file_actions_addopen(&fa, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    (void)posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0);

    pid_t pid = -1;
    int rc = posix_spawn(&pid, tcc_path, &fa, &attrs, argv, *_NSGetEnviron());
    posix_spawn_file_actions_destroy(&fa);
    posix_spawnattr_destroy(&attrs);
    if (rc == 0 && pid > 0) {
        int st = 0;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    }
}

int32_t shield_reset_screen_permission(void) {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            shield_run_tccutil_reset("com.abdullah.mango");
            (void)CGRequestScreenCaptureAccess();
            (void)shield_open_screen_settings();
            shield_action_push(SHIELD_ACTION_APP_ACTIVATED);
        }
    });
    return 0;
}

int32_t shield_relaunch_app(void) {
    @autoreleasepool {
        NSString *bundlePath = [[NSBundle mainBundle] bundlePath];
        if (!bundlePath || ![bundlePath hasSuffix:@".app"]) {
            return -1;
        }
        const char *bundle_c = bundlePath.UTF8String;
        if (!bundle_c || !bundle_c[0]) {
            return -1;
        }

        char pid_buf[32];
        snprintf(pid_buf, sizeof(pid_buf), "%d", (int)getpid());
        char bundle_buf[PATH_MAX];
        (void)shield_copy_cstr(bundle_c, bundle_buf, sizeof(bundle_buf));

        char sh_path[] = "/bin/sh";
        char opt_c[]   = "-c";
        char script[]  = "pid=$1; bundle=$2; while kill -0 \"$pid\" 2>/dev/null; do sleep 0.1; done; exec /usr/bin/open \"$bundle\"";
        char arg0[]    = "mango-relaunch";
        char *argv[]   = { sh_path, opt_c, script, arg0, pid_buf, bundle_buf, NULL };

        posix_spawnattr_t attrs;
        posix_spawn_file_actions_t fa;
        if (posix_spawnattr_init(&attrs) != 0) return -1;
        (void)posix_spawnattr_setflags(&attrs, POSIX_SPAWN_CLOEXEC_DEFAULT | POSIX_SPAWN_SETSID);

        if (posix_spawn_file_actions_init(&fa) != 0) {
            posix_spawnattr_destroy(&attrs);
            return -1;
        }
        (void)posix_spawn_file_actions_addopen(&fa, STDIN_FILENO,  "/dev/null", O_RDONLY, 0);
        (void)posix_spawn_file_actions_addopen(&fa, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
        (void)posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0);

        pid_t child = -1;
        int rc = posix_spawn(&child, sh_path, &fa, &attrs, argv, *_NSGetEnviron());
        posix_spawn_file_actions_destroy(&fa);
        posix_spawnattr_destroy(&attrs);
        return (rc == 0 && child > 0) ? 0 : -1;
    }
}

uint64_t shield_bundle_resource_path(const char *rel_path, char *buf, uint64_t cap) {
    if (!buf || cap == 0u) return 0u;
    buf[0] = '\0';
    if (!rel_path || rel_path[0] == '\0') return 0u;
    @autoreleasepool {
        NSString *resDir = [[NSBundle mainBundle] resourcePath];
        if (!resDir || resDir.length == 0u) return 0u;
        NSString *rel = [NSString stringWithUTF8String:rel_path];
        if (!rel || rel.length == 0u) return 0u;
        NSString *full = [resDir stringByAppendingPathComponent:rel];
        if (![[NSFileManager defaultManager] fileExistsAtPath:full]) {
            return 0u;
        }
        return shield_copy_nsstring_utf8(full, buf, cap);
    }
}

int32_t shield_signing_status(char *buf, uint64_t cap) {
    if (buf && cap > 0u) buf[0] = '\0';
    @autoreleasepool {
        NSString *target = [[NSBundle mainBundle] bundlePath];
        if (!target || ![target hasSuffix:@".app"]) {
            target = shield_resolve_exec_path(NULL);
        }
        if (!target || target.length == 0u) return -1;
        const char *target_c = target.UTF8String;
        if (!target_c || !target_c[0]) return -1;

        int pipefd[2] = { -1, -1 };
        if (pipe(pipefd) != 0) return -1;
        (void)fcntl(pipefd[0], F_SETFD, FD_CLOEXEC);
        (void)fcntl(pipefd[1], F_SETFD, FD_CLOEXEC);

        posix_spawnattr_t attrs;
        posix_spawn_file_actions_t fa;
        if (posix_spawnattr_init(&attrs) != 0) {
            close(pipefd[0]);
            close(pipefd[1]);
            return -1;
        }
        (void)posix_spawnattr_setflags(&attrs, POSIX_SPAWN_CLOEXEC_DEFAULT);

        if (posix_spawn_file_actions_init(&fa) != 0) {
            posix_spawnattr_destroy(&attrs);
            close(pipefd[0]);
            close(pipefd[1]);
            return -1;
        }
        (void)posix_spawn_file_actions_addopen(&fa, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
        (void)posix_spawn_file_actions_adddup2(&fa, pipefd[1], STDOUT_FILENO);
        (void)posix_spawn_file_actions_adddup2(&fa, pipefd[1], STDERR_FILENO);

        char cs_path[] = "/usr/bin/codesign";
        char opt_dvv[] = "-dvv";
        char tgt_buf[PATH_MAX];
        (void)shield_copy_cstr(target_c, tgt_buf, sizeof(tgt_buf));
        char *argv[] = { cs_path, opt_dvv, tgt_buf, NULL };

        pid_t pid = -1;
        int rc = posix_spawn(&pid, cs_path, &fa, &attrs, argv, *_NSGetEnviron());
        posix_spawn_file_actions_destroy(&fa);
        posix_spawnattr_destroy(&attrs);
        close(pipefd[1]);
        if (rc != 0 || pid <= 0) {
            close(pipefd[0]);
            return -1;
        }

        char output[4096];
        size_t total = 0u;
        while (total < sizeof(output) - 1u) {
            ssize_t n = read(pipefd[0], output + total, sizeof(output) - 1u - total);
            if (n > 0) {
                total += (size_t)n;
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
        output[total] = '\0';
        close(pipefd[0]);

        int st = 0;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
            (void)shield_copy_cstr("unsigned", buf, cap);
            return -1;
        }

        int is_adhoc = (strstr(output, "Signature=adhoc") != NULL) ? 1 : 0;
        char ident[160] = { 0 };
        char auth[256]  = { 0 };
        char team[64]   = { 0 };

        char *line = output;
        while (line && *line) {
            char *nl = strchr(line, '\n');
            if (nl) *nl = '\0';
            if (strncmp(line, "Identifier=", 11) == 0 && ident[0] == '\0') {
                (void)shield_copy_cstr(line + 11, ident, sizeof(ident));
            } else if (strncmp(line, "Authority=", 10) == 0 && auth[0] == '\0') {
                (void)shield_copy_cstr(line + 10, auth, sizeof(auth));
            } else if (strncmp(line, "TeamIdentifier=", 15) == 0 && team[0] == '\0') {
                (void)shield_copy_cstr(line + 15, team, sizeof(team));
            }
            if (!nl) break;
            line = nl + 1;
        }

        if (buf && cap > 0u) {
            char summary[512];
            if (is_adhoc) {
                snprintf(summary, sizeof(summary), "adhoc (%s)",
                         ident[0] ? ident : "unknown");
            } else {
                snprintf(summary, sizeof(summary), "%s (%s%s%s)",
                         auth[0] ? auth : "signed",
                         ident[0] ? ident : "unknown",
                         (team[0] && strcmp(team, "not set") != 0) ? ", team=" : "",
                         (team[0] && strcmp(team, "not set") != 0) ? team : "");
            }
            (void)shield_copy_cstr(summary, buf, cap);
        }
        return is_adhoc ? 0 : 1;
    }
}

uint64_t shield_active_app_name(char *buf, uint64_t cap) {
    if (!buf || cap == 0u) return 0u;
    __block NSString *name = nil;
    @autoreleasepool {
        NSRunningApplication *front = [[NSWorkspace sharedWorkspace] frontmostApplication];
        name = front.localizedName;
    }
    return shield_copy_nsstring_utf8(name, buf, cap);
}

uint64_t shield_active_app_bundle_id(char *buf, uint64_t cap) {
    if (!buf || cap == 0u) return 0u;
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
        if (!execPath || execPath.length == 0u) {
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
 * 2. Single-Instance Lock + Owner-Only Local Unix Socket IPC
 * ============================================================================ */

static pthread_mutex_t g_ipc_mu        = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_ipc_status_mu = PTHREAD_MUTEX_INITIALIZER;
static int             g_lock_fd       = -1;
static int             g_ipc_listen_fd = -1;
static int             g_ipc_stop_pipe[2] = { -1, -1 };
static pthread_t       g_ipc_thread;
static int             g_ipc_thread_started = 0;
static _Atomic int32_t g_ipc_running   = 0;
static char            g_ipc_sock_path[PATH_MAX];
static char            g_ipc_status_json[4096] = "{\"ok\":true,\"running\":true}\n";

static ssize_t shield_write_all(int fd, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    size_t sent = 0u;
    while (sent < len) {
        ssize_t n = write(fd, p + sent, len - sent);
        if (n > 0) {
            sent += (size_t)n;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            return -1;
        }
    }
    return (ssize_t)sent;
}

static void shield_set_sock_timeouts(int fd, long sec, suseconds_t usec) {
    struct timeval tv;
    tv.tv_sec = sec;
    tv.tv_usec = usec;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

int32_t shield_acquire_instance_lock(void) {
    char dir[PATH_MAX];
    if (shield_ensure_config_dir(dir, sizeof(dir)) != 0) {
        return -1;
    }
    char lock_path[PATH_MAX];
    int n = snprintf(lock_path, sizeof(lock_path), "%s/control.lock", dir);
    if (n <= 0 || (size_t)n >= sizeof(lock_path)) {
        return -1;
    }

    int fd = open(lock_path, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    (void)fchmod(fd, 0600);

    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        int err = errno;
        close(fd);
        if (err == EWOULDBLOCK || err == EAGAIN) {
            char sink[128];
            (void)shield_ipc_send_command("open", sink, sizeof(sink));
            return 1;
        }
        return -1;
    }

    pthread_mutex_lock(&g_ipc_mu);
    if (g_lock_fd >= 0) close(g_lock_fd);
    g_lock_fd = fd;
    pthread_mutex_unlock(&g_ipc_mu);
    return 0;
}

void shield_release_instance_lock(void) {
    pthread_mutex_lock(&g_ipc_mu);
    if (g_lock_fd >= 0) {
        close(g_lock_fd);
        g_lock_fd = -1;
    }
    pthread_mutex_unlock(&g_ipc_mu);
}

void shield_ipc_set_status_json(const char *json) {
    if (!json) return;
    pthread_mutex_lock(&g_ipc_status_mu);
    size_t len = strlen(json);
    if (len >= sizeof(g_ipc_status_json) - 2u) {
        len = sizeof(g_ipc_status_json) - 2u;
    }
    memcpy(g_ipc_status_json, json, len);
    if (len == 0u || g_ipc_status_json[len - 1u] != '\n') {
        g_ipc_status_json[len++] = '\n';
    }
    g_ipc_status_json[len] = '\0';
    pthread_mutex_unlock(&g_ipc_status_mu);
}

static void shield_ipc_handle_client(int cfd) {
    shield_set_sock_timeouts(cfd, 1, 0);
    int one = 1;
    (void)setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));

    char req[256];
    size_t got = 0u;
    while (got < sizeof(req) - 1u) {
        ssize_t n = read(cfd, req + got, sizeof(req) - 1u - got);
        if (n > 0) {
            got += (size_t)n;
            if (memchr(req, '\n', got) != NULL) break;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    req[got] = '\0';
    char *nl = strpbrk(req, "\r\n");
    if (nl) *nl = '\0';
    size_t rlen = strlen(req);
    while (rlen > 0u && (req[rlen - 1u] == ' ' || req[rlen - 1u] == '\t')) {
        req[--rlen] = '\0';
    }

    const char *reply = NULL;
    char status_copy[4096];
    if (strcmp(req, "open") == 0) {
        shield_action_push(SHIELD_ACTION_OPEN_WINDOW);
        reply = "{\"ok\":true,\"command\":\"open\"}\n";
    } else if (strcmp(req, "hide") == 0) {
        shield_action_push(SHIELD_ACTION_HIDE_WINDOW);
        reply = "{\"ok\":true,\"command\":\"hide\"}\n";
    } else if (strcmp(req, "toggle") == 0) {
        shield_action_push(SHIELD_ACTION_TOGGLE_PROTECTION);
        reply = "{\"ok\":true,\"command\":\"toggle\"}\n";
    } else if (strcmp(req, "pause") == 0) {
        shield_action_push(SHIELD_ACTION_PAUSE_5M);
        reply = "{\"ok\":true,\"command\":\"pause\"}\n";
    } else if (strcmp(req, "resume") == 0) {
        shield_action_push(SHIELD_ACTION_RESUME);
        reply = "{\"ok\":true,\"command\":\"resume\"}\n";
    } else if (strcmp(req, "quit") == 0) {
        shield_action_push(SHIELD_ACTION_QUIT);
        reply = "{\"ok\":true,\"command\":\"quit\"}\n";
    } else if (strcmp(req, "status") == 0) {
        pthread_mutex_lock(&g_ipc_status_mu);
        memcpy(status_copy, g_ipc_status_json, sizeof(status_copy));
        pthread_mutex_unlock(&g_ipc_status_mu);
        reply = status_copy;
    } else {
        reply = "{\"ok\":false,\"error\":\"unknown_command\"}\n";
    }
    (void)shield_write_all(cfd, reply, strlen(reply));
}

static void *shield_ipc_thread_main(void *arg) {
    (void)arg;
    for (;;) {
        if (!atomic_load_explicit(&g_ipc_running, memory_order_acquire)) break;

        struct pollfd pfds[2];
        pthread_mutex_lock(&g_ipc_mu);
        pfds[0].fd = g_ipc_listen_fd;
        pfds[0].events = POLLIN;
        pfds[0].revents = 0;
        pfds[1].fd = g_ipc_stop_pipe[0];
        pfds[1].events = POLLIN;
        pfds[1].revents = 0;
        pthread_mutex_unlock(&g_ipc_mu);

        if (pfds[0].fd < 0 || pfds[1].fd < 0) break;

        int pr = poll(pfds, 2, -1);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pfds[1].revents & (POLLIN | POLLHUP | POLLERR)) {
            break;
        }
        if (pfds[0].revents & POLLIN) {
            int cfd = accept(pfds[0].fd, NULL, NULL);
            if (cfd >= 0) {
                (void)fcntl(cfd, F_SETFD, FD_CLOEXEC);
                shield_ipc_handle_client(cfd);
                close(cfd);
            }
        }
    }
    return NULL;
}

int32_t shield_ipc_start(void) {
    (void)signal(SIGPIPE, SIG_IGN);
    pthread_mutex_lock(&g_ipc_mu);
    if (atomic_load_explicit(&g_ipc_running, memory_order_acquire)) {
        pthread_mutex_unlock(&g_ipc_mu);
        return 0;
    }

    char dir[PATH_MAX];
    if (shield_ensure_config_dir(dir, sizeof(dir)) != 0) {
        pthread_mutex_unlock(&g_ipc_mu);
        return -1;
    }
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    int n = snprintf(g_ipc_sock_path, sizeof(g_ipc_sock_path), "%s/control.sock", dir);
    if (n <= 0 || (size_t)n >= sizeof(addr.sun_path)) {
        pthread_mutex_unlock(&g_ipc_mu);
        return -1;
    }

    int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (lfd < 0) {
        pthread_mutex_unlock(&g_ipc_mu);
        return -1;
    }
    (void)fcntl(lfd, F_SETFD, FD_CLOEXEC);

    (void)unlink(g_ipc_sock_path);
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, g_ipc_sock_path, (size_t)n + 1u);

    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(lfd);
        pthread_mutex_unlock(&g_ipc_mu);
        return -1;
    }
    (void)chmod(g_ipc_sock_path, 0600);

    if (listen(lfd, 8) != 0) {
        close(lfd);
        (void)unlink(g_ipc_sock_path);
        pthread_mutex_unlock(&g_ipc_mu);
        return -1;
    }

    int sp[2] = { -1, -1 };
    if (pipe(sp) != 0) {
        close(lfd);
        (void)unlink(g_ipc_sock_path);
        pthread_mutex_unlock(&g_ipc_mu);
        return -1;
    }
    for (int i = 0; i < 2; i++) {
        int fl = fcntl(sp[i], F_GETFL, 0);
        if (fl >= 0) (void)fcntl(sp[i], F_SETFL, fl | O_NONBLOCK);
        (void)fcntl(sp[i], F_SETFD, FD_CLOEXEC);
    }

    g_ipc_listen_fd = lfd;
    g_ipc_stop_pipe[0] = sp[0];
    g_ipc_stop_pipe[1] = sp[1];
    atomic_store_explicit(&g_ipc_running, 1, memory_order_release);

    if (pthread_create(&g_ipc_thread, NULL, shield_ipc_thread_main, NULL) != 0) {
        atomic_store_explicit(&g_ipc_running, 0, memory_order_release);
        close(sp[0]);
        close(sp[1]);
        close(lfd);
        g_ipc_listen_fd = -1;
        g_ipc_stop_pipe[0] = -1;
        g_ipc_stop_pipe[1] = -1;
        (void)unlink(g_ipc_sock_path);
        pthread_mutex_unlock(&g_ipc_mu);
        return -1;
    }
    g_ipc_thread_started = 1;
    pthread_mutex_unlock(&g_ipc_mu);
    return 0;
}

void shield_ipc_stop(void) {
    pthread_t th;
    int join_it = 0;
    pthread_mutex_lock(&g_ipc_mu);
    if (!atomic_exchange_explicit(&g_ipc_running, 0, memory_order_acq_rel)) {
        pthread_mutex_unlock(&g_ipc_mu);
        return;
    }
    if (g_ipc_stop_pipe[1] >= 0) {
        uint8_t b = 1u;
        ssize_t w = write(g_ipc_stop_pipe[1], &b, 1u);
        (void)w;
    }
    if (g_ipc_thread_started) {
        th = g_ipc_thread;
        join_it = 1;
        g_ipc_thread_started = 0;
    }
    pthread_mutex_unlock(&g_ipc_mu);

    if (join_it) {
        (void)pthread_join(th, NULL);
    }

    pthread_mutex_lock(&g_ipc_mu);
    if (g_ipc_listen_fd >= 0) {
        close(g_ipc_listen_fd);
        g_ipc_listen_fd = -1;
    }
    if (g_ipc_stop_pipe[0] >= 0) {
        close(g_ipc_stop_pipe[0]);
        g_ipc_stop_pipe[0] = -1;
    }
    if (g_ipc_stop_pipe[1] >= 0) {
        close(g_ipc_stop_pipe[1]);
        g_ipc_stop_pipe[1] = -1;
    }
    if (g_ipc_sock_path[0] != '\0') {
        (void)unlink(g_ipc_sock_path);
        g_ipc_sock_path[0] = '\0';
    }
    pthread_mutex_unlock(&g_ipc_mu);
}

int32_t shield_ipc_send_command(const char *cmd, char *resp_buf, uint64_t resp_cap) {
    if (resp_buf && resp_cap > 0u) resp_buf[0] = '\0';
    if (!cmd || cmd[0] == '\0') return -1;

    char dir[PATH_MAX];
    if (shield_config_dir_path(dir, sizeof(dir)) != 0) return -1;

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    char sock_path[PATH_MAX];
    int n = snprintf(sock_path, sizeof(sock_path), "%s/control.sock", dir);
    if (n <= 0 || (size_t)n >= sizeof(addr.sun_path)) return -1;

    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
    shield_set_sock_timeouts(fd, 1, 500000);

    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, sock_path, (size_t)n + 1u);

    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        int err = errno;
        close(fd);
        if (err == ENOENT || err == ECONNREFUSED) return -3;
        return -1;
    }

    char line[256];
    int wn = snprintf(line, sizeof(line), "%s\n", cmd);
    if (wn <= 0 || (size_t)wn >= sizeof(line)) {
        close(fd);
        return -1;
    }
    if (shield_write_all(fd, line, (size_t)wn) < 0) {
        close(fd);
        return -1;
    }

    if (resp_buf && resp_cap > 0u) {
        size_t got = 0u;
        size_t max_read = (size_t)resp_cap - 1u;
        while (got < max_read) {
            ssize_t r = read(fd, resp_buf + got, max_read - got);
            if (r > 0) {
                got += (size_t)r;
                if (memchr(resp_buf, '\n', got) != NULL) break;
            } else if (r < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
        resp_buf[got] = '\0';
        while (got > 0u && (resp_buf[got - 1u] == '\n' || resp_buf[got - 1u] == '\r')) {
            resp_buf[--got] = '\0';
        }
    }
    close(fd);
    return 0;
}

/* ============================================================================
 * 3. macOS Menu Bar Tray (NSStatusItem) + Atomic Lock-Free Action Queue
 * ============================================================================ */

#define SHIELD_ACTION_Q_CAP 32u /* Power of 2 */

static _Atomic uint32_t g_action_q[SHIELD_ACTION_Q_CAP];
static _Atomic uint32_t g_action_head = 0u;
static _Atomic uint32_t g_action_tail = 0u;
static _Atomic int32_t  g_app_shutting_down = 0;
static BOOL             g_app_hooks_installed = NO;
static id               g_app_active_observer = nil;

static void shield_action_push(int32_t action) {
    if (action <= SHIELD_ACTION_NONE) return;
    uint32_t tail = atomic_load_explicit(&g_action_tail, memory_order_relaxed);
    uint32_t head = atomic_load_explicit(&g_action_head, memory_order_acquire);
    if ((uint32_t)(tail - head) >= SHIELD_ACTION_Q_CAP) {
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
@property (nonatomic, strong) NSMenuItem *updateItem;
@property (nonatomic, strong) NSMenuItem *toggleItem;
@property (nonatomic, strong) NSMenuItem *pauseItem;
@property (nonatomic, strong) NSMenuItem *openItem;
@property (nonatomic, strong) NSMenuItem *quitItem;
@property (nonatomic, copy)   NSString *baseToolTip;
@property (nonatomic, copy)   NSString *updateVersion;
@property (nonatomic, assign) BOOL updateReadyToRestart;
@end

@implementation ShieldTrayController

- (void)onOpenWindow:(id)sender {
    (void)sender;
    shield_action_push(SHIELD_ACTION_OPEN_WINDOW);
}

- (void)onOpenUpdates:(id)sender {
    (void)sender;
    shield_action_push(SHIELD_ACTION_OPEN_UPDATES);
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
            self.baseToolTip = @"Mango — Paused";
        } else if (active && regionsCount > 0) {
            self.baseToolTip = [NSString stringWithFormat:@"Mango — Active (%llu shielded)",
                                (unsigned long long)regionsCount];
        } else if (active) {
            self.baseToolTip = @"Mango — Active";
        } else {
            self.baseToolTip = @"Mango — Inactive";
        }
        [self syncUpdatePresentation];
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

- (void)syncUpdatePresentation {
    BOOL hasUpdate = (self.updateVersion && self.updateVersion.length > 0);
    if (self.updateItem) {
        if (hasUpdate) {
            if (self.updateReadyToRestart) {
                self.updateItem.title = [NSString stringWithFormat:@"Restart Mango to Finish Update (v%@)...",
                                         self.updateVersion];
            } else {
                self.updateItem.title = [NSString stringWithFormat:@"Update Available (v%@)...",
                                         self.updateVersion];
            }
            self.updateItem.hidden = NO;
        } else {
            self.updateItem.hidden = YES;
        }
    }
    NSStatusBarButton *btn = self.statusItem.button;
    if (btn) {
        NSString *base = self.baseToolTip ?: @"Mango";
        if (hasUpdate) {
            btn.toolTip = self.updateReadyToRestart
                ? [NSString stringWithFormat:@"%@ • Restart to finish update v%@", base, self.updateVersion]
                : [NSString stringWithFormat:@"%@ • Update v%@ available", base, self.updateVersion];
        } else {
            btn.toolTip = base;
        }
    }
}

- (void)applyUpdateVersion:(NSString *)ver readyToRestart:(BOOL)ready {
    self.updateVersion = (ver && ver.length > 0) ? ver : nil;
    self.updateReadyToRestart = ready;
    [self syncUpdatePresentation];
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

            NSMenuItem *updateItem = [[NSMenuItem alloc] initWithTitle:@"Update Available..."
                                                                action:@selector(onOpenUpdates:)
                                                         keyEquivalent:@""];
            updateItem.target = ctrl;
            updateItem.hidden = YES;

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
            [menu addItem:updateItem];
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
            ctrl.updateItem = updateItem;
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

void shield_tray_set_update(const char *available_version, int32_t ready_to_restart) {
    NSString *ver = (available_version && available_version[0] != '\0')
        ? [NSString stringWithUTF8String:available_version]
        : nil;
    BOOL ready = (ready_to_restart != 0);
    shield_run_main_async(^{
        @autoreleasepool {
            if (!g_tray) return;
            [g_tray applyUpdateVersion:ver readyToRestart:ready];
        }
    });
}

void shield_tray_shutdown(void) {
    atomic_store_explicit(&g_app_shutting_down, 1, memory_order_release);
    shield_run_main_sync(^{
        @autoreleasepool {
            if (g_app_active_observer) {
                [[NSNotificationCenter defaultCenter] removeObserver:g_app_active_observer];
                g_app_active_observer = nil;
            }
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
                win.collectionBehavior |= NSWindowCollectionBehaviorMoveToActiveSpace;
                if (win.isMiniaturized) {
                    [win deminiaturize:nil];
                }
                [win makeKeyAndOrderFront:nil];
            }
        }
    });
}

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
            if (!g_app_active_observer) {
                g_app_active_observer = [[NSNotificationCenter defaultCenter]
                    addObserverForName:NSApplicationDidBecomeActiveNotification
                                object:nil
                                 queue:nil
                            usingBlock:^(NSNotification *note) {
                                (void)note;
                                shield_action_push(SHIELD_ACTION_APP_ACTIVATED);
                            }];
            }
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

void shield_overlay_shutdown(void) {
    /* Legacy no-op: live overlay is owned by mango_engine_macos.m */
}

/* ---- 4. Native macOS File Reveal, Open/Save Panels & PNG Clipboard ---- */

int32_t shield_reveal_file(const char *path) {
    if (!path || path[0] == '\0') return -1;
    __block int32_t rc = -1;
    NSString *nsPath = [NSString stringWithUTF8String:path];
    if (!nsPath) return -1;
    shield_run_main_sync(^{
        @autoreleasepool {
            NSURL *url = [NSURL fileURLWithPath:nsPath];
            if (url) {
                [[NSWorkspace sharedWorkspace] activateFileViewerSelectingURLs:@[url]];
                rc = 0;
            }
        }
    });
    return rc;
}

int64_t shield_pick_image_file(const char *title, char *buf, uint64_t cap) {
    if (buf && cap > 0u) buf[0] = '\0';
    if (!buf || cap == 0u) return -1;
    NSString *nsTitle = (title && title[0] != '\0') ? [NSString stringWithUTF8String:title] : @"Choose Manga Page";
    __block int64_t out_len = 0;
    shield_run_main_sync(^{
        @autoreleasepool {
            NSOpenPanel *panel = [NSOpenPanel openPanel];
            panel.canChooseFiles = YES;
            panel.canChooseDirectories = NO;
            panel.allowsMultipleSelection = NO;
            if (nsTitle) panel.title = nsTitle;
            panel.prompt = @"Open";
            NSMutableArray<UTType *> *types = [NSMutableArray array];
            for (NSString *ext in @[@"png", @"jpg", @"jpeg", @"webp"]) {
                UTType *t = [UTType typeWithFilenameExtension:ext];
                if (t) [types addObject:t];
            }
            if (types.count > 0u) {
                panel.allowedContentTypes = types;
            }
            if ([panel runModal] == NSModalResponseOK && panel.URL) {
                out_len = (int64_t)shield_copy_nsstring_utf8(panel.URL.path, buf, cap);
            }
        }
    });
    return out_len;
}

int64_t shield_save_image_file(const char *title, const char *default_name, char *buf, uint64_t cap) {
    if (buf && cap > 0u) buf[0] = '\0';
    if (!buf || cap == 0u) return -1;
    NSString *nsTitle = (title && title[0] != '\0') ? [NSString stringWithUTF8String:title] : @"Export Protected Page";
    NSString *nsDefault = (default_name && default_name[0] != '\0') ? [NSString stringWithUTF8String:default_name] : @"mango_protected.png";
    __block int64_t out_len = 0;
    shield_run_main_sync(^{
        @autoreleasepool {
            NSSavePanel *panel = [NSSavePanel savePanel];
            if (nsTitle) panel.title = nsTitle;
            if (nsDefault) panel.nameFieldStringValue = nsDefault;
            panel.prompt = @"Export";
            NSMutableArray<UTType *> *types = [NSMutableArray array];
            for (NSString *ext in @[@"png", @"jpg", @"jpeg"]) {
                UTType *t = [UTType typeWithFilenameExtension:ext];
                if (t) [types addObject:t];
            }
            if (types.count > 0u) {
                panel.allowedContentTypes = types;
            }
            if ([panel runModal] == NSModalResponseOK && panel.URL) {
                out_len = (int64_t)shield_copy_nsstring_utf8(panel.URL.path, buf, cap);
            }
        }
    });
    return out_len;
}

static NSData *shield_pasteboard_png_data(void) {
    NSPasteboard *pb = [NSPasteboard generalPasteboard];
    NSData *png = [pb dataForType:NSPasteboardTypePNG];
    if (png && png.length > 0u) return png;
    NSData *tiff = [pb dataForType:NSPasteboardTypeTIFF];
    if (tiff && tiff.length > 0u) {
        NSBitmapImageRep *rep = [NSBitmapImageRep imageRepWithData:tiff];
        if (rep) {
            NSData *conv = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
            if (conv && conv.length > 0u) return conv;
        }
    }
    return nil;
}

uint64_t shield_clipboard_png_size(void) {
    __block uint64_t sz = 0u;
    shield_run_main_sync(^{
        @autoreleasepool {
            NSData *png = shield_pasteboard_png_data();
            if (png) sz = (uint64_t)png.length;
        }
    });
    return sz;
}

int64_t shield_clipboard_read_png(uint8_t *buf, uint64_t cap) {
    if (!buf || cap == 0u) return -1;
    __block int64_t n = 0;
    shield_run_main_sync(^{
        @autoreleasepool {
            NSData *png = shield_pasteboard_png_data();
            if (!png || png.length == 0u) {
                n = 0;
                return;
            }
            if ((uint64_t)png.length > cap) {
                n = -2;
                return;
            }
            memcpy(buf, png.bytes, png.length);
            n = (int64_t)png.length;
        }
    });
    return n;
}

int32_t shield_clipboard_write_png(const uint8_t *data, uint64_t len) {
    if (!data || len == 0u) return -1;
    NSData *nsData = [NSData dataWithBytes:data length:(NSUInteger)len];
    if (!nsData) return -1;
    __block int32_t rc = -1;
    shield_run_main_sync(^{
        @autoreleasepool {
            NSPasteboard *pb = [NSPasteboard generalPasteboard];
            [pb clearContents];
            if ([pb setData:nsData forType:NSPasteboardTypePNG]) {
                rc = 0;
            }
        }
    });
    return rc;
}
