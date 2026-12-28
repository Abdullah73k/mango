/*
 * updater_macos.m — Mango Native Async Auto-Updater (macOS)
 *
 * Implements Hex-grade self-updating for Mango.app:
 *   - Async NSURLSession check against GitHub Releases API (15s timeout, HTTPS-only)
 *   - Real byte-level download progress (0..100) via NSURLSessionDownloadDelegate
 *   - Streaming CommonCrypto SHA-256 check against SHA256SUMS.txt when published
 *   - Safe sibling staging via /usr/bin/ditto -x -k (no shell interpolation)
 *   - Bundle identifier, `codesign --verify --deep --strict`, and Team ID checks
 *   - Atomic renamex_np(RENAME_SWAP) swap with backup-move + rollback fallback
 *   - Next-launch cleanup of .Mango.app.previous and stale staging dirs
 *   - Zero-CPU UI wakeup via mango_engine_notify_wake() on every state change
 */

#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>

#include <errno.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "mango_engine.h"
#include "updater.h"

#define MANGO_DEFAULT_UPDATE_REPO "Abdullah73k/noramlmanga"
#define MANGO_PREVIOUS_BASENAME   ".Mango.app.previous"
#define MANGO_STAGE_PREFIX        ".Mango.app.update-"
#define MANGO_STAGE_PREFIX_ALT    ".Mango-update-"
#define MANGO_PREV_DEFAULTS_KEY   @"MangoPendingPreviousBundlePath"
#define MANGO_VER_BUF_CAP         128u
#define MANGO_MSG_BUF_CAP         512u
#define MANGO_MAX_CHECKSUMS_BYTES (256u * 1024u)
#define MANGO_MAX_RELEASE_BYTES   (1024u * 1024u)

/* ---- Shared State ---- */

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int32_t g_state = MANGO_UPD_IDLE;
static _Atomic int32_t g_progress = 0;

static char g_current_ver[MANGO_VER_BUF_CAP];
static char g_latest_ver[MANGO_VER_BUF_CAP];
static char g_message[MANGO_MSG_BUF_CAP];
static NSString *g_asset_url = nil;
static NSString *g_asset_name = nil;
static NSString *g_checksums_url = nil;
static bool g_in_flight = false;

/* ---- String & Snapshot Helpers ---- */

static void upd_copy_cstr(char *dst, uint64_t cap, const char *src) {
    if (!dst || cap == 0u) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t len = strlen(src);
    if (len >= (size_t)cap) {
        len = (size_t)cap - 1u;
        /* Avoid splitting a UTF-8 multibyte sequence. */
        while (len > 0u && (((unsigned char)src[len] & 0xC0u) == 0x80u)) {
            len--;
        }
    }
    if (len > 0u) {
        memcpy(dst, src, len);
    }
    dst[len] = '\0';
}

static void upd_set_state(int32_t state, int32_t progress, const char *ver, const char *msg) {
    if (progress < 0) progress = 0;
    if (progress > 100) progress = 100;

    pthread_mutex_lock(&g_mu);
    if (ver) {
        upd_copy_cstr(g_latest_ver, sizeof(g_latest_ver), ver);
    }
    if (msg) {
        upd_copy_cstr(g_message, sizeof(g_message), msg);
    }
    atomic_store_explicit(&g_progress, progress, memory_order_release);
    atomic_store_explicit(&g_state, state, memory_order_release);
    pthread_mutex_unlock(&g_mu);

    mango_engine_notify_wake();
}

static void upd_finish_error(NSString *msg) {
    pthread_mutex_lock(&g_mu);
    g_in_flight = false;
    pthread_mutex_unlock(&g_mu);
    upd_set_state(MANGO_UPD_ERROR, 0, NULL, msg ? msg.UTF8String : "Update failed");
}

static void upd_set_progress(int32_t progress) {
    if (progress < 0) progress = 0;
    if (progress > 100) progress = 100;
    int32_t prev = atomic_exchange_explicit(&g_progress, progress, memory_order_acq_rel);
    if (prev != progress) {
        mango_engine_notify_wake();
    }
}

/* ---- Validation & Semver ---- */

static bool upd_is_valid_repo_slug(const char *slug) {
    if (!slug || slug[0] == '\0') return false;
    size_t len = strlen(slug);
    if (len > 200u) return false;

    size_t slashes = 0u;
    size_t slash_pos = 0u;
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)slug[i];
        if (c == '/') {
            slashes++;
            slash_pos = i;
        } else if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                     (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-')) {
            return false;
        }
    }
    if (slashes != 1u || slash_pos == 0u || slash_pos + 1u >= len) return false;
    if (strstr(slug, "..") != NULL) return false;
    return true;
}

static bool upd_is_https_url(NSURL *url) {
    return url && url.scheme && [url.scheme.lowercaseString isEqualToString:@"https"] &&
           url.host.length > 0;
}

typedef struct {
    int64_t major;
    int64_t minor;
    int64_t patch;
    bool    is_prerelease;
} MangoSemver;

static bool upd_parse_semver_part(const char **p, int64_t *out) {
    const char *s = *p;
    if (*s < '0' || *s > '9') return false;
    int64_t val = 0;
    while (*s >= '0' && *s <= '9') {
        int digit = *s - '0';
        if (val > (INT64_MAX - digit) / 10) return false;
        val = val * 10 + digit;
        s++;
    }
    *out = val;
    *p = s;
    return true;
}

static bool upd_parse_semver(const char *raw, MangoSemver *out) {
    if (!raw || !out) return false;
    const char *p = raw;
    while (*p == ' ' || *p == '\t') p++;
    if (*p == 'v' || *p == 'V') p++;

    MangoSemver v = {0, 0, 0, false};
    if (!upd_parse_semver_part(&p, &v.major)) return false;
    if (*p == '.') {
        p++;
        if (!upd_parse_semver_part(&p, &v.minor)) return false;
        if (*p == '.') {
            p++;
            if (!upd_parse_semver_part(&p, &v.patch)) return false;
        }
    }
    if (*p == '-') {
        v.is_prerelease = true;
    }
    *out = v;
    return true;
}

static int upd_compare_semver(const char *a_str, const char *b_str) {
    MangoSemver a, b;
    if (!upd_parse_semver(a_str, &a) || !upd_parse_semver(b_str, &b)) {
        return 0;
    }
    if (a.major != b.major) return (a.major < b.major) ? -1 : 1;
    if (a.minor != b.minor) return (a.minor < b.minor) ? -1 : 1;
    if (a.patch != b.patch) return (a.patch < b.patch) ? -1 : 1;
    if (a.is_prerelease != b.is_prerelease) {
        return a.is_prerelease ? -1 : 1;
    }
    return 0;
}

static NSString *upd_strip_v_prefix(NSString *tag) {
    if (!tag) return @"";
    NSString *trimmed = [tag stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if (trimmed.length > 1 && ([trimmed hasPrefix:@"v"] || [trimmed hasPrefix:@"V"])) {
        return [trimmed substringFromIndex:1];
    }
    return trimmed;
}

static NSString *upd_condense_release_notes(NSString *body, NSString *version) {
    if (![body isKindOfClass:[NSString class]] || body.length == 0) {
        return [NSString stringWithFormat:@"Mango %@ is available.", version];
    }
    NSMutableArray<NSString *> *parts = [NSMutableArray array];
    NSArray<NSString *> *lines = [body componentsSeparatedByCharactersInSet:[NSCharacterSet newlineCharacterSet]];
    for (NSString *raw in lines) {
        NSString *line = [raw stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
        if (line.length == 0) continue;
        /* Strip leading markdown heading or bullet markers for compact UI display. */
        while ([line hasPrefix:@"#"]) {
            line = [[line substringFromIndex:1] stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
        }
        if ([line hasPrefix:@"- "] || [line hasPrefix:@"* "]) {
            line = [line substringFromIndex:2];
        }
        if (line.length == 0) continue;
        [parts addObject:line];
        if (parts.count >= 4) break;
    }
    if (parts.count == 0) {
        return [NSString stringWithFormat:@"Mango %@ is available.", version];
    }
    NSString *joined = [parts componentsJoinedByString:@" · "];
    if (joined.length > 420) {
        joined = [[joined substringToIndex:417] stringByAppendingString:@"..."];
    }
    return joined;
}

static bool upd_is_macos_zip_asset(NSString *name) {
    if (![name isKindOfClass:[NSString class]] || name.length == 0) return false;
    NSString *lower = name.lowercaseString;
    if ([lower isEqualToString:@"mango.app.zip"]) return true;
    return [lower hasPrefix:@"mango-"] && [lower hasSuffix:@"-macos-arm64.zip"];
}

static bool upd_is_checksums_asset(NSString *name) {
    if (![name isKindOfClass:[NSString class]] || name.length == 0) return false;
    NSString *lower = name.lowercaseString;
    return [lower isEqualToString:@"sha256sums.txt"] || [lower isEqualToString:@"sha256sums"];
}

/* ---- Running Bundle Detection ---- */

static NSString *upd_running_bundle_path(void) {
    char raw_exec[PATH_MAX];
    uint32_t size = (uint32_t)sizeof(raw_exec);
    if (_NSGetExecutablePath(raw_exec, &size) == 0) {
        char resolved[PATH_MAX];
        if (realpath(raw_exec, resolved) != NULL) {
            NSString *exec_path = [NSString stringWithUTF8String:resolved];
            NSString *macos_dir = exec_path.stringByDeletingLastPathComponent;
            NSString *contents_dir = macos_dir.stringByDeletingLastPathComponent;
            NSString *bundle = contents_dir.stringByDeletingLastPathComponent;
            NSString *plist = [bundle stringByAppendingPathComponent:@"Contents/Info.plist"];
            if ([bundle.pathExtension isEqualToString:@"app"] &&
                [[NSFileManager defaultManager] fileExistsAtPath:plist]) {
                return bundle;
            }
        }
    }
    NSString *bundle = [[NSBundle mainBundle] bundlePath];
    if (bundle && [bundle.pathExtension isEqualToString:@"app"]) {
        NSString *plist = [bundle stringByAppendingPathComponent:@"Contents/Info.plist"];
        if ([[NSFileManager defaultManager] fileExistsAtPath:plist]) {
            return bundle;
        }
    }
    return nil;
}

static bool upd_bundle_is_replaceable(NSString *bundle_path) {
    if (!bundle_path || bundle_path.length == 0) return false;
    if ([bundle_path containsString:@"/AppTranslocation/"]) return false;
    NSString *parent = bundle_path.stringByDeletingLastPathComponent;
    if (!parent || parent.length == 0) return false;
    return access(parent.fileSystemRepresentation, W_OK) == 0 &&
           access(bundle_path.fileSystemRepresentation, W_OK) == 0;
}

static NSString *upd_resolve_current_version(const char *override_ver) {
    if (override_ver && override_ver[0] != '\0') {
        return upd_strip_v_prefix([NSString stringWithUTF8String:override_ver]);
    }
    NSString *plist_ver = [[NSBundle mainBundle] objectForInfoDictionaryKey:@"CFBundleShortVersionString"];
    if ([plist_ver isKindOfClass:[NSString class]] && plist_ver.length > 0) {
        return upd_strip_v_prefix(plist_ver);
    }
    return @"0.3.0";
}

static NSString *upd_resolve_repo_slug(const char *override_repo) {
    if (override_repo && override_repo[0] != '\0') {
        return [NSString stringWithUTF8String:override_repo];
    }
    const char *env_repo = getenv("MANGO_UPDATE_REPO");
    if (env_repo && env_repo[0] != '\0') {
        return [NSString stringWithUTF8String:env_repo];
    }
    return @MANGO_DEFAULT_UPDATE_REPO;
}

/* ---- Subprocess Helpers (No Shell) ---- */

static int upd_run_tool(NSString *path, NSArray<NSString *> *args, NSString **out_stdout, NSString **out_stderr) {
    NSTask *task = [[NSTask alloc] init];
    task.executableURL = [NSURL fileURLWithPath:path];
    task.arguments = args;
    task.standardInput = [NSFileHandle fileHandleWithNullDevice];

    NSPipe *out_pipe = [NSPipe pipe];
    NSPipe *err_pipe = [NSPipe pipe];
    task.standardOutput = out_pipe;
    task.standardError = err_pipe;

    NSError *launch_err = nil;
    if (![task launchAndReturnError:&launch_err]) {
        if (out_stderr) {
            *out_stderr = launch_err.localizedDescription ?: @"Failed to launch tool";
        }
        return -1;
    }

    NSData *out_data = [out_pipe.fileHandleForReading readDataToEndOfFile];
    NSData *err_data = [err_pipe.fileHandleForReading readDataToEndOfFile];
    [task waitUntilExit];

    if (out_stdout) {
        *out_stdout = [[NSString alloc] initWithData:out_data encoding:NSUTF8StringEncoding] ?: @"";
    }
    if (out_stderr) {
        *out_stderr = [[NSString alloc] initWithData:err_data encoding:NSUTF8StringEncoding] ?: @"";
    }
    return task.terminationStatus;
}

static NSString *upd_extract_team_id(NSString *bundle_path) {
    NSString *err_text = nil;
    int rc = upd_run_tool(@"/usr/bin/codesign",
                          @[@"-dv", @"--verbose=4", bundle_path],
                          NULL,
                          &err_text);
    if (rc != 0 || !err_text) return nil;

    NSArray<NSString *> *lines = [err_text componentsSeparatedByCharactersInSet:[NSCharacterSet newlineCharacterSet]];
    for (NSString *line in lines) {
        if ([line hasPrefix:@"TeamIdentifier="]) {
            NSString *tid = [[line substringFromIndex:[@"TeamIdentifier=" length]]
                             stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
            if (tid.length == 0 || [tid isEqualToString:@"not set"]) {
                return nil;
            }
            return tid;
        }
    }
    return nil;
}

/* ---- SHA-256 Verification ---- */

static NSString *upd_file_sha256_hex(NSString *path, NSError **out_error) {
    NSFileHandle *fh = [NSFileHandle fileHandleForReadingFromURL:[NSURL fileURLWithPath:path] error:out_error];
    if (!fh) return nil;

    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);

    for (;;) {
        @autoreleasepool {
            NSError *read_err = nil;
            NSData *chunk = [fh readDataUpToLength:(64u * 1024u) error:&read_err];
            if (read_err) {
                if (out_error) *out_error = read_err;
                [fh closeAndReturnError:NULL];
                return nil;
            }
            if (chunk.length == 0) break;
            CC_SHA256_Update(&ctx, chunk.bytes, (CC_LONG)chunk.length);
        }
    }
    [fh closeAndReturnError:NULL];

    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);

    NSMutableString *hex = [NSMutableString stringWithCapacity:(CC_SHA256_DIGEST_LENGTH * 2)];
    for (size_t i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        [hex appendFormat:@"%02x", digest[i]];
    }
    return hex;
}

static NSString *upd_lookup_checksum_for_file(NSString *manifest, NSString *target_name) {
    if (!manifest || !target_name || target_name.length == 0) return nil;
    NSArray<NSString *> *lines = [manifest componentsSeparatedByCharactersInSet:[NSCharacterSet newlineCharacterSet]];
    for (NSString *raw in lines) {
        NSString *line = [raw stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
        if (line.length < 66) continue;
        NSString *digest = [line substringToIndex:64];
        bool valid_hex = true;
        for (NSUInteger i = 0; i < 64; i++) {
            unichar c = [digest characterAtIndex:i];
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) {
                valid_hex = false;
                break;
            }
        }
        if (!valid_hex) continue;
        NSString *rest = [[line substringFromIndex:64]
                          stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
        if ([rest hasPrefix:@"*"]) {
            rest = [rest substringFromIndex:1];
        }
        if ([rest hasPrefix:@"./"]) {
            rest = [rest substringFromIndex:2];
        }
        if ([rest isEqualToString:target_name]) {
            return digest.lowercaseString;
        }
    }
    return nil;
}

static NSData *upd_fetch_url_sync(NSURL *url, NSString *user_agent, NSUInteger max_bytes, NSTimeInterval timeout, NSError **out_error) {
    NSURLSessionConfiguration *cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
    cfg.timeoutIntervalForRequest = timeout;
    cfg.timeoutIntervalForResource = timeout * 2.0;

    NSURLSession *session = [NSURLSession sessionWithConfiguration:cfg];
    NSMutableURLRequest *req = [NSMutableURLRequest requestWithURL:url
                                                       cachePolicy:NSURLRequestReloadIgnoringLocalCacheData
                                                   timeoutInterval:timeout];
    [req setValue:user_agent forHTTPHeaderField:@"User-Agent"];

    __block NSData *result_data = nil;
    __block NSInteger status_code = 0;
    __block NSError *req_err = nil;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);

    NSURLSessionDataTask *task = [session dataTaskWithRequest:req
                                            completionHandler:^(NSData *data, NSURLResponse *resp, NSError *err) {
        if (err) {
            req_err = err;
        } else if ([resp isKindOfClass:[NSHTTPURLResponse class]]) {
            status_code = ((NSHTTPURLResponse *)resp).statusCode;
            if (!upd_is_https_url(resp.URL)) {
                req_err = [NSError errorWithDomain:@"MangoUpdater"
                                              code:1001
                                          userInfo:@{NSLocalizedDescriptionKey: @"Refused non-HTTPS redirect"}];
            } else {
                result_data = data;
            }
        }
        dispatch_semaphore_signal(sem);
    }];
    [task resume];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    [session finishTasksAndInvalidate];

    if (req_err) {
        if (out_error) *out_error = req_err;
        return nil;
    }
    if (status_code != 200) {
        if (out_error) {
            NSString *desc = [NSString stringWithFormat:@"HTTP %ld fetching %@", (long)status_code, url.lastPathComponent];
            *out_error = [NSError errorWithDomain:@"MangoUpdater"
                                             code:status_code
                                         userInfo:@{NSLocalizedDescriptionKey: desc}];
        }
        return nil;
    }
    if (!result_data || result_data.length > max_bytes) {
        if (out_error) {
            *out_error = [NSError errorWithDomain:@"MangoUpdater"
                                             code:1002
                                         userInfo:@{NSLocalizedDescriptionKey: @"Checksums file is missing or too large"}];
        }
        return nil;
    }
    return result_data;
}

/* ---- Verify, Stage & Atomic Swap ---- */

static void upd_remove_if_not_symlink(NSString *path) {
    struct stat st;
    if (lstat(path.fileSystemRepresentation, &st) != 0) return;
    if (S_ISLNK(st.st_mode)) return;
    [[NSFileManager defaultManager] removeItemAtPath:path error:NULL];
}

static bool upd_verify_and_swap(
    NSString *zip_path,
    NSString *temp_dir,
    NSString *asset_name,
    NSString *checksums_url_str,
    NSString *target_ver,
    NSString *current_ver,
    NSString *installed_app
) {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSString *ua = [NSString stringWithFormat:@"Mango/%@", current_ver ?: @"0.3.0"];

    upd_set_state(MANGO_UPD_VERIFYING, 100, target_ver.UTF8String, "Verifying update...");

    /* 1. Verify SHA-256 against SHA256SUMS.txt when published. */
    if (checksums_url_str.length > 0) {
        NSURL *sum_url = [NSURL URLWithString:checksums_url_str];
        if (!upd_is_https_url(sum_url)) {
            upd_finish_error(@"Refused non-HTTPS checksums URL");
            [fm removeItemAtPath:temp_dir error:NULL];
            return false;
        }
        NSError *dl_err = nil;
        NSData *sum_data = upd_fetch_url_sync(sum_url, ua, MANGO_MAX_CHECKSUMS_BYTES, 15.0, &dl_err);
        if (!sum_data) {
            upd_finish_error([NSString stringWithFormat:@"Could not verify SHA-256: %@",
                              dl_err.localizedDescription ?: @"download failed"]);
            [fm removeItemAtPath:temp_dir error:NULL];
            return false;
        }
        NSString *manifest = [[NSString alloc] initWithData:sum_data encoding:NSUTF8StringEncoding];
        NSString *expected = upd_lookup_checksum_for_file(manifest, asset_name);
        if (!expected) {
            upd_finish_error([NSString stringWithFormat:@"Missing checksum entry for %@", asset_name]);
            [fm removeItemAtPath:temp_dir error:NULL];
            return false;
        }
        NSError *hash_err = nil;
        NSString *actual = upd_file_sha256_hex(zip_path, &hash_err);
        if (!actual) {
            upd_finish_error([NSString stringWithFormat:@"SHA-256 read failed: %@",
                              hash_err.localizedDescription ?: @"I/O error"]);
            [fm removeItemAtPath:temp_dir error:NULL];
            return false;
        }
        if (![actual isEqualToString:expected]) {
            upd_finish_error(@"SHA-256 checksum mismatch — update aborted");
            [fm removeItemAtPath:temp_dir error:NULL];
            return false;
        }
    }

    /* 2. Extract into sibling staging dir on the same volume as the running bundle. */
    NSString *parent = installed_app.stringByDeletingLastPathComponent;
    NSString *staging_name = [NSString stringWithFormat:@"%s%d", MANGO_STAGE_PREFIX, getpid()];
    NSString *staging_dir = [parent stringByAppendingPathComponent:staging_name];
    NSString *previous_app = [parent stringByAppendingPathComponent:@MANGO_PREVIOUS_BASENAME];

    upd_remove_if_not_symlink(staging_dir);
    NSError *mkdir_err = nil;
    if (![fm createDirectoryAtPath:staging_dir
       withIntermediateDirectories:NO
                        attributes:@{NSFilePosixPermissions: @0700}
                             error:&mkdir_err]) {
        upd_finish_error([NSString stringWithFormat:@"Could not create staging folder: %@",
                          mkdir_err.localizedDescription ?: @"permission denied"]);
        [fm removeItemAtPath:temp_dir error:NULL];
        return false;
    }

    NSString *ditto_err = nil;
    int ditto_rc = upd_run_tool(@"/usr/bin/ditto",
                                @[@"-x", @"-k", zip_path, staging_dir],
                                NULL,
                                &ditto_err);
    [fm removeItemAtPath:temp_dir error:NULL];
    if (ditto_rc != 0) {
        upd_remove_if_not_symlink(staging_dir);
        upd_finish_error([NSString stringWithFormat:@"Could not extract update archive: %@",
                          ditto_err.length ? ditto_err : @"ditto failed"]);
        return false;
    }

    /* 3. Locate staged .app bundle (single top-level .app). */
    NSString *staged_app = [staging_dir stringByAppendingPathComponent:@"Mango.app"];
    BOOL is_dir = NO;
    if (![fm fileExistsAtPath:staged_app isDirectory:&is_dir] || !is_dir) {
        upd_remove_if_not_symlink(staging_dir);
        upd_finish_error(@"Update archive does not contain Mango.app");
        return false;
    }

    /* 4. Check CFBundleIdentifier matches running app (or com.abdullah.mango). */
    NSDictionary *cur_info = [NSDictionary dictionaryWithContentsOfFile:
                              [installed_app stringByAppendingPathComponent:@"Contents/Info.plist"]];
    NSDictionary *new_info = [NSDictionary dictionaryWithContentsOfFile:
                              [staged_app stringByAppendingPathComponent:@"Contents/Info.plist"]];
    NSString *expected_id = [cur_info[@"CFBundleIdentifier"] isKindOfClass:[NSString class]]
                            ? cur_info[@"CFBundleIdentifier"]
                            : @"com.abdullah.mango";
    NSString *new_id = [new_info[@"CFBundleIdentifier"] isKindOfClass:[NSString class]]
                       ? new_info[@"CFBundleIdentifier"]
                       : nil;
    if (!new_id || ![new_id isEqualToString:expected_id]) {
        upd_remove_if_not_symlink(staging_dir);
        upd_finish_error([NSString stringWithFormat:@"Bundle ID mismatch (%@ != %@)",
                          new_id ?: @"missing", expected_id]);
        return false;
    }

    /* 5. Verify code signature strictly + matching Team ID when Developer ID signed. */
    NSString *cs_err = nil;
    int cs_rc = upd_run_tool(@"/usr/bin/codesign",
                             @[@"--verify", @"--deep", @"--strict", staged_app],
                             NULL,
                             &cs_err);
    if (cs_rc != 0) {
        upd_remove_if_not_symlink(staging_dir);
        upd_finish_error([NSString stringWithFormat:@"Update signature verification failed: %@",
                          cs_err.length ? [cs_err stringByTrimmingCharactersInSet:
                                           [NSCharacterSet whitespaceAndNewlineCharacterSet]]
                                        : @"invalid signature"]);
        return false;
    }

    NSString *cur_team = upd_extract_team_id(installed_app);
    if (cur_team) {
        NSString *new_team = upd_extract_team_id(staged_app);
        if (!new_team || ![new_team isEqualToString:cur_team]) {
            upd_remove_if_not_symlink(staging_dir);
            upd_finish_error([NSString stringWithFormat:@"Update Team ID mismatch (%@ != %@)",
                              new_team ?: @"unsigned", cur_team]);
            return false;
        }
    }

    /* 6. Atomic bundle swap via renamex_np(RENAME_SWAP), fallback backup-move + rollback. */
    upd_remove_if_not_symlink(previous_app);

    const char *src_fs = staged_app.fileSystemRepresentation;
    const char *dst_fs = installed_app.fileSystemRepresentation;
    const char *prev_fs = previous_app.fileSystemRepresentation;

    bool swapped = false;
    if (renamex_np(src_fs, dst_fs, RENAME_SWAP) == 0) {
        /* Installed path now holds the new app; staged_app holds the old app. */
        if (rename(src_fs, prev_fs) != 0) {
            /* Non-fatal: old app remains inside staging_dir and cleanup sweeps it. */
            [[NSUserDefaults standardUserDefaults] setObject:staged_app forKey:MANGO_PREV_DEFAULTS_KEY];
        } else {
            upd_remove_if_not_symlink(staging_dir);
            [[NSUserDefaults standardUserDefaults] setObject:previous_app forKey:MANGO_PREV_DEFAULTS_KEY];
        }
        swapped = true;
    } else {
        /* Fallback when filesystem does not support RENAME_SWAP. */
        if (rename(dst_fs, prev_fs) != 0) {
            int e = errno;
            upd_remove_if_not_symlink(staging_dir);
            upd_finish_error([NSString stringWithFormat:@"Could not move current Mango.app aside: %s", strerror(e)]);
            return false;
        }
        if (rename(src_fs, dst_fs) != 0) {
            int e = errno;
            /* Roll back immediately. */
            (void)rename(prev_fs, dst_fs);
            upd_remove_if_not_symlink(staging_dir);
            upd_finish_error([NSString stringWithFormat:@"Could not install new Mango.app (rolled back): %s", strerror(e)]);
            return false;
        }
        upd_remove_if_not_symlink(staging_dir);
        [[NSUserDefaults standardUserDefaults] setObject:previous_app forKey:MANGO_PREV_DEFAULTS_KEY];
        swapped = true;
    }

    if (swapped) {
        [[NSUserDefaults standardUserDefaults] synchronize];
        pthread_mutex_lock(&g_mu);
        g_in_flight = false;
        pthread_mutex_unlock(&g_mu);
        NSString *ready_msg = [NSString stringWithFormat:@"Mango %@ installed. Restart to update.", target_ver];
        upd_set_state(MANGO_UPD_READY_TO_RESTART, 100, target_ver.UTF8String, ready_msg.UTF8String);
    }
    return swapped;
}

/* ---- Download Delegate ---- */

@interface MangoUpdaterDownloadDelegate : NSObject <NSURLSessionDownloadDelegate>
@property (nonatomic, copy) NSString *tempDir;
@property (nonatomic, copy) NSString *assetName;
@property (nonatomic, copy) NSString *checksumsURL;
@property (nonatomic, copy) NSString *targetVersion;
@property (nonatomic, copy) NSString *currentVersion;
@property (nonatomic, copy) NSString *installedApp;
@property (nonatomic, assign) BOOL movedFile;
@end

@implementation MangoUpdaterDownloadDelegate

- (void)URLSession:(NSURLSession *)session
              task:(NSURLSessionTask *)task
willPerformHTTPRedirection:(NSHTTPURLResponse *)response
        newRequest:(NSURLRequest *)request
 completionHandler:(void (^)(NSURLRequest *))completionHandler {
    (void)session;
    (void)task;
    (void)response;
    if (upd_is_https_url(request.URL)) {
        completionHandler(request);
    } else {
        completionHandler(nil);
    }
}

- (void)URLSession:(NSURLSession *)session
      downloadTask:(NSURLSessionDownloadTask *)downloadTask
      didWriteData:(int64_t)bytesWritten
 totalBytesWritten:(int64_t)totalBytesWritten
totalBytesExpectedToWrite:(int64_t)totalBytesExpectedToWrite {
    (void)session;
    (void)downloadTask;
    (void)bytesWritten;
    if (totalBytesExpectedToWrite > 0 && totalBytesWritten >= 0) {
        int64_t pct = (totalBytesWritten * 100) / totalBytesExpectedToWrite;
        if (pct > 99) pct = 99;
        upd_set_progress((int32_t)pct);
    }
}

- (void)URLSession:(NSURLSession *)session
      downloadTask:(NSURLSessionDownloadTask *)downloadTask
didFinishDownloadingToURL:(NSURL *)location {
    (void)downloadTask;
    NSHTTPURLResponse *http = [downloadTask.response isKindOfClass:[NSHTTPURLResponse class]]
                              ? (NSHTTPURLResponse *)downloadTask.response
                              : nil;
    if (http && http.statusCode != 200) {
        [[NSFileManager defaultManager] removeItemAtPath:self.tempDir error:NULL];
        upd_finish_error([NSString stringWithFormat:@"Update download failed (HTTP %ld)", (long)http.statusCode]);
        [session finishTasksAndInvalidate];
        return;
    }

    NSString *dest = [self.tempDir stringByAppendingPathComponent:self.assetName];
    NSError *move_err = nil;
    NSFileManager *fm = [NSFileManager defaultManager];
    [fm removeItemAtPath:dest error:NULL];
    if (![fm moveItemAtURL:location toURL:[NSURL fileURLWithPath:dest] error:&move_err]) {
        [fm removeItemAtPath:self.tempDir error:NULL];
        upd_finish_error([NSString stringWithFormat:@"Failed saving update download: %@",
                          move_err.localizedDescription ?: @"I/O error"]);
        [session finishTasksAndInvalidate];
        return;
    }
    self.movedFile = YES;

    NSString *temp_dir = self.tempDir;
    NSString *asset_name = self.assetName;
    NSString *checksums_url = self.checksumsURL;
    NSString *target_ver = self.targetVersion;
    NSString *current_ver = self.currentVersion;
    NSString *installed_app = self.installedApp;

    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            (void)upd_verify_and_swap(dest, temp_dir, asset_name, checksums_url,
                                      target_ver, current_ver, installed_app);
        }
    });
    [session finishTasksAndInvalidate];
}

- (void)URLSession:(NSURLSession *)session
              task:(NSURLSessionTask *)task
didCompleteWithError:(NSError *)error {
    (void)task;
    if (error && !self.movedFile) {
        [[NSFileManager defaultManager] removeItemAtPath:self.tempDir error:NULL];
        upd_finish_error([NSString stringWithFormat:@"Update download failed: %@",
                          error.localizedDescription ?: @"network error"]);
    }
    [session finishTasksAndInvalidate];
}

@end

/* ---- Public C17 ABI ---- */

void mango_updater_check(const char *current_version, const char *repo_slug) {
    @autoreleasepool {
        NSString *cur_ver = upd_resolve_current_version(current_version);
        NSString *repo = upd_resolve_repo_slug(repo_slug);

        if (!upd_is_valid_repo_slug(repo.UTF8String)) {
            upd_set_state(MANGO_UPD_ERROR, 0, cur_ver.UTF8String, "Invalid update repository slug");
            return;
        }

        pthread_mutex_lock(&g_mu);
        if (g_in_flight) {
            pthread_mutex_unlock(&g_mu);
            return;
        }
        g_in_flight = true;
        upd_copy_cstr(g_current_ver, sizeof(g_current_ver), cur_ver.UTF8String);
        g_asset_url = nil;
        g_asset_name = nil;
        g_checksums_url = nil;
        pthread_mutex_unlock(&g_mu);

        upd_set_state(MANGO_UPD_CHECKING, 0, cur_ver.UTF8String, "Checking for updates...");

        NSString *url_str = [NSString stringWithFormat:@"https://api.github.com/repos/%@/releases/latest", repo];
        NSURL *url = [NSURL URLWithString:url_str];
        if (!upd_is_https_url(url)) {
            upd_finish_error(@"Invalid GitHub Releases URL");
            return;
        }

        NSURLSessionConfiguration *cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
        cfg.timeoutIntervalForRequest = 15.0;
        cfg.timeoutIntervalForResource = 30.0;
        NSURLSession *session = [NSURLSession sessionWithConfiguration:cfg];

        NSMutableURLRequest *req = [NSMutableURLRequest requestWithURL:url
                                                           cachePolicy:NSURLRequestReloadIgnoringLocalCacheData
                                                       timeoutInterval:15.0];
        [req setValue:@"application/vnd.github+json" forHTTPHeaderField:@"Accept"];
        [req setValue:[NSString stringWithFormat:@"Mango/%@", cur_ver] forHTTPHeaderField:@"User-Agent"];

        NSURLSessionDataTask *task = [session dataTaskWithRequest:req
                                                completionHandler:^(NSData *data, NSURLResponse *resp, NSError *err) {
            @autoreleasepool {
                if (err) {
                    upd_finish_error([NSString stringWithFormat:@"Update check failed: %@",
                                      err.localizedDescription ?: @"network error"]);
                    [session finishTasksAndInvalidate];
                    return;
                }
                NSHTTPURLResponse *http = [resp isKindOfClass:[NSHTTPURLResponse class]]
                                          ? (NSHTTPURLResponse *)resp
                                          : nil;
                if (!http || http.statusCode != 200) {
                    NSInteger code = http ? http.statusCode : 0;
                    upd_finish_error([NSString stringWithFormat:@"Update check failed (HTTP %ld)", (long)code]);
                    [session finishTasksAndInvalidate];
                    return;
                }
                if (!upd_is_https_url(resp.URL)) {
                    upd_finish_error(@"Refused non-HTTPS redirect during update check");
                    [session finishTasksAndInvalidate];
                    return;
                }
                if (!data || data.length == 0 || data.length > MANGO_MAX_RELEASE_BYTES) {
                    upd_finish_error(@"Invalid release response from GitHub");
                    [session finishTasksAndInvalidate];
                    return;
                }

                NSError *json_err = nil;
                id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:&json_err];
                if (![parsed isKindOfClass:[NSDictionary class]]) {
                    upd_finish_error([NSString stringWithFormat:@"Failed parsing release info: %@",
                                      json_err.localizedDescription ?: @"invalid JSON"]);
                    [session finishTasksAndInvalidate];
                    return;
                }

                NSDictionary *release = (NSDictionary *)parsed;
                NSString *tag = [release[@"tag_name"] isKindOfClass:[NSString class]] ? release[@"tag_name"] : nil;
                NSString *latest_ver = upd_strip_v_prefix(tag);
                if (latest_ver.length == 0) {
                    upd_finish_error(@"Latest release is missing a version tag");
                    [session finishTasksAndInvalidate];
                    return;
                }

                NSString *body = [release[@"body"] isKindOfClass:[NSString class]] ? release[@"body"] : nil;
                NSArray *assets = [release[@"assets"] isKindOfClass:[NSArray class]] ? release[@"assets"] : @[];

                NSString *found_zip_url = nil;
                NSString *found_zip_name = nil;
                NSString *found_sums_url = nil;

                for (id item in assets) {
                    if (![item isKindOfClass:[NSDictionary class]]) continue;
                    NSDictionary *asset = (NSDictionary *)item;
                    NSString *name = [asset[@"name"] isKindOfClass:[NSString class]] ? asset[@"name"] : nil;
                    NSString *dl_url = [asset[@"browser_download_url"] isKindOfClass:[NSString class]]
                                       ? asset[@"browser_download_url"]
                                       : nil;
                    if (!name || !dl_url) continue;
                    NSURL *check_url = [NSURL URLWithString:dl_url];
                    if (!upd_is_https_url(check_url)) continue;

                    if (!found_zip_url && upd_is_macos_zip_asset(name)) {
                        found_zip_url = dl_url;
                        found_zip_name = name;
                    } else if (!found_sums_url && upd_is_checksums_asset(name)) {
                        found_sums_url = dl_url;
                    }
                }

                int cmp = upd_compare_semver(latest_ver.UTF8String, cur_ver.UTF8String);
                if (cmp > 0) {
                    if (!found_zip_url || !found_zip_name) {
                        upd_finish_error([NSString stringWithFormat:@"Mango %@ has no macOS arm64 ZIP asset", latest_ver]);
                        [session finishTasksAndInvalidate];
                        return;
                    }
                    NSString *notes = upd_condense_release_notes(body, latest_ver);
                    pthread_mutex_lock(&g_mu);
                    g_asset_url = [found_zip_url copy];
                    g_asset_name = [found_zip_name copy];
                    g_checksums_url = [found_sums_url copy];
                    g_in_flight = false;
                    pthread_mutex_unlock(&g_mu);
                    upd_set_state(MANGO_UPD_AVAILABLE, 0, latest_ver.UTF8String, notes.UTF8String);
                } else {
                    pthread_mutex_lock(&g_mu);
                    g_in_flight = false;
                    pthread_mutex_unlock(&g_mu);
                    upd_set_state(MANGO_UPD_UP_TO_DATE, 100, cur_ver.UTF8String, "Mango is up to date");
                }
                [session finishTasksAndInvalidate];
            }
        }];
        [task resume];
    }
}

void mango_updater_download_and_install(void) {
    @autoreleasepool {
        pthread_mutex_lock(&g_mu);
        if (g_in_flight) {
            pthread_mutex_unlock(&g_mu);
            return;
        }
        int32_t st = atomic_load_explicit(&g_state, memory_order_acquire);
        if (st != MANGO_UPD_AVAILABLE || !g_asset_url || !g_asset_name) {
            pthread_mutex_unlock(&g_mu);
            upd_set_state(MANGO_UPD_ERROR, 0, NULL, "No update is currently available to install");
            return;
        }
        NSString *asset_url_str = [g_asset_url copy];
        NSString *asset_name = [g_asset_name copy];
        NSString *checksums_url_str = [g_checksums_url copy];
        NSString *target_ver = [NSString stringWithUTF8String:g_latest_ver];
        NSString *cur_ver = g_current_ver[0] ? [NSString stringWithUTF8String:g_current_ver] : @"0.3.0";
        g_in_flight = true;
        pthread_mutex_unlock(&g_mu);

        NSString *installed_app = upd_running_bundle_path();
        if (!installed_app) {
            upd_finish_error(@"Self-update is only supported when running from Mango.app");
            return;
        }
        if (!upd_bundle_is_replaceable(installed_app)) {
            upd_finish_error(@"Mango.app location is read-only or translocated; download the DMG manually");
            return;
        }

        NSURL *asset_url = [NSURL URLWithString:asset_url_str];
        if (!upd_is_https_url(asset_url)) {
            upd_finish_error(@"Refused non-HTTPS update URL");
            return;
        }

        /* Create private temporary download directory. */
        NSString *tmpl = [NSTemporaryDirectory() stringByAppendingPathComponent:@"mango-upd-XXXXXX"];
        char tmpl_buf[PATH_MAX];
        if (strlcpy(tmpl_buf, tmpl.fileSystemRepresentation, sizeof(tmpl_buf)) >= sizeof(tmpl_buf) ||
            mkdtemp(tmpl_buf) == NULL) {
            upd_finish_error(@"Could not create temporary download directory");
            return;
        }
        NSString *temp_dir = [NSString stringWithUTF8String:tmpl_buf];

        upd_set_state(MANGO_UPD_DOWNLOADING, 0, target_ver.UTF8String, "Downloading update...");

        MangoUpdaterDownloadDelegate *delegate = [[MangoUpdaterDownloadDelegate alloc] init];
        delegate.tempDir = temp_dir;
        delegate.assetName = asset_name;
        delegate.checksumsURL = checksums_url_str;
        delegate.targetVersion = target_ver;
        delegate.currentVersion = cur_ver;
        delegate.installedApp = installed_app;

        NSURLSessionConfiguration *cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
        cfg.timeoutIntervalForRequest = 30.0;
        cfg.timeoutIntervalForResource = 600.0;

        NSOperationQueue *queue = [[NSOperationQueue alloc] init];
        queue.maxConcurrentOperationCount = 1;
        NSURLSession *session = [NSURLSession sessionWithConfiguration:cfg
                                                              delegate:delegate
                                                         delegateQueue:queue];

        NSMutableURLRequest *req = [NSMutableURLRequest requestWithURL:asset_url
                                                           cachePolicy:NSURLRequestReloadIgnoringLocalCacheData
                                                       timeoutInterval:30.0];
        [req setValue:[NSString stringWithFormat:@"Mango/%@", cur_ver] forHTTPHeaderField:@"User-Agent"];
        NSURLSessionDownloadTask *task = [session downloadTaskWithRequest:req];
        [task resume];
    }
}

void mango_updater_cleanup_previous(void) {
    @autoreleasepool {
        NSString *running = upd_running_bundle_path();
        NSString *running_name = running ? running.lastPathComponent : nil;
        NSString *running_parent = running ? running.stringByDeletingLastPathComponent : nil;

        /* 1. Remove any explicitly recorded previous bundle path (basename-guarded). */
        NSUserDefaults *defaults = [NSUserDefaults standardUserDefaults];
        NSString *saved = [defaults stringForKey:MANGO_PREV_DEFAULTS_KEY];
        if (saved.length > 0) {
            NSString *base = saved.lastPathComponent;
            bool allowed = [base isEqualToString:@MANGO_PREVIOUS_BASENAME] ||
                           [base hasPrefix:@MANGO_STAGE_PREFIX] ||
                           [base hasPrefix:@MANGO_STAGE_PREFIX_ALT] ||
                           [saved containsString:@"/" MANGO_STAGE_PREFIX] ||
                           [saved containsString:@"/" MANGO_STAGE_PREFIX_ALT];
            if (allowed && (!running || ![saved isEqualToString:running])) {
                upd_remove_if_not_symlink(saved);
                /* If saved was inside a staging dir, clean the empty parent too. */
                NSString *saved_parent = saved.stringByDeletingLastPathComponent;
                NSString *sp_base = saved_parent.lastPathComponent;
                if ([sp_base hasPrefix:@MANGO_STAGE_PREFIX] || [sp_base hasPrefix:@MANGO_STAGE_PREFIX_ALT]) {
                    upd_remove_if_not_symlink(saved_parent);
                }
            }
            [defaults removeObjectForKey:MANGO_PREV_DEFAULTS_KEY];
            [defaults synchronize];
        }

        /* 2. Sweep sibling .Mango.app.previous and staging directories beside running bundle. */
        if (!running_parent) return;
        NSArray<NSString *> *entries = [[NSFileManager defaultManager] contentsOfDirectoryAtPath:running_parent error:NULL];
        if (!entries) return;

        for (NSString *entry in entries) {
            if (running_name && [entry isEqualToString:running_name]) continue;
            bool is_prev = [entry isEqualToString:@MANGO_PREVIOUS_BASENAME];
            bool is_stage = [entry hasPrefix:@MANGO_STAGE_PREFIX] ||
                            [entry hasPrefix:@MANGO_STAGE_PREFIX_ALT];
            if (!is_prev && !is_stage) continue;

            NSString *full = [running_parent stringByAppendingPathComponent:entry];
            struct stat st;
            if (lstat(full.fileSystemRepresentation, &st) != 0) continue;
            if (S_ISLNK(st.st_mode) || !S_ISDIR(st.st_mode)) continue;
            [[NSFileManager defaultManager] removeItemAtPath:full error:NULL];
        }
    }
}

int32_t mango_updater_poll(
    int32_t  *out_state,
    int32_t  *out_progress,
    char     *out_ver,
    uint64_t  ver_cap,
    char     *out_msg,
    uint64_t  msg_cap
) {
    pthread_mutex_lock(&g_mu);
    int32_t st = atomic_load_explicit(&g_state, memory_order_acquire);
    int32_t prog = atomic_load_explicit(&g_progress, memory_order_acquire);
    if (out_state) *out_state = st;
    if (out_progress) *out_progress = prog;
    if (out_ver && ver_cap > 0u) upd_copy_cstr(out_ver, ver_cap, g_latest_ver);
    if (out_msg && msg_cap > 0u) upd_copy_cstr(out_msg, msg_cap, g_message);
    pthread_mutex_unlock(&g_mu);
    return st;
}
