#ifndef MANGO_UPDATER_H
#define MANGO_UPDATER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Mango Native Async Auto-Updater C17 ABI
 *
 * All exported symbols are prefixed `mango_updater_*` with flat primitive
 * arguments and caller-owned output buffers so Blood binds cleanly via
 * `extern service UpdaterSys` with zero complex FFI structs.
 *
 * Every state transition invokes `mango_engine_notify_wake()` so the Blood UI
 * updates immediately via the wakeup pipe while keeping idle CPU at 0%.
 */

/* ---- Updater States ---- */

enum {
    MANGO_UPD_IDLE             = 0,
    MANGO_UPD_CHECKING         = 1,
    MANGO_UPD_UP_TO_DATE       = 2,
    MANGO_UPD_AVAILABLE        = 3,
    MANGO_UPD_DOWNLOADING      = 4,
    MANGO_UPD_VERIFYING        = 5,
    MANGO_UPD_READY_TO_RESTART = 6,
    MANGO_UPD_ERROR            = 7
};

/*
 * Starts an asynchronous background check against GitHub Releases:
 *   GET https://api.github.com/repos/<repo_slug>/releases/latest
 *
 * - `current_version`: e.g. "0.3.0". If NULL/empty, uses CFBundleShortVersionString.
 * - `repo_slug`: e.g. "Abdullah73k/noramlmanga". If NULL/empty, checks
 *   $MANGO_UPDATE_REPO and falls back to "Abdullah73k/noramlmanga".
 *
 * Finds a matching macOS arm64 ZIP asset (`Mango-*-macos-arm64.zip` or
 * `Mango.app.zip`) and optional `SHA256SUMS.txt`, compares semver cleanly,
 * and transitions to MANGO_UPD_AVAILABLE, MANGO_UPD_UP_TO_DATE, or MANGO_UPD_ERROR.
 */
void mango_updater_check(const char *current_version, const char *repo_slug);

/*
 * Starts an asynchronous background download, verification, and atomic install
 * for the update discovered by `mango_updater_check`:
 *   1. Downloads ZIP with real byte progress (0..100).
 *   2. Verifies SHA-256 against SHA256SUMS.txt (refuses mismatch when published).
 *   3. Extracts via `/usr/bin/ditto -x -k` beside the running .app bundle.
 *   4. Verifies CFBundleIdentifier + `codesign --verify --deep --strict`
 *      (and matching TeamIdentifier when the running app is Developer ID signed).
 *   5. Performs atomic `renamex_np(RENAME_SWAP)` (fallback: backup-move + rollback),
 *      parks the previous bundle at `.Mango.app.previous` for launch cleanup, and
 *      transitions to MANGO_UPD_READY_TO_RESTART.
 */
void mango_updater_download_and_install(void);

/*
 * Removes leftover `.Mango.app.previous` (and stale `.Mango.app.update-*` /
 * `.Mango-update-*` sibling staging directories) from a prior update relaunch.
 * Safe to call on every startup; never follows symlinks or deletes the running bundle.
 */
void mango_updater_cleanup_previous(void);

/*
 * Copies a thread-safe snapshot of the updater state. Any output pointer may be NULL.
 * Returns the current MANGO_UPD_* state.
 */
int32_t mango_updater_poll(
    int32_t  *out_state,
    int32_t  *out_progress,
    char     *out_ver,
    uint64_t  ver_cap,
    char     *out_msg,
    uint64_t  msg_cap
);

#ifdef __cplusplus
}
#endif

#endif /* MANGO_UPDATER_H */
