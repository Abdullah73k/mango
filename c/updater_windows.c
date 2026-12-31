/*
 * updater_windows.c — Windows implementation for Mango Auto-Updater C17 ABI
 *
 * Mirrors every exported symbol in `c/updater.h` 1:1 so Windows builds link cleanly.
 */

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

#include "mango_engine.h"
#include "updater.h"

#define MANGO_VER_BUF_CAP 128u
#define MANGO_MSG_BUF_CAP 512u

static SRWLOCK         g_upd_mu       = SRWLOCK_INIT;
static _Atomic int32_t g_upd_state    = MANGO_UPD_IDLE;
static _Atomic int32_t g_upd_progress = 0;
static char            g_upd_ver[MANGO_VER_BUF_CAP];
static char            g_upd_msg[MANGO_MSG_BUF_CAP];

static void upd_win_copy(char *dst, uint64_t cap, const char *src) {
    if (!dst || cap == 0u) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t len = strlen(src);
    if (len >= (size_t)cap) {
        len = (size_t)cap - 1u;
    }
    if (len > 0u) {
        memcpy(dst, src, len);
    }
    dst[len] = '\0';
}

static void upd_win_set(int32_t state, int32_t progress, const char *ver, const char *msg) {
    AcquireSRWLockExclusive(&g_upd_mu);
    if (ver) upd_win_copy(g_upd_ver, sizeof(g_upd_ver), ver);
    if (msg) upd_win_copy(g_upd_msg, sizeof(g_upd_msg), msg);
    atomic_store_explicit(&g_upd_progress, progress, memory_order_release);
    atomic_store_explicit(&g_upd_state, state, memory_order_release);
    ReleaseSRWLockExclusive(&g_upd_mu);
    mango_engine_notify_wake();
}

void mango_updater_check(const char *current_version, const char *repo_slug) {
    (void)repo_slug;
    upd_win_set(
        MANGO_UPD_ERROR,
        0,
        (current_version && current_version[0] != '\0') ? current_version : "0.4.0",
        "Download the latest Windows installer from GitHub Releases"
    );
}

void mango_updater_download_and_install(void) {
    upd_win_set(
        MANGO_UPD_ERROR,
        0,
        NULL,
        "Download the latest Windows installer from GitHub Releases"
    );
}

void mango_updater_cleanup_previous(void) {
}

int32_t mango_updater_poll(
    int32_t  *out_state,
    int32_t  *out_progress,
    char     *out_ver,
    uint64_t  ver_cap,
    char     *out_msg,
    uint64_t  msg_cap
) {
    AcquireSRWLockExclusive(&g_upd_mu);
    int32_t st = atomic_load_explicit(&g_upd_state, memory_order_acquire);
    int32_t prog = atomic_load_explicit(&g_upd_progress, memory_order_acquire);
    if (out_state) *out_state = st;
    if (out_progress) *out_progress = prog;
    if (out_ver && ver_cap > 0u) upd_win_copy(out_ver, ver_cap, g_upd_ver);
    if (out_msg && msg_cap > 0u) upd_win_copy(out_msg, msg_cap, g_upd_msg);
    ReleaseSRWLockExclusive(&g_upd_mu);
    return st;
}
