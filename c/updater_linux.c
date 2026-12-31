/*
 * updater_linux.c — Cross-platform Linux stubs for Mango Auto-Updater C17 ABI
 *
 * Mirrors every exported symbol in `c/updater.h` / `c/updater_macos.m` 1:1 so
 * Linux builds link cleanly with zero unresolved symbols and zero warnings.
 */

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

#include "mango_engine.h"
#include "updater.h"

#define MANGO_VER_BUF_CAP 128u
#define MANGO_MSG_BUF_CAP 512u

static pthread_mutex_t g_upd_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int32_t g_upd_state = MANGO_UPD_IDLE;
static _Atomic int32_t g_upd_progress = 0;
static char            g_upd_ver[MANGO_VER_BUF_CAP];
static char            g_upd_msg[MANGO_MSG_BUF_CAP];

static void upd_linux_copy(char *dst, uint64_t cap, const char *src) {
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

static void upd_linux_set(int32_t state, int32_t progress, const char *ver, const char *msg) {
    pthread_mutex_lock(&g_upd_mu);
    if (ver) upd_linux_copy(g_upd_ver, sizeof(g_upd_ver), ver);
    if (msg) upd_linux_copy(g_upd_msg, sizeof(g_upd_msg), msg);
    atomic_store_explicit(&g_upd_progress, progress, memory_order_release);
    atomic_store_explicit(&g_upd_state, state, memory_order_release);
    pthread_mutex_unlock(&g_upd_mu);
    mango_engine_notify_wake();
}

void mango_updater_check(const char *current_version, const char *repo_slug) {
    (void)repo_slug;
    upd_linux_set(
        MANGO_UPD_ERROR,
        0,
        (current_version && current_version[0] != '\0') ? current_version : "0.4.0",
        "Download the latest Linux package from GitHub Releases"
    );
}

void mango_updater_download_and_install(void) {
    upd_linux_set(
        MANGO_UPD_ERROR,
        0,
        NULL,
        "Download the latest Linux package from GitHub Releases"
    );
}

void mango_updater_cleanup_previous(void) {
    /* No-op on Linux. */
}

int32_t mango_updater_poll(
    int32_t  *out_state,
    int32_t  *out_progress,
    char     *out_ver,
    uint64_t  ver_cap,
    char     *out_msg,
    uint64_t  msg_cap
) {
    pthread_mutex_lock(&g_upd_mu);
    int32_t st = atomic_load_explicit(&g_upd_state, memory_order_acquire);
    int32_t prog = atomic_load_explicit(&g_upd_progress, memory_order_acquire);
    if (out_state) *out_state = st;
    if (out_progress) *out_progress = prog;
    if (out_ver && ver_cap > 0u) upd_linux_copy(out_ver, ver_cap, g_upd_ver);
    if (out_msg && msg_cap > 0u) upd_linux_copy(out_msg, msg_cap, g_upd_msg);
    pthread_mutex_unlock(&g_upd_mu);
    return st;
}
