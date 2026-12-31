/*
 * shield_windows.c — Windows implementation for Mango Shield C17 ABI
 *
 * Implements the exact C ABI of `c/shield.h` for Windows x86_64 builds:
 *   - Single-instance mutex (`Local\com.abdullah.mango.instance`)
 *   - Launch-at-login via HKCU\Software\Microsoft\Windows\CurrentVersion\Run
 *   - Bundled resource resolution next to mango.exe (`resources\<rel_path>`)
 *   - Frontmost application executable lookup via GetForegroundWindow
 *   - Lock-free tray/IPC action FIFO ring buffer
 */

#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <commdlg.h>
#include <shellapi.h>

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "shield.h"

/* ---- Action Queue ---- */

#define SHIELD_ACTION_Q_CAP 32u

static _Atomic uint32_t g_action_q[SHIELD_ACTION_Q_CAP];
static _Atomic uint32_t g_action_head = 0u;
static _Atomic uint32_t g_action_tail = 0u;

static SRWLOCK          g_lock_mu = SRWLOCK_INIT;
static HANDLE           g_instance_mutex = NULL;

static SRWLOCK          g_status_mu = SRWLOCK_INIT;
static char             g_status_json[4096] = "{\"ok\":true,\"running\":true}\n";

static uint64_t shield_wide_to_utf8(const wchar_t *src, char *dst, uint64_t cap) {
    if (!dst || cap == 0u) return 0u;
    dst[0] = '\0';
    if (!src || src[0] == L'\0') return 0u;
    int need = WideCharToMultiByte(CP_UTF8, 0, src, -1, NULL, 0, NULL, NULL);
    if (need <= 1) return 0u;
    if ((uint64_t)need > cap) {
        /* Truncate safely on UTF-8 boundary */
        char *tmp = (char *)malloc((size_t)need);
        if (!tmp) return 0u;
        WideCharToMultiByte(CP_UTF8, 0, src, -1, tmp, need, NULL, NULL);
        size_t len = (size_t)cap - 1u;
        while (len > 0u && (((unsigned char)tmp[len]) & 0xC0u) == 0x80u) {
            len--;
        }
        memcpy(dst, tmp, len);
        dst[len] = '\0';
        free(tmp);
        return (uint64_t)len;
    }
    int written = WideCharToMultiByte(CP_UTF8, 0, src, -1, dst, (int)cap, NULL, NULL);
    return (written > 1) ? (uint64_t)(written - 1) : 0u;
}

/* ---- 1. Permissions, Relaunch, Resources, Signing, Active App & Launch-at-Login ---- */

int32_t shield_probe_screen_permission(void) {
    return SHIELD_PERM_OFF;
}

int32_t shield_probe_screen_access_cli(void) {
    return 0x40;
}

int32_t shield_has_screen_permission(void) {
    return 0;
}

int32_t shield_request_screen_permission(void) {
    return 0;
}

int32_t shield_open_screen_settings(void) {
    return -5;
}

int32_t shield_reset_screen_permission(void) {
    return -5;
}

int32_t shield_relaunch_app(void) {
    return -5;
}

uint64_t shield_bundle_resource_path(const char *rel_path, char *buf, uint64_t cap) {
    if (buf && cap > 0u) buf[0] = '\0';
    if (!rel_path || rel_path[0] == '\0' || !buf || cap == 0u) return 0u;

    wchar_t exe_w[MAX_PATH];
    DWORD n = GetModuleFileNameW(NULL, exe_w, MAX_PATH);
    if (n == 0u || n >= MAX_PATH) return 0u;
    wchar_t *slash = wcsrchr(exe_w, L'\\');
    if (!slash) return 0u;
    *slash = L'\0';

    wchar_t rel_w[MAX_PATH];
    if (MultiByteToWideChar(CP_UTF8, 0, rel_path, -1, rel_w, MAX_PATH) <= 0) return 0u;
    for (wchar_t *p = rel_w; *p; p++) {
        if (*p == L'/') *p = L'\\';
    }

    wchar_t candidate[MAX_PATH * 2];
    if (_snwprintf(candidate, MAX_PATH * 2, L"%s\\resources\\%s", exe_w, rel_w) > 0) {
        DWORD attr = GetFileAttributesW(candidate);
        if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
            return shield_wide_to_utf8(candidate, buf, cap);
        }
    }
    if (_snwprintf(candidate, MAX_PATH * 2, L"%s\\%s", exe_w, rel_w) > 0) {
        DWORD attr = GetFileAttributesW(candidate);
        if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
            return shield_wide_to_utf8(candidate, buf, cap);
        }
    }
    return 0u;
}

int32_t shield_signing_status(char *buf, uint64_t cap) {
    if (buf && cap > 0u) buf[0] = '\0';
    return -5;
}

static uint64_t shield_foreground_exe_stem(char *buf, uint64_t cap) {
    if (!buf || cap == 0u) return 0u;
    buf[0] = '\0';
    HWND hwnd = GetForegroundWindow();
    if (!hwnd) return 0u;
    DWORD pid = 0u;
    (void)GetWindowThreadProcessId(hwnd, &pid);
    if (pid == 0u) return 0u;

    HANDLE proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!proc) return 0u;

    wchar_t path_w[MAX_PATH];
    DWORD sz = MAX_PATH;
    uint64_t out = 0u;
    if (QueryFullProcessImageNameW(proc, 0, path_w, &sz) && sz > 0u) {
        const wchar_t *base = wcsrchr(path_w, L'\\');
        base = base ? (base + 1) : path_w;
        out = shield_wide_to_utf8(base, buf, cap);
    }
    CloseHandle(proc);
    return out;
}

uint64_t shield_active_app_name(char *buf, uint64_t cap) {
    return shield_foreground_exe_stem(buf, cap);
}

uint64_t shield_active_app_bundle_id(char *buf, uint64_t cap) {
    return shield_foreground_exe_stem(buf, cap);
}

static const wchar_t *MANGO_RUN_KEY = L"Software\\Microsoft\\Windows\\CurrentVersion\\Run";
static const wchar_t *MANGO_RUN_VAL = L"Mango";

int32_t shield_set_launch_at_login(int32_t enabled, const char *app_exec_path) {
    HKEY key = NULL;
    LONG rc = RegCreateKeyExW(
        HKEY_CURRENT_USER, MANGO_RUN_KEY, 0, NULL,
        REG_OPTION_NON_VOLATILE, KEY_SET_VALUE, NULL, &key, NULL
    );
    if (rc != ERROR_SUCCESS || !key) return -1;

    if (!enabled) {
        LONG drc = RegDeleteValueW(key, MANGO_RUN_VAL);
        RegCloseKey(key);
        return (drc == ERROR_SUCCESS || drc == ERROR_FILE_NOT_FOUND) ? 0 : -2;
    }

    wchar_t exe_w[MAX_PATH];
    if (app_exec_path && app_exec_path[0] != '\0') {
        if (MultiByteToWideChar(CP_UTF8, 0, app_exec_path, -1, exe_w, MAX_PATH) <= 0) {
            RegCloseKey(key);
            return -1;
        }
    } else {
        DWORD n = GetModuleFileNameW(NULL, exe_w, MAX_PATH);
        if (n == 0u || n >= MAX_PATH) {
            RegCloseKey(key);
            return -1;
        }
    }

    wchar_t quoted[MAX_PATH + 4];
    int wn = _snwprintf(quoted, MAX_PATH + 4, L"\"%s\"", exe_w);
    if (wn <= 0 || wn >= (int)(MAX_PATH + 4)) {
        RegCloseKey(key);
        return -3;
    }

    LONG src = RegSetValueExW(
        key, MANGO_RUN_VAL, 0, REG_SZ,
        (const BYTE *)quoted, (DWORD)((wcslen(quoted) + 1u) * sizeof(wchar_t))
    );
    RegCloseKey(key);
    return (src == ERROR_SUCCESS) ? 0 : -4;
}

int32_t shield_get_launch_at_login(void) {
    HKEY key = NULL;
    if (RegOpenKeyExW(HKEY_CURRENT_USER, MANGO_RUN_KEY, 0, KEY_QUERY_VALUE, &key) != ERROR_SUCCESS) {
        return 0;
    }
    DWORD type = 0u;
    DWORD sz = 0u;
    LONG rc = RegQueryValueExW(key, MANGO_RUN_VAL, NULL, &type, NULL, &sz);
    RegCloseKey(key);
    return (rc == ERROR_SUCCESS && (type == REG_SZ || type == REG_EXPAND_SZ) && sz > sizeof(wchar_t)) ? 1 : 0;
}

/* ---- 2. Single-Instance Lock & IPC ---- */

int32_t shield_acquire_instance_lock(void) {
    AcquireSRWLockExclusive(&g_lock_mu);
    if (g_instance_mutex) {
        ReleaseSRWLockExclusive(&g_lock_mu);
        return 0;
    }
    HANDLE h = CreateMutexW(NULL, FALSE, L"Local\\com.abdullah.mango.instance");
    if (!h) {
        ReleaseSRWLockExclusive(&g_lock_mu);
        return -1;
    }
    DWORD err = GetLastError();
    if (err == ERROR_ALREADY_EXISTS) {
        CloseHandle(h);
        ReleaseSRWLockExclusive(&g_lock_mu);
        return 1;
    }
    g_instance_mutex = h;
    ReleaseSRWLockExclusive(&g_lock_mu);
    return 0;
}

void shield_release_instance_lock(void) {
    AcquireSRWLockExclusive(&g_lock_mu);
    if (g_instance_mutex) {
        CloseHandle(g_instance_mutex);
        g_instance_mutex = NULL;
    }
    ReleaseSRWLockExclusive(&g_lock_mu);
}

int32_t shield_ipc_start(void) {
    return 0;
}

void shield_ipc_stop(void) {
}

void shield_ipc_set_status_json(const char *json) {
    if (!json) return;
    AcquireSRWLockExclusive(&g_status_mu);
    size_t len = strlen(json);
    if (len >= sizeof(g_status_json) - 2u) {
        len = sizeof(g_status_json) - 2u;
    }
    memcpy(g_status_json, json, len);
    if (len == 0u || g_status_json[len - 1u] != '\n') {
        g_status_json[len++] = '\n';
    }
    g_status_json[len] = '\0';
    ReleaseSRWLockExclusive(&g_status_mu);
}

int32_t shield_ipc_send_command(const char *cmd, char *resp_buf, uint64_t resp_cap) {
    (void)cmd;
    if (resp_buf && resp_cap > 0u) resp_buf[0] = '\0';
    return -3;
}

/* ---- 3. System Tray & Window Hooks ---- */

int32_t shield_tray_init(void) {
    return -5;
}

void shield_tray_set_state(int32_t active, int32_t paused, uint64_t regions_count) {
    (void)active;
    (void)paused;
    (void)regions_count;
}

void shield_tray_set_update(const char *available_version, int32_t ready_to_restart) {
    (void)available_version;
    (void)ready_to_restart;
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

void shield_tray_shutdown(void) {
}

int32_t shield_set_dock_visible(int32_t visible) {
    (void)visible;
    return -5;
}

void shield_activate_app(void) {
}

int32_t shield_install_app_hooks(void) {
    return 0;
}

void shield_overlay_shutdown(void) {
}

/* ---- 4. Native Windows File Reveal, Open/Save Dialogs & PNG Clipboard ---- */

int32_t shield_reveal_file(const char *path) {
    if (!path || path[0] == '\0') return -1;
    wchar_t path_w[MAX_PATH * 2];
    if (MultiByteToWideChar(CP_UTF8, 0, path, -1, path_w, MAX_PATH * 2) <= 0) return -1;
    wchar_t args_w[MAX_PATH * 2 + 16];
    if (_snwprintf(args_w, MAX_PATH * 2 + 16, L"/select,\"%s\"", path_w) <= 0) return -1;
    HINSTANCE res = ShellExecuteW(NULL, L"open", L"explorer.exe", args_w, NULL, SW_SHOWNORMAL);
    return ((intptr_t)res > 32) ? 0 : -2;
}

int64_t shield_pick_image_file(const char *title, char *buf, uint64_t cap) {
    if (buf && cap > 0u) buf[0] = '\0';
    if (!buf || cap == 0u) return -1;
    wchar_t file_w[4096];
    file_w[0] = L'\0';
    wchar_t title_w[256];
    title_w[0] = L'\0';
    if (title && title[0] != '\0') {
        MultiByteToWideChar(CP_UTF8, 0, title, -1, title_w, 256);
    }

    OPENFILENAMEW ofn;
    memset(&ofn, 0, sizeof(ofn));
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = L"Images (*.png;*.jpg;*.jpeg;*.webp)\0*.png;*.jpg;*.jpeg;*.webp\0All Files (*.*)\0*.*\0";
    ofn.lpstrFile = file_w;
    ofn.nMaxFile = 4096;
    ofn.lpstrTitle = (title_w[0] != L'\0') ? title_w : L"Choose Manga Page";
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (!GetOpenFileNameW(&ofn)) return 0;
    return (int64_t)shield_wide_to_utf8(file_w, buf, cap);
}

int64_t shield_save_image_file(const char *title, const char *default_name, char *buf, uint64_t cap) {
    if (buf && cap > 0u) buf[0] = '\0';
    if (!buf || cap == 0u) return -1;
    wchar_t file_w[4096];
    file_w[0] = L'\0';
    if (default_name && default_name[0] != '\0') {
        MultiByteToWideChar(CP_UTF8, 0, default_name, -1, file_w, 4096);
    }
    wchar_t title_w[256];
    title_w[0] = L'\0';
    if (title && title[0] != '\0') {
        MultiByteToWideChar(CP_UTF8, 0, title, -1, title_w, 256);
    }

    OPENFILENAMEW ofn;
    memset(&ofn, 0, sizeof(ofn));
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = L"PNG Image (*.png)\0*.png\0JPEG Image (*.jpg;*.jpeg)\0*.jpg;*.jpeg\0";
    ofn.lpstrDefExt = L"png";
    ofn.lpstrFile = file_w;
    ofn.nMaxFile = 4096;
    ofn.lpstrTitle = (title_w[0] != L'\0') ? title_w : L"Export Protected Page";
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_NOCHANGEDIR;
    if (!GetSaveFileNameW(&ofn)) return 0;
    return (int64_t)shield_wide_to_utf8(file_w, buf, cap);
}

uint64_t shield_clipboard_png_size(void) {
    UINT fmt = RegisterClipboardFormatW(L"PNG");
    if (!fmt || !OpenClipboard(NULL)) return 0u;
    uint64_t sz = 0u;
    HANDLE h = GetClipboardData(fmt);
    if (h) {
        sz = (uint64_t)GlobalSize(h);
    }
    CloseClipboard();
    return sz;
}

int64_t shield_clipboard_read_png(uint8_t *buf, uint64_t cap) {
    if (!buf || cap == 0u) return -1;
    UINT fmt = RegisterClipboardFormatW(L"PNG");
    if (!fmt || !OpenClipboard(NULL)) return 0;
    int64_t out = 0;
    HANDLE h = GetClipboardData(fmt);
    if (h) {
        SIZE_T sz = GlobalSize(h);
        if (sz > 0u && (uint64_t)sz <= cap) {
            void *p = GlobalLock(h);
            if (p) {
                memcpy(buf, p, sz);
                GlobalUnlock(h);
                out = (int64_t)sz;
            }
        } else if (sz > 0u) {
            out = -2;
        }
    }
    CloseClipboard();
    return out;
}

int32_t shield_clipboard_write_png(const uint8_t *data, uint64_t len) {
    if (!data || len == 0u) return -1;
    UINT fmt = RegisterClipboardFormatW(L"PNG");
    if (!fmt || !OpenClipboard(NULL)) return -2;
    EmptyClipboard();
    HGLOBAL mem = GlobalAlloc(GMEM_MOVEABLE, (SIZE_T)len);
    if (!mem) {
        CloseClipboard();
        return -3;
    }
    void *dst = GlobalLock(mem);
    if (!dst) {
        GlobalFree(mem);
        CloseClipboard();
        return -3;
    }
    memcpy(dst, data, (SIZE_T)len);
    GlobalUnlock(mem);
    if (!SetClipboardData(fmt, mem)) {
        GlobalFree(mem);
        CloseClipboard();
        return -4;
    }
    CloseClipboard();
    return 0;
}
