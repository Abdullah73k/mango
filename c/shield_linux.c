/*
 * shield_linux.c — Cross-platform Linux implementation/stub for NoramlManga Shield C ABI
 *
 * Implements the exact same C ABI as shield_macos.m so `blood check --target linux-arm64` /
 * `linux-x86_64` builds cleanly with zero unresolved symbols and zero compiler warnings.
 *
 * Linux Desktop Implementation Roadmap (hook points annotated below):
 *   1. Permissions & Capture:
 *      - Wayland: org.freedesktop.portal.ScreenCast (PipeWire stream via libpipewire-0.3 + libdbus-1)
 *      - X11:     XComposite / XShmGetImage (xcb + xcb-shm + xcb-randr)
 *   2. Active Window / App:
 *      - X11:     _NET_ACTIVE_WINDOW -> WM_CLASS / _NET_WM_PID
 *      - Wayland: compositor-specific toplevel protocol (zwlr_foreign_toplevel_manager_v1)
 *   3. Menu Bar / System Tray:
 *      - StatusNotifierItem D-Bus spec (org.kde.StatusNotifierWatcher / libayatana-appindicator)
 *   4. Click-Through Overlay:
 *      - Wayland: zwlr_layer_shell_v1 (OVERLAY layer, empty wl_region input mask = click-through)
 *      - X11:     override-redirect ARGB32 window + XShapeCombineRectangles(ShapeInput, empty)
 *   5. Launch-at-Login:
 *      - XDG Autostart desktop file (~/.config/autostart/com.abdullah.noramlmanga.desktop)
 */

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "shield.h"

/* ---- 1. Permissions, Active App & XDG Autostart ---- */

int32_t shield_has_screen_permission(void) {
    /* Hook: on X11 return 1 when DISPLAY is set; on Wayland check cached PipeWire restore token. */
    return 0;
}

int32_t shield_request_screen_permission(void) {
    /* Hook: trigger org.freedesktop.portal.ScreenCast CreateSession + SelectSources + Start. */
    return 0;
}

int32_t shield_open_screen_settings(void) {
    return -5; /* Unsupported on stub */
}

uint64_t shield_active_app_name(char *buf, uint64_t cap) {
    if (buf && cap > 0) buf[0] = '\0';
    /* Hook: query _NET_ACTIVE_WINDOW WM_CLASS on X11 or wlr-foreign-toplevel on Wayland. */
    return 0;
}

uint64_t shield_active_app_bundle_id(char *buf, uint64_t cap) {
    if (buf && cap > 0) buf[0] = '\0';
    return 0;
}

static int shield_xdg_autostart_path(char *out, size_t out_cap) {
    const char *xdg = getenv("XDG_CONFIG_HOME");
    const char *home = getenv("HOME");
    int n = 0;
    if (xdg && xdg[0] != '\0') {
        n = snprintf(out, out_cap, "%s/autostart/com.abdullah.mango.desktop", xdg);
    } else if (home && home[0] != '\0') {
        n = snprintf(out, out_cap, "%s/.config/autostart/com.abdullah.mango.desktop", home);
    } else {
        return -1;
    }
    return (n > 0 && (size_t)n < out_cap) ? 0 : -1;
}

static void shield_mkdir_p_parent(const char *file_path) {
    char tmp[PATH_MAX];
    size_t len = strlen(file_path);
    if (len == 0 || len >= sizeof(tmp)) return;
    memcpy(tmp, file_path, len + 1u);
    char *last_slash = strrchr(tmp, '/');
    if (!last_slash || last_slash == tmp) return;
    *last_slash = '\0';

    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            (void)mkdir(tmp, 0755);
            *p = '/';
        }
    }
    (void)mkdir(tmp, 0755);
}

int32_t shield_set_launch_at_login(int32_t enabled, const char *app_exec_path) {
    char path[PATH_MAX];
    if (shield_xdg_autostart_path(path, sizeof(path)) != 0) {
        return -1;
    }

    if (!enabled) {
        if (unlink(path) == 0 || errno == ENOENT) return 0;
        return -2;
    }

    char resolved[PATH_MAX];
    const char *exec_path = app_exec_path;
    if (!exec_path || exec_path[0] == '\0') {
        ssize_t n = readlink("/proc/self/exe", resolved, sizeof(resolved) - 1u);
        if (n <= 0) return -1;
        resolved[n] = '\0';
        exec_path = resolved;
    }

    shield_mkdir_p_parent(path);
    FILE *f = fopen(path, "wb");
    if (!f) return -3;
    int wrote = fprintf(
        f,
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Mango\n"
        "Comment=Live Manga Screen Shield\n"
        "Exec=%s\n"
        "X-GNOME-Autostart-enabled=true\n",
        exec_path
    );
    int closed = fclose(f);
    return (wrote > 0 && closed == 0) ? 0 : -4;
}

int32_t shield_get_launch_at_login(void) {
    char path[PATH_MAX];
    if (shield_xdg_autostart_path(path, sizeof(path)) != 0) {
        return 0;
    }
    return (access(path, F_OK) == 0) ? 1 : 0;
}

/* ---- 2. System Tray (StatusNotifierItem Hook) ---- */

int32_t shield_tray_init(void) {
    /* Hook: register org.kde.StatusNotifierItem over session D-Bus. */
    return -5;
}

void shield_tray_set_state(int32_t active, int32_t paused, uint64_t regions_count) {
    (void)active;
    (void)paused;
    (void)regions_count;
}

int32_t shield_tray_poll_action(void) {
    return SHIELD_ACTION_NONE;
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

/* ---- 3. Live Screen Capture (PipeWire / XShm Hook) ---- */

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
    (void)display_mode;
    (void)max_dim;
    (void)out_rgba;
    (void)out_cap;
    if (out_disp_x) *out_disp_x = 0.0f;
    if (out_disp_y) *out_disp_y = 0.0f;
    if (out_disp_w) *out_disp_w = 0.0f;
    if (out_disp_h) *out_disp_h = 0.0f;
    if (out_img_w)  *out_img_w  = 0u;
    if (out_img_h)  *out_img_h  = 0u;
    if (out_scale)  *out_scale  = 1.0f;
    /* Hook: PipeWire DMA-BUF/SHM frame grab (Wayland) or XShmGetImage (X11). */
    return -5;
}

/* ---- 4. Click-Through Overlay (wlr-layer-shell / XShape Hook) ---- */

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
    (void)blurred_rgba;
    (void)img_w;
    (void)img_h;
    (void)region_rects;
    (void)region_count;
    (void)shield_rects;
    (void)shield_kinds;
    (void)shield_count;
    (void)style_mode;
    (void)show_debug;
    (void)opacity;
    /* Hook: composite feathered superellipses to Wayland layer-shell or X11 ARGB32 surface. */
    return -5;
}

void shield_overlay_clear(void) {
}

void shield_overlay_shutdown(void) {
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
    (void)blurred_rgba;
    (void)img_w;
    (void)img_h;
    (void)region_rects;
    (void)region_count;
    (void)shield_rects;
    (void)shield_kinds;
    (void)shield_count;
    (void)style_mode;
    (void)show_debug;
    (void)opacity;
    (void)out_overlay_rgba;
    (void)out_cap;
    return -5;
}
