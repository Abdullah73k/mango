#ifndef NORAMLMANGA_SHIELD_H
#define NORAMLMANGA_SHIELD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Action, Style, Shield Kind & Display Mode Constants ---- */

enum {
    SHIELD_ACTION_NONE              = 0,
    SHIELD_ACTION_OPEN_WINDOW       = 1,
    SHIELD_ACTION_TOGGLE_PROTECTION = 2,
    SHIELD_ACTION_PAUSE_5M          = 3,
    SHIELD_ACTION_QUIT              = 4
};

enum {
    SHIELD_STYLE_BLUR          = 0, /* Feathered Gaussian blur cropped from blurred_rgba */
    SHIELD_STYLE_FROSTED_STEAM = 1, /* Soft luminous anime/manga frosted steam cloud */
    SHIELD_STYLE_MOSAIC        = 2, /* Crisp pixel mosaic inside feathered superellipse */
    SHIELD_STYLE_SOFT_DIM      = 3  /* Subtle dark charcoal veil for dark readers */
};

enum {
    SHIELD_KIND_BUBBLE = 0, /* Oval speech bubble keep-clear shield */
    SHIELD_KIND_TEXT   = 1, /* Dialogue/SFX text box keep-clear shield */
    SHIELD_KIND_FACE   = 2  /* Character face keep-clear shield */
};

enum {
    SHIELD_DISPLAY_UNDER_CURSOR = 0, /* Display under mouse pointer (fallback: main) */
    SHIELD_DISPLAY_MAIN         = 1  /* Primary display (CGMainDisplayID) */
};

/* ---- 1. Permissions, Active Application & Launch-at-Login ---- */

/* Returns 1 if Screen Recording permission is already granted, 0 otherwise (no prompt). */
int32_t shield_has_screen_permission(void);

/* Prompts OS screen capture permission dialog if undetermined. Returns 1 if granted, 0 otherwise. */
int32_t shield_request_screen_permission(void);

/* Opens OS Screen Recording privacy settings pane. Returns 0 on success, <0 on failure. */
int32_t shield_open_screen_settings(void);

/* Writes UTF-8 localized name of the frontmost app into buf (NUL-terminated when cap > 0).
 * Returns byte length written (excluding NUL), or 0 if unavailable. */
uint64_t shield_active_app_name(char *buf, uint64_t cap);

/* Writes UTF-8 bundle/app ID of the frontmost app into buf (NUL-terminated when cap > 0).
 * Returns byte length written (excluding NUL), or 0 if unavailable. */
uint64_t shield_active_app_bundle_id(char *buf, uint64_t cap);

/* Installs (enabled != 0) or removes (enabled == 0) LaunchAgent
 * ~/Library/LaunchAgents/com.abdullah.noramlmanga.plist.
 * If app_exec_path is NULL/empty when enabling, resolves current executable path automatically.
 * Returns 0 on success, <0 on error. */
int32_t shield_set_launch_at_login(int32_t enabled, const char *app_exec_path);

/* Returns 1 if LaunchAgent is installed with RunAtLoad enabled, 0 otherwise. */
int32_t shield_get_launch_at_login(void);

/* ---- 2. Native Menu Bar Tray & App Visibility (Blood pkg/ui safe) ---- */

/* Creates OS menu bar status item + dropdown menu without touching NSApp.delegate or NSApp.mainMenu.
 * Idempotent. Returns 0 on success, <0 on error/unsupported. */
int32_t shield_tray_init(void);

/* Updates tray icon, status summary item, and toggle checkmark. Safe to call from any thread. */
void shield_tray_set_state(int32_t active, int32_t paused, uint64_t regions_count);

/* Pops the next queued SHIELD_ACTION_* from an atomic lock-free FIFO ring buffer (0 = none). */
int32_t shield_tray_poll_action(void);

/* Removes tray status item and releases tray resources cleanly on exit. */
void shield_tray_shutdown(void);

/* Switches macOS Dock visibility: visible == 0 -> Accessory (menu bar only), != 0 -> Regular.
 * Returns 0 on success, <0 on unsupported. */
int32_t shield_set_dock_visible(int32_t visible);

/* Brings the app / dashboard window to the foreground cleanly (macOS 14+ safe). */
void shield_activate_app(void);

/* Installs native macOS Dock reopen & Quit hooks (Cmd+Q / Dock Quit / kAEQuitApplication)
 * onto the UI host's app delegate without replacing it. Idempotent. Returns 0 on success. */
int32_t shield_install_app_hooks(void);

/* ---- 3. Live Screen Capture (ScreenCaptureKit on macOS 14/15/26/27+) ---- */

/* Captures the target display into caller-provided RGBA8 buffer (row-major, top-left origin).
 * Automatically excludes our own process (overlay + dashboard) so there is zero feedback loop.
 *
 * Returns:
 *    0  success
 *   -1  invalid arguments
 *   -2  screen capture permission not granted
 *   -3  out_rgba buffer too small (out_img_w and out_img_h contain required dimensions)
 *   -4  capture backend error / timeout
 *   -5  unsupported on this OS
 */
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
);

/* ---- 4. Click-Through, Capture-Invisible Floating Blur Overlay ---- */

/* Updates and displays the floating click-through blur overlay on the last captured (or main) display.
 * All coordinates in region_rects / shield_rects are in top-left image pixels [x1, y1, x2, y2].
 * If region_count == 0, clears and hides the overlay immediately.
 * Returns 0 on success, <0 on error/unsupported. */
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
);

/* Immediately clears and hides the overlay window (<1 ms). Safe to call from any thread. */
void shield_overlay_clear(void);

/* Destroys overlay window and releases cached resources cleanly on exit. */
void shield_overlay_shutdown(void);

/* Deterministic offscreen render of the exact overlay compositing pipeline into out_overlay_rgba
 * (size img_w * img_h * 4, premultiplied RGBA8, top-left origin) for automated verification.
 * Returns 0 on success, <0 on error/unsupported. */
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
);

#ifdef __cplusplus
}
#endif

#endif /* NORAMLMANGA_SHIELD_H */
