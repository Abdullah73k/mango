#ifndef MANGO_SHIELD_H
#define MANGO_SHIELD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Permission State & Action Constants ---- */

enum {
    SHIELD_PERM_OFF           = 0, /* Screen Recording permission denied / not yet granted */
    SHIELD_PERM_NEEDS_RESTART = 1, /* Live TCC grants Screen Recording, but current process needs relaunch */
    SHIELD_PERM_ALLOWED       = 2  /* CGPreflightScreenCaptureAccess() reports granted in this process */
};

enum {
    SHIELD_ACTION_NONE              = 0,
    SHIELD_ACTION_OPEN_WINDOW       = 1,
    SHIELD_ACTION_TOGGLE_PROTECTION = 2,
    SHIELD_ACTION_PAUSE_5M          = 3,
    SHIELD_ACTION_QUIT              = 4,
    SHIELD_ACTION_APP_ACTIVATED     = 5,
    SHIELD_ACTION_RESUME            = 6,
    SHIELD_ACTION_HIDE_WINDOW       = 7,
    SHIELD_ACTION_OPEN_UPDATES      = 8
};

/* ---- 1. Permissions, Relaunch, Bundle Resources, Signing & Launch-at-Login ---- */

/* 3-state Screen Recording permission probe (Hex/Isocast standard):
 *   SHIELD_PERM_ALLOWED       (2) — CGPreflightScreenCaptureAccess() is true.
 *   SHIELD_PERM_NEEDS_RESTART (1) — live TCC or disclaimed self-probe reports granted,
 *                                   but this process still holds stale negative TCC cache.
 *   SHIELD_PERM_OFF           (0) — not granted. */
int32_t shield_probe_screen_permission(void);

/* CLI helper invoked by `mango --probe-screen-access`.
 * Returns tagged exit code: 0x40 | (granted ? 1 : 0). */
int32_t shield_probe_screen_access_cli(void);

/* Returns 1 if Screen Recording permission is already granted in this process, 0 otherwise. */
int32_t shield_has_screen_permission(void);

/* Prompts OS screen capture permission dialog if undetermined. Returns 1 if granted, 0 otherwise. */
int32_t shield_request_screen_permission(void);

/* Opens OS Screen Recording privacy settings pane with cold-launch re-send workaround.
 * Returns 0 on success, <0 on failure. */
int32_t shield_open_screen_settings(void);

/* Resets stale TCC ScreenCapture entries off-thread for com.abdullah.mango,
 * re-requests Screen Recording access, opens System Settings,
 * and wakes the app. Returns 0 on dispatch. */
int32_t shield_reset_screen_permission(void);

/* Spawns a detached helper that waits for this PID to exit and re-opens the .app bundle.
 * Returns 0 on success (caller should quit immediately), -1 if not running from a .app bundle. */
int32_t shield_relaunch_app(void);

/* Resolves rel_path inside the .app bundle Resources directory, checks existence, copies UTF-8
 * path into buf, and returns byte length written (0 if not found / unsupported). */
uint64_t shield_bundle_resource_path(const char *rel_path, char *buf, uint64_t cap);

/* Checks code signing status via /usr/bin/codesign -dvv without extra framework deps.
 * Writes concise identifier/authority summary into buf.
 * Returns 1 if non-adhoc stable cert, 0 if ad-hoc, -1 on error / unsupported. */
int32_t shield_signing_status(char *buf, uint64_t cap);

/* Writes UTF-8 localized name of the frontmost app into buf (NUL-terminated when cap > 0).
 * Returns byte length written (excluding NUL), or 0 if unavailable. */
uint64_t shield_active_app_name(char *buf, uint64_t cap);

/* Writes UTF-8 bundle/app ID of the frontmost app into buf (NUL-terminated when cap > 0).
 * Returns byte length written (excluding NUL), or 0 if unavailable. */
uint64_t shield_active_app_bundle_id(char *buf, uint64_t cap);

/* Installs (enabled != 0) or removes (enabled == 0) LaunchAgent
 * ~/Library/LaunchAgents/com.abdullah.mango.plist (or XDG autostart on Linux).
 * If app_exec_path is NULL/empty when enabling, resolves current executable path automatically.
 * Returns 0 on success, <0 on error. */
int32_t shield_set_launch_at_login(int32_t enabled, const char *app_exec_path);

/* Returns 1 if LaunchAgent / autostart entry is installed with RunAtLoad enabled, 0 otherwise. */
int32_t shield_get_launch_at_login(void);

/* ---- 2. Single-Instance Lock & Owner-Only Unix Socket IPC ---- */

/* Creates ~/.config/mango (0700), opens control.lock (0600), and attempts non-blocking flock.
 * If another instance holds the lock, sends "open\n" to control.sock and returns 1.
 * Returns 0 when lock is acquired, 1 if already running, -1 on error. */
int32_t shield_acquire_instance_lock(void);

/* Releases the held instance lock FD cleanly on exit. */
void shield_release_instance_lock(void);

/* Starts the owner-only (0600) Unix socket IPC listener on ~/.config/mango/control.sock.
 * Supported newline-delimited commands: open, toggle, pause, resume, quit, status.
 * Returns 0 on success, <0 on error. */
int32_t shield_ipc_start(void);

/* Stops the IPC listener thread cleanly and unlinks control.sock. */
void shield_ipc_stop(void);

/* Updates cached JSON status payload returned by the "status" IPC command. Thread-safe. */
void shield_ipc_set_status_json(const char *json);

/* Connects to ~/.config/mango/control.sock (1.5s timeout), sends cmd + "\n", and reads
 * the response line into resp_buf.
 * Returns 0 on success, -3 if not running / connection refused, -1 on other error. */
int32_t shield_ipc_send_command(const char *cmd, char *resp_buf, uint64_t resp_cap);

/* ---- 3. Native Menu Bar Tray & App Visibility (Blood pkg/ui safe) ---- */

/* Creates OS menu bar status item + dropdown menu without touching NSApp.delegate or NSApp.mainMenu.
 * Idempotent. Returns 0 on success, <0 on error/unsupported. */
int32_t shield_tray_init(void);

/* Updates tray icon, status summary item, and toggle checkmark. Safe to call from any thread. */
void shield_tray_set_state(int32_t active, int32_t paused, uint64_t regions_count);

/* Shows or hides the menu bar "Update Available" / "Restart to Finish Update" item.
 * Pass NULL or empty version to hide. Safe to call from any thread. */
void shield_tray_set_update(const char *available_version, int32_t ready_to_restart);

/* Pops the next queued SHIELD_ACTION_* from an atomic lock-free FIFO ring buffer (0 = none). */
int32_t shield_tray_poll_action(void);

/* Removes tray status item, observers, and releases tray resources cleanly on exit. */
void shield_tray_shutdown(void);

/* Switches macOS Dock visibility: visible == 0 -> Accessory (menu bar only), != 0 -> Regular.
 * Returns 0 on success, <0 on unsupported. */
int32_t shield_set_dock_visible(int32_t visible);

/* Brings the app / dashboard window to the active Space foreground cleanly (macOS 14+ safe). */
void shield_activate_app(void);

/* Installs native macOS Dock reopen, Quit, and NSApplicationDidBecomeActiveNotification hooks
 * onto the UI host's app delegate without replacing it. Idempotent. Returns 0 on success. */
int32_t shield_install_app_hooks(void);

/* Legacy no-op retained so ui_app.blood's shutdown defer stays link-compatible. */
void shield_overlay_shutdown(void);

/* ---- 4. Native File Reveal, Image Picker/Save Dialogs & PNG Clipboard ---- */

/* Reveals path in Finder / Explorer / file manager. Returns 0 on success, <0 on error/unsupported. */
int32_t shield_reveal_file(const char *path);

/* Opens a native single-image open dialog (png/jpg/jpeg/webp).
 * Writes UTF-8 path into buf and returns byte length (>0), 0 if cancelled, <0 on error/unsupported. */
int64_t shield_pick_image_file(const char *title, char *buf, uint64_t cap);

/* Opens a native save dialog (png/jpg/jpeg) pre-filled with default_name.
 * Writes UTF-8 path into buf and returns byte length (>0), 0 if cancelled, <0 on error/unsupported. */
int64_t shield_save_image_file(const char *title, const char *default_name, char *buf, uint64_t cap);

/* Returns byte size of PNG data currently on the OS clipboard (0 if none / unsupported). */
uint64_t shield_clipboard_png_size(void);

/* Reads PNG bytes from the OS clipboard into buf (up to cap bytes).
 * Returns byte length written (>0), 0 if no image on clipboard, <0 on error/unsupported. */
int64_t shield_clipboard_read_png(uint8_t *buf, uint64_t cap);

/* Writes PNG bytes to the OS clipboard. Returns 0 on success, <0 on error/unsupported. */
int32_t shield_clipboard_write_png(const uint8_t *data, uint64_t len);

#ifdef __cplusplus
}
#endif

#endif /* MANGO_SHIELD_H */
