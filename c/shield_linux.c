/*
 * shield_linux.c — Cross-platform Linux implementation for Mango Shield C ABI
 *
 * Implements the exact same C ABI as shield_macos.m so `blood check --target linux-arm64` /
 * `linux-x86_64` builds cleanly with zero unresolved symbols and zero compiler warnings.
 * Includes full POSIX single-instance flock + owner-only Unix socket IPC.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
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
#include <unistd.h>

#include "shield.h"

/* ---- Helpers ---- */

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

static void shield_mkdir_p_parent(const char *file_path) {
    char tmp[PATH_MAX];
    size_t len = strlen(file_path);
    if (len == 0u || len >= sizeof(tmp)) return;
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

static ssize_t shield_write_all(int fd, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    size_t sent = 0u;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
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

/* ---- Action Queue ---- */

#define SHIELD_ACTION_Q_CAP 32u

static _Atomic uint32_t g_action_q[SHIELD_ACTION_Q_CAP];
static _Atomic uint32_t g_action_head = 0u;
static _Atomic uint32_t g_action_tail = 0u;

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
}

/* ---- 1. Permissions, Recovery, Resources, Signing, Active App & XDG Autostart ---- */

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
    (void)rel_path;
    if (buf && cap > 0u) buf[0] = '\0';
    return 0u;
}

int32_t shield_signing_status(char *buf, uint64_t cap) {
    if (buf && cap > 0u) buf[0] = '\0';
    return -5;
}

uint64_t shield_active_app_name(char *buf, uint64_t cap) {
    if (buf && cap > 0u) buf[0] = '\0';
    return 0u;
}

uint64_t shield_active_app_bundle_id(char *buf, uint64_t cap) {
    if (buf && cap > 0u) buf[0] = '\0';
    return 0u;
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

/* ---- 2. Single-Instance Lock + Owner-Only Unix Socket IPC ---- */

static pthread_mutex_t g_ipc_mu           = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_ipc_status_mu    = PTHREAD_MUTEX_INITIALIZER;
static int             g_lock_fd          = -1;
static int             g_ipc_listen_fd    = -1;
static int             g_ipc_stop_pipe[2] = { -1, -1 };
static pthread_t       g_ipc_thread;
static int             g_ipc_thread_started = 0;
static _Atomic int32_t g_ipc_running      = 0;
static char            g_ipc_sock_path[PATH_MAX];
static char            g_ipc_status_json[4096] = "{\"ok\":true,\"running\":true}\n";

int32_t shield_acquire_instance_lock(void) {
    char dir[PATH_MAX];
    if (shield_ensure_config_dir(dir, sizeof(dir)) != 0) return -1;

    char lock_path[PATH_MAX];
    int n = snprintf(lock_path, sizeof(lock_path), "%s/control.lock", dir);
    if (n <= 0 || (size_t)n >= sizeof(lock_path)) return -1;

    int fd = open(lock_path, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    (void)fchmod(fd, 0600);

    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        int err = errno;
        close(fd);
        if (err == EWOULDBLOCK || err == EAGAIN) {
            (void)shield_ipc_send_command("open", NULL, 0u);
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
        if (pfds[1].revents & (POLLIN | POLLHUP | POLLERR)) break;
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

/* ---- 3. System Tray (StatusNotifierItem Hook) ---- */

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

int32_t shield_reveal_file(const char *path) {
    (void)path;
    return -5;
}

int64_t shield_pick_image_file(const char *title, char *buf, uint64_t cap) {
    (void)title;
    if (buf && cap > 0u) buf[0] = '\0';
    return -5;
}

int64_t shield_save_image_file(const char *title, const char *default_name, char *buf, uint64_t cap) {
    (void)title;
    (void)default_name;
    if (buf && cap > 0u) buf[0] = '\0';
    return -5;
}

uint64_t shield_clipboard_png_size(void) {
    return 0u;
}

int64_t shield_clipboard_read_png(uint8_t *buf, uint64_t cap) {
    (void)buf;
    (void)cap;
    return -5;
}

int32_t shield_clipboard_write_png(const uint8_t *data, uint64_t len) {
    (void)data;
    (void)len;
    return -5;
}
