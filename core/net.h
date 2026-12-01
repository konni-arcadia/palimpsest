/* SPDX-License-Identifier: AGPL-3.0-only */
/*
 * The core's files over HTTP, included by palimpsest_core.c after
 * map_shared and now().
 *
 * The overlay, the pause control, the key counts and the frames' ring are files the server
 * shares with this core. With a server address (a core option, PALIMPSEST_SERVER, or `server=` in
 * palimpsest.cfg) the same bytes travel over HTTP instead, and the core touches no file for
 * them: each channel's memory is a buffer on the heap, and threads of their own move it.
 *
 *   down thread    GET /core/poll, held by the server up to a second, answered when the overlay,
 *                  its live word (the indicator's state, the heartbeat) or the control block changed
 *                  or the server wants frames; the overlay waits in `net_ov_next` for the frame
 *                  thread to take it, as the Windows overlay reader does
 *   up thread      POST /core/keys when the counts changed, POST /core/state (the newest frame)
 *   frames thread  POST /core/frames when the server asked: the newest slots of the ring
 *
 * The game's thread never touches a socket and takes a lock only to swap in an overlay (a try-lock:
 * it goes on with the one it has when the thread holds it). A server that is slow or gone costs
 * the game nothing: the last overlay stays as it is, the server's heartbeat stops, the indicator
 * says so, and the threads try again with a back-off.
 *
 * HTTP/1.0, one request a connection, plain `http://` over sockets; no library. `https://` is not
 * spoken yet: it is refused with an error on the indicator.
 */

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
typedef SOCKET net_fd_t;
#define NET_BAD INVALID_SOCKET
#define net_close closesocket
typedef CRITICAL_SECTION net_mutex_t;
#define net_mutex_init(m) InitializeCriticalSection(m)
#define net_mutex_lock(m) EnterCriticalSection(m)
#define net_mutex_trylock(m) (!TryEnterCriticalSection(m))
#define net_mutex_unlock(m) LeaveCriticalSection(m)
typedef HANDLE net_thread_t;
#define NET_THREAD_FN DWORD WINAPI
#define NET_THREAD_RET 0
static void net_sleep_ms(unsigned ms) { Sleep(ms); }
#else
#include <arpa/inet.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sys/socket.h>
typedef int net_fd_t;
#define NET_BAD (-1)
#define net_close close
typedef pthread_mutex_t net_mutex_t;
#define net_mutex_init(m) pthread_mutex_init(m, NULL)
#define net_mutex_lock(m) pthread_mutex_lock(m)
#define net_mutex_trylock(m) pthread_mutex_trylock(m)
#define net_mutex_unlock(m) pthread_mutex_unlock(m)
typedef pthread_t net_thread_t;
#define NET_THREAD_FN void *
#define NET_THREAD_RET NULL
static void net_sleep_ms(unsigned ms) { struct timespec t = { ms / 1000, (long)(ms % 1000) * 1000000L }; nanosleep(&t, NULL); }
#endif

#define NET_PROTOCOL 1
#define NET_CONNECT_S 1.0     /* seconds to connect */
#define NET_SEND_S 8.0        /* seconds an upload may take */
#define NET_POLL_S 4.0        /* seconds a poll may take: the server holds it for one */
#define NET_LOST_S 3.0        /* seconds without an answer after which the indicator says the server is gone */
#define NET_KEYS_MS 4         /* how often the up thread looks at the key counts */
#define NET_STATE_MS 100      /* how often it tells the newest frame's number */
#define NET_SEC_FULL 1        /* the sections of a poll's answer (palimpsest/corenet.py) */
#define NET_SEC_LIVE 2
#define NET_SEC_CONTROL 3
#define NET_SEC_WANT 4

enum { CH_KEYS, CH_CONTROL, CH_FRAMES, CH_AUDIO, CHANNELS };

static bool net_on;                    /* the files travel over HTTP */
static char net_host[256], net_port[16] = "4406", net_token[512], net_sid[24];
static volatile int net_stop_now;
static struct { uint8_t *p; size_t len; } net_ch[CHANNELS];
static net_mutex_t net_lock;           /* the overlay's copy, the live word */
static net_mutex_t net_ring_lock;      /* the frames' ring while it is copied or remade */
static uint8_t *net_ov_next;           /* a whole overlay read, not taken yet */
static size_t net_ov_next_len;
static uint32_t net_live_ver, net_live_word;
static bool net_live_new;
static volatile uint32_t net_want_id, net_want_n;  /* the frames the server asked for, by request number */
enum { NET_EV_NONE, NET_EV_GONE, NET_EV_REFUSED };  /* what a thread tells the indicator (the game's thread plays it) */
static volatile int net_event;
static net_thread_t net_threads[3];
static int net_thread_n;
static volatile net_fd_t net_down_fd = NET_BAD;
static double net_last_ok;             /* when a request last succeeded */
static bool net_told;                  /* the indicator has been told of this outage */
static char net_servers[8][256];       /* the menu's list: `server=` lines of the config */
static int net_server_n;
static char net_cfg_text[8192];        /* palimpsest.cfg, as read */

/* --- configuration: the environment, then palimpsest.cfg ------------------------------------- */

static bool net_read_file(const char *path, char *buf, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    size_t got = fread(buf, 1, n - 1, f);
    fclose(f);
    buf[got] = 0;
    return true;
}

static void net_dir_of_core(char *out, size_t n) {
    out[0] = 0;
#ifdef _WIN32
    HMODULE m = NULL;
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCSTR)&net_dir_of_core, &m)) GetModuleFileNameA(m, out, (DWORD)n);
#else
    Dl_info i;
    if (dladdr((void *)&net_dir_of_core, &i) && i.dli_fname) snprintf(out, n, "%s", i.dli_fname);
#endif
    char *slash = strrchr(out, '/');
#ifdef _WIN32
    char *back = strrchr(out, '\\');
    if (back && (!slash || back > slash)) slash = back;
#endif
    if (slash) *slash = 0; else out[0] = 0;
}

/* Find and read palimpsest.cfg: PALIMPSEST_CONFIG (the file, or the folder that holds it), else
 * RetroArch's system folder (and its palimpsest folder), else the folder of this core. */
static void net_cfg_load(void) {
    static bool loaded;  /* once per process: the option's declaration and net_setup both ask */
    if (loaded) return;
    loaded = true;
    char path[1200], dir[1024], sys[1024] = "";
    const char *named = getenv("PALIMPSEST_CONFIG");
    const char *system = NULL;
    if (named && *named) {
        if (net_read_file(named, net_cfg_text, sizeof net_cfg_text)) goto parsed;
        snprintf(path, sizeof path, "%s/palimpsest.cfg", named);
        if (net_read_file(path, net_cfg_text, sizeof net_cfg_text)) goto parsed;
    }
    if (frontend_env && frontend_env(9 /* GET_SYSTEM_DIRECTORY */, &system) && system && *system) {
        snprintf(sys, sizeof sys, "%s", system);
        snprintf(path, sizeof path, "%s/palimpsest.cfg", sys);
        if (net_read_file(path, net_cfg_text, sizeof net_cfg_text)) goto parsed;
        snprintf(path, sizeof path, "%s/palimpsest/palimpsest.cfg", sys);
        if (net_read_file(path, net_cfg_text, sizeof net_cfg_text)) goto parsed;
    }
    net_dir_of_core(dir, sizeof dir);
    if (*dir) {
        snprintf(path, sizeof path, "%s/palimpsest.cfg", dir);
        if (net_read_file(path, net_cfg_text, sizeof net_cfg_text)) goto parsed;
    }
    net_cfg_text[0] = 0;
parsed:;
}

/* The value of `key` (lower case) for `buf`: PALIMPSEST_<KEY> in the environment, else the last
 * `key=value` line of the config; false when neither names it. */
static bool net_cfg(const char *key, char *buf, size_t n) {
    char var[64];
    snprintf(var, sizeof var, "PALIMPSEST_%s", key);
    for (char *c = var; *c; c++) *c = (char)toupper((unsigned char)*c);
    const char *v = getenv(var);
    if (v && *v) { snprintf(buf, n, "%s", v); return true; }
    bool found = false;
    size_t kl = strlen(key);
    for (const char *line = net_cfg_text; *line; ) {
        const char *end = strchr(line, '\n');
        size_t len = end ? (size_t)(end - line) : strlen(line);
        const char *s = line;
        while (len && (*s == ' ' || *s == '\t')) { s++; len--; }
        if (len > kl && !strncmp(s, key, kl) && s[kl] == '=') {
            size_t vl = len - kl - 1;
            while (vl && (s[kl + vl] == '\r' || s[kl + vl] == ' ')) vl--;
            if (vl >= n) vl = n - 1;
            memcpy(buf, s + kl + 1, vl); buf[vl] = 0;
            found = true;
        }
        line = end ? end + 1 : line + strlen(line);
    }
    return found;
}

/* The `server=` lines of the config, for the core option's list of values. */
static void net_cfg_servers(void) {
    net_cfg_load();
    net_server_n = 0;
    for (const char *line = net_cfg_text; *line && net_server_n < 8; ) {
        const char *end = strchr(line, '\n');
        size_t len = end ? (size_t)(end - line) : strlen(line);
        if (len > 7 && !strncmp(line, "server=", 7)) {
            size_t vl = len - 7;
            while (vl && (line[7 + vl - 1] == '\r' || line[7 + vl - 1] == ' ')) vl--;
            if (vl && vl < sizeof net_servers[0]) { memcpy(net_servers[net_server_n], line + 7, vl); net_servers[net_server_n++][vl] = 0; }
        }
        line = end ? end + 1 : line + strlen(line);
    }
}

/* --- one request ----------------------------------------------------------------------------- */

static void net_timeout(net_fd_t fd, double s) {
#ifdef _WIN32
    DWORD ms = (DWORD)(s * 1000);
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&ms, sizeof ms);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, (const char *)&ms, sizeof ms);
#else
    struct timeval tv = { (time_t)s, (suseconds_t)((s - (long)s) * 1e6) };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
#endif
}

static net_fd_t net_connect(void) {
    struct addrinfo hints = { .ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM }, *res = NULL;
    if (getaddrinfo(net_host, net_port, &hints, &res) || !res) return NET_BAD;
    net_fd_t fd = NET_BAD;
    for (struct addrinfo *a = res; a && fd == NET_BAD; a = a->ai_next) {
        net_fd_t s = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (s == NET_BAD) continue;
#ifdef _WIN32
        u_long nb = 1;
        ioctlsocket(s, FIONBIO, &nb);
        int rc = connect(s, a->ai_addr, (int)a->ai_addrlen);
        bool pending = rc != 0 && WSAGetLastError() == WSAEWOULDBLOCK;
        if (rc != 0 && pending) {
            fd_set w; FD_ZERO(&w); FD_SET(s, &w);
            struct timeval tv = { 1, 0 };
            rc = select(0, NULL, &w, NULL, &tv) > 0 ? 0 : -1;
        }
        nb = 0;
        ioctlsocket(s, FIONBIO, &nb);
#else
        int flags = fcntl(s, F_GETFL, 0);
        fcntl(s, F_SETFL, flags | O_NONBLOCK);
        int rc = connect(s, a->ai_addr, a->ai_addrlen);
        if (rc != 0 && errno == EINPROGRESS) {
            struct pollfd p = { s, POLLOUT, 0 };
            int err = 0; socklen_t el = sizeof err;
            rc = poll(&p, 1, (int)(NET_CONNECT_S * 1000)) == 1 && !getsockopt(s, SOL_SOCKET, SO_ERROR, &err, &el) && !err ? 0 : -1;
        }
        fcntl(s, F_SETFL, flags);
#endif
        if (rc == 0) fd = s; else net_close(s);
    }
    freeaddrinfo(res);
    if (fd != NET_BAD) {
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof one);
#ifdef SO_NOSIGPIPE
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
    }
    return fd;
}

static bool net_send_all(net_fd_t fd, const void *data, size_t n) {
    const char *p = data;
    while (n) {
#ifdef MSG_NOSIGNAL
        long k = (long)send(fd, p, n, MSG_NOSIGNAL);
#else
        long k = (long)send(fd, p, (int)n, 0);
#endif
        if (k <= 0) return false;
        p += k; n -= (size_t)k;
    }
    return true;
}

/* One request: the status, or -1 when the server could not be reached or did not answer in
 * `seconds`. The answer's body is in *out (malloc; the caller frees it), *outn long. `down`
 * marks the down thread's own socket, which a stop shuts. */
static int net_http(const char *method, const char *path, const void *body, size_t blen, double seconds,
                    uint8_t **out, size_t *outn, bool down) {
    *out = NULL; *outn = 0;
    net_fd_t fd = net_connect();
    if (fd == NET_BAD) return -1;
    if (down) net_down_fd = fd;
    net_timeout(fd, seconds);
    char head[1400];
    int hn = snprintf(head, sizeof head, "%s %s HTTP/1.0\r\nHost: %s:%s\r\nConnection: close\r\n%s%s%sContent-Length: %zu\r\n\r\n",
                      method, path, net_host, net_port, *net_token ? "Authorization: Bearer " : "", net_token,
                      *net_token ? "\r\n" : "", blen);
    int status = -1;
    size_t cap = 4096, got = 0;
    uint8_t *buf = malloc(cap);
    if (!buf || !net_send_all(fd, head, (size_t)hn) || (blen && !net_send_all(fd, body, blen))) goto done;
    for (;;) {
        if (got == cap) { cap *= 2; uint8_t *b = realloc(buf, cap); if (!b) goto done; buf = b; }
        long k = (long)recv(fd, (char *)buf + got, (int)(cap - got), 0);
        if (k <= 0) break;
        got += (size_t)k;
    }
    if (got >= 12 && !memcmp(buf, "HTTP/1.", 7)) {
        status = atoi((char *)buf + 9);
        uint8_t *sep = NULL;
        for (size_t i = 0; i + 3 < got; i++) if (!memcmp(buf + i, "\r\n\r\n", 4)) { sep = buf + i + 4; break; }
        if (!sep) { status = -1; goto done; }
        *outn = got - (size_t)(sep - buf);
        memmove(buf, sep, *outn);
        *out = buf; buf = NULL;
    }
done:
    free(buf);
    if (down) net_down_fd = NET_BAD;
    net_close(fd);
    return status;
}

/* --- the threads ----------------------------------------------------------------------------- */

static void net_ok(void) { net_last_ok = now(); net_told = false; }

/* A request failed: the indicator is told once per outage, a refusal at once. */
static void net_failed(int status) {
    if (status == 401 || status == 403 || status == 426) {
        if (!net_told) {
            fprintf(stderr, "[palimpsest] the server %s:%s refused this core (status %d)\n", net_host, net_port, status);
            net_event = NET_EV_REFUSED; net_told = true;
        }
    } else if (!net_told && now() - net_last_ok > NET_LOST_S) {
        fprintf(stderr, "[palimpsest] the server %s:%s does not answer\n", net_host, net_port);
        net_event = NET_EV_GONE; net_told = true;
    }
}

static void net_wait(unsigned *ms) {  /* the back-off between two failed tries */
    net_sleep_ms(*ms);
    if (*ms < 2000) *ms *= 2;
}

static uint32_t net_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }

static NET_THREAD_FN net_down(void *arg) {
    (void)arg;
    uint32_t held_ov = 0, held_lw = 0, served = 0;
    uint8_t held_ctl[32] = {0};
    unsigned backoff = 100;
    while (!net_stop_now) {
        char path[256], ctl[65];
        for (int i = 0; i < 32; i++) snprintf(ctl + 2 * i, 3, "%02x", held_ctl[i]);
        snprintf(path, sizeof path, "/core/poll?sid=%s&ov=%u&lw=%u&ctl=%s&w=%u", net_sid, held_ov, held_lw, ctl, served);
        uint8_t *r; size_t n;
        int st = net_http("GET", path, NULL, 0, NET_POLL_S, &r, &n, true);
        if (st != 200) {
            free(r);
            if (net_stop_now) break;
            net_failed(st);
            net_wait(&backoff);
            continue;
        }
        backoff = 100;
        net_ok();
        for (size_t at = 0; at + 5 <= n; ) {
            uint8_t kind = r[at];
            uint32_t len = net_u32(r + at + 1);
            const uint8_t *pl = r + at + 5;
            if (at + 5 + len > n) break;
            if (kind == NET_SEC_FULL && len >= sizeof(struct overlay_header)) {
                uint8_t *copy = malloc(len);
                if (copy) {
                    memcpy(copy, pl, len);
                    struct overlay_header h;
                    memcpy(&h, pl, sizeof h);
                    net_mutex_lock(&net_lock);
                    free(net_ov_next); net_ov_next = copy; net_ov_next_len = len;
                    net_live_new = false;
                    net_mutex_unlock(&net_lock);
                    held_ov = h.version; held_lw = h.morph;
                }
            } else if (kind == NET_SEC_LIVE && len == 8) {
                net_mutex_lock(&net_lock);
                net_live_ver = net_u32(pl); net_live_word = net_u32(pl + 4); net_live_new = true;
                net_mutex_unlock(&net_lock);
                held_lw = net_u32(pl + 4);
            } else if (kind == NET_SEC_CONTROL && len == 32) {
                memcpy(held_ctl, pl, 32);
                if (net_ch[CH_CONTROL].p)
                    for (int i = 0; i < 8; i++) __atomic_store_n((uint32_t *)net_ch[CH_CONTROL].p + i, net_u32(pl + 4 * i), __ATOMIC_RELAXED);
            } else if (kind == NET_SEC_WANT && len == 8) {
                net_want_n = net_u32(pl + 4);
                __atomic_store_n(&net_want_id, net_u32(pl), __ATOMIC_RELEASE);
                served = net_u32(pl);
            }
            at += 5 + len;
        }
        free(r);
    }
    return NET_THREAD_RET;
}

static NET_THREAD_FN net_up(void *arg) {
    (void)arg;
    uint8_t sent[sizeof(struct keys_header)] = {0}, now_keys[sizeof(struct keys_header)];
    uint64_t sent_seq = (uint64_t)-1;
    double state_at = 0;
    unsigned backoff = 100;
    while (!net_stop_now) {
        net_sleep_ms(NET_KEYS_MS);
        uint8_t *r; size_t n;
        if (net_ch[CH_KEYS].p) {
            memcpy(now_keys, net_ch[CH_KEYS].p, sizeof now_keys);
            if (memcmp(now_keys, sent, sizeof sent)) {
                int st = net_http("POST", "/core/keys", now_keys, sizeof now_keys, NET_SEND_S, &r, &n, false);
                free(r);
                if (st == 200) { memcpy(sent, now_keys, sizeof sent); net_ok(); backoff = 100; }
                else { net_failed(st); net_wait(&backoff); }
            }
        }
        double t = now();
        uint64_t seq = __atomic_load_n(&frames_seq, __ATOMIC_RELAXED);
        if (seq != sent_seq && t - state_at >= NET_STATE_MS / 1000.0 && seq) {
            int st = net_http("POST", "/core/state", &seq, sizeof seq, NET_SEND_S, &r, &n, false);
            free(r);
            state_at = t;
            if (st == 200) sent_seq = seq;
        }
    }
    return NET_THREAD_RET;
}

/* The newest `want` slots of the ring (all of it when `want` is 0 or more), as the server's
 * /core/frames takes them: ring size, slot size, count, then each slot's index and bytes. Each
 * slot is copied under its own seq (0 while the core writes it) and left out when it changed. */
static uint8_t *net_gather_frames(uint32_t want, size_t *outn) {
    net_mutex_lock(&net_ring_lock);
    uint8_t *ring = net_ch[CH_FRAMES].p;
    size_t slot = ring ? frames_slot : 0;
    uint32_t order[RING], count = 0;
    uint64_t seq[RING];
    *outn = 0;
    if (slot) {
        for (uint32_t i = 0; i < RING; i++) {
            uint64_t s = __atomic_load_n((uint64_t *)(ring + sizeof(struct frames_header) + i * slot), __ATOMIC_ACQUIRE);
            if (s) { order[count] = i; seq[count] = s; count++; }
        }
        for (uint32_t a = 1; a < count; a++)  /* newest first */
            for (uint32_t b = a; b > 0 && seq[b] > seq[b - 1]; b--) {
                uint64_t ts = seq[b]; seq[b] = seq[b - 1]; seq[b - 1] = ts;
                uint32_t to = order[b]; order[b] = order[b - 1]; order[b - 1] = to;
            }
        if (want && want < count) count = want;
    }
    size_t each = 4 + slot;
    uint8_t *buf = malloc(12 + count * each);
    if (!buf) { net_mutex_unlock(&net_ring_lock); return NULL; }
    uint32_t head[3] = { slot ? RING : 1, slot ? (uint32_t)slot : (uint32_t)sizeof(struct slot_header) + 1, 0 };
    uint8_t *w = buf + 12;
    for (uint32_t k = 0; k < count; k++) {
        const uint8_t *src = ring + sizeof(struct frames_header) + (size_t)order[k] * slot;
        memcpy(w, &order[k], 4);
        memcpy(w + 4, src, slot);
        if (__atomic_load_n((const uint64_t *)src, __ATOMIC_ACQUIRE) != seq[k]) continue;  /* written over meanwhile */
        w += each; head[2]++;
    }
    net_mutex_unlock(&net_ring_lock);
    memcpy(buf, head, 12);
    *outn = (size_t)(w - buf);
    return buf;
}

static NET_THREAD_FN net_frames(void *arg) {
    (void)arg;
    uint32_t done = 0;
    unsigned backoff = 100;
    while (!net_stop_now) {
        net_sleep_ms(2);
        uint32_t id = __atomic_load_n(&net_want_id, __ATOMIC_ACQUIRE);
        if (!id || id == done) continue;
        size_t n;
        uint8_t *body = net_gather_frames(net_want_n, &n);
        if (!body) continue;
        char path[64];
        snprintf(path, sizeof path, "/core/frames?id=%u", id);
        uint8_t *r; size_t rn;
        int st = net_http("POST", path, body, n, NET_SEND_S, &r, &rn, false);
        free(r); free(body);
        if (st == 200) { done = id; net_ok(); backoff = 100; }
        else { net_failed(st); net_wait(&backoff); }
    }
    return NET_THREAD_RET;
}

static void net_spawn(NET_THREAD_FN (*fn)(void *)) {
#ifdef _WIN32
    net_threads[net_thread_n++] = CreateThread(NULL, 0, (LPTHREAD_START_ROUTINE)fn, NULL, 0, NULL);
#else
    if (!pthread_create(&net_threads[net_thread_n], NULL, fn, NULL)) net_thread_n++;
#endif
}

/* --- what the core's other code calls -------------------------------------------------------- */

/* A channel's memory: the shared file mapped, or in HTTP mode a buffer on the heap. */
static uint8_t *map_channel(int ch, const char *path, size_t len, bool *kept) {
    if (!net_on) return map_shared(path, len, kept);
    uint8_t *p = calloc(1, len);
    *kept = false;
    if (!p) return NULL;
    if (ch == CH_FRAMES) net_mutex_lock(&net_ring_lock);
    net_ch[ch].p = p; net_ch[ch].len = len;
    if (ch == CH_FRAMES) net_mutex_unlock(&net_ring_lock);
    return p;
}

static void unmap_channel(int ch, void *p, size_t len) {
    if (!net_on) { unmap_shared(p, len); return; }
    if (ch == CH_FRAMES) net_mutex_lock(&net_ring_lock);
    if (net_ch[ch].p == p) net_ch[ch].p = NULL;
    free(p);
    if (ch == CH_FRAMES) net_mutex_unlock(&net_ring_lock);
}

/* In HTTP mode, the place of read_overlay_file: the overlay the down thread read, taken once a
 * frame; false while none has come. The server's live word is put into the header here. */
static bool net_overlay_take(void) {
    if (net_mutex_trylock(&net_lock)) return overlay_len > 0;
    if (net_ov_next) {
        free(overlay_map);
        overlay_map = net_ov_next; overlay_len = net_ov_next_len; net_ov_next = NULL;
        if (pace_now) pace_now->flags |= PACE_REMAP;
    }
    if (net_live_new && overlay_len >= sizeof(struct overlay_header)
        && ((struct overlay_header *)overlay_map)->version == net_live_ver) {
        ((struct overlay_header *)overlay_map)->morph = net_live_word;
        net_live_new = false;
    }
    net_mutex_unlock(&net_lock);
    return overlay_len > 0;
}

/* What a thread raised since the last call (NET_EV_*), or 0. */
static int net_take_event(void) {
    int e = net_event;
    net_event = NET_EV_NONE;
    return e;
}

/* The server named by `url` ("http://host:port"): false for what this core cannot speak. */
static bool net_parse_url(const char *url) {
    if (strncmp(url, "http://", 7)) {
        fprintf(stderr, "[palimpsest] the server address %s must start with http:// (https is not spoken yet)\n", url);
        return false;
    }
    const char *h = url + 7;
    size_t hl = strcspn(h, ":/");
    if (!hl || hl >= sizeof net_host) return false;
    memcpy(net_host, h, hl); net_host[hl] = 0;
    if (h[hl] == ':') snprintf(net_port, sizeof net_port, "%d", atoi(h + hl + 1));
    else snprintf(net_port, sizeof net_port, "80");
    return true;
}

/* The menu's choice, when the frontend has the option: "auto" (the configuration decides),
 * "files", or a server address. */
static void net_menu_choice(char *out, size_t n) {
    const char *v = wrapper_option("palimpsest_server");
    snprintf(out, n, "auto");
    if (v && *v) snprintf(out, n, "%s", v);
}

/* The menu's option "Palimpsest server" (a list of values, never free text): auto (the
 * environment or palimpsest.cfg decide), files (this machine's files), this machine's usual
 * address, and the `server=` lines of palimpsest.cfg. Declared before the real core registers its
 * options (core_options.h calls this). */
static void net_declare_option(void) {
    static char values[10][256];
    static const char *list[11];
    net_cfg_servers();
    int n = 0;
    const char *fixed[] = { "auto", "files", "http://127.0.0.1:4406" };
    for (int i = 0; i < 3; i++) { snprintf(values[n], sizeof values[n], "%s", fixed[i]); list[n] = values[n]; n++; }
    for (int i = 0; i < net_server_n && n < 10; i++) {
        bool dup = false;
        for (int j = 0; j < n; j++) dup |= !strcmp(values[j], net_servers[i]);
        if (dup) continue;
        snprintf(values[n], sizeof values[n], "%s", net_servers[i]); list[n] = values[n]; n++;
    }
    list[n] = NULL;
    wrapper_option_add("palimpsest_server", "Palimpsest server",
                       "auto: PALIMPSEST_SERVER or palimpsest.cfg; files: this machine's files; or a server's address",
                       "auto", list);
}

/* Decide the transport and start its threads, before the channels are opened. A configuration
 * the core cannot use leaves the files in charge and raises an event (NET_EV_REFUSED). */
static void net_setup(void) {
    static bool done;
    if (done) return;
    done = true;
    net_cfg_load();
    net_cfg_servers();
    char transport[16] = "", server[300] = "", menu[300];
    net_cfg("transport", transport, sizeof transport);
    net_cfg("server", server, sizeof server);
    net_menu_choice(menu, sizeof menu);
    fprintf(stderr, "[palimpsest] menu option Palimpsest server: %s\n", menu);
    /* The menu wins over the file, unless the environment forces a transport. */
    if (!strcmp(transport, "files")) return;
    if (strcmp(menu, "auto")) snprintf(server, sizeof server, "%s", menu);
    if (!strcmp(server, "files") || (!*server) || !strcmp(transport, "files")) return;
    if (!net_parse_url(server)) { net_event = NET_EV_REFUSED; return; }
    net_cfg("token", net_token, sizeof net_token);
    snprintf(net_sid, sizeof net_sid, "%08x%08x", (unsigned)(now() * 1000), (unsigned)(uintptr_t)&net_sid);
#ifdef _WIN32
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
    net_mutex_init(&net_lock);
    net_mutex_init(&net_ring_lock);
    net_last_ok = now();
    net_on = true;
    net_spawn(net_down);
    net_spawn(net_up);
    net_spawn(net_frames);
    fprintf(stderr, "[palimpsest] files over HTTP: %s:%s\n", net_host, net_port);
}

static void net_stop(void) {
    if (!net_on) return;
    net_stop_now = 1;
    net_fd_t fd = net_down_fd;
    if (fd != NET_BAD) {
#ifdef _WIN32
        shutdown(fd, SD_BOTH);
#else
        shutdown(fd, SHUT_RDWR);
#endif
    }
    for (int i = 0; i < net_thread_n; i++) {
#ifdef _WIN32
        WaitForSingleObject(net_threads[i], INFINITE);
        CloseHandle(net_threads[i]);
#else
        pthread_join(net_threads[i], NULL);
#endif
    }
    net_thread_n = 0;
    net_on = false;
}
