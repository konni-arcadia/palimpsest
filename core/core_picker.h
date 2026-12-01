/* SPDX-License-Identifier: AGPL-3.0-only */
/*
 * Which real core runs inside the wrapper, when the player gave none.
 *
 * RetroArch asks a core for its extensions before it knows the game, so the wrapper reports
 * the extensions of every installed core, and chooses the real core only when the game arrives
 * (retro_load_game). In order:
 *   1. PALIMPSEST_CORE (handled by palimpsest_core.c, not here);
 *   2. the mapping file, palimpsest-cores.txt (PALIMPSEST_CORES_MAP, beside the wrapper, or in
 *      RetroArch's own folder): lines "ext:chd = mednafen_saturn", "system:sega_saturn = ...",
 *      "path:Saturn = ..." (a part of the full path), "name:Tengai = ..." (a part of the file's
 *      name), first match wins; the core is a name or a path;
 *   3. the installed cores whose RetroArch info file lists the game's extension;
 *   4. when they are of several systems (a .cue, a .chd), the system the disc itself says it is
 *      (a few bytes at the start of the disc), then the usual core of that system.
 * Installed: a `<name>_libretro.<dylib|so|dll>` in the wrapper's folder, PALIMPSEST_CORES or
 * RetroArch's cores folder, with its `<name>_libretro.info` in PALIMPSEST_INFO, `../info` or
 * `info` of the wrapper's folder, or RetroArch's info folder.
 */

#include <sys/stat.h>
#ifndef _WIN32
#include <dirent.h>
#else
#define strcasecmp _stricmp
#endif

#define PICK_MAX 256
#define PICK_SNIFF 1048576   /* bytes read at the start of each file of a disc */

struct inner_core {
    char name[64];          /* "mednafen_saturn" */
    char lib[1024];         /* the library's path */
    char exts[512];         /* "ccd|chd|cue|toc|m3u" */
    char sys[48];           /* RetroArch's systemid: "sega_saturn" */
};
static struct inner_core inner_cores[PICK_MAX];
static int inner_n;
static bool inner_scanned;
static char union_exts[8192];
static char self_dir[1024], ra_dir[1024];
static char pick_error[512];

#ifdef _WIN32
#define LIB_EXT ".dll"
#elif defined(__APPLE__)
#define LIB_EXT ".dylib"
#else
#define LIB_EXT ".so"
#endif

static bool is_file(const char *p) {
    struct stat st;
    return !stat(p, &st) && (st.st_mode & S_IFMT) == S_IFREG;
}

static bool contains_ci(const char *s, const char *needle) {
    size_t n = strlen(needle);
    if (!n) return false;
    for (; *s; s++) if (!strncasecmp(s, needle, n)) return true;
    return false;
}

/* This library's own folder: where the real cores are kept beside it. */
static void find_dirs(void) {
    if (*self_dir) return;
    char self[1024] = "";
#ifdef _WIN32
    HMODULE m;
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCSTR)&find_dirs, &m)) GetModuleFileNameA(m, self, sizeof self);
    const char *home = getenv("APPDATA");
    if (home) snprintf(ra_dir, sizeof ra_dir, "%s/RetroArch", home);
#else
    Dl_info di;
    if (dladdr((void *)&find_dirs, &di) && di.dli_fname) snprintf(self, sizeof self, "%s", di.dli_fname);
    const char *home = getenv("HOME");
#ifdef __APPLE__
    if (home) snprintf(ra_dir, sizeof ra_dir, "%s/Library/Application Support/RetroArch", home);
#else
    const char *xdg = getenv("XDG_CONFIG_HOME");
    if (xdg && *xdg) snprintf(ra_dir, sizeof ra_dir, "%s/retroarch", xdg);
    else if (home) snprintf(ra_dir, sizeof ra_dir, "%s/.config/retroarch", home);
#endif
#endif
    for (char *c = self; *c; c++) if (*c == '\\') *c = '/';
    char *slash = strrchr(self, '/');
    if (slash) *slash = 0;
    else snprintf(self, sizeof self, ".");
    snprintf(self_dir, sizeof self_dir, "%s", self);
}

/* The value of `key = "value"` in a RetroArch info file's text. */
static bool info_value(const char *text, const char *key, char *out, size_t n) {
    size_t kn = strlen(key);
    for (const char *l = text; l && *l; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : NULL) {
        if (strncmp(l, key, kn)) continue;
        const char *p = l + kn;
        while (*p == ' ' || *p == '\t') p++;
        if (*p != '=') continue;
        p++;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '"') p++;
        size_t i = 0;
        while (*p && *p != '"' && *p != '\n' && *p != '\r' && i + 1 < n) out[i++] = *p++;
        out[i] = 0;
        return true;
    }
    return false;
}

static char *read_text(const char *path, size_t max) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *s = malloc(max + 1);
    size_t got = s ? fread(s, 1, max, f) : 0;
    fclose(f);
    if (!s) return NULL;
    s[got] = 0;
    return s;
}

/* Folders to look in, in order, `NULL` ending the list. */
static void core_dirs(char dirs[4][1024]) {
    const char *env = getenv("PALIMPSEST_CORES");
    snprintf(dirs[0], 1024, "%s", env ? env : "");
    snprintf(dirs[1], 1024, "%s", self_dir);
    snprintf(dirs[2], 1024, "%s", *ra_dir ? ra_dir : "");
    if (*ra_dir) snprintf(dirs[2], 1024, "%s/cores", ra_dir);
    dirs[3][0] = 0;
}

static void info_dirs(char dirs[5][1024]) {
    const char *env = getenv("PALIMPSEST_INFO");
    snprintf(dirs[0], 1024, "%s", env ? env : "");
    snprintf(dirs[1], 1024, "%s/../info", self_dir);
    snprintf(dirs[2], 1024, "%s/info", self_dir);
    snprintf(dirs[3], 1024, "%s", *ra_dir ? ra_dir : "");
    if (*ra_dir) snprintf(dirs[3], 1024, "%s/info", ra_dir);
    dirs[4][0] = 0;
}

static int by_core_name(const void *a, const void *b) {
    return strcmp(((const struct inner_core *)a)->name, ((const struct inner_core *)b)->name);
}

static void add_core(const char *dir, const char *file, const char (*infos)[1024], int info_n) {
    size_t fl = strlen(file), el = strlen("_libretro" LIB_EXT);
    if (fl <= el || strcmp(file + fl - el, "_libretro" LIB_EXT) || fl - el >= sizeof inner_cores[0].name) return;
    if (inner_n >= PICK_MAX) return;
    struct inner_core *c = &inner_cores[inner_n];
    memset(c, 0, sizeof *c);
    memcpy(c->name, file, fl - el);
    if (!strncmp(c->name, "palimpsest", 10) || !strncmp(c->name, "crt_bridge", 10) || !strncmp(c->name, "groovy", 6)) return;
    for (int i = 0; i < inner_n; i++) if (!strcmp(inner_cores[i].name, c->name)) return;  /* the first folder wins */
    for (int i = 0; i < info_n; i++) {
        char p[1100];
        snprintf(p, sizeof p, "%s/%s_libretro.info", infos[i], c->name);
        char *text = read_text(p, 65536);
        if (!text) continue;
        info_value(text, "supported_extensions", c->exts, sizeof c->exts);
        info_value(text, "systemid", c->sys, sizeof c->sys);
        free(text);
        break;
    }
    if (!*c->exts) return;  /* with no info file, its extensions are not known */
    snprintf(c->lib, sizeof c->lib, "%s/%s", dir, file);
    inner_n++;
}

static void list_dir(const char *dir, const char (*infos)[1024], int info_n) {
    if (!*dir) return;
#ifdef _WIN32
    char pat[1100];
    WIN32_FIND_DATAA fd;
    snprintf(pat, sizeof pat, "%s/*", dir);
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do add_core(dir, fd.cFileName, infos, info_n); while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(dir);
    if (!d) return;
    for (struct dirent *e; (e = readdir(d));) add_core(dir, e->d_name, infos, info_n);
    closedir(d);
#endif
}

/* The installed cores, and the extensions of all of them. */
static void scan_cores(void) {
    if (inner_scanned) return;
    inner_scanned = true;
    find_dirs();
    char cd[4][1024], id[5][1024];
    core_dirs(cd);
    info_dirs(id);
    for (int i = 0; i < 3; i++) list_dir(cd[i], (const char (*)[1024])id, 5);  /* an empty one is skipped */
    fprintf(stderr, "[palimpsest] looked in %s (cores) and %s (info): %d cores\n", self_dir, ra_dir, inner_n);
    qsort(inner_cores, (size_t)inner_n, sizeof inner_cores[0], by_core_name);
    union_exts[0] = 0;
    for (int i = 0; i < inner_n; i++) {
        char list[512];
        snprintf(list, sizeof list, "%s", inner_cores[i].exts);
        for (char *ext = strtok(list, "|"); ext; ext = strtok(NULL, "|")) {
            char key[64];
            snprintf(key, sizeof key, "|%s|", ext);
            char all[8200];
            snprintf(all, sizeof all, "|%s|", union_exts);
            if (strstr(all, key) || strlen(union_exts) + strlen(ext) + 2 >= sizeof union_exts) continue;
            if (*union_exts) strcat(union_exts, "|");
            strcat(union_exts, ext);
        }
    }
}

/* The game's extension, lower case, from a path that may be `archive.zip#inner.ext`. */
static void path_ext(const char *path, char *ext, size_t n) {
    const char *hash = strrchr(path, '#');
    const char *p = hash ? hash + 1 : path;
    const char *dot = strrchr(p, '.');
    size_t i = 0;
    if (dot && !strpbrk(dot, "/\\"))
        for (dot++; *dot && i + 1 < n; dot++) ext[i++] = (char)tolower((unsigned char)*dot);
    ext[i] = 0;
}

static bool ext_listed(const char *list, const char *ext) {
    size_t n = strlen(ext);
    if (!n) return false;
    for (const char *p = list; *p;) {
        const char *end = strchr(p, '|');
        size_t len = end ? (size_t)(end - p) : strlen(p);
        if (len == n && !strncasecmp(p, ext, n)) return true;
        if (!end) break;
        p = end + 1;
    }
    return false;
}

static const struct inner_core *core_by_name(const char *name) {
    char base[64];
    snprintf(base, sizeof base, "%s", name);
    char *tail = strstr(base, "_libretro");
    if (tail) *tail = 0;
    for (int i = 0; i < inner_n; i++) if (!strcasecmp(inner_cores[i].name, base)) return &inner_cores[i];
    return NULL;
}

/* What a disc says it is: signatures in the first bytes of its files (a cue's, an m3u's first
 * entry, an iso or bin itself), the same wherever the disc's sectors start in them. */
static const struct { const char *text; const char *sys; } signatures[] = {
    {"SEGA SEGASATURN", "sega_saturn"},
    {"PC Engine CD-ROM SYSTEM", "pc_engine"},
    {"PC-FX:Hu_CD-ROM", "pc_fx"},
    {"SEGADISCSYSTEM", "mega_drive"},
    {"PLAYSTATION", "playstation"},
};

static bool find_bytes(const uint8_t *buf, size_t len, const char *needle) {
    size_t n = strlen(needle);
    for (size_t i = 0; i + n <= len; i++) {
        const uint8_t *at = memchr(buf + i, (unsigned char)needle[0], len - i - n + 1);
        if (!at) return false;
        i = (size_t)(at - buf);
        if (!memcmp(at, needle, n)) return true;
    }
    return false;
}

static const char *sniff_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    uint8_t *buf = malloc(PICK_SNIFF);
    size_t got = buf ? fread(buf, 1, PICK_SNIFF, f) : 0;
    fclose(f);
    const char *sys = NULL;
    for (size_t i = 0; buf && i < sizeof signatures / sizeof *signatures && !sys; i++)
        if (find_bytes(buf, got, signatures[i].text)) sys = signatures[i].sys;
    free(buf);
    return sys;
}

/* `rel` next to the file `from`. */
static void sibling(const char *from, const char *rel, char *out, size_t n) {
    if (rel[0] == '/' || (rel[0] && rel[1] == ':')) { snprintf(out, n, "%s", rel); return; }
    snprintf(out, n, "%s", from);
    char *s = strrchr(out, '/');
    char *b = strrchr(out, '\\');
    if (b > s) s = b;
    snprintf(s ? s + 1 : out, s ? n - (size_t)(s + 1 - out) : n, "%s", rel);
}

static const char *sniff_system(const char *path, int depth) {
    char ext[16];
    path_ext(path, ext, sizeof ext);
    char other[1100];
    if (!strcmp(ext, "cue")) {
        char *text = read_text(path, 65536);
        const char *sys = NULL;
        int seen = 0;
        for (const char *l = text; l && *l && !sys && seen < 3; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : NULL) {
            while (*l == ' ' || *l == '\t') l++;
            if (strncasecmp(l, "FILE", 4)) continue;
            const char *q = strchr(l, '"'), *e = q ? strchr(q + 1, '"') : NULL;
            if (!e) continue;
            char name[512];
            snprintf(name, sizeof name, "%.*s", (int)(e - q - 1), q + 1);
            const char *nl = strchr(e, '\n');  /* the track of this file: audio has nothing to read */
            const char *track = nl ? strstr(nl, "TRACK") : NULL;
            const char *track_end = track ? strchr(track, '\n') : NULL;
            bool audio = track && track_end && find_bytes((const uint8_t *)track, (size_t)(track_end - track), "AUDIO");
            if (audio) continue;
            sibling(path, name, other, sizeof other);
            sys = sniff_file(other);
            seen++;
        }
        free(text);
        return sys;
    }
    if (!strcmp(ext, "m3u") && depth < 2) {
        char *text = read_text(path, 65536);
        const char *sys = NULL;
        for (const char *l = text; l && *l && !sys; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : NULL) {
            if (*l == '#' || *l == '\n' || *l == '\r') continue;
            char name[512];
            snprintf(name, sizeof name, "%.*s", (int)strcspn(l, "\r\n"), l);
            sibling(path, name, other, sizeof other);
            sys = sniff_system(other, depth + 1);
            break;
        }
        free(text);
        return sys;
    }
    if (!strcmp(ext, "ccd")) {  /* the image is its sibling */
        snprintf(other, sizeof other, "%s", path);
        char *dot = strrchr(other, '.');
        if (dot) { strcpy(dot, ".img"); return sniff_file(other); }
    }
    if (!strcmp(ext, "chd")) return NULL;  /* compressed: nothing to read without unpacking it */
    return sniff_file(path);
}

/* The usual core of each system when several are installed, first the one played most. */
static const char *const preferred[] = {
    "snes9x", "bsnes", "mednafen_pce", "mednafen_pce_fast", "mednafen_saturn", "mednafen_psx",
    "genesis_plus_gx", "picodrive", "gambatte", "mgba", "mesen", NULL };

static int rank_of(const struct inner_core *c) {
    int i = 0;
    for (; preferred[i]; i++) if (!strcmp(preferred[i], c->name)) return i;
    return 100 + i;
}

static const struct inner_core *best_of(const struct inner_core *const *c, int n) {
    const struct inner_core *best = NULL;
    for (int i = 0; i < n; i++) if (!best || rank_of(c[i]) < rank_of(best)) best = c[i];
    return best;
}

/* The mapping file's choice, or NULL. */
static const struct inner_core *mapped_core(const char *path, const char *ext, const char *sys, bool *broken) {
    char file[1100] = "";
    const char *env = getenv("PALIMPSEST_CORES_MAP");
    if (env && *env) snprintf(file, sizeof file, "%s", env);
    else {
        snprintf(file, sizeof file, "%s/palimpsest-cores.txt", self_dir);
        if (!is_file(file) && *ra_dir) snprintf(file, sizeof file, "%s/palimpsest-cores.txt", ra_dir);
    }
    char *text = read_text(file, 65536);
    if (!text) return NULL;
    const char *base = path;
    for (const char *c = path; *c; c++) if (*c == '/' || *c == '\\') base = c + 1;
    const struct inner_core *found = NULL;
    for (char *l = text, *next; l && *l && !found; l = next) {
        next = strchr(l, '\n');
        if (next) *next++ = 0;
        while (*l == ' ' || *l == '\t') l++;
        char *eq = strchr(l, '=');
        if (*l == '#' || !eq) continue;
        *eq = 0;
        char *key = l, *val = eq + 1;
        for (char *e = key + strlen(key); e > key && (e[-1] == ' ' || e[-1] == '\t'); ) *--e = 0;
        while (*val == ' ' || *val == '\t') val++;
        for (char *e = val + strlen(val); e > val && strchr(" \t\r", e[-1]); ) *--e = 0;
        char *colon = strchr(key, ':');
        if (!colon) continue;
        *colon++ = 0;
        bool hit = (!strcmp(key, "ext") && !strcasecmp(colon, ext)) ||
                   (!strcmp(key, "system") && sys && !strcasecmp(colon, sys)) ||
                   (!strcmp(key, "path") && contains_ci(path, colon)) ||
                   (!strcmp(key, "name") && contains_ci(base, colon));
        if (!hit) continue;
        found = core_by_name(val);
        if (!found) {
            static struct inner_core by_path;  /* a library given by its path */
            if (is_file(val)) {
                memset(&by_path, 0, sizeof by_path);
                snprintf(by_path.name, sizeof by_path.name, "%s", val);
                snprintf(by_path.lib, sizeof by_path.lib, "%s", val);
                found = &by_path;
            } else {
                snprintf(pick_error, sizeof pick_error, "palimpsest-cores.txt names the core \"%s\", which is not installed", val);
                *broken = true;
                break;
            }
        }
    }
    free(text);
    return found;
}

/* The real core for a game: its library's path in `lib`, and why in `why`; false with
 * `pick_error` saying what to do when it cannot be told. */
static bool pick_core(const char *path, char *lib, size_t n, char *why, size_t wn) {
    scan_cores();
    char ext[16];
    path_ext(path, ext, sizeof ext);
    bool broken = false;
    const struct inner_core *c = mapped_core(path, ext, NULL, &broken);
    if (broken) return false;
    if (c) { snprintf(lib, n, "%s", c->lib); snprintf(why, wn, "%s: chosen in palimpsest-cores.txt", c->name); return true; }
    const struct inner_core *cand[PICK_MAX];
    int cn = 0;
    for (int i = 0; i < inner_n; i++) if (ext_listed(inner_cores[i].exts, ext)) cand[cn++] = &inner_cores[i];
    if (!cn) {
        snprintf(pick_error, sizeof pick_error, "no installed core takes .%s files (cores looked for: %d)", ext, inner_n);
        return false;
    }
    bool one_system = true;
    for (int i = 1; i < cn; i++) if (strcmp(cand[i]->sys, cand[0]->sys)) one_system = false;
    const char *sys = one_system ? cand[0]->sys : NULL;
    if (!one_system) {
        sys = sniff_system(path, 0);
        if (sys) {
            int m = 0;
            for (int i = 0; i < cn; i++) if (!strcmp(cand[i]->sys, sys)) cand[m++] = cand[i];
            if (!m) {
                snprintf(pick_error, sizeof pick_error, "this is a %s disc but no installed core takes it", sys);
                return false;
            }
            cn = m;
        } else {
            snprintf(pick_error, sizeof pick_error,
                     "cannot tell which system this .%s is from: add a line such as \"ext:%s = %s\" to palimpsest-cores.txt",
                     ext, ext, cand[0]->name);
            return false;
        }
        c = mapped_core(path, ext, sys, &broken);
        if (broken) return false;
        if (c) { snprintf(lib, n, "%s", c->lib); snprintf(why, wn, "%s: chosen in palimpsest-cores.txt for %s", c->name, sys); return true; }
    }
    c = best_of((const struct inner_core *const *)cand, cn);
    snprintf(lib, n, "%s", c->lib);
    if (one_system) snprintf(why, wn, "%s: takes .%s%s", c->name, ext, cn > 1 ? " (the usual one of several)" : "");
    else snprintf(why, wn, "%s: the disc says %s%s", c->name, sys, cn > 1 ? " (the usual one of several)" : "");
    return true;
}

/* What RetroArch asks before it knows the game: every installed core's extensions. */
static void union_system_info(struct retro_system_info *i) {
    scan_cores();
    i->library_name = "Palimpsest";
    i->library_version = "1";
    i->valid_extensions = union_exts;
    i->need_fullpath = true;   /* the wrapper reads the file itself for a core that wants its data */
    i->block_extract = false;
}
