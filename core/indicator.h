/* SPDX-License-Identifier: AGPL-3.0-only */
/* The in-game indicator: a small parchment scroll in a corner of the screen, drawn by the core
 * over every frame, in our own pixel art (12 by 11 pixels at the game's resolution).
 *
 * The server tells what it is doing in the overlay header's last word, flipped in place on every
 * change (prototype's overlay.py, `Overlay`); the core reads it on every frame and decides the
 * animations and how long each lasts by itself:
 *   bit 4     automatic mode: the scroll stays open in the corner, unrolled when it is switched on
 *             and rolled up when it is switched off;
 *   bit 64    a translation is being made: a quill writes on the scroll;
 *   bit 128   automatic mode saw text and waits for it to be finished: one blinking dot of ink;
 *   bits 8-11 the latest event (IND_*), bits 12-15 its count: a new count plays the event (a
 *             seal for the translation's source, nothing found, a warning, an error and its word);
 *   bits 16-18 the language of the error words (IND_LANG_*);
 *   bits 19-23 how many translations are being asked at once (the server's translations in
 *             flight): a drop of ink each beside the scroll, on the side away from the screen's
 *             edge, up to IND_DOTS; past that a gauge of the same size, filled to n of 16;
 *   bits 24-30 the server's heartbeat, counted on every second: three seconds without a beat grey
 *             the scroll out (the server is gone, or was never there: an overlay file left by a
 *             server that stopped says what it said then, a quill writing for ever);
 *   bit 31    the voice subtitles are on: a speech bubble at the scroll's
 *             foot, or alone in the corner; switched off, the bubble crossed out for a while.
 * Errors carry a short word in the player's language; warnings are an icon alone. When the
 * gamepad's Palimpsest button is chosen (pad.h), its name shows beside the scroll for a while.
 *
 * The scroll sits at the top right, 4 pixels from the edges, or in the first other corner (top
 * left, bottom right, bottom left) that no box of the translation shown covers. At most a few
 * hundred pixels are written per frame. */

enum {
    IND_NONE, IND_SEAL_MEMORY, IND_SEAL_LOCAL, IND_SEAL_API, IND_SEAL_OFFLINE, IND_NOTHING,
    IND_WARN_WAIT, IND_WARN_BUDGET, IND_ERR_KEY, IND_ERR_NET, IND_ERR_SLOW, IND_ERR_BUSY, IND_ERR_FAIL,
    IND_RETRANSLATE, IND_BAD, IND_ERR_VOICE, IND_EVENTS
};  /* IND_ERR_VOICE: the spoken translation failed */
enum { IND_LANG_EN, IND_LANG_FR, IND_LANG_ES, IND_LANG_DE, IND_LANG_IT, IND_LANG_PT, IND_LANGS };

#define IND_W 12         /* the icon's size */
#define IND_H 11
#define IND_MARGIN 4     /* pixels from the screen's edges */
#define IND_LOST 180     /* frames without a heartbeat before the server counts as gone */
#define IND_SEAL 120     /* frames a seal, a warning stays */
#define IND_ERROR 240    /* frames an error stays */
#define IND_BUTTON 300   /* frames the button's name stays, once chosen */
#define IND_DOTS 3       /* translations in flight shown as drops of ink; a gauge past that */
#define IND_FLIGHT_W (IND_DOTS * 5 - 1)  /* the drops' (and the gauge's) width, a pixel apart */
#define IND_FLIGHT_MOST 16  /* the gauge is full at this many */

static struct {
    bool auto_on, auto_known, busy, watch, seq_known, beat_known, beat_moved;
    bool voice, voice_known;  /* the voice subtitles are on */
    unsigned voice_age;       /* frames since they were switched on or off */
    bool paused;          /* the game is paused by the core: a ribbon marks the page */
    unsigned tick;        /* frames drawn */
    unsigned toggle_age;  /* frames since automatic mode changed, for the unroll or roll-up */
    unsigned busy_age;    /* frames since the quill began to write */
    unsigned event, event_age, seq, lang, beat, beat_still;
    unsigned flight;      /* translations being asked at once */
} ind = {.toggle_age = 1000, .event_age = 1000, .voice_age = 1000};

/* The header's last word, read on every frame. */
static void indicator_read(uint32_t word) {
    bool on = word & 4, busy = word & 64;
    if (ind.auto_known && on != ind.auto_on) ind.toggle_age = 0;
    ind.auto_on = on; ind.auto_known = true;
    if (busy && !ind.busy) ind.busy_age = 0;
    ind.busy = busy;
    ind.watch = word & 128;
    unsigned seq = word >> 12 & 15, event = word >> 8 & 15;
    if (ind.seq_known && seq != ind.seq && event && event < IND_EVENTS) { ind.event = event; ind.event_age = 0; }
    ind.seq = seq; ind.seq_known = true;
    ind.lang = word >> 16 & 7;
    ind.flight = word >> 19 & 31;
    bool voice = word >> 31;
    if (ind.voice_known && voice != ind.voice) ind.voice_age = 0;
    ind.voice = voice; ind.voice_known = true;
    unsigned beat = word >> 24 & 127;
    if (!ind.beat_known) ind.beat_known = true;
    else if (beat != ind.beat) { ind.beat_moved = true; ind.beat_still = 0; }
    ind.beat = beat;
}

/* An event the core makes itself (a chord of the gamepad). */
static inline void indicator_event(unsigned event) { ind.event = event; ind.event_age = 0; }

/* --- drawing ------------------------------------------------------------------------------- */

static struct { uint8_t *buf; size_t pitch; unsigned w, h; int x0, y0; } ip;

static const uint8_t IND_PAL[][3] = {
    ['k'] = {0, 0, 0}, ['p'] = {242, 227, 184}, ['P'] = {201, 168, 104}, ['i'] = {42, 35, 64},
    ['q'] = {255, 255, 255}, ['Q'] = {184, 184, 208}, ['r'] = {224, 72, 72}, ['R'] = {138, 28, 36},
    ['a'] = {240, 176, 48}, ['A'] = {160, 106, 16}, ['w'] = {58, 42, 16},
    ['g'] = {200, 200, 208}, ['G'] = {140, 140, 152}, ['h'] = {92, 92, 108}, ['b'] = {16, 16, 48},
};
static const uint8_t IND_SEALS[4][2][3] = {  /* memory, local model, API, offline: light, dark */
    {{232, 176, 48}, {168, 112, 16}}, {{60, 192, 106}, {29, 122, 64}},
    {{111, 125, 255}, {58, 68, 184}}, {{160, 160, 176}, {96, 96, 112}},
};

static void ind_put(int x, int y, const uint8_t rgb[3]) {
    x += ip.x0; y += ip.y0;
    if (x < 0 || y < 0 || (unsigned)x >= ip.w || (unsigned)y >= ip.h) return;
    frost_pack(pixel_format, ip.buf + (size_t)y * ip.pitch, (unsigned)x, rgb);
}

/* Rows of palette letters ('.' left as it is); `grey` draws the parchment and ink in greys. */
static void ind_blit(const char *const *rows, int n, int x0, int y0, bool grey) {
    for (int y = 0; y < n; y++)
        for (int x = 0; rows[y][x]; x++) {
            char c = rows[y][x];
            if (c == '.') continue;
            if (grey) c = c == 'p' ? 'g' : c == 'P' ? 'G' : c == 'i' ? 'h' : c;
            ind_put(x0 + x, y0 + y, IND_PAL[(unsigned char)c]);
        }
}

/* The open scroll, with `inner` rows of room (0 rolled up, 5 open), its top at row 2. */
static void ind_scroll(int inner, bool grey) {
    static const char *const EDGE[2] = {".kkkkkkk.", "kPPPPPPPk"}, *const ROOM[1] = {".kpppppk."};
    static const char *const FOOT[2] = {"kPPPPPPPk", ".kkkkkkk."};
    int y = 2 + (5 - inner) / 2;
    ind_blit(EDGE, 2, 0, y, grey);
    for (int i = 0; i < inner; i++) ind_blit(ROOM, 1, 0, y + 2 + i, grey);
    ind_blit(FOOT, 2, 0, y + 2 + inner, grey);
}

static void ind_ink(int first, int second) {
    for (int x = 0; x < first; x++) ind_put(2 + x, 5, IND_PAL['i']);
    for (int x = 0; x < second; x++) ind_put(2 + x, 7, IND_PAL['i']);
}

static void ind_quill(int nx, int ny) {  /* the nib at (nx, ny) */
    static const char *const QUILL[6] = {"...kkk", "..kqqk", ".kqQk.", "kqQk..", "kQk...", "ik...."};
    ind_blit(QUILL, 6, nx, ny - 5, false);
}

/* The quill writing two lines, lifting, again: 9 steps of 7 frames. */
static void ind_writing(unsigned age) {
    static const uint8_t STEP[9][2] = {{1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0}, {5, 1}, {5, 2}, {5, 3}, {5, 3}};
    unsigned s = age / 7 % 9;
    ind_scroll(5, false);
    ind_ink(STEP[s][0], STEP[s][1]);
    int second = STEP[s][1];
    ind_quill(second ? 1 + second : 1 + STEP[s][0], (second ? 7 : 5) - (s == 8));
}

static void ind_seal(int kind, unsigned age) {
    static const char *const SEAL[4] = {".kkk.", "kssSk", "ksSSk", ".kkk."};
    static const int DROP[3] = {3, 5, 7};
    int y = DROP[age / 3 < 2 ? age / 3 : 2];
    ind_scroll(5, false);
    ind_ink(5, 3);
    for (int r = 0; r < 4; r++)
        for (int x = 0; x < 5; x++) {
            char c = SEAL[r][x];
            if (c == '.') continue;
            ind_put(7 + x, y + r, c == 'k' ? IND_PAL['k'] : IND_SEALS[kind][c == 'S']);
        }
}

/* --- the error words (and the cheat sheet's, sheet.h): a 5 by 7 font, two rows above for
 * accents, one below for a cedilla; capitals only ---------------------------------------------- */

enum { ACC_NONE, ACC_ACUTE, ACC_UMLAUT, ACC_GRAVE, ACC_CIRCUMFLEX, ACC_TILDE, ACC_CEDILLA };

static const char *const *ind_glyph(const char **s, int *accent) {
    static const char *const G[32][7] = {
        {".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"}, {"####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."},
        {".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."}, {"####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."},
        {"#####", "#....", "#....", "####.", "#....", "#....", "#####"}, {"#####", "#....", "#....", "####.", "#....", "#....", "#...."},
        {".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".###."}, {"#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"},
        {".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."}, {"..###", "...#.", "...#.", "...#.", "...#.", "#..#.", ".##.."},
        {"#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"}, {"#....", "#....", "#....", "#....", "#....", "#....", "#####"},
        {"#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"}, {"#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"},
        {".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."}, {"####.", "#...#", "#...#", "####.", "#....", "#....", "#...."},
        {".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"}, {"####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"},
        {".####", "#....", "#....", ".###.", "....#", "....#", "####."}, {"#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."},
        {"#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."}, {"#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."},
        {"#...#", "#...#", "#...#", "#...#", "#.#.#", "#.#.#", ".#.#."}, {"#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"},
        {"#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."}, {"#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"},
        {".....", ".....", ".....", ".....", ".....", ".....", "....."}, {".....", ".....", ".....", "#####", ".....", ".....", "....."},
        {"..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."}, {".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"},
        {"####.", "....#", "....#", ".###.", "....#", "....#", "####."}, {".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."},
    };
    static const char *const MORE[][7] = {  /* 0, 4 to 9, then / . , : ( ) ' */
        {".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."}, {"...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."},
        {"#####", "#....", "####.", "....#", "....#", "#...#", ".###."}, {".###.", "#....", "#....", "####.", "#...#", "#...#", ".###."},
        {"#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."}, {".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."},
        {".###.", "#...#", "#...#", ".####", "....#", "....#", ".###."}, {"....#", "...#.", "...#.", "..#..", ".#...", ".#...", "#...."},
        {".....", ".....", ".....", ".....", ".....", ".##..", ".##.."}, {".....", ".....", ".....", ".....", ".##..", "..#..", ".#..."},
        {".....", ".##..", ".##..", ".....", ".##..", ".##..", "....."}, {"...#.", "..#..", ".#...", ".#...", ".#...", "..#..", "...#."},
        {".#...", "..#..", "...#.", "...#.", "...#.", "..#..", ".#..."}, {"..#..", "..#..", ".#...", ".....", ".....", ".....", "....."},
    };
    static const char PUNCT[] = "/.,:()'";
    unsigned char c = (unsigned char)**s;
    *accent = ACC_NONE;
    (*s)++;
    if (c == 0xC3) {  /* the capitals with accents of Latin-1, in UTF-8 */
        unsigned char d = (unsigned char)**s;
        (*s)++;
        static const struct { unsigned char code; char base; int accent; } ACCENTED[] = {
            {0x80, 'A', ACC_GRAVE}, {0x81, 'A', ACC_ACUTE}, {0x82, 'A', ACC_CIRCUMFLEX}, {0x83, 'A', ACC_TILDE},
            {0x84, 'A', ACC_UMLAUT}, {0x87, 'C', ACC_CEDILLA}, {0x88, 'E', ACC_GRAVE}, {0x89, 'E', ACC_ACUTE},
            {0x8A, 'E', ACC_CIRCUMFLEX}, {0x8B, 'E', ACC_UMLAUT}, {0x8C, 'I', ACC_GRAVE}, {0x8D, 'I', ACC_ACUTE},
            {0x8E, 'I', ACC_CIRCUMFLEX}, {0x8F, 'I', ACC_UMLAUT}, {0x91, 'N', ACC_TILDE}, {0x92, 'O', ACC_GRAVE},
            {0x93, 'O', ACC_ACUTE}, {0x94, 'O', ACC_CIRCUMFLEX}, {0x95, 'O', ACC_TILDE}, {0x96, 'O', ACC_UMLAUT},
            {0x99, 'U', ACC_GRAVE}, {0x9A, 'U', ACC_ACUTE}, {0x9B, 'U', ACC_CIRCUMFLEX}, {0x9C, 'U', ACC_UMLAUT}};
        for (size_t i = 0; i < sizeof ACCENTED / sizeof *ACCENTED; i++)
            if (ACCENTED[i].code == d) { *accent = ACCENTED[i].accent; return G[ACCENTED[i].base - 'A']; }
        return G[26];
    }
    if (c >= 'A' && c <= 'Z') return G[c - 'A'];
    if (c >= '1' && c <= '3') return G[28 + c - '1'];
    if (c == '0') return MORE[0];
    if (c >= '4' && c <= '9') return MORE[1 + c - '4'];
    const char *p = c ? strchr(PUNCT, c) : NULL;
    if (p) return MORE[7 + (p - PUNCT)];
    return G[c == '-' ? 27 : c == '+' ? 31 : 26];
}

static const char *const IND_WORDS[IND_LANGS][6] = {  /* key, network, timeout, overloaded, other, voice */
    [IND_LANG_EN] = {"NO API KEY", "NETWORK", "TOO SLOW", "SERVER BUSY", "FAILED", "VOICE"},
    [IND_LANG_FR] = {"CLÉ API", "RÉSEAU", "TROP LENT", "SATURÉ", "ÉCHEC", "VOIX"},
    [IND_LANG_ES] = {"CLAVE API", "RED", "MUY LENTO", "SATURADO", "ERROR", "VOZ"},
    [IND_LANG_DE] = {"SCHLÜSSEL", "NETZWERK", "ZU LANGSAM", "ÜBERLASTET", "FEHLER", "STIMME"},
    [IND_LANG_IT] = {"CHIAVE API", "RETE", "LENTO", "OCCUPATO", "ERRORE", "VOCE"},
    [IND_LANG_PT] = {"CHAVE API", "REDE", "LENTO", "SOBRECARGA", "FALHA", "VOZ"},
};

static int ind_letters(const char *s) {
    int n = 0;
    for (; *s; s++) n += ((unsigned char)*s & 0xC0) != 0x80;
    return n;
}

static const char *ind_word(void) {
    unsigned lang = ind.lang < IND_LANGS ? ind.lang : IND_LANG_EN;
    return IND_WORDS[lang][ind.event == IND_ERR_VOICE ? 5 : ind.event - IND_ERR_KEY];
}

/* A letter's accent, its glyph's top row at `top`. */
static void ind_accent(int gx, int top, int accent, const uint8_t rgb[3]) {
    switch (accent) {
    case ACC_ACUTE: ind_put(gx + 2, top - 1, rgb); ind_put(gx + 3, top - 2, rgb); break;
    case ACC_GRAVE: ind_put(gx + 2, top - 1, rgb); ind_put(gx + 1, top - 2, rgb); break;
    case ACC_UMLAUT: ind_put(gx + 1, top - 1, rgb); ind_put(gx + 3, top - 1, rgb); break;
    case ACC_CIRCUMFLEX: ind_put(gx + 1, top - 1, rgb); ind_put(gx + 2, top - 2, rgb); ind_put(gx + 3, top - 1, rgb); break;
    case ACC_TILDE: ind_put(gx + 1, top - 1, rgb); ind_put(gx + 2, top - 2, rgb); ind_put(gx + 3, top - 1, rgb);
                    ind_put(gx + 4, top - 2, rgb); break;
    case ACC_CEDILLA: ind_put(gx + 2, top + 7, rgb); break;
    }
}

/* The word in white on a dark box, 10 pixels high, from x (relative to the icon). */
static void ind_message(const char *s, int x0) {
    int n = ind_letters(s);
    for (int y = 0; y < 10; y++)
        for (int x = 0; x < n * 6 + 3; x++) ind_put(x0 + x, 1 + y, IND_PAL['b']);
    for (int i = 0; *s; i++) {
        int accent;
        const char *const *g = ind_glyph(&s, &accent);
        int gx = x0 + 2 + i * 6;
        for (int y = 0; y < 7; y++)
            for (int x = 0; x < 5; x++)
                if (g[y][x] == '#') ind_put(gx + x, 3 + y, IND_PAL['q']);
        ind_accent(gx, 3, accent, IND_PAL['q']);
    }
}

/* --- the states ------------------------------------------------------------------------------ */

static void ind_error(unsigned age) {
    static const char *const B1[1] = {"r"}, *const B2[3] = {".r.", "rRr", ".r."};
    static const char *const B3[4] = {".rr.", "rRRr", "rRRr", ".rr."};
    ind_scroll(5, false);
    ind_ink(3, 0);
    unsigned s = age / 5;
    if (s == 0) ind_blit(B1, 1, 4, 6, false);
    else if (s == 1) ind_blit(B2, 3, 3, 5, false);
    else ind_blit(B3, 4, 2, 4, false);
}

static void ind_hourglass(unsigned age) {  /* light walls and amber sand: it reads on black too */
    static const char *const GLASS[9] = {"kkkkkkk", "kAAAAAk", "kQ...Qk", ".kQ.Qk.", "..kQk..", ".kQ.Qk.",
                                         "kQ...Qk", "kAAAAAk", "kkkkkkk"};
    ind_blit(GLASS, 9, 2, 1, false);
    unsigned s = age / 10 % 4;
    const uint8_t *a = IND_PAL['a'];
    if (s < 3) for (int x = s == 2 ? 5 : 4; x <= (s == 2 ? 5 : 6); x++) ind_put(x, 3, a);  /* the top's sand */
    if (s < 2) ind_put(5, 4, a);
    if (s == 1 || s == 2) ind_put(5, 5 + s, a);                                          /* a grain falling */
    if (s >= 1) ind_put(5, 7, a);                                                        /* the bottom's pile */
    if (s == 3) { ind_put(4, 7, a); ind_put(6, 7, a); ind_put(5, 6, a); }
}

static void ind_inkwell(unsigned age) {
    static const char *const WELL[8] = {"..kkk..", "..kAk..", ".kkkkk.", "kaaaaak", "kawwwak", "kawwwak", "kaaaaak", ".kkkkk."};
    if (age < 40 && age / 10 % 2) return;  /* two blinks, then it stays */
    ind_blit(WELL, 8, 2, 2, false);
}

/* The translations in flight beside the scroll (`left`: on its left, the scroll at the right):
 * a drop of ink each, amber in a dark rim so it reads on light and dark screens, up to IND_DOTS;
 * past that a gauge of the same size, its amber part n of IND_FLIGHT_MOST. */
static void ind_flight(bool left) {
    static const char *const DROP[4] = {".kk.", "kaak", "kaAk", ".kk."};
    int x0 = left ? -1 - IND_FLIGHT_W : IND_W + 1, y0 = 4;
    unsigned n = ind.flight;
    if (n <= IND_DOTS) {
        for (unsigned i = 0; i < n; i++)  /* the first drop nearest the scroll */
            ind_blit(DROP, 4, left ? -1 - 4 - 5 * (int)i : IND_W + 1 + 5 * (int)i, y0, false);
        return;
    }
    int inner = IND_FLIGHT_W - 2;
    int full = (int)((n > IND_FLIGHT_MOST ? IND_FLIGHT_MOST : n) * (unsigned)inner + IND_FLIGHT_MOST - 1) / IND_FLIGHT_MOST;
    for (int x = 0; x < IND_FLIGHT_W; x++) { ind_put(x0 + x, y0, IND_PAL['k']); ind_put(x0 + x, y0 + 3, IND_PAL['k']); }
    for (int y = 1; y < 3; y++) {
        ind_put(x0, y0 + y, IND_PAL['k']);
        ind_put(x0 + IND_FLIGHT_W - 1, y0 + y, IND_PAL['k']);
        for (int x = 0; x < inner; x++) {
            /* it fills from the scroll's side */
            bool lit = left ? x >= inner - full : x < full;
            ind_put(x0 + 1 + x, y0 + y, IND_PAL[lit ? (y == 1 ? 'a' : 'A') : 'w']);
        }
    }
}

/* Returns false once the event is over. */
static bool ind_play(void) {
    unsigned age = ind.event_age;
    switch (ind.event) {
    case IND_SEAL_MEMORY: case IND_SEAL_LOCAL: case IND_SEAL_API: case IND_SEAL_OFFLINE:
        if (age >= IND_SEAL) return false;
        ind_seal(ind.event - IND_SEAL_MEMORY, age);
        return true;
    case IND_NOTHING: {  /* the quill taps the blank scroll twice, then it rolls up */
        if (age < 32) { ind_scroll(5, false); ind_quill(4, age / 8 % 2 ? 5 : 3); return true; }
        static const int ROLL[3] = {3, 1, 0};
        if (age >= 44) return false;
        ind_scroll(ROLL[(age - 32) / 4], false);
        return true;
    }
    case IND_WARN_WAIT:
        if (age >= IND_SEAL) return false;
        ind_hourglass(age);
        return true;
    case IND_WARN_BUDGET:
        if (age >= IND_SEAL) return false;
        ind_inkwell(age);
        return true;
    case IND_RETRANSLATE:  /* the ink scraped off, right to left, before the quill writes again */
        if (age >= 20) return false;
        ind_scroll(5, false);
        ind_ink(5 - (int)(age / 4), age / 4 < 3 ? 3 - (int)(age / 4) : 0);
        return true;
    case IND_BAD:  /* a red cross over the page, blinking twice */
        if (age >= 32) return false;
        ind_scroll(5, false);
        ind_ink(5, 3);
        if (age / 8 % 2 == 0)
            for (int d = 0; d < 5; d++) { ind_put(2 + d, 4 + d, IND_PAL['r']); ind_put(6 - d, 4 + d, IND_PAL['r']); }
        return true;
    }
    return false;
}

/* The gamepad's button by name, or NULL when there is none. */
static const char *ind_button(void) {
    static const struct { uint32_t bits; const char *name; } NAMES[] = {
        {BIT(PAD_R3), "R3"}, {BIT(PAD_L3), "L3"}, {BIT(PAD_R2), "R2"}, {BIT(PAD_L2), "L2"}, {BIT(PAD_R), "R1"},
        {BIT(PAD_L), "L1"}, {BIT(PAD_SELECT) | BIT(PAD_R3), "SELECT+R3"}};
    for (size_t i = 0; i < sizeof NAMES / sizeof *NAMES; i++)
        if (pad_button == NAMES[i].bits) return NAMES[i].name;
    return NULL;
}

static bool ind_is_error(void) {
    return ((ind.event >= IND_ERR_KEY && ind.event <= IND_ERR_FAIL) || ind.event == IND_ERR_VOICE) && ind.event_age < IND_ERROR;
}

/* How much of the rectangle lies over the boxes of the translation shown, in pixels. */
static unsigned ind_covers(int x0, int y0, int x1, int y1) {
    unsigned area = 0;
    if (!ov.visible) return 0;
    for (uint32_t b = 0; b < ov.boxes && b < MAX_BOXES; b++) {
        int w = (x1 < (int)box[b][2] ? x1 : (int)box[b][2]) - (x0 > (int)box[b][0] ? x0 : (int)box[b][0]);
        int h = (y1 < (int)box[b][3] ? y1 : (int)box[b][3]) - (y0 > (int)box[b][1] ? y0 : (int)box[b][1]);
        if (w > 0 && h > 0) area += (unsigned)(w * h);
    }
    return area;
}

/* The voice subtitles' mark: a speech bubble at the open scroll's foot (`on_scroll`), or alone
 * in the corner; for IND_VOICE_OFF frames after they are switched off, crossed out in red. It
 * pops up when they are switched on. */
#define IND_VOICE_OFF 120
static void ind_voice(bool on_scroll) {
    static const char *const BUBBLE[6] = {".kkkk.", "kqqqqk", "kqiiqk", "kqqqqk", ".kqkk.", "..k..."};
    bool off = !ind.voice;
    if (off && ind.voice_age >= IND_VOICE_OFF) return;
    int x = on_scroll ? 6 : 3, y = on_scroll ? 5 : 3;
    if (!off && ind.voice_age < 8) y += (8 - (int)ind.voice_age) / 3;  /* switched on: it pops up */
    ind_blit(BUBBLE, 6, x, y, false);
    if (off)
        for (int k = 0; k < 6; k++) ind_put(x + k, y + 5 - k, IND_PAL['r']);
}

/* Once a frame, over everything else drawn. */
static void indicator_draw(uint8_t *buf, unsigned w, unsigned h, size_t pitch) {
    ind.tick++;
    if (ind.toggle_age < 1000) ind.toggle_age++;
    if (ind.event_age < 1000) ind.event_age++;
    if (ind.busy) ind.busy_age++;
    if (ind.beat_known && ind.beat_still < IND_LOST) ind.beat_still++;
    if (ind.voice_age < 1000) ind.voice_age++;
    if (w < 48 || h < 32) return;
    if (pad_shown_age < IND_BUTTON) pad_shown_age++;
    bool error = ind_is_error();
    const char *button = !error && pad_shown_age < IND_BUTTON ? ind_button() : NULL;
    const char *text = error ? ind_word() : button;
    int word = text ? ind_letters(text) * 6 + 3 + 2 : 0;  /* the error's word or the button's, beside the icon */
    if (!text && ind.flight) word = IND_FLIGHT_W + 1;        /* or the translations in flight */
    /* The corner: the first one whose icon and word lie over no box of the translation shown,
     * else the one where they cover the least of it (a long word on a narrow screen). */
    int right = (int)w - IND_MARGIN - IND_W, bottom = (int)h - IND_MARGIN - IND_H;
    static const int CORNERS[4][2] = {{1, 0}, {0, 0}, {1, 1}, {0, 1}};
    int c = 0;
    unsigned least = ~0u;
    for (int k = 0; k < 4 && least; k++) {
        int x = CORNERS[k][0] ? right : IND_MARGIN, y = CORNERS[k][1] ? bottom : IND_MARGIN;
        int x0 = CORNERS[k][0] ? x - word : x, x1 = CORNERS[k][0] ? x + IND_W : x + IND_W + word;
        unsigned a = ind_covers(x0, y, x1, y + IND_H);
        if (a < least) { least = a; c = k; }
    }
    ip.buf = buf; ip.pitch = pitch; ip.w = w; ip.h = h;
    ip.x0 = CORNERS[c][0] ? right : IND_MARGIN; ip.y0 = CORNERS[c][1] ? bottom : IND_MARGIN;

    if (ind.beat_still >= IND_LOST) {  /* the server is gone, or not there: a grey scroll */
        ind_scroll(5, true);
        ind_put(4, 5, IND_PAL['h']); ind_put(5, 6, IND_PAL['h']); ind_put(4, 7, IND_PAL['h']);
        if (error) ind_message(ind_word(), CORNERS[c][0] ? -word : IND_W + 2);  /* the core's own error (net, fail) beside it */
        return;
    }
    if (error) {
        ind_error(ind.event_age);
        ind_message(ind_word(), CORNERS[c][0] ? -word : IND_W + 2);
        return;
    }
    if (button) ind_message(button, CORNERS[c][0] ? -word : IND_W + 2);  /* the button just chosen, beside the icon */
    else if (ind.flight) ind_flight(CORNERS[c][0]);
    if ((ind.event == IND_RETRANSLATE || ind.event == IND_BAD) && ind_play()) return;
    if (ind.busy) { ind_writing(ind.busy_age); return; }
    if (ind.event != IND_RETRANSLATE && ind.event != IND_BAD && ind_play()) return;
    if (ind.paused) {  /* a red ribbon over the page, as a bookmark */
        static const char *const RIBBON[10] = {"kkk", "krR", "krR", "krR", "krR", "krR", "krR", "krR", "kr.", "k.."};
        ind_scroll(5, false);
        ind_ink(5, 3);
        ind_blit(RIBBON, 10, 6, 0, false);
        return;
    }
    if (ind.toggle_age < 20 && !ind.auto_on) {  /* switched off: rolled up, then gone */
        static const int ROLL[5] = {3, 1, 0, 0, 0};
        ind_scroll(ROLL[ind.toggle_age / 4], false);
        return;
    }
    if (!ind.auto_on) { ind_voice(false); return; }
    if (ind.toggle_age < 16) {  /* switched on: unrolled */
        static const int UNROLL[4] = {0, 1, 3, 5};
        ind_scroll(UNROLL[ind.toggle_age / 4], false);
        return;
    }
    ind_scroll(5, false);
    if (ind.watch && ind.tick / 30 % 2 == 0) ind_put(2, 5, IND_PAL['i']);  /* text seen, waiting for its end */
    ind_voice(true);
}
