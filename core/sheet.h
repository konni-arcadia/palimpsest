/* SPDX-License-Identifier: AGPL-3.0-only */
/*
 * The cheat sheet, included by palimpsest_core.c after indicator.h: the Palimpsest button held,
 * then Select (or PALIMPSEST_KEY_SHEET, Shift+F11 by default) opens it over the game, paused
 * (pad.h). It shows the shortcuts, then the indicator's icons, each drawn by the indicator's own
 * code beside what it means, in the indicator's language (ind.lang; English for the others).
 * Pages follow the screen's size: the same chord goes to the next page, and closes it after the
 * last; a tap of the button closes it at once.
 *
 * Drawn by the core alone, with the indicator's 5 by 7 font: it works with the server on another
 * machine, or with none.
 */

enum { SH_TAP, SH_HOLD, SH_TAPTAP, SH_HEAD, SH_TRANSLATE, SH_ORIGINAL, SH_AUTO, SH_AGAIN, SH_BAD, SH_PAUSE,
       SH_VOICE, SH_SHEET, SH_KEYS, SH_ICONS,
       SH_I_AUTO, SH_I_WATCH, SH_I_WRITING, SH_I_FLIGHT, SH_I_MEMORY, SH_I_LOCAL, SH_I_API, SH_I_OFFLINE,
       SH_I_NOTHING, SH_I_AGAIN, SH_I_BAD, SH_I_PAUSED, SH_I_WAIT, SH_I_BUDGET, SH_I_ERROR, SH_I_VOICE,
       SH_I_GONE, SH_WORDS };

static const char *const SHEET_WORDS[IND_LANGS][SH_WORDS] = {
    [IND_LANG_EN] = {"TAP", "HOLD", "TAP TAP", "HOLD THE BUTTON, THEN PRESS:",
        "TRANSLATE THE SCREEN, OR HIDE THE TRANSLATION", "SEE THE ORIGINAL", "AUTOMATIC MODE ON OR OFF",
        "TRANSLATE AGAIN, DIFFERENTLY", "MARK THE TRANSLATION BAD", "PAUSE OR RESUME THE GAME",
        "VOICE SUBTITLES ON OR OFF", "THIS SHEET: NEXT PAGE, THEN CLOSE", "SHORTCUTS", "ICONS",
        "AUTOMATIC MODE ON", "TEXT SEEN, WAITING FOR ITS END", "TRANSLATING", "TRANSLATIONS BEING ASKED",
        "FROM THE MEMORY (FREE)", "LOCAL MODEL", "API (ONE PAID CALL)", "OFFLINE: NOT TRANSLATED",
        "NOTHING TO TRANSLATE", "TRANSLATED AGAIN", "MARKED BAD", "GAME PAUSED", "TOO MANY REQUESTS: WAIT",
        "CALL LIMIT REACHED", "ERROR (ITS WORD BESIDE IT)", "VOICE SUBTITLES ON", "THE SERVER IS NOT ANSWERING"},
    [IND_LANG_FR] = {"APPUI", "MAINTENIR", "2 APPUIS", "MAINTENIR LE BOUTON, PUIS :",
        "TRADUIRE L'ÉCRAN, OU CACHER LA TRADUCTION", "VOIR L'ORIGINAL", "ACTIVER OU COUPER LE MODE AUTOMATIQUE",
        "TRADUIRE À NOUVEAU, AUTREMENT", "MARQUER LA TRADUCTION MAUVAISE", "METTRE LE JEU EN PAUSE OU REPRENDRE",
        "ACTIVER OU COUPER LES SOUS-TITRES DES VOIX", "CETTE FICHE : PAGE SUIVANTE, PUIS FERMER", "RACCOURCIS", "ICÔNES",
        "MODE AUTOMATIQUE ACTIF", "TEXTE VU, ATTENTE DE SA FIN", "TRADUCTION EN COURS", "TRADUCTIONS DEMANDÉES",
        "DE LA MÉMOIRE (GRATUIT)", "MODÈLE LOCAL", "API (UN APPEL PAYANT)", "HORS LIGNE : NON TRADUIT",
        "RIEN À TRADUIRE", "TRADUIT À NOUVEAU", "MARQUÉE MAUVAISE", "JEU EN PAUSE", "TROP DE DEMANDES : ATTENDRE",
        "LIMITE D'APPELS ATTEINTE", "ERREUR (SON MOT À CÔTÉ)", "SOUS-TITRES DES VOIX", "LE SERVEUR NE RÉPOND PAS"},
    [IND_LANG_ES] = {"TOQUE", "MANTENER", "2 TOQUES", "MANTÉN EL BOTÓN Y PULSA:",
        "TRADUCIR LA PANTALLA, U OCULTAR LA TRADUCCIÓN", "VER EL ORIGINAL", "ACTIVAR O QUITAR EL MODO AUTOMÁTICO",
        "TRADUCIR DE NUEVO, DE OTRA FORMA", "MARCAR LA TRADUCCIÓN COMO MALA", "PAUSAR O REANUDAR EL JUEGO",
        "ACTIVAR O QUITAR LOS SUBTÍTULOS DE VOZ", "ESTA HOJA: PÁGINA SIGUIENTE, LUEGO CERRAR", "ATAJOS", "ICONOS",
        "MODO AUTOMÁTICO ACTIVO", "TEXTO VISTO, ESPERANDO SU FIN", "TRADUCIENDO", "TRADUCCIONES PEDIDAS",
        "DE LA MEMORIA (GRATIS)", "MODELO LOCAL", "API (UNA LLAMADA DE PAGO)", "SIN CONEXIÓN: SIN TRADUCIR",
        "NADA QUE TRADUCIR", "TRADUCIDO DE NUEVO", "MARCADA COMO MALA", "JUEGO EN PAUSA", "DEMASIADAS PETICIONES: ESPERA",
        "LÍMITE DE LLAMADAS ALCANZADO", "ERROR (SU PALABRA AL LADO)", "SUBTÍTULOS DE VOZ", "EL SERVIDOR NO RESPONDE"},
    [IND_LANG_DE] = {"TIPPEN", "HALTEN", "2 MAL TIPPEN", "TASTE HALTEN, DANN DRÜCKEN:",
        "BILDSCHIRM ÜBERSETZEN ODER ÜBERSETZUNG AUSBLENDEN", "ORIGINAL ANSEHEN", "AUTOMATIK EIN ODER AUS",
        "NEU ÜBERSETZEN, ANDERS", "ÜBERSETZUNG ALS SCHLECHT MARKIEREN", "SPIEL PAUSIEREN ODER FORTSETZEN",
        "UNTERTITEL FÜR STIMMEN EIN ODER AUS", "DIESE SEITE: WEITER, DANN SCHLIESSEN", "TASTEN", "SYMBOLE",
        "AUTOMATIK AN", "TEXT GESEHEN, WARTET AUF SEIN ENDE", "ÜBERSETZT GERADE", "ANGEFRAGTE ÜBERSETZUNGEN",
        "AUS DEM SPEICHER (GRATIS)", "LOKALES MODELL", "API (EIN BEZAHLTER AUFRUF)", "OFFLINE: NICHT ÜBERSETZT",
        "NICHTS ZU ÜBERSETZEN", "NEU ÜBERSETZT", "ALS SCHLECHT MARKIERT", "SPIEL PAUSIERT", "ZU VIELE ANFRAGEN: WARTEN",
        "AUFRUFLIMIT ERREICHT", "FEHLER (SEIN WORT DANEBEN)", "UNTERTITEL FÜR STIMMEN", "DER SERVER ANTWORTET NICHT"},
    [IND_LANG_IT] = {"TOCCO", "TIENI", "2 TOCCHI", "TIENI IL PULSANTE E PREMI:",
        "TRADURRE LO SCHERMO, O NASCONDERE LA TRADUZIONE", "VEDERE L'ORIGINALE",
        "ATTIVARE O TOGLIERE LA MODALITÀ AUTOMATICA", "TRADURRE DI NUOVO, DIVERSAMENTE",
        "SEGNARE LA TRADUZIONE COME CATTIVA", "METTERE IN PAUSA O RIPRENDERE IL GIOCO",
        "ATTIVARE O TOGLIERE I SOTTOTITOLI DELLE VOCI", "QUESTA SCHEDA: PAGINA SEGUENTE, POI CHIUDERE",
        "SCORCIATOIE", "ICONE",
        "MODALITÀ AUTOMATICA ATTIVA", "TESTO VISTO, IN ATTESA DELLA FINE", "TRADUZIONE IN CORSO", "TRADUZIONI RICHIESTE",
        "DALLA MEMORIA (GRATIS)", "MODELLO LOCALE", "API (UNA CHIAMATA A PAGAMENTO)", "OFFLINE: NON TRADOTTO",
        "NIENTE DA TRADURRE", "TRADOTTO DI NUOVO", "SEGNATA COME CATTIVA", "GIOCO IN PAUSA", "TROPPE RICHIESTE: ATTENDI",
        "LIMITE DI CHIAMATE RAGGIUNTO", "ERRORE (LA SUA PAROLA ACCANTO)", "SOTTOTITOLI DELLE VOCI", "IL SERVER NON RISPONDE"},
    [IND_LANG_PT] = {"TOQUE", "SEGURAR", "2 TOQUES", "SEGURE O BOTÃO E APERTE:",
        "TRADUZIR A IMAGEM, OU ESCONDER A TRADUÇÃO", "VER O ORIGINAL", "ATIVAR OU DESATIVAR O MODO AUTOMÁTICO",
        "TRADUZIR DE NOVO, DE OUTRA FORMA", "MARCAR A TRADUÇÃO COMO MÁ", "PAUSAR OU RETOMAR O JOGO",
        "ATIVAR OU DESATIVAR AS LEGENDAS DAS VOZES", "ESTA FOLHA: PÁGINA SEGUINTE, DEPOIS FECHAR", "ATALHOS", "ÍCONES",
        "MODO AUTOMÁTICO ATIVO", "TEXTO VISTO, À ESPERA DO FIM", "TRADUZINDO", "TRADUÇÕES PEDIDAS",
        "DA MEMÓRIA (GRÁTIS)", "MODELO LOCAL", "API (UMA CHAMADA PAGA)", "OFFLINE: NÃO TRADUZIDO",
        "NADA A TRADUZIR", "TRADUZIDO DE NOVO", "MARCADA COMO MÁ", "JOGO EM PAUSA", "PEDIDOS DEMAIS: ESPERE",
        "LIMITE DE CHAMADAS ATINGIDO", "ERRO (A PALAVRA AO LADO)", "LEGENDAS DAS VOZES", "O SERVIDOR NÃO RESPONDE"},
};

#define SH_MARGIN 4
#define SH_LINE 10      /* a line of text: two rows of accents, the 7 of the letters, one for a cedilla */
#define SH_ICON_W 28    /* the icons' column: the scroll, or the drops of ink beside it */
#define SH_ICON_H 13

/* An entry of the sheet: a title, a line across, a shortcut (keys and what it does) or an icon. */
enum { SE_TITLE, SE_HEAD, SE_KEY, SE_ICON };
struct sheet_entry { int kind; const char *left; int word; int icon; };

static const char *sh_word(int word) {
    unsigned lang = ind.lang < IND_LANGS ? ind.lang : IND_LANG_EN;
    return SHEET_WORDS[lang][word];
}

/* The entries in order; pages are cut from them by height (sheet_pages). */
static int sheet_entries(struct sheet_entry *e) {
    int n = 0;
#define ADD(...) (e[n++] = (struct sheet_entry){__VA_ARGS__})
    ADD(SE_TITLE, NULL, SH_KEYS, 0);
    ADD(SE_KEY, sh_word(SH_TAP), SH_TRANSLATE, 0);
    ADD(SE_KEY, sh_word(SH_HOLD), SH_ORIGINAL, 0);
    ADD(SE_KEY, sh_word(SH_TAPTAP), SH_AUTO, 0);
    ADD(SE_HEAD, NULL, SH_HEAD, 0);
    ADD(SE_KEY, "+UP/X", SH_AGAIN, 0);
    ADD(SE_KEY, "+DOWN/B", SH_BAD, 0);
    ADD(SE_KEY, "+L/R", SH_PAUSE, 0);
    ADD(SE_KEY, "+LEFT/Y", SH_VOICE, 0);
    ADD(SE_KEY, "+SELECT", SH_SHEET, 0);
    ADD(SE_TITLE, NULL, SH_ICONS, 0);
    for (int w = SH_I_AUTO; w <= SH_I_GONE; w++) ADD(SE_ICON, NULL, w, w);
#undef ADD
    return n;
}

static void sh_dim(uint8_t *buf, unsigned w, unsigned h, size_t pitch) {
    for (unsigned y = 0; y < h; y++)
        for (unsigned x = 0; x < w; x++) {
            uint8_t rgb[3];
            frost_unpack(pixel_format, buf + y * pitch, x, rgb);
            for (int c = 0; c < 3; c++) rgb[c] = (uint8_t)(rgb[c] * 3 / 16 + (c == 2 ? 10 : 6));
            frost_pack(pixel_format, buf + y * pitch, x, rgb);
        }
}

/* `s` from (x, y), its lines cut between words at `most` letters; returns how many lines it took.
 * Measures only when `draw` is false. */
static int sh_text(const char *s, int x, int y, int most, const uint8_t rgb[3], bool draw) {
    int lines = 0;
    if (most < 4) most = 4;
    while (*s) {
        while (*s == ' ') s++;
        if (!*s) break;
        /* the longest run of whole words that fits */
        const char *end = s, *p = s;
        int letters = 0;
        while (*p) {
            const char *word = p;
            int n = 0;
            while (*p && *p != ' ') { n += ((unsigned char)*p & 0xC0) != 0x80; p++; }
            int with = letters + (letters ? 1 : 0) + n;
            if (with > most && letters) { p = word; break; }
            letters = with;
            end = p;
            while (*p == ' ') p++;
            if (with > most) break;  /* one word longer than a line: alone on it, cut by the edge */
        }
        if (draw)
            for (int i = 0; s < end; i++) {
                int accent;
                const char *const *g = ind_glyph(&s, &accent);
                int gx = x + i * 6;
                for (int r = 0; r < 7; r++)
                    for (int c = 0; c < 5; c++)
                        if (g[r][c] == '#') ind_put(gx + c, y + lines * SH_LINE + 2 + r, rgb);
                ind_accent(gx, y + lines * SH_LINE + 2, accent, rgb);
            }
        s = end;
        lines++;
    }
    return lines;
}

/* An icon drawn by the indicator's own code, its top left at (x, y). */
static void sh_icon(int icon, int x, int y) {
    static const char *const DROP[4] = {".kk.", "kaak", "kaAk", ".kk."};
    unsigned t = ind.tick;
    ip.x0 = x; ip.y0 = y;
    switch (icon) {
    case SH_I_AUTO: ind_scroll(5, false); break;
    case SH_I_WATCH: ind_scroll(5, false); if (t / 30 % 2 == 0) ind_put(2, 5, IND_PAL['i']); break;
    case SH_I_WRITING: ind_writing(t); break;
    case SH_I_FLIGHT: ind_scroll(5, false); ind_blit(DROP, 4, IND_W + 1, 4, false); ind_blit(DROP, 4, IND_W + 6, 4, false); break;
    case SH_I_MEMORY: case SH_I_LOCAL: case SH_I_API: case SH_I_OFFLINE: ind_seal(icon - SH_I_MEMORY, 30); break;
    case SH_I_NOTHING: ind_scroll(5, false); ind_quill(4, t / 8 % 2 ? 5 : 3); break;
    case SH_I_AGAIN: { unsigned a = t % 40 < 20 ? t % 40 : 19;
        ind_scroll(5, false); ind_ink(5 - (int)(a / 4), a / 4 < 3 ? 3 - (int)(a / 4) : 0); break; }
    case SH_I_BAD:
        ind_scroll(5, false); ind_ink(5, 3);
        if (t / 16 % 2 == 0)
            for (int d = 0; d < 5; d++) { ind_put(2 + d, 4 + d, IND_PAL['r']); ind_put(6 - d, 4 + d, IND_PAL['r']); }
        break;
    case SH_I_PAUSED: {
        static const char *const RIBBON[10] = {"kkk", "krR", "krR", "krR", "krR", "krR", "krR", "krR", "kr.", "k.."};
        ind_scroll(5, false); ind_ink(5, 3); ind_blit(RIBBON, 10, 6, 0, false); break; }
    case SH_I_WAIT: ind_hourglass(t); break;
    case SH_I_BUDGET: ind_inkwell(100); break;
    case SH_I_ERROR: ind_error(20); break;
    case SH_I_VOICE: {
        bool v = ind.voice; unsigned a = ind.voice_age;
        ind.voice = true; ind.voice_age = 100;
        ind_voice(false);
        ind.voice = v; ind.voice_age = a;
        break; }
    case SH_I_GONE:
        ind_scroll(5, true);
        ind_put(4, 5, IND_PAL['h']); ind_put(5, 6, IND_PAL['h']); ind_put(4, 7, IND_PAL['h']);
        break;
    }
    ip.x0 = ip.y0 = 0;
}

/* Whether a shortcut's meaning goes under its keys (a narrow screen) rather than beside them. */
static bool sh_stacked(int w, int left) { return (w - 2 * SH_MARGIN - left - 6) / 6 < 20; }

/* The height of an entry, `left` the shortcuts' column width in pixels. */
static int sh_height(const struct sheet_entry *e, int w, int left) {
    bool stacked = e->kind == SE_KEY && sh_stacked(w, left);
    int text_x = e->kind == SE_ICON ? SH_ICON_W : e->kind == SE_KEY ? (stacked ? 6 : left + 6) : 0;
    int most = (w - 2 * SH_MARGIN - text_x) / 6;
    int h = sh_text(sh_word(e->word), 0, 0, most, NULL, false) * SH_LINE;
    if (e->kind == SE_ICON && h < SH_ICON_H) h = SH_ICON_H;
    if (stacked) h += SH_LINE;
    return h + (e->kind == SE_TITLE ? 3 : 1);
}

/* Once a frame while the sheet is open (sheet_page, pad.h), over everything else drawn. */
static void sheet_draw(uint8_t *buf, unsigned w, unsigned h, size_t pitch) {
    if (!sheet_page) return;
    if (w < 96 || h < 64) { sheet_page = 0; return; }
    struct sheet_entry e[40];
    int n = sheet_entries(e);
    int left = 0;
    for (int i = 0; i < n; i++)
        if (e[i].kind == SE_KEY && ind_letters(e[i].left) * 6 > left) left = ind_letters(e[i].left) * 6;
    /* The pages: as many entries as fit under the page's number. */
    int first[41] = {0}, pages = 1, room = (int)h - 2 * SH_MARGIN - SH_LINE - 2, used = 0;
    for (int i = 0; i < n; i++) {
        int own = sh_height(&e[i], (int)w, left), need = own;
        if (e[i].kind == SE_TITLE)  /* a section starts a page unless it fits whole where it is */
            for (int j = i + 1; j < n && e[j].kind != SE_TITLE; j++) need += sh_height(&e[j], (int)w, left);
        if (used && used + need > room) { first[pages++] = i; used = 0; }
        used += own;
    }
    first[pages] = n;
    if (sheet_page > pages) { sheet_page = 0; return; }  /* past the last page: closed */
    ip.buf = buf; ip.pitch = pitch; ip.w = w; ip.h = h; ip.x0 = ip.y0 = 0;
    sh_dim(buf, w, h, pitch);
    /* The page's number at the top right, the button's name at the top left. */
    char num[8];
    snprintf(num, sizeof num, "%d/%d", sheet_page, pages);
    sh_text(num, (int)w - SH_MARGIN - ind_letters(num) * 6, SH_MARGIN, 8, IND_PAL['G'], true);
    const char *button = ind_button();
    sh_text(button ? button : "F12", SH_MARGIN, SH_MARGIN, 12, IND_PAL['a'], true);
    int y = SH_MARGIN + SH_LINE + 2;
    for (int i = first[sheet_page - 1]; i < first[sheet_page]; i++) {
        int most_all = ((int)w - 2 * SH_MARGIN) / 6;
        switch (e[i].kind) {
        case SE_TITLE:
            sh_text(sh_word(e[i].word), SH_MARGIN, y, most_all, IND_PAL['p'], true);
            for (int x = SH_MARGIN; x < (int)w - SH_MARGIN; x++) ind_put(x, y + SH_LINE, IND_PAL['P']);
            break;
        case SE_HEAD:
            sh_text(sh_word(e[i].word), SH_MARGIN, y, most_all, IND_PAL['G'], true);
            break;
        case SE_KEY:
            sh_text(e[i].left, SH_MARGIN, y, left / 6, IND_PAL['a'], true);
            if (sh_stacked((int)w, left))
                sh_text(sh_word(e[i].word), SH_MARGIN + 6, y + SH_LINE, ((int)w - 2 * SH_MARGIN - 6) / 6, IND_PAL['q'], true);
            else
                sh_text(sh_word(e[i].word), SH_MARGIN + left + 6, y, ((int)w - 2 * SH_MARGIN - left - 6) / 6, IND_PAL['q'], true);
            break;
        case SE_ICON:
            sh_icon(e[i].icon, SH_MARGIN, y);
            sh_text(sh_word(e[i].word), SH_MARGIN + SH_ICON_W, y + 1, ((int)w - 2 * SH_MARGIN - SH_ICON_W) / 6,
                    IND_PAL['q'], true);
            break;
        }
        y += sh_height(&e[i], (int)w, left);
    }
}
