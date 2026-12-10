/* SPDX-License-Identifier: AGPL-3.0-only */
/*
 * Options of the wrapper's own, in RetroArch's core options menu, beside the real core's.
 *
 * RetroArch keeps one set of options per core, and the real core registers its own from
 * `retro_set_environment` or `retro_load_game`. So the wrapper catches those calls (SET_VARIABLES,
 * SET_CORE_OPTIONS and the _INTL, _V2 and _V2_INTL forms; the localised sets are dropped for
 * their English one) and registers the real core's options with the wrapper's after them. A real
 * core that registers none gets the wrapper's alone (options_register_alone). Reading is plain
 * GET_VARIABLE, which the frontend answers for any key it has.
 *
 * To add an option, call wrapper_option_add from wrapper_declare_options below; read it with
 * wrapper_option(key) once the game is loaded (a value changed in the menu while the game runs
 * shows through wrapper_options_changed(), true once per change). Keys start with "palimpsest_".
 *
 * Tested without a frontend by test_options.c.
 */

#define RETRO_ENVIRONMENT_GET_VARIABLE 15
#define RETRO_ENVIRONMENT_SET_VARIABLES 16
#define RETRO_ENVIRONMENT_GET_VARIABLE_UPDATE 17
#define RETRO_ENVIRONMENT_GET_CORE_OPTIONS_VERSION 52
#define RETRO_ENVIRONMENT_SET_CORE_OPTIONS 53
#define RETRO_ENVIRONMENT_SET_CORE_OPTIONS_INTL 54
#define RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2 67
#define RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2_INTL 68
#define OPT_VALUES_MAX 128

struct retro_variable { const char *key, *value; };
struct opt_value { const char *value, *label; };
struct opt_v1 { const char *key, *desc, *info; struct opt_value values[OPT_VALUES_MAX]; const char *def; };
struct opt_v2_category { const char *key, *desc, *info; };
struct opt_v2 { const char *key, *desc, *desc_categorized, *info, *info_categorized, *category_key;
                struct opt_value values[OPT_VALUES_MAX]; const char *def; };
struct opt_v2_set { struct opt_v2_category *categories; struct opt_v2 *definitions; };
struct opt_v1_intl { struct opt_v1 *us, *local; };
struct opt_v2_intl { struct opt_v2_set *us, *local; };

#ifdef __GNUC__
#define OPT_API static __attribute__((unused))   /* the hooks below may not all be used */
#else
#define OPT_API static
#endif
#define WRAPPER_OPTIONS_MAX 16
static struct opt_v2 wrapper_opts[WRAPPER_OPTIONS_MAX];
static int wrapper_opt_n;
static bool options_seen;   /* the real core has registered its options */

/* An option of the wrapper's: `values` ends with NULL, `def` is one of them (or NULL for the first). */
OPT_API void wrapper_option_add(const char *key, const char *desc, const char *info, const char *def,
                               const char *const *values) {
    if (wrapper_opt_n >= WRAPPER_OPTIONS_MAX) return;
    struct opt_v2 *o = &wrapper_opts[wrapper_opt_n++];
    memset(o, 0, sizeof *o);
    o->key = key; o->desc = desc; o->info = info;
    int i = 0;
    for (; values[i] && i < OPT_VALUES_MAX - 1; i++) o->values[i].value = values[i];
    o->def = def ? def : values[0];
}

/* The place to declare them. */
OPT_API void wrapper_declare_options(void) {
    wrapper_opt_n = 0;
#ifdef WRAPPER_EXTRA_OPTIONS
    WRAPPER_EXTRA_OPTIONS();  /* the network's (net.h) and the pause's (pad.h), defined by palimpsest_core.c */
#endif
}

/* The wrapper's option `key` now ("palimpsest_..."), or NULL when the frontend has none. */
OPT_API const char *wrapper_option(const char *key) {
    struct retro_variable v = { key, NULL };
    return frontend_env && frontend_env(RETRO_ENVIRONMENT_GET_VARIABLE, &v) ? v.value : NULL;
}

OPT_API bool wrapper_options_changed(void) {
    bool changed = false;
    return frontend_env && frontend_env(RETRO_ENVIRONMENT_GET_VARIABLE_UPDATE, &changed) && changed;
}

static size_t count_v2(const struct opt_v2 *d) { size_t n = 0; while (d && d[n].key) n++; return n; }
static size_t count_v1(const struct opt_v1 *d) { size_t n = 0; while (d && d[n].key) n++; return n; }

static struct opt_v2_set *append_v2(const struct opt_v2_set *in) {
    size_t n = count_v2(in ? in->definitions : NULL);
    struct opt_v2 *defs = calloc(n + (size_t)wrapper_opt_n + 1, sizeof *defs);
    struct opt_v2_set *out = calloc(1, sizeof *out);  /* kept: the frontend may keep what it was given */
    if (!defs || !out) return NULL;
    if (n) memcpy(defs, in->definitions, n * sizeof *defs);
    memcpy(defs + n, wrapper_opts, (size_t)wrapper_opt_n * sizeof *defs);
    out->categories = in ? in->categories : NULL;
    out->definitions = defs;
    return out;
}

static struct opt_v1 *append_v1(const struct opt_v1 *in) {
    size_t n = count_v1(in);
    struct opt_v1 *defs = calloc(n + (size_t)wrapper_opt_n + 1, sizeof *defs);
    if (!defs) return NULL;
    if (n) memcpy(defs, in, n * sizeof *defs);
    for (int i = 0; i < wrapper_opt_n; i++) {
        struct opt_v1 *d = &defs[n + (size_t)i];
        d->key = wrapper_opts[i].key; d->desc = wrapper_opts[i].desc; d->info = wrapper_opts[i].info;
        memcpy(d->values, wrapper_opts[i].values, sizeof d->values);
        d->def = wrapper_opts[i].def;
    }
    return defs;
}

static struct retro_variable *append_variables(const struct retro_variable *in) {
    size_t n = 0;
    while (in && in[n].key) n++;
    struct retro_variable *out = calloc(n + (size_t)wrapper_opt_n + 1, sizeof *out);
    if (!out) return NULL;
    if (n) memcpy(out, in, n * sizeof *out);
    for (int i = 0; i < wrapper_opt_n; i++) {
        char text[1024];
        int len = snprintf(text, sizeof text, "%s; ", wrapper_opts[i].desc);
        /* the default comes first in this form */
        const char *def = wrapper_opts[i].def;
        if (def && len < (int)sizeof text) len += snprintf(text + len, sizeof text - (size_t)len, "%s", def);
        for (int v = 0; wrapper_opts[i].values[v].value && len < (int)sizeof text; v++)
            if (!def || strcmp(def, wrapper_opts[i].values[v].value))
                len += snprintf(text + len, sizeof text - (size_t)len, "%s%s", len && text[len - 1] != ' ' ? "|" : "",
                                wrapper_opts[i].values[v].value);
        out[n + (size_t)i].key = wrapper_opts[i].key;
        out[n + (size_t)i].value = strdup(text);
    }
    return out;
}

/* The real core's registration of its options: the same, with the wrapper's after it. `handled`
 * says the call was taken here; the result is the frontend's answer. */
static bool options_intercept(unsigned cmd, void *data, bool *handled) {
    *handled = false;
    unsigned c = cmd & 0xFFFF;
    if (!data || !wrapper_opt_n || !frontend_env) return false;
    if (c == RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2 || c == RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2_INTL) {
        const struct opt_v2_set *us = c == RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2
                                      ? (const struct opt_v2_set *)data : ((const struct opt_v2_intl *)data)->us;
        struct opt_v2_set *set = append_v2(us);
        if (!set) return false;
        *handled = options_seen = true;
        return frontend_env(RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2, set);
    }
    if (c == RETRO_ENVIRONMENT_SET_CORE_OPTIONS || c == RETRO_ENVIRONMENT_SET_CORE_OPTIONS_INTL) {
        const struct opt_v1 *us = c == RETRO_ENVIRONMENT_SET_CORE_OPTIONS
                                  ? (const struct opt_v1 *)data : ((const struct opt_v1_intl *)data)->us;
        struct opt_v1 *defs = append_v1(us);
        if (!defs) return false;
        *handled = options_seen = true;
        return frontend_env(RETRO_ENVIRONMENT_SET_CORE_OPTIONS, defs);
    }
    if (c == RETRO_ENVIRONMENT_SET_VARIABLES) {
        struct retro_variable *vars = append_variables((const struct retro_variable *)data);
        if (!vars) return false;
        *handled = options_seen = true;
        return frontend_env(RETRO_ENVIRONMENT_SET_VARIABLES, vars);
    }
    return false;
}

/* After the real core is set up: its options never came, so the wrapper's go alone. */
static void options_register_alone(void) {
    if (options_seen || !wrapper_opt_n || !frontend_env) return;
    unsigned version = 0;
    if (!frontend_env(RETRO_ENVIRONMENT_GET_CORE_OPTIONS_VERSION, &version)) version = 0;
    bool handled;
    if (version >= 2) { struct opt_v2_set none = {0}; options_intercept(RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2, &none, &handled); }
    else if (version == 1) { struct opt_v1 none[1] = {{0}}; options_intercept(RETRO_ENVIRONMENT_SET_CORE_OPTIONS, none, &handled); }
    else { struct retro_variable none[1] = {{0}}; options_intercept(RETRO_ENVIRONMENT_SET_VARIABLES, none, &handled); }
}
