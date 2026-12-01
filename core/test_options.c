/* SPDX-License-Identifier: AGPL-3.0-only */
/* Tests core_options.h without RetroArch: cc -O1 -Wall -Wextra -o /tmp/test_options test_options.c && /tmp/test_options */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef bool (*env_t)(unsigned, void *);
static env_t frontend_env;
#include "core_options.h"

static int failures;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); failures++; } } while (0)

static unsigned last_cmd;
static struct opt_v2_set last_v2;
static struct opt_v1 *last_v1;
static struct retro_variable *last_vars;
static bool fake(unsigned cmd, void *data) {
    last_cmd = cmd;
    if (cmd == RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2) last_v2 = *(struct opt_v2_set *)data;
    if (cmd == RETRO_ENVIRONMENT_SET_CORE_OPTIONS) last_v1 = data;
    if (cmd == RETRO_ENVIRONMENT_SET_VARIABLES) last_vars = data;
    if (cmd == RETRO_ENVIRONMENT_GET_CORE_OPTIONS_VERSION) { *(unsigned *)data = 2; return true; }
    return true;
}

int main(void) {
    frontend_env = fake;
    const char *const vals[] = { "http://localhost:4406", "off", NULL };
    wrapper_option_add("palimpsest_server", "Server", "Where the server is", NULL, vals);
    bool handled;

    struct opt_v2 inner[3] = {{ .key = "core_a", .def = "x" }, { .key = "core_b", .def = "y" }, { 0 }};
    struct opt_v2_set in = { NULL, inner };
    CHECK(options_intercept(RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2 | 0x10000, &in, &handled) && handled);
    CHECK(last_cmd == RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2);
    CHECK(!strcmp(last_v2.definitions[0].key, "core_a") && !strcmp(last_v2.definitions[1].key, "core_b"));
    CHECK(!strcmp(last_v2.definitions[2].key, "palimpsest_server") && !last_v2.definitions[3].key);
    CHECK(!strcmp(last_v2.definitions[2].def, "http://localhost:4406"));

    struct opt_v1 v1[2] = {{ .key = "old_a" }, { 0 }};
    CHECK(options_intercept(RETRO_ENVIRONMENT_SET_CORE_OPTIONS, v1, &handled) && handled);
    CHECK(last_cmd == RETRO_ENVIRONMENT_SET_CORE_OPTIONS);
    CHECK(!strcmp(last_v1[0].key, "old_a") && !strcmp(last_v1[1].key, "palimpsest_server") && !last_v1[2].key);
    CHECK(!strcmp(last_v1[1].values[1].value, "off"));

    struct retro_variable vars[2] = {{ "legacy", "Legacy; a|b" }, { 0 }};
    CHECK(options_intercept(RETRO_ENVIRONMENT_SET_VARIABLES, vars, &handled) && handled);
    CHECK(!strcmp(last_vars[1].key, "palimpsest_server"));
    CHECK(!strcmp(last_vars[1].value, "Server; http://localhost:4406|off"));
    CHECK(!last_vars[2].key);

    options_seen = false;
    options_register_alone();  /* the real core registered nothing: the wrapper's go alone */
    CHECK(last_cmd == RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2 && !strcmp(last_v2.definitions[0].key, "palimpsest_server"));

    options_intercept(10, &in, &handled);
    CHECK(!handled);
    printf(failures ? "%d failed\n" : "all passed\n", failures);
    return failures != 0;
}
