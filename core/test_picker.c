/* SPDX-License-Identifier: AGPL-3.0-only */
/* Tests core_picker.h without RetroArch: cc -O1 -Wall -Wextra -o /tmp/test_picker test_picker.c
 * then /tmp/test_picker <game> ... prints the core chosen for each (PALIMPSEST_CORES and
 * PALIMPSEST_INFO as for the wrapper). */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <ctype.h>
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
struct retro_system_info { const char *library_name, *library_version, *valid_extensions; bool need_fullpath, block_extract; };
#include "core_picker.h"
int main(int argc, char **argv) {
    scan_cores();
    printf("%d cores, extensions: %s\n", inner_n, union_exts);
    for (int i = 1; i < argc; i++) {
        char lib[1024], why[300];
        if (pick_core(argv[i], lib, sizeof lib, why, sizeof why)) printf("%s\n  -> %s\n  (%s)\n", argv[i], lib, why);
        else printf("%s\n  -> none: %s\n", argv[i], pick_error);
    }
    return 0;
}
