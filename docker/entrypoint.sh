#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# Starts the server in the container: the folders it needs, the command line from the image's
# defaults, then whatever the container is given after the image's name.
set -e
mkdir -p /run/palimpsest /app/data/memory /app/data/hf
# A first start: the player's defaults (automatic mode, the morph into the translation) as saved
# settings, which the settings page can change (palimpsest/start.py, FIRST_SETTINGS)
[ -e /app/data/settings.json ] || printf '{\n "auto": true,\n "morph": true\n}\n' > /app/data/settings.json
cd /app
F=fonts
hosts=""
for h in $PALIMPSEST_ALLOW_HOSTS; do hosts="$hosts --allow-host $h"; done
# shellcheck disable=SC2086
exec python -u -m palimpsest.server $hosts \
  --font $F/PressStart2P-Regular.ttf --in-frame --port "${PALIMPSEST_PORT:-4406}" --memory data/memory \
  --ladder $F/PressStart2P-Regular.ttf:8 $F/ark-pixel-10px-proportional-latin.ttf:10 \
           $F/ark-pixel-12px-proportional-latin.ttf:12 $F/Micro5-Regular.ttf:10 \
  "$@"
