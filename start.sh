#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# Starts Palimpsest (Linux and macOS). The first time, it installs uv (https://docs.astral.sh/uv/),
# which then installs Python 3.12 and the libraries in .venv here: a few minutes, about 300 MB.
cd "$(dirname "$0")" || exit 1
UV=$(command -v uv || echo "$HOME/.local/bin/uv")
if [ ! -x "$UV" ]; then
  echo "Installing uv, once..."
  curl -LsSf https://astral.sh/uv/install.sh | sh || { echo "Could not install uv."; exit 1; }
fi
exec "$UV" run --locked python -m palimpsest.start "$@"
