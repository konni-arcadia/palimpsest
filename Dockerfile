# SPDX-License-Identifier: AGPL-3.0-only
# The Palimpsest server, on CPU, for a core on this machine or another.
#
#   docker build -t palimpsest-server .
#   docker run --rm -p 127.0.0.1:4406:4406 -v palimpsest-data:/app/data palimpsest-server
#
# Each release publishes it built, for linux/amd64 and linux/arm64: ghcr.io/konni-arcadia/palimpsest.
#
# Nothing secret is in the image: the API key, the subscription token and the server's token are
# set from the settings page (written to /app/data/.env, on the volume) or given to the container
# as environment variables. The models (the text finder's, the reader's) are fetched on the first
# run into the volume (/app/data/hf), not at build time; a LaMa model, if wanted, goes in
# /app/data/models. Apple Vision is not in the image: the text is found by the Linux chain
#.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# The locked versions, every one the server needs (uv export of uv.lock): the public copy has no
# requirements.txt
COPY docker/constraints.txt docker/constraints.txt
RUN pip install --no-cache-dir -r docker/constraints.txt

COPY fonts fonts
COPY palimpsest palimpsest
COPY docker/entrypoint.sh /entrypoint.sh

# Where the server keeps what it learns and what it is given: seeds and memory, settings, the
# models' cache, the env file the settings page writes, the token made at the first start.
ENV PALIMPSEST_DATA=/app/data \
    PALIMPSEST_ENV_FILE=/app/data/.env \
    PALIMPSEST_OVERLAY=/run/palimpsest/overlay \
    PALIMPSEST_FRAMES=/run/palimpsest/frames \
    HF_HOME=/app/data/hf \
    PALIMPSEST_HOST=0.0.0.0 \
    PALIMPSEST_ALLOW=lan \
    PYTHONUNBUFFERED=1
VOLUME /app/data
ENV PALIMPSEST_PORT=4406
EXPOSE 4406
# Listening is all it checks: every call needs the token when there is one.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import os,socket;socket.create_connection(('127.0.0.1',int(os.environ['PALIMPSEST_PORT'])),4).close()" || exit 1
ENTRYPOINT ["/entrypoint.sh"]
