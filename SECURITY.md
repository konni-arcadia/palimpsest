# Security

## Your keys

- Your Anthropic API key, or your Claude subscription token, is set on the settings page
  (`http://127.0.0.1:4406/settings`). It is written to the `.env` file of your Palimpsest folder
  (file mode 600 where the system has modes) and to the server's environment, nothing else.
- The pages can set or clear a key but never read it back: they show whether it is set and, for
  a long key, its last four characters. The journal and the logs never contain it.
- Settings and keys are only changed from this machine (`127.0.0.1` or `localhost` at the
  server's port), so a web page elsewhere cannot change them.
- The API key pays for every screen sent. Set a spending limit on your Anthropic account; `--max-calls N` also stops
  the server's API calls after N in a run.

## What leaves your machine

- Each screen not found in the memory is sent to Anthropic as an image, with the recent text of
  the session, to be read and translated; the game's title may be sent to look up its
  established names. Anthropic's terms for your account apply.
- With the optional services (`docs/recipes/`), the game's sound and the translated lines go to
  the machine you set them up on, on your own network.
- The text reading models are downloaded from Hugging Face on first use, and the library that
  reads them may ask Hugging Face whether they changed when the server starts.
- Nothing else: no telemetry, no update check. What the server keeps (the memory per game, the
  journal of screens, the logs) stays in its `data` folder.

## The server on the network

- By default the server answers this machine only.
- Opened to the network (`--host 0.0.0.0`, or the Docker container), it asks every call for a
  token, made at its first start and kept in `data/token`. `--no-token` turns that off; use it
  only on a network you trust.
- The optional voice and speech services have no access control: keep them on `127.0.0.1` and
  reach them through an SSH tunnel, or on a private network only.
- Never open any of these ports to the internet.

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private vulnerability reporting: the Security tab
of this repository, then "Report a vulnerability".
Palimpsest is a pre-release maintained in spare time: fixes go into the next release; older
releases are not patched.
