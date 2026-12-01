# Recipe: subtitles for voices

Some games speak lines that are not written on screen. With this setting, Palimpsest listens to
the game's sound, transcribes each spoken line, translates it with the game's names and draws it
as a subtitle at the bottom of the screen. This page explains how to set up the speech
recognition it needs on a machine of yours. Palimpsest neither ships nor downloads the speech
model: the voice service fetches it from Hugging Face on first start, and you accept its license.

Experimental. Japanese speech only.

## How it works

- The wrapper core hands the game's sound to the Palimpsest server, which sends it to the **voice
  service** (`services/voice/voice_server.py`) on a machine with an NVIDIA GPU.
- The service finds where each line starts and ends (Silero VAD), then transcribes it
  (anime-whisper, a Whisper model fine-tuned on Japanese game and anime speech): 0.2 to 0.4 s a
  line on an RTX 2080 Ti.
- The server translates the line with the game's glossary and shows it. A translation of the
  screen always comes first: the subtitle waits under it, and moves off the game's own text box.
- Each line is kept in the game's seed with a fingerprint of its sound. The next time it is heard,
  it shows at its start, with no recognition and no translation.
- Every failure shows on the in-game indicator: the service unreachable, a line that cannot be
  recognised or translated, a subtitle later than 6 s.

## What you need

- A machine with an NVIDIA GPU and about 2 GB of free video memory, on your local network: the
  "GPU machine" below. It can be the one you play on. Measured on an RTX 2080 Ti.
- Python 3.12 on it.
- Palimpsest running with the wrapper core (`--in-frame`): only the wrapper core passes the
  game's sound.

## 1. Install the voice service on the GPU machine

Copy the `services/voice/` folder there, then, inside it:

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux: . .venv/bin/activate
pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Pick the PyTorch index that matches your CUDA version (`cu126` is CUDA 12.6).

## 2. Start it

```sh
python voice_server.py --port 4420
```

The first start downloads the model (`litagin/anime-whisper`, a few GB) into the Hugging Face
cache. It prints `voice server on 127.0.0.1:4420, model anime` when ready.

Options:

- `--model kotoba` uses `kotoba-tech/kotoba-whisper-v2.0`, and `--model turbo` uses
  `openai/whisper-large-v3-turbo`; any other Hugging Face id of a Whisper model works too.
  anime-whisper is the most accurate on game voices.
- `--separate` takes the voice out of the music first (Demucs; `pip install demucs==4.1.0`).
  A little more accurate, slower.

## 3. Reach it from the machine that runs Palimpsest

The service has **no access control**: anyone who reaches it can send it sound. Keep it on
`127.0.0.1` (the default) and reach it through an SSH tunnel. From the Palimpsest machine:

```sh
ssh -L 4420:127.0.0.1:4420 <user>@<gpu-machine> "<the command of step 2, with its venv's python>"
```

The address is then `http://127.0.0.1:4420`. If you run both on the same machine, no tunnel is
needed. Only with `--host 0.0.0.0` does it listen on the network: then on a private network
only, never on the internet.

## 4. Turn it on in Palimpsest

- In `.env`: `PALIMPSEST_VOICE_URL=http://127.0.0.1:4420`, or set "Voice service address" on
  the settings page.
- Tick **Subtitles for voices** on the settings page, or add `--voice-subs` to the server's
  command line (with `--in-frame`).
- The subtitles' fonts are the server's font ladder at 10 px and up, the largest first;
  `--voice-font PATH:SIZE ...` names others.

## Stopping it

Stop `voice_server.py` on the GPU machine (closing the SSH session may not stop it on Windows:
stop its process). Palimpsest goes on without subtitles; lines already kept in a game's seed
still show.

## Licenses

anime-whisper's weights are under the MIT license. It is fine-tuned from
kotoba-tech/kotoba-whisper-v2.0 on a dataset of commercial visual-novel speech; read both model
cards before you use it. Silero VAD is under the MIT license, Demucs under the MIT license.
