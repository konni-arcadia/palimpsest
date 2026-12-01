# Recipe: spoken translation

**Early and little tested.** The translated dialogue and narration are spoken aloud, one voice
per character, by a speech service on a machine with an NVIDIA GPU. French and English.

1. On the GPU machine (about 4.5 GB of free video memory), Python 3.12 and a venv:

   ```sh
   pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
   pip install moshi==0.2.13
   ```

2. Copy `services/speech/` there and start it (the model, Kyutai TTS 1.6B en/fr, is fetched from
   Hugging Face on first start; read its license and its voices' licenses, some are
   non-commercial):

   ```sh
   python service.py --engine kyutai --port 8091
   ```

3. From the Palimpsest machine, reach it through an SSH tunnel (the service has no access
   control): `ssh -L 8091:127.0.0.1:8091 <user>@<gpu-machine>`.

4. `PALIMPSEST_SPEECH_URL=http://127.0.0.1:8091` in `.env` (or "Speech service address" on the
   settings page), and tick **Spoken translation**, or `--speech` with `--in-frame`.

When the service cannot be reached, the indicator shows VOICE and the translation goes on silent.
