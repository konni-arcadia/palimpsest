# Third-party licenses

What Palimpsest uses that others wrote, under which license, and what that means for a public
release and for a possible paid hosted service. Inventory of 2026-11-30, updated 2026-12-01. Libraries were read from
the installed packages' metadata; models from their model cards. Not legal advice: a paid service
needs a professional check.

## Python libraries

All permissive, compatible with any license chosen for Palimpsest, AGPL included.

| Library | License |
|---|---|
| numpy | BSD-3-Clause (and 0BSD, MIT, Zlib, CC0 parts) |
| Pillow | MIT-CMU |
| opencv-python-headless | Apache-2.0 |
| onnxruntime | MIT |
| meikiocr (code) | Apache-2.0 |
| rapidocr | Apache-2.0 |
| anthropic | Apache-2.0 |
| uharfbuzz | Apache-2.0 |
| freetype-py | BSD |
| shapely | BSD-3-Clause |
| pyclipper | MIT |
| pyobjc (macOS only) | MIT |

## The voice service

`services/voice/`, run by the user on their GPU machine with its own environment
(`requirements.txt`), not part of the Python package: torch and torchaudio (BSD-3-Clause),
transformers and accelerate (Apache-2.0), silero-vad (MIT), soundfile (BSD-3-Clause), and
optionally demucs (MIT). The speech service, `services/speech/`, the same way: moshi (MIT).

## Fonts

Every font in `fonts/` is under the SIL Open Font License (Ark Pixel, Fusion Pixel, DotGothic16,
Galmuri, Jersey 10, Micro 5, Noto, Pixelify Sans, Press Start 2P, Unifont). They may be
redistributed with the project as long as their license files travel with them, as they do now.

## Models

A public release ships models in one of three ways, and the obligations differ:

- **bundled**: the file travels inside a package we distribute; we redistribute it and must carry
  its license and notices;
- **fetched**: a library downloads it on first use from its author's page; we do not
  redistribute it, but we cite it and the user accepts its license;
- **recipe**: not wired by default; the documentation explains how a user sets it up on their own
  machine (a home server, for example). We neither ship nor fetch it (`docs/recipes/`).

| Model | Use | Delivery | License | Paid hosted service |
|---|---|---|---|---|
| PaddleOCR detection and recognition (PP-OCR), through RapidOCR | finding text | bundled in the `rapidocr` package | Apache-2.0 | yes |
| DBNet detector (PP-OCRv4 detection, as RapidOCR ships it) | optional text finder | bundled in the `rapidocr_onnxruntime` package | Apache-2.0 | yes |
| MeikiOCR detection and recognition (rtr46/meiki.text.detect.v0, rtr46/meiki.txt.recognition.v0) | reading Japanese | fetched by `meikiocr` from Hugging Face | LGPL-3.0 | yes with its conditions; training data to check |
| LaMa, ONNX port (Carve/LaMa-ONNX) | optional classic erase | path given by the user | Apache-2.0 | yes |
| anime-whisper (litagin/anime-whisper) | voice subtitles | recipe | MIT | to check (training data) |
| Kyutai TTS 1.6B en/fr (kyutai/tts-1.6b-en_fr) and its voices (kyutai/tts-voices) | spoken translation | recipe | model CC-BY 4.0; voices per dataset, CC-BY 4.0 (cml-tts) or CC-BY-NC 4.0 (expresso) | to check (non-commercial voices) |
| Gemma 4 E4B, GGUF | local translation tier | recipe | Gemma 4 license, reportedly Apache-2.0 | to confirm |
| Claude, through the Anthropic API | translation | the user's own key | Anthropic's commercial terms | yes, the intended use |

Notes:

- **PaddleOCR and DBNet.** RapidOCR's model notice (`MODEL_LICENSES.md` in the package, read
  2026-12-01) states that its PaddleOCR-derived ONNX files are under Apache-2.0, copyright Baidu
  and the PaddleOCR rights holders, with no extra model-specific restriction or NOTICE file.
  Redistributing them means giving the Apache-2.0 text and keeping the attribution. The DBNet
  finder uses the same PP-OCRv4 detection file that `rapidocr_onnxruntime` bundles. The
  fine-tuned DBNet weights made in the experiments were trained on screens of commercial games;
  they are not used by default and stay private.
- **MeikiOCR (LGPL-3.0).** The `meikiocr` code is Apache-2.0, and its README calls the models
  permissive, but both model cards on Hugging Face (read 2026-12-01) say LGPL-3.0: the stricter
  statement is the one to follow. The weights are fetched at first use, not shipped. LGPL-3.0
  allows commercial use; the license must be cited and the user must be able to swap the model
  files, which a download path already allows. The models are fine-tuned from D-FINE (Apache-2.0)
  on Japanese video-game text; for a paid hosted service the rights on that training data are
  unclear, as for anime-whisper.
- **anime-whisper.** Recipe only in a public release, with a note that the user accepts its
  license. The weights are MIT, fine-tuned from kotoba-tech/kotoba-whisper-v2.0 on a dataset of
  commercial visual-novel speech (litagin/Galgame_Speech_ASR_16kHz). For a paid hosted service the
  rights on that training data are unclear.
- **Gemma.** Recipe only in a public release, so its terms reach the user directly from Google.
  A hosted service would have to pass on Google's Prohibited Use Policy; Gemma 4's own license page
  is still to be read.
- **Anthropic API.** In a public release each user brings their own key and pays their own calls.
  A hosted service would pay the API itself and bill its users, which the commercial terms allow.

## Emulator side

The wrapper core (`core/palimpsest_core.c`) loads libretro cores, most of which are
GPL. The wrapper should therefore carry a GPL-compatible license (GPL-3.0 or AGPL-3.0); to be
confirmed by a specialist. The translation server is a separate program reached over the network
and is free of that constraint.

## Still to check

Before a public release: nothing blocking. The release notes cite every model above, and the
bundled ones carry the Apache-2.0 text.

Before a paid hosted service, where every model runs on our machines:

- Gemma 4's license page.
- The licenses of kotoba-whisper-v2.0 and of anime-whisper's training dataset.
- The rights on MeikiOCR's training data (Japanese video-game text).
- A professional legal check.
