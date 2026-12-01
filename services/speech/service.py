# SPDX-License-Identifier: AGPL-3.0-only
"""The speech service Palimpsest's server asks to speak a translated line (setting "Spoken
translation"). Early and little tested. How to set it up: docs/recipes/spoken-translation.md.

    python service.py --engine kyutai --port 8091 [--host 127.0.0.1]

One engine per process, in that engine's own venv (their dependencies conflict). Standard
library HTTP only:

    GET  /health         {"engine", "lang": [...], "rate", "busy"}
    GET  /voices         [{"id", "lang", "gender", "styles": {tone: voice id}}]; the genders from
                         voices-<engine>.json next to this file (voice_meta.py), when there
    POST /speak          {"text", "voice", "tone", "lang", "id"} -> raw int16 mono PCM, streamed
                         (header X-Rate); the answer ends when the line is spoken

A new /speak stops the one being made (the player moved on): only one line is made at a time,
the newest. The engine maps the tone to what it can do (a style sample, a voice's variant, a
pace); a tone it cannot do is spoken neutral.
"""

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HF_HOME = os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))  # Hugging Face's cache
sys.path.insert(0, HERE)


class Stopped(Exception):
    """A newer line came: this one is dropped."""


class Engine:
    rate = 24000
    langs = ()

    def voices(self):
        return []

    def speak(self, text, voice, tone, lang, chunk, alive):
        """Calls chunk(float32 mono array) as audio is made; alive() false -> raise Stopped."""
        raise NotImplementedError


class Kokoro(Engine):
    """Kokoro 82M: no style control; the tone only shapes the speed."""
    langs = ("en", "fr")
    SPEED = {"angry": 1.1, "shout": 1.1, "hesitant": 0.85, "sad": 0.9, "whisper": 0.95, "scared": 1.1}

    def __init__(self):
        from kokoro import KPipeline
        self.pipes = {"en": KPipeline(lang_code="a", device="cuda"), "fr": KPipeline(lang_code="f", device="cuda")}
        voices = os.path.join(HF_HOME, "hub", "models--hexgrad--Kokoro-82M", "snapshots")
        names = set()
        for root, _, files in os.walk(voices):
            names |= {f[:-3] for f in files if f.endswith(".pt")}
        self.names = sorted(names) or ["af_heart", "ff_siwis"]

    def voices(self):
        lang = {"a": "en", "b": "en", "f": "fr"}
        return [{"id": n, "lang": lang.get(n[0], "other"), "gender": {"f": "female", "m": "male"}.get(n[1], ""),
                 "styles": {}} for n in self.names]

    def speak(self, text, voice, tone, lang, chunk, alive):
        for r in self.pipes[lang](text, voice=voice, speed=self.SPEED.get(tone, 1.0)):
            if not alive():
                raise Stopped()
            chunk(r.audio.cpu().numpy())


class Kyutai(Engine):
    """Kyutai TTS 1.6B en/fr: streams 80 ms frames; the voice (and so the style) is a sample."""
    langs = ("en", "fr")

    def __init__(self):
        import torch
        from moshi.models.loaders import CheckpointInfo
        from moshi.models.tts import DEFAULT_DSM_TTS_REPO, TTSModel
        self.torch = torch
        self.m = TTSModel.from_checkpoint_info(CheckpointInfo.from_hf_repo(DEFAULT_DSM_TTS_REPO), n_q=32, temp=0.6,
                                               device="cuda", dtype=torch.float16)
        self.rate = self.m.mimi.sample_rate
        self.conds = {}
        hub = os.path.join(HF_HOME, "hub", "models--kyutai--tts-voices", "snapshots")
        self.files = []
        for root, _, files in os.walk(hub):
            rel = os.path.relpath(root, hub).split(os.sep)[1:]
            self.files += ["/".join(rel + [f.split(".wav.")[0] + ".wav"]) for f in files if f.endswith(".safetensors")]
        self.files = sorted(set(self.files))

    def voices(self):
        out, styled = [], {}
        for f in self.files:
            top, name = f.split("/")[0], f.split("/")[-1]
            if top == "expresso":
                # ex03-ex01_angry_001_channel1_201s.wav: speaker ex03 (channel1) or ex01 (channel2)
                pair, style = name.split("_")[0], name.split("_")[1]
                who = pair.split("-")[0] if "channel1" in name else pair.split("-")[1]
                styled.setdefault(who, {}).setdefault(style, f)
            else:
                lang = "fr" if "/fr/" in f or any(k in name for k in ("developpeuse", "fabien")) else "en"
                if top == "cml-tts" and "_enhanced" not in name:
                    continue  # the enhanced copy of each sample is the clean one
                out.append({"id": f, "lang": lang, "gender": "", "styles": {}})
        for who, styles in sorted(styled.items()):
            base = styles.get("default") or styles.get("calm") or next(iter(styles.values()))
            tones = {"angry": "angry", "shout": "projected", "whisper": "whisper", "sad": "sad", "happy": "happy",
                     "hesitant": "confused", "scared": "fearful", "surprised": "awe"}
            out.append({"id": base, "lang": "en", "gender": "", "speaker": who,
                        "styles": {t: styles[s] for t, s in tones.items() if s in styles}})
        return out

    def cond(self, voice):
        if voice not in self.conds:
            self.conds[voice] = self.m.make_condition_attributes([self.m.get_voice_path(voice)], cfg_coef=2.0)
        return self.conds[voice]

    def speak(self, text, voice, tone, lang, chunk, alive):
        torch, m = self.torch, self.m
        styles = next((v["styles"] for v in self.voices_cache() if v["id"] == voice), {})
        voice = styles.get(tone, voice)
        entries = m.prepare_script([text], padding_between=1)
        frames = []

        def on_frame(frame):
            if not alive():
                raise Stopped()
            if (frame != -1).all():
                pcm = m.mimi.decode(frame[:, 1:, :]).float().cpu().numpy()[0, 0]
                chunk(np.clip(pcm, -1, 1))

        with m.mimi.streaming(1), torch.no_grad():
            m.generate([entries], [self.cond(voice)], on_frame=on_frame)

    def voices_cache(self):
        if not hasattr(self, "_voices"):
            self._voices = self.voices()
        return self._voices


class Xtts(Engine):
    """XTTS-v2: 58 studio voices in 17 languages, streamed; no style control: the tone shapes the
    pace and the sampling temperature only."""
    langs = ("fr", "en", "es", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko", "hi")
    PACE = {"angry": (1.1, 0.85), "shout": (1.1, 0.9), "hesitant": (0.85, 0.75), "sad": (0.9, 0.7),
            "whisper": (0.95, 0.6), "scared": (1.1, 0.85), "happy": (1.05, 0.8), "surprised": (1.05, 0.85)}

    def __init__(self):
        import glob
        import torch
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts as Model
        snap = glob.glob(os.path.join(HF_HOME, "hub", "models--coqui--XTTS-v2",
                                      "snapshots", "*"))[0]
        cfg = XttsConfig()
        cfg.load_json(os.path.join(snap, "config.json"))
        self.m = Model.init_from_config(cfg)
        self.m.load_checkpoint(cfg, checkpoint_dir=snap, use_deepspeed=False)
        self.m.cuda()
        self.torch = torch
        self.speakers = self.m.speaker_manager.speakers

    def voices(self):
        return [{"id": n, "lang": lang, "gender": "", "styles": {}}
                for lang in ("fr", "en") for n in self.speakers]

    def speak(self, text, voice, tone, lang, chunk, alive):
        v = self.speakers.get(voice) or next(iter(self.speakers.values()))
        speed, temp = self.PACE.get(tone, (1.0, 0.75))
        with self.torch.no_grad():
            for c in self.m.inference_stream(text, lang, v["gpt_cond_latent"], v["speaker_embedding"],
                                             speed=speed, temperature=temp, enable_text_splitting=True):
                if not alive():
                    raise Stopped()
                chunk(c.float().cpu().numpy())


ENGINES = {"kokoro": Kokoro, "kyutai": Kyutai, "xtts": Xtts}


def serve(engine, host, port):
    lock = threading.Lock()
    newest = {"n": 0}
    busy = {"since": None}
    # Each voice's gender, heard once by voice_meta.py, when the file is here.
    path = os.path.join(HERE, f"voices-{type(engine).__name__.lower()}.json")
    meta = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def answer(self, obj, status=200):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self.answer({"engine": type(engine).__name__.lower(), "lang": list(engine.langs),
                                    "rate": engine.rate, "busy": busy["since"] is not None})
            if self.path == "/voices":
                return self.answer([dict(v, gender=v.get("gender") or (meta.get(v["id"]) or {}).get("gender", ""))
                                    for v in engine.voices()])
            self.answer({"error": "not found"}, 404)

        def do_POST(self):
            if self.path != "/speak":
                return self.answer({"error": "not found"}, 404)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                text = str(body["text"]).strip()
            except (ValueError, KeyError) as e:
                return self.answer({"error": f"bad request: {e}"}, 400)
            newest["n"] += 1
            me = newest["n"]
            alive = lambda: newest["n"] == me  # noqa: E731
            with lock:  # the older line sees it is not the newest and stops at its next frame
                if not alive():
                    return self.answer({"error": "superseded"}, 409)
                t0, sent = time.time(), [0, None]

                def chunk(audio):
                    pcm = (np.asarray(audio, dtype=np.float32).reshape(-1) * 32767).astype("<i2").tobytes()
                    if sent[1] is None:  # the status waits for the first audio: an early failure is a 500
                        sent[1] = time.time() - t0
                        self.send_response(200)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("X-Rate", str(engine.rate))
                        self.end_headers()
                    sent[0] += len(pcm) // 2
                    self.wfile.write(pcm)
                    self.wfile.flush()

                busy["since"] = t0
                try:
                    engine.speak(text, body.get("voice") or None, body.get("tone") or "neutral",
                                 body.get("lang") or engine.langs[0], chunk, alive)
                    if sent[1] is None:
                        self.answer({"error": "nothing to say"}, 422)
                        return
                    print(f"spoke {len(text)} chars: first {sent[1] or 0:.2f}s, {sent[0] / engine.rate:.2f}s audio "
                          f"in {time.time() - t0:.2f}s", flush=True)
                except Stopped:
                    print("stopped: a newer line came", flush=True)
                    if sent[1] is None:
                        self.answer({"error": "superseded"}, 409)
                except (BrokenPipeError, ConnectionResetError):
                    print("the server hung up", flush=True)
                except Exception as e:  # before any audio, the server is told why; after, the stream ends early
                    print(f"failed: {e!r}", flush=True)
                    if sent[1] is None:
                        self.answer({"error": f"{type(e).__name__}: {e}"[:200]}, 500)
                finally:
                    busy["since"] = None

        def log_message(self, *args):
            pass

    print(f"{type(engine).__name__} ready on {host}:{port}", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=sorted(ENGINES), required=True)
    ap.add_argument("--host", default="127.0.0.1")  # no access control: an SSH tunnel, or a private network
    ap.add_argument("--port", type=int, default=8091)
    a = ap.parse_args()
    serve(ENGINES[a.engine](), a.host, a.port)
