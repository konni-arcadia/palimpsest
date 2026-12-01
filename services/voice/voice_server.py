# SPDX-License-Identifier: AGPL-3.0-only
"""The voice service: live speech recognition for a game's sound, on a machine with an NVIDIA GPU.
The Palimpsest server sends it the game's sound and gets back the spoken lines, which it
translates and draws as subtitles (setting "Subtitles for voices"). How to set it up:
docs/recipes/voice-subtitles.md.

    python voice_server.py [--host 127.0.0.1] [--port 4420] [--model anime] [--separate]

POST /audio   body: int16 mono samples, the next ones of the stream, at X-Rate per second
              (default 16000; resampled to 16 kHz chunk by chunk); X-Start gives the first
              one's index in the stream at that rate; a jump starts a new stream. Answer: JSON {"lines": [...], "speaking": bool, "error": ...}
              with the lines finished since the last call, each
              {start, end (seconds of the stream), text, asr_ms, queued_ms}.
GET  /status  the model, the lines done, the latency so far.

Silero VAD runs on every 32 ms window as the samples come (VADIterator); a line ends after
MIN_SILENCE of silence, or at MOST seconds. Each line is transcribed on its own thread, so a
POST never waits for the model: its text comes with a later POST. With --separate, Demucs takes
the voice out of the music first (slower, a little more accurate).

The service has no access control: keep it on 127.0.0.1 and reach it through an SSH tunnel, or
on a private network only.
"""

import argparse
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

RATE = 16000
WINDOW = 512        # Silero's window at 16 kHz
MIN_SILENCE = 300   # ms of silence that end a line
PAD = 150           # ms kept before and after
MOST = 12.0         # seconds a line is cut at
KEEP = 60 * RATE    # samples of the stream kept

MODELS = {  # short names for Hugging Face ids; any other id is used as it is
    "anime": "litagin/anime-whisper",
    "kotoba": "kotoba-tech/kotoba-whisper-v2.0",
    "turbo": "openai/whisper-large-v3-turbo",
}


def to_16k(audio, rate):
    """Mono float32 at 16 kHz."""
    import torchaudio.functional as F
    mono = torch.from_numpy(audio.mean(axis=1) if audio.ndim == 2 else audio).float()
    return F.resample(mono, rate, RATE).numpy() if rate != RATE else mono.numpy()


def separate(audio, rate):
    """The vocals stem of htdemucs, at the input's rate, and the seconds it took."""
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    t = time.time()
    model = get_model("htdemucs").cuda().eval()
    wav = torch.from_numpy(audio.T.copy()).float()
    if rate != model.samplerate:
        import torchaudio.functional as F
        wav = F.resample(wav, rate, model.samplerate)
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / (ref.std() + 1e-8)
    with torch.no_grad():
        out = apply_model(model, wav[None].cuda(), split=True, overlap=0.25, progress=False)[0]
    vocals = out[model.sources.index("vocals")] * (ref.std() + 1e-8) + ref.mean()
    vocals = vocals.cpu()
    if rate != model.samplerate:
        import torchaudio.functional as F
        vocals = F.resample(vocals, model.samplerate, rate)
    del model
    torch.cuda.empty_cache()
    return vocals.numpy().T, time.time() - t




class Stream:
    def __init__(self, args):
        from silero_vad import VADIterator, load_silero_vad
        self.args = args
        self.vad = VADIterator(load_silero_vad(), threshold=0.5, sampling_rate=RATE,
                               min_silence_duration_ms=MIN_SILENCE, speech_pad_ms=PAD)
        self.buf = np.zeros(0, np.float32)  # the last KEEP samples
        self.base = 0                       # stream index of buf[0]
        self.end = 0                        # stream index after the last sample
        self.fed = 0                        # stream index fed to the VAD
        self.start = None                   # stream index where the current line began
        self.vad_base = 0                   # stream index the VAD counts its samples from
        self.feeding = threading.Lock()
        self.done, self.lock = [], threading.Lock()
        self.jobs = queue.Queue()
        self.pipe = asr_pipeline(args.model)
        self.times = []
        threading.Thread(target=self.work, daemon=True).start()

    def reset(self, at):
        self.vad.reset_states()
        self.buf, self.base, self.end, self.fed, self.start = np.zeros(0, np.float32), at, at, at, None
        self.vad_base = at

    def feed(self, samples, at):
        if at != self.end:
            self.reset(at)
        self.buf = np.concatenate([self.buf, np.asarray(samples, np.float32) / 32768])
        self.end += len(samples)
        if len(self.buf) > KEEP:
            cut = len(self.buf) - KEEP
            self.buf, self.base = self.buf[cut:], self.base + cut
        while self.end - self.fed >= WINDOW:
            k = self.fed - self.base
            ev = self.vad(torch.from_numpy(self.buf[k:k + WINDOW].copy()), return_seconds=False)
            self.fed += WINDOW
            if ev and "start" in ev and self.start is None:
                self.start = max(self.base, self.vad_base + int(ev["start"]))
            elif ev and "end" in ev and self.start is not None:
                self.cut(self.vad_base + int(ev["end"]))
            elif self.start is not None and self.fed - self.start > MOST * RATE:
                self.cut(self.fed)

    def cut(self, end):
        a, b = self.start - self.base, min(end, self.end) - self.base
        self.jobs.put((self.start, end, self.buf[max(0, a):b].copy(), time.time()))
        self.start = None

    def work(self):
        while True:
            start, end, clip, queued = self.jobs.get()
            t = time.time()
            try:
                if self.args.separate:
                    clip = to_16k(separate(np.stack([clip, clip], 1), RATE)[0], RATE)
                text = transcribe(self.pipe, self.args.model, clip)
                err = None
            except Exception as e:  # the client shows it on the indicator
                text, err = "", f"{type(e).__name__}: {e}"
            ms = (time.time() - t) * 1000
            line = {"start": start / RATE, "end": end / RATE, "text": text, "asr_ms": round(ms),
                    "queued_ms": round((t - queued) * 1000), "error": err}
            with self.lock:
                self.done.append(line)
                self.times.append(ms)


def asr_pipeline(name):
    from transformers import pipeline
    return pipeline("automatic-speech-recognition", model=MODELS.get(name, name), torch_dtype=torch.float16,
                    device="cuda")


def transcribe(pipe, name, clip):
    kwargs = {"language": "ja", "task": "transcribe"}
    if name == "anime":
        kwargs.update(no_repeat_ngram_size=0, repetition_penalty=1.0)
    return pipe({"raw": clip, "sampling_rate": RATE}, generate_kwargs=kwargs)["text"].strip()


def serve(args):
    stream = Stream(args)
    transcribe(stream.pipe, args.model, np.zeros(RATE, np.float32))  # warm up

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/audio":
                return self.reply({"error": "not found"}, 404)
            try:
                n = int(self.headers.get("Content-Length", 0))
                samples = np.frombuffer(self.rfile.read(n), np.int16)
                rate = int(self.headers.get("X-Rate", RATE))
                at = self.headers.get("X-Start")
                if at is None:
                    at = stream.end
                elif rate != RATE:  # exact indices at 16 kHz: each chunk trimmed or padded to its share
                    import torchaudio.functional as F
                    first, last = round(int(at) * RATE / rate), round((int(at) + len(samples)) * RATE / rate)
                    out = F.resample(torch.from_numpy(samples.astype(np.float32)), rate, RATE).numpy()
                    samples = np.pad(out, (0, max(0, last - first - len(out))))[:last - first]
                    at = first
                else:
                    at = int(at)
                with stream.feeding:
                    stream.feed(samples, at)
                with stream.lock:
                    lines, stream.done = stream.done, []
                self.reply({"lines": lines, "speaking": stream.start is not None})
            except Exception as e:
                self.reply({"lines": [], "error": f"{type(e).__name__}: {e}"}, 500)

        def do_GET(self):
            t = sorted(stream.times)
            self.reply({"model": args.model, "separate": args.separate, "lines": len(t),
                        "asr_ms_median": t[len(t) // 2] if t else None})

    print(f"voice server on {args.host}:{args.port}, model {args.model}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")  # reached through an ssh tunnel
    ap.add_argument("--port", type=int, default=4420)
    ap.add_argument("--model", default="anime")
    ap.add_argument("--separate", action="store_true")
    serve(ap.parse_args())


if __name__ == "__main__":
    main()
