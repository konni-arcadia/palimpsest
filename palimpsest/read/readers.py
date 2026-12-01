# SPDX-License-Identifier: AGPL-3.0-only
"""Japanese OCR engines behind one interface.

Each reader takes an RGB frame (numpy, native resolution) and returns a list of lines
{text, box, chars?}, box being (x, y, w, h) in native pixels. `chars`, when the engine gives
them, are per-character boxes, used to crop glyphs for visual checking.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image



def upscale(frame, k):
    h, w = frame.shape[:2]
    return np.asarray(Image.fromarray(frame).resize((w * k, h * k), Image.NEAREST))


class Vision:
    name = "vision"

    def __init__(self):
        from palimpsest.read import textdetect
        self.t = textdetect

    def read(self, frame):
        return [{"text": l["text"], "box": l["box"]} for l in self.t.detect(frame, scale=3)]


class ExactResize:
    """What MeikiOCR's module sees as `cv2`: its resizes made bit-exact. OpenCV's INTER_LINEAR is
    computed with each processor's own code (NEON on Arm, SSE and AVX on x86-64) and gives other
    pixels for the same image, so the Mac and the bench hosts read some frames otherwise;
    INTER_LINEAR_EXACT gives the same pixels everywhere. Anything else of cv2 is refused: the
    library is only known to use these two names."""

    def __init__(self, cv):
        self.cv = cv
        self.INTER_LINEAR = cv.INTER_LINEAR

    def resize(self, image, size, interpolation=None):
        if interpolation != self.cv.INTER_LINEAR:
            raise RuntimeError(f"MeikiOCR asked cv2.resize for interpolation {interpolation}, not INTER_LINEAR")
        return self.cv.resize(image, size, interpolation=self.cv.INTER_LINEAR_EXACT)

    def __getattr__(self, name):
        raise AttributeError(f"MeikiOCR uses cv2.{name}, which the exact resize does not know")


# What MeikiOCR's code names of cv2, and how often: its three resizes (the detection's input,
# a horizontal line's crop, a vertical line's segment), each asked as INTER_LINEAR.
MEIKI_CV2 = {"resize": 3, "INTER_LINEAR": 3}


def exact_resize(module):
    """Make `module` (meikiocr.ocr) resize bit-exactly, in this process, without touching the
    installed file. Fails loudly when the library's code no longer names cv2 as expected (a new
    version: look again before trusting the reading on two machines)."""
    import collections
    import inspect
    import re
    if isinstance(module.cv2, ExactResize):
        return
    used = collections.Counter(re.findall(r"\bcv2\.(\w+)", inspect.getsource(module)))
    if dict(used) != MEIKI_CV2:
        raise RuntimeError(f"{module.__name__} names cv2 as {dict(used)}, not {MEIKI_CV2}: "
                           "the exact resize no longer knows its code")
    module.cv2 = ExactResize(module.cv2)


class Meiki:
    """MeikiOCR: detection and recognition trained on game text. `threads`: (intra-op, inter-op)
    threads for onnxruntime (here and in Rapid), or None for its default, a thread per core. Its
    resizes are made bit-exact (`exact_resize`), so that every machine reads a frame alike."""
    name = "meiki"

    def __init__(self, scale=1, threads=None):
        from meikiocr import MeikiOCR
        from meikiocr import ocr as m
        exact_resize(m)
        self.ocr, self.scale = MeikiOCR(), scale
        if threads:
            # MeikiOCR takes no session options: its three sessions are made again with them,
            # its own settings kept (all graph optimisations, no spinning threads).
            import onnxruntime as ort
            from meikiocr import ocr as m
            o = ort.SessionOptions()
            o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            o.intra_op_num_threads, o.inter_op_num_threads = threads
            o.add_session_config_entry("session.intra_op.allow_spinning", "0")
            o.add_session_config_entry("session.inter_op.allow_spinning", "0")
            providers = self.ocr.det_session.get_providers()
            for attr, repo, name in (("det_session", m.DET_MODEL_REPO, m.DET_MODEL_NAME),
                                     ("rec_session", m.REC_MODEL_REPO, m.REC_MODEL_NAME),
                                     ("vrec_session", m.REC_MODEL_REPO, m.VREC_MODEL_NAME)):
                setattr(self.ocr, attr, ort.InferenceSession(m._get_model_path(repo, name), sess_options=o,
                                                             providers=providers))

    def read(self, frame):
        k = self.scale
        img = upscale(frame, k)[:, :, ::-1].copy()  # BGR, as cv2 gives it
        return self.lines(self.ocr.run_ocr(img))

    def read_boxes(self, frame, boxes, sure=0.6):
        """Recognition alone on lines whose boxes (x0, y0, x1, y1) are known (the classic
        finder's), in one batch: the detection resizes whatever it is given to 960x544, so a
        small crop costs it as much as the whole frame. One line or None per box: None where
        the characters' mean confidence is under `sure` (without the detection, artwork is read
        as text too: 0.2 to 0.45 on it, 0.7 and over on text, on a PC-98 screen)."""
        k = self.scale
        img = upscale(frame, k)[:, :, ::-1].copy()
        found = [{"bbox": [v * k for v in b]} for b in boxes]
        results = [{"text": "", "chars": [], "is_vertical": False} for _ in found]
        self.ocr._process_recognition_pipeline(img, found, list(range(len(found))), results, 0.1, 1.0, False)
        return [self.lines([r])[0] if r["text"] and np.mean([c["conf"] for c in r["chars"]]) >= sure else None
                for r in results]

    def lines(self, results):
        k = self.scale
        lines = []
        for line in results:
            if not line["text"]:
                continue
            chars = [{"char": c["char"], "box": [round(v / k) for v in
                                                 (c["bbox"][0], c["bbox"][1], c["bbox"][2] - c["bbox"][0],
                                                  c["bbox"][3] - c["bbox"][1])]}
                     for c in line["chars"]]
            xs = [c["box"][0] for c in chars] + [c["box"][0] + c["box"][2] for c in chars]
            ys = [c["box"][1] for c in chars] + [c["box"][1] + c["box"][3] for c in chars]
            lines.append({"text": line["text"], "box": [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)],
                          "chars": chars})
        return lines


class Rapid:
    """PaddleOCR's PP-OCR models (Japanese recognition) through RapidOCR and ONNX Runtime."""
    name = "paddle"

    def __init__(self, scale=3, threads=None):
        from rapidocr import LangRec, RapidOCR
        params = {"Rec.lang_type": LangRec.JAPAN}
        if threads:
            params |= {"EngineConfig.onnxruntime.intra_op_num_threads": threads[0],
                       "EngineConfig.onnxruntime.inter_op_num_threads": threads[1]}
        self.ocr = RapidOCR(params=params)
        self.scale = scale

    def read(self, frame):
        k = self.scale
        r = self.ocr(upscale(frame, k))
        if r.txts is None:
            return []
        lines = []
        for box, text in zip(r.boxes, r.txts):
            xs, ys = box[:, 0] / k, box[:, 1] / k
            lines.append({"text": text, "box": [round(xs.min()), round(ys.min()),
                                                round(xs.max() - xs.min()), round(ys.max() - ys.min())]})
        return lines

    def read_lines(self, frame, boxes):
        """The text in each of `boxes` (x, y, w, h), by recognition alone on its crop, with a
        margin of a quarter of its height: no detection over the whole frame, which costs ten
        times the recognition on a 640x400 screen. "" where nothing is read for sure."""
        if not boxes:
            return []
        h, w = frame.shape[:2]
        crops = []
        for x, y, bw, bh in boxes:
            pad = max(2, bh // 4)
            crop = frame[max(0, y - pad): min(h, y + bh + pad), max(0, x - pad): min(w, x + bw + pad)]
            crops.append(upscale(crop, self.scale) if crop.size else np.zeros((8, 8, 3), np.uint8))
        r = self.ocr.recognize_txt(crops)
        return [t if s >= self.ocr.text_score else "" for t, s in zip(r.txts, r.scores)]


class MangaOcr:
    """manga-ocr recognises one text region at a time; regions come from another reader."""
    name = "manga"

    def __init__(self, regions, scale=3):
        from manga_ocr import MangaOcr as M
        self.ocr, self.regions, self.scale = M(), regions, scale

    def read(self, frame):
        h, w = frame.shape[:2]
        lines = []
        for r in self.regions.read(frame):
            x, y, bw, bh = r["box"]
            pad = max(2, bh // 4)
            crop = frame[max(0, y - pad): min(h, y + bh + pad), max(0, x - pad): min(w, x + bw + pad)]
            if crop.size == 0:
                continue
            text = self.ocr(Image.fromarray(upscale(crop, self.scale)))
            lines.append({"text": text, "box": r["box"]})
        return lines
