# SPDX-License-Identifier: AGPL-3.0-only
"""Way A: a small detector trained on model-made labels, run on the processor.

The network (trained there; its README says how to make the
weights again) looks at the frame at its own resolution and answers on a grid of stride 8: per
cell, whether a window's centre region lies there, the window's distances to the cell's centre,
its class among the five windows and whether it is framed; and the same for the labels to keep.
This file runs it with onnxruntime on the processor (no torch, no platform-specific
acceleration, within OMP_NUM_THREADS) and turns its answer into the format:

    d = Detector()                        # <data>/region-detector/detector.onnx and its .json
    d.regions(frame)                      # regions.screen(size, [...], "detector", ms=...) or None

- `prepare(frame)`: the frame (H x W x 3, uint8, RGB) as the network's input: 0-1 floats,
  channels first, padded with zeros on the right and the bottom to a multiple of 32;
- `decode(out, size, ...)`: the cells above the thresholds as boxes in the frame's pixels,
  overlapping boxes of one head suppressed (the most confident kept), clipped to the frame. The
  head of the labels to keep is read only with a `keep` threshold: by default it is not (on the
  training games' validation split its marks are right at best 6 times in 10, and a wrong mark
  leaves text untranslated).

The thresholds are the ones tuned on the training games' validation split, kept beside the
weights (`detector.json`); never on the held-out games.
"""

import json
import os
import time
from pathlib import Path

import numpy as np

from palimpsest import regions as R
from palimpsest import regionsource

STRIDE = 8
PAD = 32
WINDOWS = R.WINDOWS  # the network's class order
# `keep` None: the labels-to-keep head is not read (its labels did not prove usable: README).
DEFAULTS = {"window": 0.35, "keep": None, "nms": 0.5, "most": 24}


def data_folder():
    """<data>/region-detector of the main checkout (data/ is ignored by git)."""
    import subprocess
    here = Path(__file__).resolve().parents[1]
    common = subprocess.run(["git", "-C", str(here), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                            capture_output=True, text=True).stdout.strip()
    root = Path(common).parent if common else here
    return root / "data" / "region-detector"


def prepare(frame):
    """The network's input for a frame: (1, 3, H', W') float32, H' and W' the next multiples of 32."""
    a = np.asarray(frame)[:, :, :3]
    h, w = a.shape[:2]
    hp, wp = (h + PAD - 1) // PAD * PAD, (w + PAD - 1) // PAD * PAD
    x = np.zeros((1, 3, hp, wp), np.float32)
    x[0, :, :h, :w] = a.transpose(2, 0, 1) * np.float32(1 / 255)
    return x


def _sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def _boxes(dist, ys, xs):
    """Distances (log of pixels / STRIDE: left, top, right, bottom) at cells (ys, xs) as boxes."""
    d = np.exp(np.clip(dist, -6.0, 6.0)) * STRIDE
    cx, cy = (xs + 0.5) * STRIDE, (ys + 0.5) * STRIDE
    return np.stack([cx - d[0], cy - d[1], cx + d[2], cy + d[3]], axis=1)


def iou_one(box, boxes):
    ix = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    iy = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = ix * iy
    area = (box[2] - box[0]) * (box[3] - box[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter
    return inter / np.maximum(area, 1e-6)


def nms(boxes, scores, at, most):
    """Indices kept, most confident first: a box overlapping a kept one at `at` or more is dropped."""
    order = np.argsort(-scores, kind="stable")
    kept = []
    while order.size and len(kept) < most:
        i = order[0]
        kept.append(i)
        order = order[1:][iou_one(boxes[i], boxes[order[1:]]) < at]
    return kept


def decode(out, size, window=DEFAULTS["window"], keep=DEFAULTS["keep"], nms_at=DEFAULTS["nms"],
           most=DEFAULTS["most"], source="detector"):
    """The network's output (16, H'/8, W'/8) as regions of a frame of `size` (width, height)."""
    out = np.asarray(out, np.float32)
    if out.ndim == 4:
        out = out[0]
    w, h = size
    gh, gw = (h + STRIDE - 1) // STRIDE, (w + STRIDE - 1) // STRIDE  # cells over the frame, not the padding
    out = out[:, :gh, :gw]
    regions = []
    for obj, first, thr in ((0, 1, window), (11, 12, keep)):
        if thr is None:
            continue
        p = _sigmoid(out[obj])
        ys, xs = np.nonzero(p >= thr)
        if not ys.size:
            continue
        scores = p[ys, xs]
        boxes = _boxes(out[first:first + 4, ys, xs], ys, xs)
        for i in nms(boxes, scores, nms_at, most):
            rect = R.clipped([round(float(v), 1) for v in boxes[i]], (w, h))
            if rect is None:
                continue
            if obj == 0:
                logits = out[5:10, ys[i], xs[i]]
                cls = WINDOWS[int(np.argmax(logits))]
                framed = bool(out[10, ys[i], xs[i]] > 0)
            else:
                cls, framed = "label_keep", False
            regions.append(R.region(rect, cls, framed, round(float(scores[i]), 4), source))
    return regions


class Detector(regionsource.Provider):
    name = "detector"

    def __init__(self, weights=None, threads=None, **thresholds):
        """`weights`: the ONNX file (<data>/region-detector/detector.onnx by default), its
        thresholds in the .json beside it; `threads`: the processor threads (OMP_NUM_THREADS, else 2);
        `thresholds`: window, keep, nms, most, over the kept ones."""
        path = Path(weights) if weights else data_folder() / "detector.onnx"
        if not path.exists():
            raise regionsource.NotBuilt(
                f"the region detector's weights are missing: {path} ("
                f"says how to make them: labels, then train.py on a GPU host, then its ONNX export)")
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise regionsource.NotBuilt(f"the region detector needs onnxruntime: {e}")
        meta = path.with_suffix(".json")
        self.meta = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
        self.thresholds = dict(DEFAULTS, **self.meta.get("thresholds", {}), **thresholds)
        opts = ort.SessionOptions()
        n = int(threads or os.environ.get("OMP_NUM_THREADS") or 2)
        opts.intra_op_num_threads = n
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.path = path

    def regions(self, frame, game=None, memory=None):
        """The frame's regions in the format (regions.screen, source "detector"), or None when
        nothing is found."""
        t0 = time.perf_counter()
        a = np.asarray(frame)
        h, w = a.shape[:2]
        out = self.session.run(None, {self.input: prepare(a)})[0]
        t = self.thresholds
        found = decode(out, (w, h), t["window"], t["keep"], t["nms"], int(t["most"]))
        if not found:
            return None
        return R.screen((w, h), found, "detector", ms=1000 * (time.perf_counter() - t0))

    def close(self):
        self.session = None
