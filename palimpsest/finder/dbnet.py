# SPDX-License-Identifier: AGPL-3.0-only
"""PP-OCRv4's text detector (DBNet) through plain onnxruntime: a per-pixel text probability and
the boxes it gives, with nothing but onnxruntime, OpenCV and numpy.

    prob, boxes, k = Detector()(a)

The model is the 4.7 MB ONNX that rapidocr_onnxruntime bundles (ch_PP-OCRv4_det_infer.onnx),
kept in <data>/detectors/models. Pre- and post-processing are rapidocr's defaults, written out:
the screen enlarged by the whole number that brings its longer side nearest 1024 pixels (sharp
pixels: the model was trained on text far larger than 8 pixels), then as rapidocr does: the
shorter side brought to 736 at least, both sides to a multiple of 32, pixels scaled to [-1, 1];
the probability above THRESH, dilated by 2 x 2, each contour's minimum-area box kept when its
mean probability is BOX_THRESH or more, pushed out by area * UNCLIP / perimeter.

prob is the probability at the enlarged screen's size (the boxes are taken at the model's own
size, as rapidocr does); boxes are [x0, y0, x1, y1] in the
screen's own pixels, rounded outward; k is the enlargement.

The settings that exist without training are the detector's arguments: thresh (the map's
threshold), box (the box threshold), min_size, unclip, and sides: the longer sides the screen is
enlarged towards, one or more (with two, the boxes of the second scale that do not overlap the
first's by half are added). The defaults are rapidocr's.
"""

import os
from pathlib import Path

import cv2
import numpy as np

THRESH = 0.3
BOX_THRESH = 0.5
UNCLIP = 1.6
MIN_SIZE = 3
LIMIT = 736
MODEL = "ch_PP-OCRv4_det_infer.onnx"


def model_path():
    """The model in <data>/detectors/models; DBNET_MODEL names another file there (a fine-tuned one)."""
    return Path(os.environ["PALIMPSEST_DATA"]) / "detectors" / "models" / os.environ.get("DBNET_MODEL", MODEL)


def enlarge(a, side=1024):
    k = max(1, int(round(float(side) / max(a.shape[:2]))))
    return cv2.resize(a, (a.shape[1] * k, a.shape[0] * k), interpolation=cv2.INTER_NEAREST), k


class Detector:
    def __init__(self, threads=None, thresh=THRESH, box=BOX_THRESH, min_size=MIN_SIZE, unclip=UNCLIP,
                 sides=(1024,)):
        self.thresh, self.box, self.min_size, self.unclip, self.sides = thresh, box, min_size, unclip, tuple(sides)
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads or int(os.environ.get("OMP_NUM_THREADS", "2"))
        o.inter_op_num_threads = 1
        self.s = ort.InferenceSession(str(model_path()), o, providers=["CPUExecutionProvider"])
        self.name = self.s.get_inputs()[0].name

    def prob(self, big):
        """The text probability at the model's size (big: RGB)."""
        h, w = big.shape[:2]
        r = LIMIT / float(min(h, w)) if min(h, w) < LIMIT else 1.0
        rh, rw = max(32, int(round(h * r / 32) * 32)), max(32, int(round(w * r / 32) * 32))
        x = cv2.resize(big[:, :, ::-1], (rw, rh))                    # the model was trained on BGR
        x = ((x.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
        return self.s.run(None, {self.name: x})[0][0, 0]

    def scale(self, a, side):
        """The probability at the model's size for one enlargement, and its pixel in screen pixels."""
        big, k = enlarge(a, side)
        p = self.prob(big)
        return p, big.shape[1] / float(p.shape[1]) / k, big.shape[0] / float(p.shape[0]) / k, big, k

    def __call__(self, a):
        out, first = [], None
        for side in self.sides:
            p, sx, sy, big, k = self.scale(a, side)
            bs = boxes(p, sx, sy, a.shape[1], a.shape[0], self.thresh, self.box, self.min_size, self.unclip)
            if first is None:
                first, out = (cv2.resize(p, (big.shape[1], big.shape[0])), k), bs
            else:
                out += [b for b in bs if not any(_half(b, o) for o in out)]
        return first[0], out, first[1]


def _half(b, o):
    """b overlaps o by half of the smaller one's area."""
    x0, y0, x1, y1 = max(b[0], o[0]), max(b[1], o[1]), min(b[2], o[2]), min(b[3], o[3])
    if x1 <= x0 or y1 <= y0:
        return False
    small = min((b[2] - b[0]) * (b[3] - b[1]), (o[2] - o[0]) * (o[3] - o[1]))
    return (x1 - x0) * (y1 - y0) >= 0.5 * small


def boxes(p, sx, sy, w, h, thresh=THRESH, box=BOX_THRESH, min_size=MIN_SIZE, unclip=UNCLIP, why=None):
    """rapidocr's boxes from the probability, brought back to the screen (sx, sy: one pixel of
    the probability in screen pixels). why, a list: every contour is appended to it with its
    fate ("kept", "small", "score", "small after unclip") and its mean probability."""
    mask = cv2.dilate((p > thresh).astype(np.uint8), np.ones((2, 2), np.uint8))
    cs, _ = cv2.findContours(mask * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        rect = cv2.minAreaRect(c)
        cx, cy, cw, ch = cv2.boundingRect(c)
        where = [int(cx * sx), int(cy * sy), int(np.ceil((cx + cw) * sx)), int(np.ceil((cy + ch) * sy))]
        if min(rect[1]) < min_size:
            if why is not None:
                why.append((where, "small", None))
            continue
        pts = cv2.boxPoints(rect)
        x0, y0 = np.floor(pts.min(0)).astype(int)
        x1, y1 = np.ceil(pts.max(0)).astype(int)
        x0, y0 = max(0, x0), max(0, y0)
        sub = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        cv2.fillPoly(sub, [(pts - [x0, y0]).astype(np.int32)], 1)
        score = cv2.mean(p[y0:y1 + 1, x0:x1 + 1], sub[:p.shape[0] - y0, :p.shape[1] - x0])[0]
        if score < box:
            if why is not None:
                why.append((where, "score", round(score, 2)))
            continue
        bw, bh = rect[1]
        d = bw * bh * unclip / (2.0 * (bw + bh))
        big = (rect[0], (bw + 2 * d, bh + 2 * d), rect[2])
        if min(big[1]) < min_size + 2:
            if why is not None:
                why.append((where, "small after unclip", round(score, 2)))
            continue
        q = cv2.boxPoints(big)
        r = [int(np.floor(q[:, 0].min() * sx)), int(np.floor(q[:, 1].min() * sy)),
             int(np.ceil(q[:, 0].max() * sx)), int(np.ceil(q[:, 1].max() * sy))]
        r = [max(0, r[0]), max(0, r[1]), min(w, r[2]), min(h, r[3])]
        if r[2] > r[0] and r[3] > r[1]:
            out.append(r)
            if why is not None:
                why.append((r, "kept", round(score, 2)))
    return out
