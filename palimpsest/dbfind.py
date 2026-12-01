# SPDX-License-Identifier: AGPL-3.0-only
"""Finding the text with DBNet and the tightening on top (finder/find_db.py),
in place of MeikiOCR's own detection; MeikiOCR then reads each rectangle (recognition alone).

    finder = DBNetFinder()             # loads the spike's chain and the model, once
    rects = finder.rects(frame)        # [x0, y0, x1, y1] tight to the pixel, in reading order

The model is the published PP-OCRv4 detector as ONNX, under <data>/detectors/models (dbnet.MODEL;
PALIMPSEST_DATA names the data folder, the repository's data/ by default), run by onnxruntime
alone on the processor, as in the spike. Its parts are the spike's frozen DEFAULT (split, along,
marks, cells) with rapidocr's settings.

Any failure, loading or finding, is a FinderError: the server
shows it on the player's indicator (server.trouble).
"""

import importlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The finder's modules the chain imports, at load or inside find_db.run (cells, find).
OWN = ("find_db", "dbnet", "body", "measure", "tighten", "cells", "find", "net")


class FinderError(RuntimeError):
    """The DBNet text finder failed (its model missing, or an error while finding)."""


def _load():
    os.environ.setdefault("PALIMPSEST_DATA", str(ROOT / "data"))
    mods = {k: importlib.import_module(f"palimpsest.finder.{k}") for k in OWN}
    return mods["find_db"], mods


class DBNetFinder:
    def __init__(self, threads=None):
        try:
            self.fd, self.mods = _load()
            D = self.mods["dbnet"]
            path = D.model_path()
            if not path.exists():
                raise FinderError("DBNet model missing: %s (see .env.example)" % path)
            self.det = D.Detector(threads=threads)
        except FinderError:
            raise
        except Exception as e:
            raise FinderError("DBNet finder could not load: %r" % e) from e

    def rects(self, frame):
        """The text rectangles of an RGB frame, [x0, y0, x1, y1], top to bottom, left to right."""
        import numpy as np
        a = np.ascontiguousarray(frame[:, :, :3])
        try:
            items, _ = self.fd.run(a, self.det)
        except Exception as e:
            raise FinderError("DBNet finder failed: %r" % e) from e
        h, w = a.shape[:2]
        out = []
        for i in items:
            x0, y0, x1, y1 = [int(v) for v in i["tight"]["rect"]]
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if x1 > x0 and y1 > y0:
                out.append([x0, y0, x1, y1])
        return sorted(out, key=lambda r: (r[1], r[0]))
