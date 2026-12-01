# SPDX-License-Identifier: AGPL-3.0-only
"""LaMa inpainting (ONNX, 512x512 input) for text drawn over artwork.

The frame is padded to a square and scaled to 512 with nearest-neighbour, inpainted, scaled
back, and only the masked pixels are taken from the result, so the rest of the frame keeps
its exact pixels.
"""

import time

import numpy as np
import onnxruntime as ort
from PIL import Image

SIZE = 512


class Lama:
    def __init__(self, model_path, coreml=False, threads=None):
        """`threads`: (intra-op, inter-op) threads for onnxruntime, or None for its default."""
        providers = (["CoreMLExecutionProvider"] if coreml else []) + ["CPUExecutionProvider"]
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads, options.inter_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
        self.seconds = []

    def __call__(self, frame, mask):
        h, w = frame.shape[:2]
        side = max(h, w)
        img = np.zeros((side, side, 3), np.uint8)
        img[:h, :w] = frame
        m = np.zeros((side, side), np.uint8)
        m[:h, :w] = mask.astype(np.uint8) * 255
        img = np.asarray(Image.fromarray(img).resize((SIZE, SIZE), Image.NEAREST), np.float32) / 255
        m = (np.asarray(Image.fromarray(m).resize((SIZE, SIZE), Image.NEAREST)) > 0).astype(np.float32)
        t = time.perf_counter()
        out = self.session.run(None, {"image": img.transpose(2, 0, 1)[None], "mask": m[None, None]})[0][0]
        self.seconds.append(time.perf_counter() - t)
        out = np.clip(out.transpose(1, 2, 0), 0, 255).astype(np.uint8)
        out = np.asarray(Image.fromarray(out).resize((side, side), Image.BILINEAR))[:h, :w]
        result = frame.copy()
        result[mask] = out[mask]
        return result
