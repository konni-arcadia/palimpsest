# SPDX-License-Identifier: AGPL-3.0-only
"""Japanese text detection with Apple's Vision framework (macOS only).

Used to decide whether a frame is worth keeping, and to store a first, unverified reading of
it. Pixel fonts at native resolution are small, so frames are upscaled with nearest-neighbour
before recognition.
"""

import io
import re

import Quartz  # noqa: F401  (loads CoreGraphics bridges used by Vision)
import Vision
from Foundation import NSData
from PIL import Image

JAPANESE = re.compile(r"[぀-ヿ㐀-鿿ｦ-ﾟ]")


def detect(frame, scale=3, accurate=True):
    """Return a list of {text, confidence, box} for a frame (RGB numpy array).

    box is (x, y, w, h) in native frame pixels, origin at the top-left.
    """
    h, w = frame.shape[:2]
    img = Image.fromarray(frame).resize((w * scale, h * scale), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = NSData.dataWithBytes_length_(buf.getvalue(), len(buf.getvalue()))

    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLanguages_(["ja-JP"])
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate if accurate
                                 else Vision.VNRequestTextRecognitionLevelFast)
    request.setUsesLanguageCorrection_(False)
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    ok, _ = handler.performRequests_error_([request], None)
    if not ok:
        return []

    lines = []
    for obs in request.results() or []:
        cand = obs.topCandidates_(1)
        if not cand:
            continue
        bb = obs.boundingBox()  # normalised, origin bottom-left
        x, y = bb.origin.x * w, (1 - bb.origin.y - bb.size.height) * h
        lines.append({"text": str(cand[0].string()), "confidence": round(float(cand[0].confidence()), 3),
                      "box": [round(x), round(y), round(bb.size.width * w), round(bb.size.height * h)]})
    return lines


def has_japanese(lines, line_chars=3, total_chars=6):
    """Vision reads Latin pixel fonts as stray kana and kanji (SCORE as 5CロRE), so only lines
    that are mostly Japanese count: one with line_chars such characters, or total_chars over
    several (vertical text comes as one character per line)."""
    best = total = 0
    for l in lines:
        t = l["text"].replace(" ", "")
        j = len(JAPANESE.findall(t))
        if t and j >= 0.5 * len(t):
            best, total = max(best, j), total + j
    return best >= line_chars or total >= total_chars
