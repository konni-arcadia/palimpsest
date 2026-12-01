# SPDX-License-Identifier: AGPL-3.0-only
"""Hide text over artwork by blurring instead of rebuilding the background.

Each function takes the frame, the text mask and the text's region (x0, y0, x1, y1), and works
only inside the region, so nothing from outside the window bleeds in or out.
  smear    blur the region as it is (text included) and take it on the text pixels
  fill     blur the region without the text pixels (normalised convolution): the holes take
           the average of the artwork around them
  frost    the same blur over the whole region, as frosted glass behind the translation
"""

import cv2
import numpy as np


def _blur(img, sigma):
    return cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def _fill(crop, mask, sigma):
    """Blur of the crop that ignores the masked pixels; the radius grows until every masked
    pixel has some background around it."""
    keep = (~mask).astype(np.float32)
    img = crop.astype(np.float32)
    while True:
        den = _blur(keep, sigma)
        num = _blur(img * keep[..., None], sigma)
        if den[mask].min(initial=1) > 1e-3 or sigma > max(crop.shape[:2]):
            # Rounded, not cut: the blur's float sums differ in their last bits from one processor's
            # code to another's, and a flat 255 came out 254.99998 on one machine, 255 on the other.
            return np.clip(np.rint(num / np.maximum(den, 1e-6)[..., None]), 0, 255).astype(np.uint8)
        sigma *= 2


def smear(frame, mask, region, sigma):
    x0, y0, x1, y1 = region
    out = frame.copy()
    crop, m = out[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    crop[m] = _blur(crop, sigma)[m]
    return out


def fill(frame, mask, region, sigma):
    x0, y0, x1, y1 = region
    out = frame.copy()
    crop, m = out[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    crop[m] = _fill(crop, m, sigma)[m]
    return out


def frost(frame, mask, region, sigma):
    x0, y0, x1, y1 = region
    out = frame.copy()
    crop, m = out[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    out[y0:y1, x0:x1] = _fill(crop, m, sigma)
    return out
