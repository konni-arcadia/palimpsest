# SPDX-License-Identifier: AGPL-3.0-only
"""Split a translated frame into what the wrapper core draws: boxes of frosted glass it
recomputes from every frame, RGBA pixels over them, and a role per pixel.

Every block erased with frost gets live glass, flat backgrounds included: the eraser judges
the background on one frame, and a frame caught during a fade (an RPG's opening narration
coming in from black) looks flat where the scene then moves; on a background that really is
flat, the glass gives the same flat colour back. `live` can restrict it to some background
kinds. The guard is the original text's own ink, not its whole box, so a background that moves
does not take the translation down.
"""

import cv2
import numpy as np

HOLE, GUARD, TEXT = 1, 2, 4  # as in palimpsest/overlay.py
LIVE = ("flat", "gradient", "inner", "textured")  # every kind the eraser gives
INK = 48  # distance (sum over R, G, B) from the text's colour for a pixel to be its ink


def layers(frame, erased, written, info, holes, live=LIVE):
    """frame: the game's frame; erased: after erasing; written: with the translation; info and
    holes: from erase(). Returns (rgba, roles, boxes)."""
    h, w = frame.shape[:2]
    roles = np.zeros((h, w), np.uint8)
    text = np.any(written != erased, axis=2)
    glass = np.zeros((h, w), bool)
    boxes = []
    for i in info:
        x0, y0, x1, y1 = i["region"]
        hole = holes.get(i["block"])
        if hole is None:  # erased without frost: the text is somewhere in the region
            hole = np.zeros((h, w), bool)
            hole[y0:y1, x0:x1] = True
        ink = np.abs(frame.astype(np.int16) - np.array(i["text_colour"], np.int16)).sum(axis=2) <= INK
        roles[hole] |= HOLE
        roles[hole & ink] |= GUARD
        if i["background"] in live and i["block"] in holes:
            # The block's panes (a name's plate apart from its speech), else its region.
            for gx0, gy0, gx1, gy1 in i.get("glass") or [i["region"]]:
                glass[gy0:gy1, gx0:gx1] = True
                boxes.append((gx0, gy0, gx1, gy1))
    roles[text] |= TEXT
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., :3] = written
    rgba[..., 3] = ((np.any(written != frame, axis=2) & ~glass) | text) * 255
    return rgba, roles, boxes


def _signed_distance(mask):
    """Distance in pixels to the shape's edge, negative inside, in eighths of a pixel."""
    out = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    inside = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    return np.clip(np.round((out - inside) * 8), -32768, 32767).astype(np.int16)


def _nearest_colour(mask, img):
    """Each pixel takes the colour of the shape's pixel nearest to it."""
    _, labels = cv2.distanceTransformWithLabels((~mask).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(mask)  # labels number the shape's pixels in this (row-major) order
    return img[ys[labels - 1], xs[labels - 1]]


def morph(frame, written, roles):
    """The planes the core needs to melt the original text (its ink, the guard pixels) into the
    translation (its pixels): both signed distances and both nearest colours. None when either
    shape is empty."""
    source, target = (roles & GUARD) > 0, (roles & TEXT) > 0
    if not source.any() or not target.any():
        return None
    return (_signed_distance(source), _signed_distance(target),
            _nearest_colour(source, frame), _nearest_colour(target, written))
