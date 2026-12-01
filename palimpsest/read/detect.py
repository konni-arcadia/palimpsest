# SPDX-License-Identifier: AGPL-3.0-only
"""Classic text block finders for retro game frames: no learned model, deterministic.

Every method makes a mask of candidate ink at a common working scale (about 256 lines, pixels
square), keeps the components of glyph size, and hands them to the same grouping: run-length
smearing along rows makes lines, a line test keeps the lines that look like text, smearing
between close lines makes blocks, and a block test keeps the blocks that look like text. They
differ in how ink is found:

- cc:     connected components of each colour (colours cut to 3 or 2 bits a channel);
- local:  pixels far from a median-filtered background (local contrast);
- mser:   stable extremal regions of the grey image, both polarities (MSER's idea);
- morph:  morphological gradient, Otsu threshold (edge density);
- window: flat window backgrounds first, then what is not window colour inside them;
- hybrid: window, plus cc outside the windows;
- cc+local: the lines of cc and local together.

detect(frame, method) returns block boxes (x0, y0, x1, y1) in frame pixels.
"""

import cv2
import numpy as np

GLYPH_H = (4, 20)  # glyph component height at the working scale
LINE_H = (5, 22)
MAX_W = 160  # widest component before smearing: glyphs of a pixel font often touch along a line


def work_scale(frame):
    """(sx, sy) that bring a frame to about 256 lines with square pixels: 640x400 and 448-480
    line modes are halved, 512-704 wide frames of 224-240 lines are halved across."""
    h, w = frame.shape[:2]
    sy = 2 if h >= 400 else 1
    sx = 2 if w >= 500 else 1
    return sx, sy


def components(mask, conn=8):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=conn)
    return lab, st[1:]


def glyph_mask(mask, lo=GLYPH_H[0], hi=GLYPH_H[1], max_w=MAX_W, min_px=2):
    """The mask's components of glyph size."""
    lab, st = components(mask)
    if not len(st):
        return np.zeros_like(mask, dtype=np.uint8)
    w, h, a = st[:, 2], st[:, 3], st[:, 4]
    keep = ((h <= hi) & (w <= max_w) & (a >= min_px) & ((h >= lo) | (w >= lo))
            & (a < 0.9 * w * h + 1))  # a filled block is not a glyph
    lut = np.concatenate([[0], keep]).astype(np.uint8)
    return lut[lab]


def smear(mask, kx, ky):
    if kx <= 1 and ky <= 1:
        return mask
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)))


KERNEL3 = np.ones((3, 3), np.uint8)


def median(v):
    """np.median of a small 1-D array, as a float, without its overhead."""
    v = np.sort(v)
    m = len(v) // 2
    return float(v[m]) if len(v) % 2 else (float(v[m - 1]) + float(v[m])) / 2


FEATS = None  # set to a list to collect each candidate line's measures (tuning only)


ISOLATED = 0.25


def line_feats(gmask, lum, q, x, y, w, h, full=False):
    """Measures of a candidate line, cheapest first; unless `full`, stops at the first that fails
    the line test (`ok` False): ink fill, ink transitions per row over the width, the share of ink
    pixels with no ink on any side (dithering leaves those, strokes do not), contrast of the ink
    with the pixels around it; then, for the block test, the number of glyph pieces and how much of
    the rest of the box the two commonest other colours cover."""
    ink = gmask[y:y + h, x:x + w]
    n = int(ink.sum())
    f = {"h": int(h), "w": int(w), "fill": n / int(h * w),
         "trans": int((ink[:, 1:] != ink[:, :-1]).sum()) / max(1, int(h)) / int(w)}
    side = np.zeros_like(ink)  # ink on any side, within the box
    side[1:] |= ink[:-1]
    side[:-1] |= ink[1:]
    side[:, 1:] |= ink[:, :-1]
    side[:, :-1] |= ink[:, 1:]
    f["isolated"] = int((ink & (side == 0)).sum()) / max(1, n)
    f["ok"] = 0.08 <= f["fill"] <= 0.7 and f["trans"] >= 0.12 and f["isolated"] <= ISOLATED
    if not (f["ok"] or full):
        return f
    if lum is not None:
        y0, x0 = max(0, y - 1), max(0, x - 1)
        ink1 = gmask[y0:y + h + 1, x0:x + w + 1]
        near = (cv2.dilate(ink1, KERNEL3) > 0) & (ink1 == 0)
        l = lum[y0:y + h + 1, x0:x + w + 1]
        f["contrast"] = abs(median(l[ink1 > 0]) - median(l[near])) if near.any() else 0.0
        f["ok"] = f["ok"] and f["contrast"] >= 60
        if not (f["ok"] or full):
            return f
    f["pieces"] = cv2.connectedComponents(ink, connectivity=8)[0] - 1
    f["bg2"] = 1.0
    if q is not None:
        rest = q[y:y + h, x:x + w][ink == 0]
        if len(rest):
            cnt = np.bincount(rest)
            f["bg2"] = float(np.sort(cnt)[-2:].sum() / len(rest))
    return f


def first_test(gmask, st):
    """line_feats' first two measures, ink fill and transitions per row over the width, for every
    candidate (x, y, w, h) at once from sums over the whole mask, the same values: whether each
    can pass the line test."""
    x, y, w, h = (st[:, i].astype(np.int64) for i in range(4))
    ink = cv2.integral(gmask, sdepth=cv2.CV_32S)
    fill = (ink[y + h, x + w] - ink[y, x + w] - ink[y + h, x] + ink[y, x]) / (w * h)
    turns = cv2.integral((gmask[:, 1:] != gmask[:, :-1]).astype(np.uint8), sdepth=cv2.CV_32S)
    xe = x + w - 1  # transitions between columns x .. x + w - 1, ending in column x + w - 2
    trans = (turns[y + h, xe] - turns[y, xe] - turns[y + h, x] + turns[y, x]) / np.maximum(1, h) / w
    return (0.08 <= fill) & (fill <= 0.7) & (trans >= 0.12)


def lines_of(gmask, lum, q=None, gap=7):
    """Lines from a mask of glyph components: smear along rows only (gaps up to `gap`; pixel fonts
    leave a single empty row between lines), keep components of line height that pass the line test.
    Returns [(box, measures)]."""
    sm = smear(gmask, gap, 1)
    _, st = components(sm)
    out = []
    size = (LINE_H[0] <= st[:, 3]) & (st[:, 3] <= LINE_H[1]) & (st[:, 2] >= 0.8 * st[:, 3])
    # Most candidates fail the first measures: only the others are measured one by one.
    can = size & first_test(gmask, st) if FEATS is None and len(st) else size
    for x, y, w, h, a in st[can]:
        f = line_feats(gmask, lum, q, x, y, w, h, full=FEATS is not None)
        box = (int(x), int(y), int(x + w), int(y + h))
        if FEATS is not None:
            FEATS.append({**f, "box": box})
        if f["ok"]:
            out.append((box, f))
    return out


# The block test: a block is kept when at least K of these hold (tuned on the pilot and batch1).
BLOCK_TEST = {"contrast": 200, "background": 0.95, "width": 2.5, "pieces": 5, "k": 2}


def block_ok(members, t=None):
    """Measures over a block's lines: the strongest ink contrast, how plain the background is
    (mean share of the two commonest other colours), the widest line in line heights, and the
    number of glyph pieces. Text is drawn to be read: high contrast on a plain window, in rows of
    several glyphs."""
    t = t or BLOCK_TEST
    cmax = max(f.get("contrast", 255) for _, f in members)
    bg = sum(f.get("bg2", 1.0) for _, f in members) / len(members)
    wmax = max(f["w"] / f["h"] for _, f in members)
    pieces = sum(f["pieces"] for _, f in members)
    return ((cmax >= t["contrast"]) + (bg >= t["background"]) + (wmax >= t["width"])
            + (pieces >= t["pieces"])) >= t["k"]


def blocks_of(lines, shape, pad=2, test=block_ok):
    """Blocks from lines: lines whose gap is under a line height, overlapping across, join, as do
    pieces of a row closer than a line height and a half; blocks that pass `test` grow by `pad`."""
    if not lines:
        return []
    m = np.zeros(shape, np.uint8)
    for (x0, y0, x1, y1), _ in lines:
        m[y0:y1, x0:x1] = 1
    hs = sorted(y1 - y0 for (_, y0, _, y1), _ in lines)
    lh = hs[len(hs) // 2]
    m = smear(m, max(3, int(1.5 * lh)), max(3, int(1.0 * lh)))
    lab, st = components(m)
    members = [[] for _ in st]
    for line in lines:
        (x0, y0, x1, y1), _ = line
        members[lab[(y0 + y1) // 2, (x0 + x1) // 2] - 1].append(line)
    H, W = shape
    return [(max(0, int(x) - pad), max(0, int(y) - pad), min(W, int(x + w) + pad), min(H, int(y + h) + pad))
            for (x, y, w, h, _), mem in zip(st, members) if mem and (test is None or test(mem))]


MAX_COLOURS = 96


def quantise(frame):
    """One int per pixel, colours cut to 3 bits a channel, or 2 when that leaves more than
    MAX_COLOURS (anti-aliased and shaded disc-era frames)."""
    for bits in (3, 2):
        q = (frame >> (8 - bits)).astype(np.int32)
        q = (q[..., 0] << (2 * bits)) | (q[..., 1] << bits) | q[..., 2]
        if bits == 2 or len(np.bincount(q.ravel()).nonzero()[0]) <= MAX_COLOURS:
            return q


def lum(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


# --- ink finders ---------------------------------------------------------------------------

CROP_PAD = 8  # pixels kept around a colour's pixels: more than the smearing reaches (gap 7, half each way)


def ink_cc(img, q):
    """Glyph-sized components of each colour, colour by colour, smeared into lines per colour.
    Each colour is worked on in the box of its pixels, CROP_PAD around: the same lines as on the
    whole frame."""
    cnt = np.bincount(q.ravel())
    vals = np.nonzero(cnt)[0]
    cnt = cnt[vals]
    n, (H, W) = q.size, q.shape
    grey = lum(img)
    lines = []
    for v, c in zip(vals, cnt):
        if c < 8 or c > 0.4 * n:
            continue
        m = q == v
        y0, x0 = 0, 0
        if FEATS is None:  # the tuning keeps whole-frame boxes
            ys, xs = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
            y0, y1 = max(0, ys[0] - CROP_PAD), min(H, ys[-1] + 1 + CROP_PAD)
            x0, x1 = max(0, xs[0] - CROP_PAD), min(W, xs[-1] + 1 + CROP_PAD)
            m = m[y0:y1, x0:x1]
        g = glyph_mask(m.astype(np.uint8))
        if g.any():
            lines += [((bx0 + x0, by0 + y0, bx1 + x0, by1 + y0), f) for (bx0, by0, bx1, by1), f in
                      lines_of(g, grey[y0:y0 + g.shape[0], x0:x0 + g.shape[1]], q[y0:y0 + g.shape[0], x0:x0 + g.shape[1]])]
    return lines


def ink_local(img, q, thresh=48):
    bg = cv2.medianBlur(img, 7)
    d = np.abs(img.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    return lines_of(glyph_mask((d > thresh).astype(np.uint8)), lum(img), q)


def ink_mser(img, q, step=16, delta=2):
    """Stable extremal regions, the idea of MSER (OpenCV 5.0.0's MSER returned no region at all
    here, even on a synthetic square): threshold the grey image every `step` levels, both
    polarities; a glyph-sized component is stable when a component with the same box is there
    `delta` levels further on."""
    grey = lum(img)
    m = np.zeros(grey.shape, np.uint8)
    for g in (grey, 255 - grey):
        prev = None
        for t in range(step, 256, step):
            lab, st = components((g >= t).astype(np.uint8))
            w, h = st[:, 2], st[:, 3]
            ok = (h <= GLYPH_H[1]) & (w <= MAX_W) & ((h >= GLYPH_H[0]) | (w >= GLYPH_H[0]))
            boxes = {tuple(r[:4]): i for i, r in enumerate(st, 1) if ok[i - 1]}
            if prev is not None:
                plab, pboxes = prev
                stable = [i for b, i in pboxes.items() if b in boxes]
                if stable:
                    m |= np.isin(plab, stable).astype(np.uint8)
            prev = (lab, boxes)
    return lines_of(glyph_mask(m), lum(img), q)


def ink_morph(img, q):
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    grad = cv2.morphologyEx(grey, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8))
    _, b = cv2.threshold(grad, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return lines_of(glyph_mask(b), None, q)  # edges have no inside to contrast


def windows(q, min_area=600):
    """Window backgrounds: large components of one colour whose outline, holes filled, is close to
    a rectangle. Returns [(x, y, w, h, colour)]."""
    vals, cnt = np.unique(q, return_counts=True)
    out = []
    for v, c in zip(vals, cnt):
        if c < min_area:
            continue
        lab, st = components((q == v).astype(np.uint8), conn=4)
        for i, (x, y, w, h, a) in enumerate(st, 1):
            if a < min_area or w < 24 or h < 10:
                continue
            region = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
            # Fill holes (the text) by row and column spans.
            rows = np.maximum.accumulate(region, axis=1) & np.maximum.accumulate(region[:, ::-1], axis=1)[:, ::-1]
            cols = np.maximum.accumulate(region, axis=0) & np.maximum.accumulate(region[::-1], axis=0)[::-1]
            filled = rows & cols
            if filled.mean() >= 0.85 and a <= 0.97 * filled.sum():  # rectangle-like, with something inside
                out.append((int(x), int(y), int(w), int(h), int(v)))
    return out


def ink_window(img, q, wins=None):
    wins = windows(q) if wins is None else wins
    lines = []
    for x, y, w, h, v in wins:
        ink = (q[y:y + h, x:x + w] != v).astype(np.uint8)
        # Drop what touches the window's edge (frame, neighbours).
        lab, st = components(ink)
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        ink[np.isin(lab, edge[edge > 0])] = 0
        for (x0, y0, x1, y1), f in lines_of(glyph_mask(ink), lum(img)[y:y + h, x:x + w], q[y:y + h, x:x + w]):
            lines.append(((x0 + x, y0 + y, x1 + x, y1 + y), f))
    return lines


def ink_hybrid(img, q):
    wins = windows(q)
    lines = ink_window(img, q, wins)
    inside = np.zeros(q.shape, bool)
    for x, y, w, h, _ in wins:
        inside[y:y + h, x:x + w] = True
    for line in ink_cc(img, q):
        x0, y0, x1, y1 = line[0]
        if not inside[(y0 + y1) // 2, (x0 + x1) // 2]:
            lines.append(line)
    return lines


def ink_cc_local(img, q):
    return ink_cc(img, q) + ink_local(img, q)


METHODS = {"cc": ink_cc, "local": ink_local, "mser": ink_mser, "morph": ink_morph,
           "window": ink_window, "hybrid": ink_hybrid, "cc+local": ink_cc_local}


def find_lines(frame, method):
    """The method's candidate lines at the working scale, with the scale back to the frame."""
    sx, sy = work_scale(frame)
    img = frame
    if sx > 1 or sy > 1:
        img = cv2.resize(frame, (frame.shape[1] // sx, frame.shape[0] // sy), interpolation=cv2.INTER_AREA)
    img = np.ascontiguousarray(img)
    q = quantise(img)
    return METHODS[method](img, q), q.shape, sx, sy


def detect(frame, method, test=block_ok):
    lines, shape, sx, sy = find_lines(frame, method)
    return [(x0 * sx, y0 * sy, x1 * sx, y1 * sy) for x0, y0, x1, y1 in blocks_of(lines, shape, test=test)]


def detect_lines(frame, method, test=block_ok):
    """detect's blocks, and the candidate lines whose centre is in one of them, (x0, y0, x1, y1)
    in frame pixels: several methods' lines overlap (cc and local find the same line)."""
    lines, shape, sx, sy = find_lines(frame, method)
    blocks = [(x0 * sx, y0 * sy, x1 * sx, y1 * sy) for x0, y0, x1, y1 in blocks_of(lines, shape, test=test)]
    inside = []
    for (x0, y0, x1, y1), _ in lines:
        x0, y0, x1, y1 = x0 * sx, y0 * sy, x1 * sx, y1 * sy
        if any(b[0] <= (x0 + x1) / 2 < b[2] and b[1] <= (y0 + y1) / 2 < b[3] for b in blocks):
            inside.append((x0, y0, x1, y1))
    return blocks, inside
