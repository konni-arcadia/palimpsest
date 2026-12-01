# SPDX-License-Identifier: AGPL-3.0-only
"""The frames the wrapper core keeps (core/palimpsest_core.c): its last frames,
untouched, in a shared file, so that the server has the frames from just before the one
RetroArch sends on the hotkey.
"""

import os
import struct

import numpy as np

HEADER = struct.Struct("<8sII")     # magic, ring, slot
SLOT = struct.Struct("<QIIII")      # seq, width, height, pitch, format
TEMP = os.path.join(os.environ.get("TEMP", "."), "") if os.name == "nt" else "/tmp/"  # the core's default folder
DEFAULT = os.environ.get("PALIMPSEST_FRAMES", TEMP + "palimpsest-frames")
BAND_MIN = 20  # ink pixels for a band of rows to be judged on its own (a cursor alone is not)
SOFT_OFF = 32  # off the fit by this much on its 3x3 mean, and by 48 on itself, a pixel of text changed
GONE = 0.15    # share of its contrast under which text no longer stands out: gone
VIDEO_TOP = 0.2      # over video, no one colour makes this share of the lines' pixels (a line on black: 13 %)
VIDEO_COLOURS = 0.2  # and they have at least this many colours per pixel (art: 0.04 at most)
VIDEO_PIXELS = 64    # pixels the lines need for that to be judged
VIDEO_CHANGED = 0.2  # share of text's ink over video that may change, video noise, with it still the same text
VIDEO_BAND = 0.4     # and of one line's ink
BACK = (6, 12)                      # frames before, at 60 fps: 0.1 and 0.2 s
remote = None                       # corenet.Remote, when the core is reached over HTTP: the ring is asked for first
SLOTS = 32                          # frames asked for by default: the whole ring


def rgb(data, width, height, pitch, fmt):
    """A frame as the core gave it, as RGB, expanded like core/frost.h does."""
    if fmt == 1:  # XRGB8888
        px = np.frombuffer(data, np.uint32, height * pitch // 4).reshape(height, pitch // 4)[:, :width]
        return np.stack([(px >> 16) & 255, (px >> 8) & 255, px & 255], axis=2).astype(np.uint8)
    px = np.frombuffer(data, np.uint16, height * pitch // 2).reshape(height, pitch // 2)[:, :width].astype(np.uint32)
    if fmt == 2:  # RGB565
        r, g, b = (px >> 11) << 3, ((px >> 5) & 63) << 2, (px & 31) << 3
        g |= g >> 6
    else:         # 0RGB1555
        r, g, b = ((px >> 10) & 31) << 3, ((px >> 5) & 31) << 3, (px & 31) << 3
        g |= g >> 5
    r |= r >> 5
    b |= b >> 5
    return np.stack([r, g, b], axis=2).astype(np.uint8)


def read(path=DEFAULT, slots=None):
    """{seq: RGB frame} of the frames in the ring, or {} without one. Over HTTP the core is asked
    for its newest `slots` frames first (all of the ring by default)."""
    if remote is not None and str(path) == str(remote.frames):
        remote.fetch_frames(slots or SLOTS)
    try:
        with open(path, "rb") as f:
            buf = f.read()
    except OSError:
        return {}
    if len(buf) < HEADER.size:
        return {}
    magic, ring, slot = HEADER.unpack_from(buf)
    if magic != b"PLMPFRM1":
        return {}
    out = {}
    for i in range(ring):
        at = HEADER.size + i * slot
        if at + slot > len(buf):
            break
        seq, w, h, pitch, fmt = SLOT.unpack_from(buf, at)
        if seq:
            out[seq] = rgb(buf[at + SLOT.size:at + SLOT.size + pitch * h], w, h, pitch, fmt)
    return out


def newest(path=DEFAULT):
    """The newest frame number in the ring, without reading the frames, or None without one."""
    if remote is not None and str(path) == str(remote.frames) and remote.connected():
        return remote.newest
    try:
        with open(path, "rb") as f:
            magic, ring, slot = HEADER.unpack(f.read(HEADER.size))
            if magic != b"PLMPFRM1":
                return None
            seqs = []
            for i in range(ring):
                f.seek(HEADER.size + i * slot)
                seqs.append(SLOT.unpack(f.read(SLOT.size))[0])
    except (OSError, struct.error):
        return None
    return max(seqs, default=0) or None


def matching(frames, frame):
    """The seq of the newest ring frame with the same pixels as `frame`, or None. Its colours
    may be expanded a little differently, so the same pixels means nearly the same values."""
    for seq in sorted(frames, reverse=True):
        f = frames[seq]
        if f.shape == frame.shape and np.abs(f.astype(np.int16) - frame.astype(np.int16)).max() <= 8:
            return seq
    return None


def back_from(frames, seq, back=BACK):
    """The frames `back` frames before frame `seq`, newest first, or () when one is missing or
    of another size than `seq`'s (the game changed resolution, or another game started)."""
    found = [frames.get(seq - k) for k in back]
    now = frames.get(seq)
    shape = None if now is None else now.shape
    return tuple(found) if all(f is not None and (shape is None or f.shape == shape) for f in found) else ()


def earlier(frame, path=DEFAULT, back=BACK):
    """The frames `back` frames before the one RetroArch sent, newest first, or () when they
    cannot be found. RetroArch's frame is the newest one of the ring with the same pixels (a
    frame or two may have come since)."""
    frames = read(path)
    sent = matching(frames, frame)
    return () if sent is None else back_from(frames, sent, back)


def game(frame, path=DEFAULT, back=BACK):
    """What the game itself shows: (frame, earlier frames, whether RetroArch's frame was it).
    RetroArch sends the core's output, with our overlay drawn in; the ring has the game's frames
    untouched. When RetroArch's frame is in the ring it has no overlay and is kept; otherwise the
    newest ring frame stands for it. Without a ring, RetroArch's frame is all there is."""
    frames = read(path)
    sent = matching(frames, frame)
    if sent is not None:
        return frame, back_from(frames, sent, back), True
    if not frames:
        return frame, (), False
    newest = max(frames)
    return frames[newest], back_from(frames, newest, back), False


def soft(frame, ys, xs):
    """The mean colour of the 3x3 pixels around each of (ys, xs), the frame's edge repeated past
    it. Text in video (a PC-FX game's intro) has ink whose brightness varies by a third from
    pixel to pixel and from frame to frame, the background still: its strokes, a pixel or two
    wide, cannot be thinned to a steady core, but over 3x3 pixels the noise averages out and the
    strokes stay."""
    h, w = frame.shape[:2]
    out = np.zeros((len(ys), 3), np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out += frame[np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)]
    return out / 9


def video(counts):
    """Whether the lines' pixels (their colours' `counts`) are compressed video rather than drawn
    art: many colours, none of them common. Drawn art over the text keeps a few colours, each
    of many pixels (the bench's games: 13 to 400 colours, the commonest at 12 % or more of the
    pixels; a PC-FX game's video: 0.4 colours per pixel, the commonest under 11 %)."""
    n = int(counts.sum())
    return n >= VIDEO_PIXELS and counts.max() < VIDEO_TOP * n and len(counts) >= VIDEO_COLOURS * n


def on_video(frame, at):
    """Whether the text whose ink is `at` (a mask) is compressed video: its ink's own colours
    are many (drawn text: one to a few, whatever lies behind it)."""
    n = int(at.sum())
    if n < VIDEO_PIXELS:
        return False
    ink = frame[at].astype(np.int32)
    return len(np.unique(ink[:, 0] << 16 | ink[:, 1] << 8 | ink[:, 2])) >= VIDEO_COLOURS * n


def off_fit(a, b):
    """How far each of the colours `b` is from `a` (n, 3) after a per-channel fit of them all: a
    gain, or for a dark channel an offset."""
    ref, cur = a.mean(axis=0), b.mean(axis=0)
    gain = np.where(ref > 32, cur / np.maximum(ref, 1), 1)
    offset = np.where(ref > 32, 0, cur - ref)
    return np.abs(b - (a * gain + offset)).sum(axis=1)


def contrast(frame, at, around):
    """How much the ink at `at` stands out from the pixels `around` it: the difference of their
    mean R + G + B."""
    return abs(float(frame[at].sum(axis=1).mean()) - float(frame[around].sum(axis=1).mean()))


def same_text(then, now, at, noisy=True):
    """Whether `now` shows what `then` showed at the pixels `at`: fewer than a tenth of them
    changed, after a per-channel fit of the colours (a fade or a tint of the text is not a
    change of text), as the core counts its guard pixels. The fit is made line by line (each
    band of rows with ink): one line whose colour pulses, the choice a menu points at, keeps
    its text. With `noisy`, a pixel changed when it is off the fit both as it is and as the mean
    of its 3x3 (`soft`: noisy ink, a PC-FX game's video, keeps its text; the mean alone would
    see the ink typed out beside it, a dialogue going on): the test of whether a translation
    still stands for the screen; and text that no longer stands out from the pixels around it
    (under GONE of its contrast then, as the core judges it) is gone, though it followed the fit
    (a fade to the background). Without, as it is only: the test of whether text has stopped
    changing (the probe), which the mean would pass a little early; text on compressed video
    (`on_video`) is judged noisy all the same."""
    if now.shape != then.shape:
        return False
    # Video's noise moves every pixel of its text by more than a change of text would be told
    # by, pixel for pixel: text on video is always judged as noisy, and a frame of it noisier
    # than most (an eighth of a still card's ink off, a third against another such frame) is
    # not a change of text: another text changes most of the ink, a line typed out all of its.
    video = on_video(then, at)
    noisy = noisy or video
    share, band_share = (VIDEO_CHANGED, VIDEO_BAND) if video else (0.1, 0.25)
    ys, xs = np.nonzero(at)
    a, b = then[at].astype(np.float32), now[at].astype(np.float32)
    sa, sb = (soft(then, ys, xs), soft(now, ys, xs)) if noisy else (None, None)
    if noisy:
        around = np.zeros_like(at)
        around[1:] |= at[:-1]
        around[:-1] |= at[1:]
        around[:, 1:] |= at[:, :-1]
        around[:, :-1] |= at[:, 1:]
        around &= ~at
        if around.any():
            was = contrast(then, at, around)
            if was > 0 and contrast(now, at, around) < GONE * was:
                return False
    rows = ys
    starts = np.flatnonzero(np.diff(np.unique(rows)) > 1) + 1
    bands = [(rows >= band[0]) & (rows <= band[-1]) for band in np.split(np.unique(rows), starts)]
    changed = np.zeros(len(rows), bool)
    for here in bands:
        changed[here] = off_fit(a[here], b[here]) > 48
        if noisy:
            changed[here] &= off_fit(sa[here], sb[here]) > SOFT_OFF
    if changed.mean() > share:
        return False
    # One line of many changing (a shop's answer under its list) stays under a tenth of the
    # whole: each line is held to a quarter on its own.
    return not any(here.sum() >= BAND_MIN and changed[here].mean() > band_share for here in bands)


def still_there(frame, at, path=DEFAULT):
    """Whether the game still shows `frame` at the pixels `at` (a boolean mask, the original
    text's ink): fewer than a tenth of them changed in the newest ring frame, as the core counts
    its guard pixels, after the same fit of the colours (a fade or a tint of the text is not
    a change of text). True without a ring or a mask, since nothing says otherwise."""
    frames = read(path)
    if not frames or at is None or not at.any():
        return True
    return same_text(frame, frames[max(frames)], at)
