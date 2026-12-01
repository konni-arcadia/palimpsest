# SPDX-License-Identifier: AGPL-3.0-only
"""Read the game's sound from the wrapper core's audio ring (core/audio_ring.h).

    ring = AudioRing()            # PALIMPSEST_AUDIO, or palimpsest-audio in the temporary folder
    samples, start = ring.read()  # int16 (n, 2) written since the last read, and the first one's index
    ring.at_frame(seq)            # the sample index where video frame `seq` stood

Indices count stereo frames since the core made the file; a reader too slow by more than the
ring's length loses the oldest samples (read() then starts at the oldest still there and
`lost` counts what went).
"""

import mmap
import os
import struct

import numpy as np

HEADER = struct.Struct("<8sdIIQQ")  # magic, rate, capacity, marks, written, seq
TEMP = os.path.join(os.environ.get("TEMP", "."), "") if os.name == "nt" else "/tmp/"
DEFAULT = os.environ.get("PALIMPSEST_AUDIO", TEMP + "palimpsest-audio")


class AudioRing:
    def __init__(self, path=DEFAULT):
        self.path, self.map, self.ino = path, None, None
        self.pos, self.lost = None, 0

    def _open(self):
        """(Re)map the file when it is new (the core restarted); False while there is none."""
        try:
            st = os.stat(self.path)
        except FileNotFoundError:
            return False
        if self.map is not None and st.st_ino == self.ino and len(self.map) == st.st_size:
            return True
        if st.st_size < HEADER.size:
            return False
        with open(self.path, "rb") as f:
            self.map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.ino, self.pos = st.st_ino, None
        magic, self.rate, self.capacity, self.marks, _, _ = HEADER.unpack_from(self.map)
        if magic != b"PLMPAUD1":
            self.map = None
            raise ValueError(f"{self.path} is not an audio ring")
        self.marks_at = HEADER.size
        self.ring_at = HEADER.size + 8 * self.marks
        return True

    def written(self):
        return struct.unpack_from("<Q", self.map, HEADER.size - 16)[0]

    def read(self, most=None):
        """The samples written since the last call (int16 (n, 2)) and the first one's index; at
        the first call, the last `most` frames (default: none, only the position is taken)."""
        if not self._open():
            return np.zeros((0, 2), np.int16), 0
        end = self.written()
        if self.pos is None or end < self.pos:  # first read, or the core started the ring again
            self.pos = max(0, end - (most or 0))
        start = self.pos
        if end - start > self.capacity:
            self.lost += end - self.capacity - start
            start = end - self.capacity
        n = end - start
        ring = np.frombuffer(self.map, np.int16, self.capacity * 2, self.ring_at).reshape(-1, 2)
        k = start % self.capacity
        out = np.concatenate([ring[k:k + n], ring[:max(0, k + n - self.capacity)]]).copy()
        if self.written() - start > self.capacity:  # overwritten while copied
            cut = self.written() - self.capacity - start
            self.lost += cut
            out, start = out[cut:], start + cut
        self.pos = end
        return out, start

    def at_frame(self, seq):
        """The sample index where video frame `seq` was kept (None if its mark is gone)."""
        if not self._open():
            return None
        return struct.unpack_from("<Q", self.map, self.marks_at + 8 * (seq % self.marks))[0]
