"""Bounded in-memory store of decoded segments, named by key."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Callable

from .wire import Segment

# (record id bytes, sequence, raw fingerprint key). The record id is chosen
# by the caller and is only ever used as a dictionary key.
Key = tuple[bytes, int, bytes]


def segment_bytes(seg: Segment) -> int:
    return sum(t.numel() * t.element_size() for t in seg.keys + seg.values)


class SegmentCache:
    """Least-recently-used cache capped by tensor bytes.

    A key that was just asked about, loaded or encoded is held for
    `hold_seconds`: eviction passes over it while anything older can go. That
    covers the gap between a caller checking what is missing and its generate
    call when other requests are loading at the same time. The byte cap still
    wins: if only held entries are left, the oldest of them is evicted.
    """

    def __init__(self, max_bytes: int, hold_seconds: float = 30.0,
                 clock: Callable[[], float] = time.monotonic):
        self.max_bytes = max_bytes
        self.hold_seconds = hold_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._items: OrderedDict[Key, tuple[Segment, int, float]] = OrderedDict()
        self.bytes = 0
        self.evictions = 0

    def __len__(self) -> int:
        return len(self._items)

    def put(self, key: Key, seg: Segment) -> bool:
        """Keep seg under key, evicting as needed. Returns False when the
        segment alone is over the cap and so is not kept."""
        size = segment_bytes(seg)
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self.bytes -= old[1]
            if size > self.max_bytes:
                return False
            self._items[key] = (seg, size, self._clock() + self.hold_seconds)
            self.bytes += size
            self._evict(keep=key)
            return True

    def _evict(self, keep: Key) -> None:
        now = self._clock()
        for held_too in (False, True):
            for k in list(self._items):
                if self.bytes <= self.max_bytes:
                    return
                _, size, until = self._items[k]
                if k == keep or (until > now and not held_too):
                    continue
                del self._items[k]
                self.bytes -= size
                self.evictions += 1

    def missing(self, keys: list[Key]) -> list[int]:
        """Indexes of the keys not held, in input order. Held keys are marked
        as used and held for a while."""
        out = []
        with self._lock:
            until = self._clock() + self.hold_seconds
            for i, k in enumerate(keys):
                item = self._items.get(k)
                if item is None:
                    out.append(i)
                else:
                    self._items[k] = (item[0], item[1], until)
                    self._items.move_to_end(k)
        return out

    def drop(self, keys: list[Key]) -> int:
        """Forget the keys and return how many were held. A key that is not
        held is skipped; a generation already running keeps its tensors."""
        n = 0
        with self._lock:
            for k in keys:
                item = self._items.pop(k, None)
                if item is not None:
                    self.bytes -= item[1]
                    n += 1
        return n

    def get_all(self, keys: list[Key]) -> tuple[list[Segment], list[int]]:
        """The segments for keys, and the indexes of any that are not held.
        The lookup is one step, so the caller either gets every segment or
        learns which are gone. The returned segments stay usable if they are
        evicted afterwards."""
        segs, gone = [], []
        with self._lock:
            for i, k in enumerate(keys):
                item = self._items.get(k)
                if item is None:
                    gone.append(i)
                else:
                    segs.append(item[0])
                    self._items.move_to_end(k)
        return ([], gone) if gone else (segs, [])

    def stats(self) -> dict:
        with self._lock:
            return {"segments": len(self._items), "bytes": self.bytes,
                    "max_bytes": self.max_bytes, "evictions": self.evictions}
