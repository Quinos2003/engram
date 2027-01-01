import torch

from engram_runtime.cache import SegmentCache, segment_bytes
from engram_runtime.wire import Segment


def seg(tokens=1):
    t = lambda: torch.zeros(1, tokens, 25)  # noqa: E731  100 bytes per token
    return Segment(bytes(32), tokens, 0, [t()], [t()])  # 200 bytes per token


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def key(n):
    return (b"id-%d" % n, n, bytes(32))


def cache(max_bytes, hold=0.0):
    clock = Clock()
    return SegmentCache(max_bytes, hold, clock), clock


def test_size_is_tensor_bytes():
    assert segment_bytes(seg(3)) == 600


def test_least_recently_used_goes_first():
    c, _ = cache(600)
    for n in (1, 2, 3):
        assert c.put(key(n), seg())
    assert c.missing([key(1)]) == []  # use 1, so 2 is now the oldest
    c.put(key(4), seg())
    assert c.missing([key(1), key(2), key(3), key(4)]) == [1]
    assert (c.bytes, len(c), c.evictions) == (600, 3, 1)


def test_missing_keeps_input_order_and_repeats():
    c, _ = cache(10_000)
    c.put(key(2), seg())
    assert c.missing([key(3), key(2), key(1), key(3)]) == [0, 2, 3]
    assert c.missing([]) == []


def test_key_parts_are_all_significant():
    c, _ = cache(10_000)
    c.put((b"a", 1, bytes(32)), seg())
    others = [(b"a", 2, bytes(32)), (b"b", 1, bytes(32)), (b"a", 1, b"\x01" * 32),
              (b"../a", 1, bytes(32)), (b"a\x00", 1, bytes(32))]
    assert c.missing(others) == [0, 1, 2, 3, 4]


def test_replacing_a_key_does_not_leak_bytes():
    c, _ = cache(10_000)
    c.put(key(1), seg(2))
    c.put(key(1), seg(1))
    assert (c.bytes, len(c)) == (200, 1)


def test_segment_over_the_cap_is_not_kept():
    c, _ = cache(300)
    c.put(key(1), seg())
    assert not c.put(key(2), seg(2))
    assert c.missing([key(1), key(2)]) == [1]
    assert c.bytes == 200


def test_get_all_is_all_or_nothing():
    c, _ = cache(10_000)
    a, b = seg(), seg()
    c.put(key(1), a)
    c.put(key(2), b)
    segs, gone = c.get_all([key(2), key(1), key(2)])
    assert gone == [] and [s is x for s, x in zip(segs, (b, a, b))] == [True] * 3
    segs, gone = c.get_all([key(1), key(9), key(2), key(8)])
    assert (segs, gone) == ([], [1, 3])


def test_segments_survive_eviction_while_in_use():
    c, _ = cache(200)
    c.put(key(1), seg())
    segs, _ = c.get_all([key(1)])
    c.put(key(2), seg())  # evicts 1
    assert c.missing([key(1)]) == [0]
    assert segs[0].keys[0].shape == (1, 1, 25)


def test_recently_checked_keys_are_held_against_other_loads():
    c, clock = cache(600, hold=30)
    for n in (1, 2, 3):
        c.put(key(n), seg())
    clock.now = 100  # the holds from put have lapsed
    assert c.missing([key(1), key(2)]) == []  # a request is about to use these
    c.put(key(4), seg())  # another request loads; 1 is oldest but held
    assert c.missing([key(1), key(2), key(3), key(4)]) == [2]


def test_cap_wins_when_everything_is_held():
    c, _ = cache(400, hold=30)
    for n in (1, 2, 3):
        c.put(key(n), seg())
    assert c.bytes == 400
    assert c.missing([key(1), key(2), key(3)]) == [0]


def test_drop_forgets_keys_and_frees_their_bytes():
    c, _ = cache(1000, hold=60)  # a held key is dropped like any other
    for n in (1, 2, 3):
        c.put(key(n), seg())
    assert c.drop([key(2), key(9), key(2)]) == 1  # unknown and repeated keys are skipped
    assert c.missing([key(1), key(2), key(3)]) == [1]
    assert (c.bytes, len(c), c.evictions) == (400, 2, 0)
    assert c.drop([]) == 0 and c.drop([key(1), key(3)]) == 2
    assert (c.bytes, len(c)) == (0, 0)
    assert c.put(key(2), seg())  # a dropped key can be kept again
