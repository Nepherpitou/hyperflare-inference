"""Smoke test of the Python surface.

It drives the same three cases the Python overlay's stand used (three pairs with distinct victims, a free flip row used
before any victim, a gap below the price of a copy refused), then exercises the matrix path, the map round trip and the
diagnostics.

Run `./build.sh` first, then `python3 smoke.py`.
"""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import expert_residency as res  # noqa: E402


def build(**kw):
    d = tempfile.mkdtemp()
    args = dict(layers=1, experts=384, swap_slots=3, flip_slots=0, map_path=os.path.join(d, "map.bin"), arena=False)
    args.update(kw)
    return res.Residency(**args), args["map_path"]


def feed(r, layer, counts):
    for e, n in counts.items():
        if n:
            r.count(layer, np.full(n, e, dtype=np.int64))


def case_three_swaps():
    r, path = build()
    feed(r, 0, {3: 50, 4: 40, 5: 30})
    moves = r.rebalance()
    assert len(moves) == 3, moves
    assert [m.kind for m in moves] == ["swap", "swap", "swap"], moves
    assert [m.expert for m in moves] == [3, 4, 5], moves
    victims = [m.victim for m in moves]
    assert len(set(victims)) == 3, "victims must be distinct: %s" % victims
    for m in moves:
        r.complete(m.ticket)
    swap, flip, host = r.layout(0)
    assert set(m.expert for m in moves) <= set(swap), (swap, "candidates must be resident")
    assert set(victims) <= set(host), (host, "victims must hold host rows")
    st = r.stats()
    assert st["swaps"] == 3 and st["flips"] == 0, st
    assert st["inflight"] == 0, st
    assert st["miss_last"] == 1.0, "every route went to a host-side expert: %s" % st
    r.save()
    r2 = res.Residency(layers=1, experts=384, swap_slots=3, flip_slots=0, map_path=path, arena=False)
    assert np.array_equal(np.asarray(r.scores()), np.asarray(r2.scores())), "scores must survive the map"
    assert r2.layout(0) == r.layout(0), "the layout must survive the map"
    print("three swaps: ok  (%s)" % st)


def case_free_flip_row():
    r, _ = build(flip_slots=1)
    feed(r, 0, {3: 50, 4: 40, 5: 30})
    moves = r.rebalance()
    assert moves, "a hot expert on the host side must be admitted"
    first = moves[0]
    assert first.kind == "flip" and first.victim is None, first
    st = r.stats()
    assert st["rejected"]["free"] == 1, st
    r.complete(first.ticket)
    _, flip, _ = r.layout(0)
    assert first.expert in flip, (flip, "the flip row must hold the candidate")
    print("free flip row: ok  (%s)" % first)


def case_weak_gap():
    r, _ = build(experts=64, swap_slots=4, flip_slots=0)
    # a flat window: no expert stands out, so no copy can pay for itself
    counts = np.zeros((1, 64), dtype=np.float32)
    counts[0, :8] = 10.0
    moves = r.rebalance(counts=counts)
    assert moves == [], moves
    st = r.stats()
    assert st["rejected"]["floor"] >= 1, st
    print("weak gap: ok  (%s)" % st["rejected"])


def case_matrix_and_errors():
    r, _ = build(experts=64, swap_slots=4, flip_slots=2)
    counts = np.zeros((1, 64), dtype=np.int64)
    counts[0, 10:14] = 100
    moves = r.rebalance(counts=counts)
    assert moves, "a strong window must move something"
    try:
        r.rebalance(counts=np.zeros((2, 64), dtype=np.float32))
    except ValueError as e:
        assert "layers x experts" in str(e), e
    else:
        raise AssertionError("a wrong shape must be rejected")
    assert r.config()["swap_slots"] == 4
    assert r.config()["routes_per_score"] == 2.0, "the price must stay independent of the decay"
    assert r.bytes_per_row() == 6_640_000
    print("matrix path: ok  (%d moves)" % len(moves))


def case_abort():
    r, _ = build()
    feed(r, 0, {3: 50})
    moves = r.rebalance()
    assert moves
    free_before = r.staging_free() if moves[0].kind == "swap" else None
    r.abort(moves[0].ticket)
    if free_before is not None:
        assert r.staging_free() == free_before + 1, "an aborted swap must return its staging row"
    assert r.stats()["inflight"] == 0
    print("abort: ok")


if __name__ == "__main__":
    case_three_swaps()
    case_free_flip_row()
    case_weak_gap()
    case_matrix_and_errors()
    case_abort()
    print("all python cases passed")
