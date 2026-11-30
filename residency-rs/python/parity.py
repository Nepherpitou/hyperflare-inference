"""A numpy reference of the same policy, used two ways: as an oracle for the Rust implementation and as the timing
baseline it has to beat.

The reference is written from the same specification (the equations in `src/policy.rs`), so agreement is a check of the
implementation -- accumulation, ordering, tie-breaking, slot reservation -- not a check of the specification itself.

Run `python3 parity.py`; it needs numpy and the extension built by `build.sh`.
"""

import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import expert_residency as ext  # noqa: E402

NONE = np.iinfo(np.uint64).max


class Ref:
    """The policy in numpy, straight from the specification."""

    def __init__(self, layers, experts, swap, flip, decay=0.85, payback=None, z=2.0, margin="z", hyst=2.0,
                 candidates=3, actions=32, rows_max=128, miss_m0=0.002, miss_c=8.0, price="link",
                 pcie_gbs=24.0, row_bytes=6_640_000, stage_rows=16):
        self.layers, self.experts = layers, experts
        self.swap, self.flip = swap, flip
        self.decay = decay
        self.payback = payback if payback else 2.0 / (1.0 - decay)
        self.per = (1.0 - decay) * self.payback
        self.z, self.margin, self.hyst = z, margin, hyst
        self.candidates, self.actions, self.rows_max = candidates, actions, rows_max
        self.miss_m0, self.miss_c, self.price_mode = miss_m0, miss_c, price
        self.pcie_gbs, self.row_bytes, self.stage_rows = pcie_gbs, row_bytes, stage_rows
        self.score = np.zeros((layers, experts))
        self.counts = np.zeros((layers, experts))
        # layout: swap occupants in the first `swap` rows, flip rows after them, everyone else on the host side
        self.vram = np.full((layers, swap + flip), NONE, dtype=np.uint64)
        self.vram[:, :swap] = np.arange(swap)
        self.host = np.array([[e for e in range(experts) if e >= swap] for _ in range(layers)], dtype=np.uint64)
        self.flip_free = [[swap + j for j in range(flip)][::-1] for _ in range(layers)]
        self.stage_free = list(range(stage_rows))[::-1]
        self.inflight = []
        self.turn = [0] * layers
        self.sm_miss = self.sm_util = 0.0
        self.miss_last = 0.0
        self.last_moved = 0
        self.reb = 1
        self.ticket = 1
        self.plans = []
        self.rej = dict(free=0, floor=0, noise=0, hyst=0, no_victim=0, budget=0, stage=0)
        self.swaps = self.flips = 0

    # -- layout helpers ----------------------------------------------------------------------------------------------
    def resident(self, li):
        return self.vram[li] != NONE

    def expert_vram(self, li):
        out = np.full(self.experts, NONE, dtype=np.uint64)
        for slot, e in enumerate(self.vram[li]):
            if e != NONE:
                out[e] = slot
        return out

    def host_row(self, li, e):
        idx = np.where(self.host[li] == e)[0]
        return int(idx[0]) if len(idx) else None

    # -- the step ----------------------------------------------------------------------------------------------------
    def count(self, li, e, w=1.0):
        self.counts[li, e] += w

    def fold(self, counts):
        """Adds a whole `layers x experts` window; the counterpart of `Residency.rebalance(counts=...)`."""
        self.counts += counts

    def rebalance(self, period):
        self.rej = dict(free=0, floor=0, noise=0, hyst=0, no_victim=0, budget=0, stage=0)
        self.score = self.score * self.decay + self.counts
        res = np.zeros((self.layers, self.experts), dtype=bool)
        for li in range(self.layers):
            res[li] = self.expert_vram(li) != NONE
        tot = self.counts.sum()
        miss = float((self.counts * ~res).sum())
        self.counts = np.zeros_like(self.counts)
        if tot > 0:
            self.miss_last = miss / tot
            if tot >= 200:
                self.sm_miss = self.decay * self.sm_miss + (1 - self.decay) * self.miss_last
        routed = float(self.score.sum()) * (1.0 - self.decay)
        util = (self.sm_miss * routed * 2 * self.row_bytes + self.last_moved * self.row_bytes) / (
            max(period, 1e-3) * self.pcie_gbs * 1e9)
        self.sm_util = self.decay * self.sm_util + (1 - self.decay) * max(0.0, util)
        if self.price_mode == "link":
            lam = (1.0 / self.per) / (1.0 - min(self.sm_util, 0.95))
        else:
            lam = (1.0 / self.per) / (1.0 + self.miss_c * self.sm_miss)
        budget = self.actions + (self.rows_max - self.actions) * (
            self.sm_miss / (self.sm_miss + self.miss_m0) if self.sm_miss + self.miss_m0 > 0 else 0.0)
        plans = []
        busy = {f[0] for f in self.inflight}
        for li in range(self.layers):
            if li in busy:
                continue
            sc = self.score[li]
            ev = self.expert_vram(li)
            on = np.where(ev == NONE)[0]
            if len(on) == 0:
                continue
            k = min(self.candidates, len(on))
            # a stable sort, because the library breaks ties by expert index and numpy's default argsort does not
            cands = on[np.argsort(-sc[on], kind="stable")[:k]]
            pool = [int(e) for e in self.vram[li] if e != NONE]
            pool.sort(key=lambda e: sc[e])
            free_left = len(self.flip_free[li])
            vi = 0
            for c in cands:
                if free_left > 0 and sc[c] > 0.0:
                    plans.append((float(sc[c]), 1, li, "flip", int(c), None))
                    free_left -= 1
                    self.rej["free"] += 1
                    continue
                if vi >= len(pool):
                    self.rej["no_victim"] += 1
                    break
                a = pool[vi]
                is_flip = ev[a] >= self.swap
                floor = lam if is_flip else 2.0 * lam
                diff = sc[c] - sc[a]
                if diff < floor:
                    self.rej["floor"] += 1
                    break
                if self.margin == "hyst":
                    if not sc[c] > self.hyst * sc[a]:
                        self.rej["hyst"] += 1
                        break
                elif self.z > 0 and diff * diff * (1 + self.decay) < (self.z * self.z) * (sc[c] + sc[a]):
                    self.rej["noise"] += 1
                    break
                plans.append((float(diff), 2 if not is_flip else 1, li, "swap" if not is_flip else "flip", int(c), a))
                vi += 1
        plans.sort(key=lambda p: (-p[0] / p[1], self.turn[p[2]], p[2]))
        moves = []
        moved = 0
        for gain, cost, li, kind, c, a in plans:
            if budget < cost:
                self.rej["budget"] += 1
                continue
            stage = None
            if kind == "swap":
                if not self.stage_free:
                    self.rej["stage"] += 1
                    continue
                stage = self.stage_free.pop()
            slot = None
            if kind == "swap":
                # a swap lands in the victim's VRAM row
                slot = int(self.expert_vram(li)[a])
            elif a is None:
                slot = self.flip_free[li].pop()
            else:
                # a flip over an occupant reuses that occupant's flip row
                slot = int(self.expert_vram(li)[a])
            ticket = self.ticket
            self.ticket += 1
            self.inflight.append((li, ticket, kind, c, a, slot, stage))
            self.turn[li] = self.reb
            budget -= cost
            moved += cost
            if kind == "swap":
                self.swaps += 1
            else:
                self.flips += 1
            moves.append(dict(ticket=ticket, layer=li, kind=kind, expert=c, victim=a, vram_row=slot,
                              host_row=self.host_row(li, c), stage_row=stage, gain=gain))
        self.last_moved = moved
        self.reb += 1
        return moves

    def complete(self, ticket):
        for i, f in enumerate(self.inflight):
            if f[1] == ticket:
                li, _, kind, c, a, slot, stage = self.inflight.pop(i)
                n = self.experts
                if kind == "swap":
                    host_row = self.host_row(li, c)
                    vram_row = int(self.expert_vram(li)[a])
                    self.host[li][host_row] = a
                    self.vram[li][vram_row] = c
                    self.stage_free.append(stage)
                else:
                    self.vram[li][slot] = c
                return
        raise KeyError(ticket)


def rust_plans(moves):
    return [(m.kind, m.expert, m.victim) for m in moves]


def ref_plans(moves):
    return [(m["kind"], m["expert"], m["victim"]) for m in moves]


def compare(seed, layers, experts, swap, flip, every=16):
    rng = np.random.default_rng(seed)
    kw = dict(decay=0.85, z=2.0, margin="z", candidates=3, actions=32, rows_max=128, price="link")
    ref = Ref(layers, experts, swap, flip, **kw)
    d = tempfile.mkdtemp()
    r = ext.Residency(layers=layers, experts=experts, swap_slots=swap, flip_slots=flip,
                      map_path=os.path.join(d, "map.bin"), decay=kw["decay"], z=kw["z"], margin=kw["margin"],
                      candidates=kw["candidates"], actions=kw["actions"], rows_max=kw["rows_max"], price=kw["price"],
                      arena=False)
    for sweep in range(6):
        counts = np.zeros((layers, experts))
        hot = rng.integers(0, experts, size=(layers, 6))
        for li in range(layers):
            for e in hot[li]:
                counts[li, e] += rng.integers(10, 80)
        # a few cold routes as well, so the miss is not zero
        for li in range(layers):
            counts[li, rng.integers(0, experts)] += rng.integers(0, 5)
        mv = r.rebalance(counts=counts, period=0.39)
        for li in range(layers):
            for e in range(experts):
                if counts[li, e]:
                    ref.counts[li, e] += counts[li, e]
        rm = ref.rebalance(0.39)
        if rust_plans(mv) != ref_plans(rm):
            print("MISMATCH seed %d sweep %d" % (seed, sweep))
            print("  rust:", rust_plans(mv)[:6])
            print("  ref :", ref_plans(rm)[:6])
            return False
        for m in mv:
            r.complete(m.ticket)
        for m in rm:
            ref.complete(m["ticket"])
        if r.stats()["rejected"] != ref.rej:
            print("REFUSAL MISMATCH seed %d sweep %d: %s vs %s" % (seed, sweep, r.stats()["rejected"], ref.rej))
            return False
    return True


def timing(layers=40, experts=384, swap=230, flip=42, sweeps=50):
    d = tempfile.mkdtemp()
    r = ext.Residency(layers=layers, experts=experts, swap_slots=swap, flip_slots=flip,
                      map_path=os.path.join(d, "map.bin"), arena=False)
    ref = Ref(layers, experts, swap, flip)
    rng = np.random.default_rng(7)
    windows = []
    for _ in range(sweeps):
        counts = np.zeros((layers, experts))
        for li in range(layers):
            hot = rng.integers(0, experts, size=6)
            counts[li, hot] += rng.integers(20, 90, size=6)
        windows.append(counts)
    t0 = time.perf_counter()
    for counts in windows:
        mv = r.rebalance(counts=counts, period=0.39)
        for m in mv:
            r.complete(m.ticket)
    t_rust = (time.perf_counter() - t0) / sweeps
    t0 = time.perf_counter()
    for counts in windows:
        for li in range(layers):
            for e in np.nonzero(counts[li])[0]:
                ref.counts[li, e] += counts[li, e]
        rm = ref.rebalance(0.39)
        for m in rm:
            ref.complete(m["ticket"])
    t_ref = (time.perf_counter() - t0) / sweeps
    print("rebalance+complete at %dx%d (%d swap, %d flip rows/layer):" % (layers, experts, swap, flip))
    print("  rust   %7.1f us" % (t_rust * 1e6))
    print("  numpy  %7.1f us" % (t_ref * 1e6))
    print("  speedup x%.1f" % (t_ref / t_rust))


if __name__ == "__main__":
    ok = True
    for seed in range(12):
        layers = 1 + seed % 4
        experts = 32 + 8 * (seed % 3)
        swap = 4 + seed % 5
        flip = seed % 4
        if swap + flip >= experts:
            flip = 0
        ok = compare(seed, layers, experts, swap, flip) and ok
    print("parity:", "ok" if ok else "FAILED")
    if ok:
        timing()
