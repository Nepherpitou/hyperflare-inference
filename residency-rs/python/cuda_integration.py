"""Integration test on a real CUDA device, and the speed comparison the integration is for: the same traffic and the
same real copies, driven once by the numpy reference ("pure Python") and once by the Rust library.

No model. The rows are the production size (6.64 MB each); a swap performs the engine's three copies (host -> staging,
victim VRAM -> host, staging -> VRAM) on a side stream, a flip is one H2D into a flip row. Every move is verified
against the expert id its row must carry afterwards, on the device and on the host side, for both engines.

Part 1 is the small layout that fits in memory end to end. Part 2 is the production shape (40 x 384, 230 swap + 42 flip
rows per layer), where only the policy runs for both engines: the copy cost of the moves it issues is the measured
per-row primitive times the measured move count, so nothing is extrapolated from theory.

Setup (a venv with torch, nothing installed system-wide):

    uv venv --python 3.12 /tmp/rs-venv
    uv pip install --python /tmp/rs-venv/bin/python numpy torch
    ABI3=1 ./build.sh
    /tmp/rs-venv/bin/python python/cuda_integration.py
"""

import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import expert_residency as res  # noqa: E402
from parity import Ref  # noqa: E402

ROW = 6_640_000           # bytes of one expert row on one rank, as in the engine
LAYERS, EXPERTS = 2, 32
SWAP, FLIP = 12, 4
STAGE = 16
ROUNDS = 120

POLICY = dict(decay=0.85, z=2.0, margin="z", candidates=3, actions=32, rows_max=128, price="link",
              pcie_gbs=24.0, row_bytes=ROW, stage_rows=STAGE)


def norm(m):
    """One move as a tuple, whichever engine produced it."""
    if isinstance(m, dict):
        return (m["kind"], m["layer"], m["expert"], m["victim"], m["vram_row"], m["host_row"], m["stage_row"], m["ticket"])
    return (m.kind, m.layer, m.expert, m.victim, m.vram_row, m.host_row, m.stage_row, m.ticket)


def build(kind, layers, experts, swap, flip, path):
    if kind == "library":
        return res.Residency(layers=layers, experts=experts, swap_slots=swap, flip_slots=flip, map_path=path,
                             arena=False, **POLICY)
    return Ref(layers, experts, swap, flip, **POLICY)


def windows(rounds, layers, experts, seed=1234):
    """The same traffic for both engines: a hot set that drifts every fifth rebalance."""
    rng = random.Random(seed)
    hot = [[rng.randrange(experts) for _ in range(6)] for _ in range(layers)]
    out = []
    for sweep in range(rounds):
        if sweep % 5 == 0:
            for layer in range(layers):
                hot[layer][rng.randrange(6)] = rng.randrange(experts)
        counts = np.zeros((layers, experts), dtype=np.float32)
        for layer in range(layers):
            for e in hot[layer]:
                counts[layer, e] += rng.randint(40, 120)
        out.append(counts)
    return out


def part1(api, dev):
    """The small layout with real copies and verification, for both engines."""
    print("\n== part 1: integration with real copies (%d layers x %d experts, %d swap + %d flip rows/layer)"
          % (LAYERS, EXPERTS, SWAP, FLIP))
    host_rows = EXPERTS - SWAP
    host = torch.empty((LAYERS * host_rows, ROW), dtype=torch.uint8, pin_memory=True)
    vram = torch.empty((LAYERS * (SWAP + FLIP), ROW), dtype=torch.uint8, device=dev)
    stage = torch.empty((STAGE, ROW), dtype=torch.uint8, device=dev)
    copy_stream = torch.cuda.Stream()
    cur = torch.cuda.current_stream()
    print("memory: host pinned %.0f MB, device %.0f MB, row %.2f MB"
          % (host.numel() / 1e6, (vram.numel() + stage.numel()) / 1e6, ROW / 1e6))

    def hs(layer, row):
        return layer * host_rows + row

    def vs(layer, slot):
        return layer * (SWAP + FLIP) + slot

    def set_id(t, ident):
        t[:8].view(torch.int64)[0] = ident

    def get_id(t):
        return int(t[:8].cpu().view(torch.int64)[0])

    data = windows(ROUNDS, LAYERS, EXPERTS)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda-integration.map")
    if os.path.exists(path):
        os.remove(path)

    results = {}
    plans = {}
    for kind in ("python", "library"):
        r = build(kind, LAYERS, EXPERTS, SWAP, FLIP, path)
        # paint the host rows, and the VRAM rows with their occupants
        for layer in range(LAYERS):
            swap, flip, hrows = r.layout(layer) if kind == "library" else (
                [int(e) for e in r.vram[layer][:SWAP]], [int(e) for e in r.vram[layer][SWAP:] if e != np.iinfo(np.uint64).max],
                [int(e) for e in r.host[layer]])
            for row, e in enumerate(hrows):
                set_id(host[hs(layer, row)], e)
            for slot, e in enumerate(list(swap) + list(flip)):
                set_id(vram[vs(layer, slot)], e)
        torch.cuda.synchronize()

        st = dict(moves=0, swaps=0, flips=0, decision_ms=0.0, copy_ms=0.0, bad=0, checks=0)
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        seen = []
        for counts in data:
            t0 = time.perf_counter()
            moves = r.rebalance(counts=counts, period=0.39) if kind == "library" else (
                r.fold(counts) or r.rebalance(0.39))
            st["decision_ms"] += (time.perf_counter() - t0) * 1e3
            if not moves:
                continue
            copy_stream.wait_stream(cur)
            ev0.record(copy_stream)
            with torch.cuda.stream(copy_stream):
                for m in moves:
                    kind_, layer, expert, victim, vram_row, host_row, stage_row, _ = norm(m)
                    if kind_ == "swap":
                        stage[stage_row].copy_(host[hs(layer, host_row)], non_blocking=True)
                        host[hs(layer, host_row)].copy_(vram[vs(layer, vram_row)], non_blocking=True)
                        vram[vs(layer, vram_row)].copy_(stage[stage_row], non_blocking=True)
                        st["swaps"] += 1
                    else:
                        vram[vs(layer, vram_row)].copy_(host[hs(layer, host_row)], non_blocking=True)
                        st["flips"] += 1
                    st["moves"] += 1
            ev1.record(copy_stream)
            ev1.synchronize()
            st["copy_ms"] += ev0.elapsed_time(ev1)
            seen.append([(k_, l, e, v) for k_, l, e, v, *_ in (norm(m) for m in moves)])

            for m in moves:
                kind_, layer, expert, victim, vram_row, host_row, stage_row, ticket = norm(m)
                if kind == "library":
                    r.complete(ticket)
                else:
                    r.complete(ticket)
                st["checks"] += 1
                got = get_id(vram[vs(layer, vram_row)])
                if got != expert:
                    st["bad"] += 1
                    print("  BAD vram (%s): layer %d slot %d holds %d, expected %d"
                          % (kind, layer, vram_row, got, expert))
                if kind_ == "swap":
                    got = get_id(host[hs(layer, host_row)])
                    if got != victim:
                        st["bad"] += 1
                        print("  BAD host (%s): layer %d row %d holds %d, expected victim %d"
                              % (kind, layer, host_row, got, victim))
        torch.cuda.synchronize()
        results[kind] = st
        plans[kind] = seen

    py, lib = results["python"], results["library"]
    same = plans["python"] == plans["library"]
    print("traffic: %d rebalances; python %d moves (%d swap + %d flip), library %d moves (%d swap + %d flip); same plans: %s"
          % (len(data), py["moves"], py["swaps"], py["flips"], lib["moves"], lib["swaps"], lib["flips"], same))
    print("%-9s | decision total %8.2f ms (%6.2f us/rebalance) | copies %7.2f ms | verify %3d checks, %d bad"
          % ("python", py["decision_ms"], py["decision_ms"] * 1e3 / len(data), py["copy_ms"], py["checks"], py["bad"]))
    print("%-9s | decision total %8.2f ms (%6.2f us/rebalance) | copies %7.2f ms | verify %3d checks, %d bad"
          % ("library", lib["decision_ms"], lib["decision_ms"] * 1e3 / len(data), lib["copy_ms"], lib["checks"], lib["bad"]))
    print("decision speedup: x%.1f (copies are the same CUDA path, %.2f ms each)"
          % (py["decision_ms"] / lib["decision_ms"] if lib["decision_ms"] else 0.0, py["copy_ms"]))
    if not same:
        print("  (plans differ: the two engines diverged somewhere)")
    if os.path.exists(path):
        os.remove(path)
    if py["bad"] or lib["bad"]:
        raise SystemExit("integration FAILED: %d + %d bad rows" % (py["bad"], lib["bad"]))
    return same


def part2(py_h2d, py_d2h, py_d2d):
    """Production shape, policy only: the copies follow from the measured primitives and the measured move count."""
    layers, experts, swap, flip = 40, 384, 230, 42
    rounds = 60
    print("\n== part 2: production shape (%d layers x %d experts, %d swap + %d flip rows/layer), policy only"
          % (layers, experts, swap, flip))
    data = windows(rounds, layers, experts, seed=99)
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "cuda-production.map")
    out = {}
    for kind in ("python", "library"):
        if os.path.exists(path):
            os.remove(path)
        r = build(kind, layers, experts, swap, flip, path)
        st = dict(decision_ms=0.0, swaps=0, flips=0, moves=0)
        for counts in data:
            t0 = time.perf_counter()
            moves = r.rebalance(counts=counts, period=0.39) if kind == "library" else (r.fold(counts) or r.rebalance(0.39))
            st["decision_ms"] += (time.perf_counter() - t0) * 1e3
            for m in moves:
                k_, *_ = norm(m)
                st["swaps" if k_ == "swap" else "flips"] += 1
                st["moves"] += 1
            for m in moves:
                r.complete(norm(m)[7])
        out[kind] = st
        if os.path.exists(path):
            os.remove(path)
    row = ROW / 1e6
    print("%-9s | decision %8.2f ms total, %7.2f us per rebalance | %4d moves (%d swap + %d flip)"
          % ("python", out["python"]["decision_ms"], out["python"]["decision_ms"] * 1e3 / rounds,
             out["python"]["moves"], out["python"]["swaps"], out["python"]["flips"]))
    print("%-9s | decision %8.2f ms total, %7.2f us per rebalance | %4d moves (%d swap + %d flip)"
          % ("library", out["library"]["decision_ms"], out["library"]["decision_ms"] * 1e3 / rounds,
             out["library"]["moves"], out["library"]["swaps"], out["library"]["flips"]))
    print("decision speedup at production shape: x%.1f"
          % (out["python"]["decision_ms"] / out["library"]["decision_ms"] if out["library"]["decision_ms"] else 0.0))
    for kind in ("python", "library"):
        s, f = out[kind]["swaps"], out[kind]["flips"]
        copy_ms = (s * (py_h2d + py_d2h + py_d2d) + f * py_h2d) / 1e3
        total = out[kind]["decision_ms"] + copy_ms
        print("%-9s | %d swaps + %d flips cost %.2f ms of copies; a rebalance: %.3f ms decision + %.3f ms copies"
              " = %.3f ms, %.0f%% decisions"
              % (kind, s, f, copy_ms, out[kind]["decision_ms"] / rounds, copy_ms / rounds, total / rounds,
                 100.0 * out[kind]["decision_ms"] / total if total else 0.0))


def primitives(dev):
    """The measured single-row costs the whole test prices moves with."""
    host = torch.empty((2, ROW), dtype=torch.uint8, pin_memory=True)
    vram = torch.empty((2, ROW), dtype=torch.uint8, device=dev)
    stage = torch.empty((2, ROW), dtype=torch.uint8, device=dev)
    s = torch.cuda.Stream()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)

    def timed(fn, n=40):
        ev0.record(s)
        with torch.cuda.stream(s):
            for _ in range(n):
                fn()
        ev1.record(s)
        ev1.synchronize()
        return ev0.elapsed_time(ev1) * 1e3 / n

    h2d = timed(lambda: stage[0].copy_(host[0], non_blocking=True))
    d2h = timed(lambda: host[0].copy_(vram[0], non_blocking=True))
    d2d = timed(lambda: vram[0].copy_(stage[0], non_blocking=True))
    tiny = timed(lambda: stage[0][:8].copy_(host[0][:8], non_blocking=True), n=200)
    print("one row 6.64 MB: H2D %.1f us (%.1f GB/s), D2H %.1f us (%.1f GB/s), D2D %.1f us (%.1f GB/s); "
          "8-byte copy %.2f us"
          % (h2d, ROW / (h2d / 1e6) / 1e9, d2h, ROW / (d2h / 1e6) / 1e9, d2d, ROW / (d2d / 1e6) / 1e9, tiny))
    return h2d, d2h, d2d


def main():
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")
    dev = torch.device("cuda", 0)
    p = torch.cuda.get_device_properties(0)
    print("device: %s, %d MB, sm_%d%d" % (p.name, p.total_memory // 2**20, p.major, p.minor))
    h2d, d2h, d2d = primitives(dev)
    same = part1(None, dev)
    part2(h2d, d2h, d2d)
    if not same:
        raise SystemExit("integration FAILED: the two engines diverged")
    print("\nintegration ok")


if __name__ == "__main__":
    main()
