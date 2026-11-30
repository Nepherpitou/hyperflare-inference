# expert-residency

The expert-residency policy of a two-rank MoE engine, as a standalone library: the mathematics that decides a move, the
memory of the swap/flip slots, and the hot map that carries both across a restart.

It issues **no copies and touches no GPU**. A `Move` carries every index a copy needs; the caller performs the copies in
the documented order and then calls `complete`, which publishes the transition. That split is deliberate — the engine
owns its streams and its kernels — and it is what makes the whole thing testable on a workstation.

```
cargo test                                  # 24 tests, no GPU
cargo clippy --all-targets --features python # clean
cargo bench --bench rebalance                # throughput at 40x384, 230 swap + 42 flip rows
./python/build.sh && python3 python/smoke.py # the Python surface
python3 python/parity.py                     # numpy oracle + speed comparison
```

## What it owns

| | |
|---|---|
| **the mathematics** | the exponentially weighted score of every expert, the price of a row copy, the row budget, the margin that decides whether a move pays, and the pairing of candidates against victims |
| **the memory of the slots** | which expert occupies which VRAM row or host row, which flip row or staging row is free, the host-row order itself, and — with `arena` — the bytes of the host and staging rows |
| **the hot map** | the score map and the layout it was measured against, in one file that is both the initial layout and the update target |

## The layout

Per layer, from the constructor:

* `swap_slots` VRAM rows whose occupant leaves by a byte exchange (`H2D + D2H + D2D`, two rows of traffic);
* `flip_slots` VRAM rows whose occupant keeps its own host row, so eviction is a pointer flip with no traffic;
* the rest of the experts live on the host side, one row each.

Both counts may be given as one number for every layer or as one number per layer (`swap_per_layer`/`flip_per_layer`
in the configuration, a sequence in the Python constructor). The engine sizes each layer's VRAM rows from the map, so
the per-layer geometry is what lets a layer that routes more experts hold more of them; the totals stay the rank's
budget, and a map whose geometry disagrees with the configuration is refused rather than adopted.

The invariants, checked on every transition in debug builds and by the tests:

1. every expert is resident in a VRAM row or owns exactly one host row;
2. a swap occupant has no host row — the row it left behind now belongs to the expert that took its place;
3. a flip occupant keeps its host row — the flip row is a copy;
4. swap rows are always occupied (an adopted layout is normalised to fill them), which is what makes an exchange a
   two-way move rather than an admission;
5. staging rows are rank-wide: one staging tensor, shared by every layer, exactly as the engine allocates it.

## The map file

```
magic      b"RSPM"
version    u32 = 2
layers     u32
experts    u32
row_bytes  u64
scores     f32 * layers * experts                      (row-major, little endian)
layouts    per layer: swap_slots u32, flip_slots u32
                      swap occupants  u32 * swap_slots
                      flip occupants  u32 * flip_slots  (0xFFFFFFFF = empty)
                      host rows       u32 * (experts - swap_slots)
crc32      u32 over every preceding byte
```

Version 1 stored one `swap_slots`/`flip_slots` pair in the header for every layer and still decodes as a uniform
geometry; `save` always writes version 2.

The host rows are stored, not derived: the row order is what the caller's host pointers were built from, so re-deriving
it would repoint every expert. `save` writes a temporary file in the same directory, syncs it, then renames it over the
target, so a crash leaves either the previous map or the new one.

The file is written by `save` and adopted by the constructor. If the path does not exist yet, the constructor invents
the canonical layout (the first `swap_slots` experts resident, no flip occupants) and the first `save` creates the file.

## Python

```python
import expert_residency as res

r = res.Residency(
    layers=40, experts=384,
    swap_slots=230, flip_slots=42,
    map_path="/var/lib/model/residency.map",
    decay=0.85,          # score memory: horizon 1/(1-decay) rebalances
    payback=0.0,         # 0 = tied to the decay (2/(1-decay)), which keeps the price decay-invariant
    margin="z", z=2.0,   # the statistical margin; margin="hyst", hyst=2.0 is the older multiplier
    price="link", pcie_gbs=24.0, row_bytes=6_640_000,
    actions=32, rows_max=128, miss_m0=0.002,
    candidates=3, stage_rows=16,
    arena=False,         # True makes the library own the host/staging bytes and hand out pointers
)

# a forward pass reports the routed experts of a layer
r.count(layer, ids)                  # ids: 1-D numpy int64 (or int32/uint32/uint16)
r.note_step()

# ...or hand over a whole window at once, layers x experts, float or integer
moves = r.rebalance(counts=window)           # period defaults to the wall time since the last call

for m in moves:
    if m.kind == "swap":
        copy(m.host_row, m.stage_row)        # H2D
        copy(m.vram_row, m.host_row)         # D2H
        copy(m.stage_row, m.vram_row)        # D2D
    else:
        copy(m.host_row, m.vram_row)         # H2D; a displaced victim is repointed first, no copy out
    r.complete(m.ticket)

print(r.stats())   # miss, served, budget, moved, link, price, hot_keep, inflight, nonfinite, rejected{...}
r.save()
```

`rebalance` releases the GIL while it computes. `rebalance(counts=..., period=...)` takes an explicit period for replays
and tests; without it the library measures the time since the previous call, which is right when the caller rebalances on
a timer.

A count that arrives NaN or infinite is dropped and counted in `stats()["nonfinite"]`, never folded into the scores: the
fold keeps whatever it is given (`s*d + NaN` stays NaN for the rest of the run), it freezes the miss sum because every
comparison against NaN is false, and the margin test reads that same falseness as "the move pays". The counter is
cumulative and a nonzero value means the window was not trustworthy — treat it as an alarm, not as a tolerance.

The moves carry `ticket, layer, kind, expert, victim, vram_row, host_row, stage_row, gain`. `bytes_per_row()`,
`staging_free()`, `host_ptr(layer, row)` and `stage_ptr(row)` are there for a caller that issues the copies itself.

## Rust

```rust
use expert_residency::{Config, Residency};

let cfg = Config { layers: 40, experts: 384, swap_slots: 230, flip_slots: 42, map_path: "residency.map".into(), ..Config::default() };
let mut r = Residency::new(cfg)?;
r.count_many(layer, &ids);
for m in r.rebalance().to_vec() {
    // copy the bytes the move names
    r.complete(m.ticket)?;
}
r.save()?;
```

`rebalance_after(period_s)` takes the window explicitly; `count_value(layer, expert, weight)` folds a weighted count.
`layout(layer)` returns `(swap occupants, flip occupants, host rows)`; `score()` returns the whole map.

## The policy, and why the numbers are what they are

**Score.** `s = decay * s + count` per rebalance. Its horizon is `1/(1-decay)` rebalances: an EMA faster than the traffic
chases it, slower lags a real regime change. `stats.hot_keep` measures the turnover of the ideal hot set (the share of
the top-`capacity` experts that survived from the previous rebalance), which is the disturbance the decay has to follow.

**Price.** A swap costs two rows of traffic, a flip one. The floor of a move is that many rows in score units:
`lam = (1/per) / (1 - utilisation)` for `price="link"`, or `/(1 + miss_c*miss)` for the older `price="miss"`. `per` is
`(1-decay) * payback`, so **keeping `payback = 2/(1-decay)` makes `per = 2` at any decay**: the price of a copy does not
depend on the memory length, and a decay change is a purely dynamical change.

**Margin.** The gap between a candidate and its victim must clear the floor and, with `margin="z"`, exceed `z` standard
deviations of the score noise. For an EMA of Poisson counts `Var(s) = s/(1+decay)` (weights decay as `decay^(2k)`), so the
noise of a difference is `sqrt((s_c + s_a)/(1+decay))`. `margin="hyst"` is the older multiplier `s_c > hyst*s_a`: it is
scale-free, so it cannot express a hot-over-warm exchange that the absolute gap accepts.

**Budget.** `actions` rows at zero miss, rising to `rows_max` as the smoothed miss grows, with `miss_m0` the miss at which
half of the extra is spent. The budget is charged in rows, not actions.

**Why the refusals are counted.** `stats.rejected` counts `floor`, `noise`, `hyst`, `no_victim`, `budget`, `stage` and
`free` per rebalance. A policy that cannot say which constraint bound it cannot be tuned: if `no_victim` dominates the
pool is saturated, if `budget` or `stage` dominates the limit is traffic, and if `floor`/`noise` dominates the gap is not
real yet.

## Measured here

`cargo bench --bench rebalance`, 40 layers × 384 experts, 230 swap + 42 flip rows per layer, 12 streams × 6 experts × 6
rows per step:

| | |
|---|---|
| `count` | 9.9 µs per 17 280 routes (0.6 ns per route) |
| `rebalance` | 53 µs per call (full selection over 40 layers, turnover probe included) |

`python/parity.py` at the same shape, folding a whole window and completing every move:

| | |
|---|---|
| Rust (matrix fold + rebalance + completions) | **128.5 µs** |
| numpy reference of the same policy | **4254.6 µs** |
| | **×33** |

`python/parity.py` also checks the Rust implementation against the numpy oracle over 12 randomized scenarios: identical
moves (kind, expert, victim) and identical refusal counters, sweep by sweep.

## Verification

* `cargo test` — 24 tests: configuration, the layout invariants over 2000 random transitions, a byte-level swap and
  flip (the victim's bytes land in the row the candidate came from; a flip occupant keeps its own row), the map round
  trip with its host-row order, corruption and shape rejection, the gates (`floor`, `noise`, `hyst`), budget and staging
  refusals, the turnover probe, and the doc example.
* `cargo clippy --all-targets --features python` — no warnings.
* `python/smoke.py` — the Python surface: incremental counts, the matrix path, completion, abort, save/reload identity.
* `python/parity.py` — the numpy oracle, plus the timing above.

### Interpreter portability

The `python` feature builds for the interpreter that runs cargo (3.14 on the workstation); `ABI3=1 ./python/build.sh`
builds against the stable ABI (CPython 3.9+), one binary for any interpreter. Both are exercised:

| build | imported by | smoke + parity |
|---|---|---|
| `--features python` | CPython 3.14.8, workstation (RTX 4090) | pass, ×33 over numpy |
| `--features abi3` | CPython 3.14.8 | pass |
| `--features abi3` | CPython 3.12.3, inside the engine image (throwaway container, no GPU attached) | pass, ×41 over numpy |

The 3.12 row is the one that matters for a future integration: the engine runs 3.12, and a version-exact build for 3.14
cannot be imported there. Measured in that image: 289.6 µs against the numpy oracle's 11 939.8 µs per
rebalance-and-complete at 40×384.

### Integration on a real device

`python/cuda_integration.py` does not need a model: it allocates pinned host rows and device rows of the production size
(6.64 MB), lets the library decide, performs the engine's copies with torch on a side stream, and then reads the device
back to prove the bytes went where the move said — the VRAM row carries the new occupant, and after a swap the host row
the candidate left carries the victim.

```
uv venv --python 3.12 /tmp/rs-venv
uv pip install --python /tmp/rs-venv/bin/python numpy torch
ABI3=1 ./build.sh
/tmp/rs-venv/bin/python python/cuda_integration.py
```

On the RTX 4090 (torch 2.15+cu132, driver 615.78.08), 2 layers × 32 experts, 12 swap + 4 flip rows per layer, 120
rebalances of drifting traffic → 19 swaps + 12 flips, 458.2 MB moved, **31 verifications, 0 bad**:

| | card idle (405 MHz memory) | clocks locked (2790 / 10501) |
|---|---|---|
| one row H2D (6.64 MB) | 1006 µs (6.6 GB/s) | **269.6 µs (24.6 GB/s)** |
| one row D2H | 1064 µs (6.2 GB/s) | **246.0 µs (27.0 GB/s)** |
| one row D2D | 21.6 µs (308 GB/s) | 7.4 µs (893 GB/s) |
| 8-byte descriptor copy | 9.10 µs | 4.73 µs |
| whole run on the copy stream | 7.1 GB/s | **31.7 GB/s** |

The same test runs both engines on identical traffic — the numpy reference ("pure Python") and the library — with
identical real copies, so the difference measured is the decision cost alone:

| 2 layers × 32 experts, real copies | decision / rebalance | copies (total) | verification |
|---|---|---|---|
| numpy reference | 35.97 µs | 14.52 ms | 31 checks, 0 bad |
| `expert_residency` | **1.92 µs** | 13.12 ms | 31 checks, 0 bad |
| | **×18.7** | same CUDA path | same plans, move for move |

At the production shape (40 × 384, 230 swap + 42 flip rows, 60 rebalances, 266 moves issued), policy only, with the copy
cost priced from the measured primitives above:

| | decision / rebalance | copies / rebalance | rebalance total |
|---|---|---|---|
| numpy reference | 3191 µs | 1114 µs | 4.305 ms (74 % decisions) |
| `expert_residency` | **62.4 µs** | 1114 µs | **1.176 ms** (5 % decisions) |
| | **×51** | identical | **×3.7** |

The library turns the decision from most of a rebalance into a rounding error; what remains is the link.

Two things this pins down. A swap costs `H2D + D2H + D2D` ≈ 270 + 246 + 7 µs ≈ 523 µs, i.e. two rows of PCIe plus a
device-local hop that is nearly free — which is exactly the price model the policy charges (`swap = 2 rows`,
`flip = 1 row`). And H2D at 24.6 GB/s matches the 24 GB/s the price assumes, so `pcie_gbs` is not folklore.

The idle row is a trap worth knowing: an unloaded card runs its memory at ~400 MHz and the same copy takes four times as
long, so a link-price policy measuring utilization on a sleeping card reads the link as slow. In production the card is
loaded; measure with the clocks locked.

### What the GPU has to do with it

Nothing, and that is checkable rather than claimed: the module exports no `cuda`/`cublas`/`nvrtc` symbol and links only
`libc` and `libgcc`. The copies are the caller's; this library only decides and bookkeeps. So "runs on the 4090" means
only that the extension was built and exercised on the machine that holds the card — which is where all the numbers
above were taken.

Nothing here is deployed or wired into an engine; it is a library with its own tests.
