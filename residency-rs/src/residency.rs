//! The library's public surface: state, the rebalance step, and the map it maintains.

use std::path::Path;
use std::time::Instant;

use crate::config::{Config, ConfigError};
use crate::layout::{Layer, RowArena, Ticket};
use crate::map::{self, MapError};
use crate::policy::{self, Move, MoveKind, Plan, Price, Rejected, NONE};

/// Anything the library can refuse to do.
#[derive(Debug)]
pub enum Error {
    Config(ConfigError),
    Map(MapError),
    NoSuchLayer(u32),
    UnknownTicket(u32),
    Move(&'static str),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Config(e) => write!(f, "configuration: {}", e),
            Error::Map(e) => write!(f, "map: {}", e),
            Error::NoSuchLayer(l) => write!(f, "no layer {}", l),
            Error::UnknownTicket(t) => write!(f, "no move in flight with ticket {}", t),
            Error::Move(s) => write!(f, "move: {}", s),
        }
    }
}

impl std::error::Error for Error {}

impl From<ConfigError> for Error {
    fn from(e: ConfigError) -> Self {
        Error::Config(e)
    }
}

impl From<MapError> for Error {
    fn from(e: MapError) -> Self {
        Error::Map(e)
    }
}

/// A snapshot of the counters, in the units the caller's log speaks.
#[derive(Debug, Clone)]
pub struct Stats {
    pub steps: u64,
    pub rebalances: u64,
    pub swaps: u64,
    pub flips: u64,
    /// Swaps of an expert that came back within `churn_window` rebalances.
    pub reswaps: u64,
    /// Host share of the routes in the last rebalance.
    pub miss_last: f32,
    pub miss_worst: f32,
    pub sm_miss: f32,
    /// VRAM share of the routes in the last rebalance.
    pub served: f32,
    pub budget: f32,
    /// Rows of traffic the last rebalance issued.
    pub moved: u32,
    /// Measured link utilization, and the price multiplier it produced.
    pub link: f32,
    pub price: f32,
    /// Share of the ideal hot set that survived from the previous rebalance.
    pub hot_keep: f32,
    pub rejected: Rejected,
    /// Moves handed out but not completed.
    pub inflight: u32,
    /// Counts that arrived NaN or infinite and were treated as zero, cumulative. Every comparison against a NaN is
    /// false, which the margin test reads as "the move pays", so a non-finite count must never reach the fold; this
    /// counter is how a caller learns that it did. A nonzero value means the window it came from was not trustworthy.
    pub nonfinite: u64,
}

/// The residency: the score map, the slots, and the policy that turns one into the other.
pub struct Residency {
    cfg: Config,
    layers: Vec<Layer>,
    /// Score map, row-major `layers x experts`.
    scores: Vec<f32>,
    /// Counts accumulated since the last rebalance, same shape.
    counts: Vec<f32>,
    /// Ideal hot mask from the previous rebalance, one byte per expert.
    prev_hot: Vec<u8>,
    hot_scratch: Vec<u8>,
    sort_scratch: Vec<f32>,
    hot_keep: f32,
    sm_miss: f32,
    sm_util: f32,
    last_upd: Option<Instant>,
    last_moved: u32,
    last_budget: f32,
    rej: Rejected,
    swaps: u64,
    flips: u64,
    thrash: u64,
    steps: u64,
    rebalances: u64,
    /// The rebalance that last swapped each expert in, for the churn counter.
    last_swap_at: Vec<u32>,
    ticket_next: u32,
    turn: Vec<u32>,
    reb: u32,
    plans: Vec<Plan>,
    moves: Vec<Move>,
    /// Free staging rows of the rank: the engine has one staging tensor shared by every layer.
    stage_free: Vec<u32>,
    /// The staging arena, when the library owns the bytes.
    stage_arena: Option<RowArena>,
    miss_last: f32,
    miss_max: f32,
    served: f32,
    /// Non-finite counts dropped on the way in, cumulative (see `Stats::nonfinite`).
    nonfinite: u64,
}

impl Residency {
    /// Validates the configuration, loads the hot map from `cfg.map_path` (creating the canonical layout when the file
    /// does not exist yet), and adopts it as the first layout.
    pub fn new(cfg: Config) -> core::result::Result<Self, Error> {
        cfg.validate()?;
        let (nl, ne) = (cfg.layers, cfg.experts);
        let mut layers = Vec::with_capacity(nl);
        for li in 0..nl {
            layers.push(Layer::new(
                ne as u32,
                cfg.swap_of(li),
                cfg.flip_of(li),
                cfg.arena,
                cfg.row_bytes as usize,
            ));
        }
        let mut scores = vec![0.0f32; nl * ne];
        if Path::new(&cfg.map_path).exists() {
            let data = map::load(&cfg.map_path, &cfg)?;
            scores.copy_from_slice(&data.scores);
            for (l, (swap, flip, host)) in layers.iter_mut().zip(data.layout.iter()) {
                l.assign(swap, flip, Some(host));
            }
        } else {
            // canonical layout: the first `swap_of(li)` experts resident, no flip occupants, the rest on the host side
            for (li, l) in layers.iter_mut().enumerate() {
                let swap: Vec<u32> = (0..cfg.swap_of(li)).collect();
                let flip: Vec<u32> = vec![NONE; cfg.flip_of(li) as usize];
                l.assign(&swap, &flip, None);
            }
        }
        let n = nl * ne;
        let stage_free: Vec<u32> = (0..cfg.stage_rows as u32).rev().collect();
        let stage_arena = if cfg.arena { Some(RowArena::new(cfg.stage_rows, cfg.row_bytes as usize)) } else { None };
        Ok(Self {
            cfg,
            layers,
            scores,
            counts: vec![0.0; n],
            prev_hot: vec![0; n],
            hot_scratch: vec![0; n],
            sort_scratch: vec![0.0; ne],
            hot_keep: 1.0,
            sm_miss: 0.0,
            sm_util: 0.0,
            last_upd: None,
            last_moved: 0,
            last_budget: 0.0,
            rej: Rejected::default(),
            swaps: 0,
            flips: 0,
            thrash: 0,
            steps: 0,
            rebalances: 0,
            last_swap_at: vec![u32::MAX; n],
            ticket_next: 1,
            turn: vec![0; nl],
            reb: 1,
            plans: Vec::with_capacity(nl * 4),
            moves: Vec::with_capacity(nl * 4),
            stage_free,
            stage_arena,
            miss_last: 0.0,
            miss_max: 0.0,
            served: 1.0,
            nonfinite: 0,
        })
    }

    /// Adopts a layout the caller has already materialised: the engine places the bytes at load time and owns the
    /// pointer tables, so its placement is the truth. Scores are untouched -- only occupancy and the host-row order
    /// change. A move in flight makes this a refusal rather than a silent repoint.
    pub fn assign(&mut self, layer: u32, swap: &[u32], flip: &[u32], host: Option<&[u32]>) -> core::result::Result<(), Error> {
        let l = self.layers.get_mut(layer as usize).ok_or(Error::NoSuchLayer(layer))?;
        if !l.idle() {
            return Err(Error::Move("cannot adopt a layout while a move is in flight"));
        }
        l.assign(swap, flip, host);
        Ok(())
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    pub fn scores(&self) -> &[f32] {
        &self.scores
    }

    /// Records one route for `expert` in `layer`: the hook a forward pass calls per layer.
    #[inline]
    pub fn count(&mut self, layer: u32, expert: u32) {
        if let Some(slot) = self.counts.get_mut((layer as usize) * self.cfg.experts + expert as usize) {
            *slot += 1.0;
        }
    }

    /// Records a weighted count, so a caller can fold a whole window at once instead of one route at a time.
    ///
    /// A non-finite `weight` is dropped and counted in `Stats::nonfinite`: the fold keeps whatever it is given, so a
    /// NaN here would make that expert's score non-finite for the rest of the run, and every margin comparison
    /// against it is false, which reads as "the move pays".
    #[inline]
    pub fn count_value(&mut self, layer: u32, expert: u32, weight: f32) {
        if !weight.is_finite() {
            self.nonfinite += 1;
            return;
        }
        if let Some(slot) = self.counts.get_mut((layer as usize) * self.cfg.experts + expert as usize) {
            *slot += weight;
        }
    }

    /// Records a batch of routes; ids outside the layer's range are ignored.
    pub fn count_many(&mut self, layer: u32, experts: &[u32]) {
        if layer as usize >= self.cfg.layers {
            return;
        }
        let base = (layer as usize) * self.cfg.experts;
        for &e in experts {
            if let Some(slot) = self.counts.get_mut(base + e as usize) {
                *slot += 1.0;
            }
        }
    }

    /// Lets the caller report an engine step, so `stats.steps` means something.
    pub fn note_step(&mut self) {
        self.steps += 1;
    }

    /// The policy step. Reads the accumulated counts, decays the scores, prices a copy, and hands out the moves it
    /// decided on. The period used for the link estimate is measured from the previous call.
    pub fn rebalance(&mut self) -> &[Move] {
        let now = Instant::now();
        let period = self.last_upd.map(|t| now.duration_since(t).as_secs_f64()).unwrap_or(0.0);
        self.last_upd = Some(now);
        self.rebalance_after(period)
    }

    /// The same step with an explicit period, so a test or a caller that measures its own window is deterministic.
    pub fn rebalance_after(&mut self, period_s: f64) -> &[Move] {
        let nl = self.cfg.layers;
        let ne = self.cfg.experts;
        let decay = self.cfg.decay;
        self.rej = Rejected::default();
        self.moves.clear();
        self.plans.clear();

        // 1. fold the counts into the score and measure the miss of this rebalance in the same pass: the decision has to
        // act on the same horizon as the score, otherwise the two loop with different lags
        let mut rb_miss = 0.0f64;
        let mut rb_tot = 0.0f64;
        for (li, l) in self.layers.iter().enumerate() {
            let base = li * ne;
            for e in 0..ne {
                // a non-finite count would survive the fold for the rest of the run (`s*d + NaN` stays NaN), freeze the
                // miss sum (every `>` against NaN is false) and read as a passing margin test; drop it and count it
                let mut c = self.counts[base + e];
                if !c.is_finite() {
                    self.nonfinite += 1;
                    c = 0.0;
                }
                self.scores[base + e] = self.scores[base + e] * decay + c;
                rb_tot += c as f64;
                if l.expert_vram[e] == NONE {
                    rb_miss += c as f64;
                }
            }
        }
        self.counts.fill(0.0);
        if rb_tot > 0.0 {
            self.served = (1.0 - rb_miss / rb_tot) as f32;
            self.miss_last = (rb_miss / rb_tot) as f32;
            if self.miss_last > self.miss_max {
                self.miss_max = self.miss_last;
            }
        }
        if rb_tot >= 200.0 {
            self.sm_miss = decay * self.sm_miss + (1.0 - decay) * self.miss_last;
        }

        // 2. turnover of the ideal hot set: the disturbance the decay has to follow, measured rather than assumed
        if self.cfg.track_turnover {
            self.update_turnover();
        } else {
            self.hot_keep = 1.0;
        }

        // 3. price and budget
        let routed = self.scores.iter().map(|&s| s as f64).sum::<f64>() * (1.0 - decay as f64);
        let miss_bytes = self.sm_miss as f64 * routed * 2.0 * self.cfg.row_bytes as f64;
        let move_bytes = self.last_moved as f64 * self.cfg.row_bytes as f64;
        if period_s > 0.0 {
            let util = (miss_bytes + move_bytes) / (period_s * self.cfg.pcie_gbs * 1e9);
            self.sm_util = decay * self.sm_util + (1.0 - decay) * util.max(0.0) as f32;
        }
        let price = Price::new(&self.cfg, self.cfg.routes_per_score(), self.sm_miss, self.sm_util);
        let mut budget = policy::budget(&self.cfg, self.sm_miss);
        self.last_budget = budget;

        // 4. one plan set per idle layer, ranked by gain per row of traffic
        for li in 0..nl {
            if !self.layers[li].idle() {
                continue;
            }
            let base = li * ne;
            policy::select(
                &self.cfg,
                &self.scores[base..base + ne],
                &self.layers[li],
                li as u32,
                &price,
                &mut self.plans,
                &mut self.rej,
            );
        }
        policy::rank(&mut self.plans, &self.turn);

        // 5. spend the budget where a row earns the most, and hand out the moves
        let plans = std::mem::take(&mut self.plans);
        let mut moved = 0u32;
        for p in &plans {
            let cost = p.cost as f32;
            if budget < cost {
                self.rej.budget += 1;
                continue;
            }
            let ticket = Ticket(self.ticket_next);
            // a swap needs a staging row, and staging is one rank-wide tensor: the reservation is what a burst of moves
            // must not overrun, because a swap in flight holds its row until it completes
            let mut stage_reserved = None;
            if p.kind == MoveKind::Swap {
                match self.stage_free.pop() {
                    Some(s) => stage_reserved = Some(s),
                    None => {
                        self.rej.stage += 1;
                        continue;
                    }
                }
            }
            let opened = match p.kind {
                MoveKind::Swap => self.layers[p.layer as usize].begin_swap(
                    ticket,
                    p.expert,
                    p.victim.unwrap_or(NONE),
                    stage_reserved.unwrap_or(0),
                ),
                MoveKind::Flip => self.layers[p.layer as usize].begin_flip(ticket, p.expert, p.victim),
            };
            match opened {
                Some(f) => {
                    self.ticket_next += 1;
                    self.turn[p.layer as usize] = self.reb;
                    budget -= cost;
                    moved += p.cost as u32;
                    match f.kind {
                        MoveKind::Swap => {
                            let key = (p.layer as usize) * ne + f.expert as usize;
                            let prev = self.last_swap_at[key];
                            if prev != u32::MAX && self.reb.saturating_sub(prev) <= self.cfg.churn_window {
                                self.thrash += 1;
                            }
                            self.last_swap_at[key] = self.reb;
                            self.swaps += 1;
                        }
                        MoveKind::Flip => self.flips += 1,
                    }
                    self.moves.push(Move {
                        ticket: f.ticket.0,
                        layer: p.layer,
                        kind: f.kind,
                        expert: f.expert,
                        victim: f.victim,
                        vram_row: f.vram_row,
                        host_row: f.host_row,
                        stage_row: f.stage_row,
                        gain: p.gain,
                    });
                }
                None => {
                    if let Some(s) = stage_reserved {
                        // the layer refused the move after the row was reserved: give it straight back
                        self.stage_free.push(s);
                    }
                    match p.kind {
                        MoveKind::Swap => self.rej.stage += 1,
                        MoveKind::Flip => self.rej.no_victim += 1,
                    }
                }
            }
        }
        self.plans = plans;
        self.plans.clear();
        self.last_moved = moved;
        self.rebalances += 1;
        self.reb += 1;
        &self.moves
    }

    /// Top-`capacity` scores per layer decide the ideal hot set; the share that survived measures the turnover. One
    /// `select_nth` per layer, i.e. O(experts) average, which is what keeps the probe free.
    fn update_turnover(&mut self) {
        let ne = self.cfg.experts;
        let mut keep_sum = 0.0f32;
        let mut n = 0u32;
        for li in 0..self.cfg.layers {
            let base = li * ne;
            let cap = self.layers[li].capacity() as usize;
            if cap == 0 || cap >= ne {
                continue;
            }
            self.sort_scratch.copy_from_slice(&self.scores[base..base + ne]);
            // ascending partition at the cap-th largest: everything at or above that value is the ideal hot set
            let idx = ne - cap;
            let (_, kth, _) = self
                .sort_scratch
                .select_nth_unstable_by(idx, |a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
            let threshold = *kth;
            let mask = &mut self.hot_scratch[base..base + ne];
            mask.fill(0);
            let mut marked = 0usize;
            // take everything at or above the threshold, but never more than the capacity (ties are broken by index)
            for (&s, m) in self.scores[base..base + ne].iter().zip(mask.iter_mut()) {
                if marked == cap {
                    break;
                }
                if s >= threshold {
                    *m = 1;
                    marked += 1;
                }
            }
            let prev = &self.prev_hot[base..base + ne];
            let hit = mask.iter().zip(prev.iter()).filter(|(a, b)| **a == 1 && **b == 1).count();
            keep_sum += hit as f32 / cap as f32;
            n += 1;
            self.prev_hot[base..base + ne].copy_from_slice(mask);
        }
        self.hot_keep = if n > 0 { keep_sum / n as f32 } else { 1.0 };
    }

    /// Applies the transition of a move the caller has performed. Nothing is published before this call.
    pub fn complete(&mut self, ticket: u32) -> core::result::Result<(), Error> {
        for l in self.layers.iter_mut() {
            if l.inflight.iter().any(|f| f.ticket.0 == ticket) {
                let f = l.complete(Ticket(ticket)).map_err(Error::Move)?;
                if let Some(s) = f.stage_row {
                    self.stage_free.push(s);
                }
                return Ok(());
            }
        }
        Err(Error::UnknownTicket(ticket))
    }

    /// Drops a move without touching the layout, releasing its staging row.
    pub fn abort(&mut self, ticket: u32) -> core::result::Result<(), Error> {
        for l in self.layers.iter_mut() {
            if l.inflight.iter().any(|f| f.ticket.0 == ticket) {
                let f = l.abort(Ticket(ticket)).map_err(Error::Move)?;
                if let Some(s) = f.stage_row {
                    self.stage_free.push(s);
                }
                return Ok(());
            }
        }
        Err(Error::UnknownTicket(ticket))
    }

    /// Address of a host row, when the library owns the bytes. `None` with `Config::arena` off.
    pub fn host_ptr(&self, layer: u32, row: u32) -> Option<*const u8> {
        self.layers.get(layer as usize)?.arena.as_ref().map(|a| a.ptr(row as usize))
    }

    /// Address of a staging row, when the library owns the bytes.
    pub fn stage_ptr(&self, row: u32) -> Option<*const u8> {
        self.stage_arena.as_ref().map(|a| a.ptr(row as usize))
    }

    /// Bytes of a host row, for a caller that copies through the arena.
    pub fn host_row(&self, layer: u32, row: u32) -> Option<&[u8]> {
        self.layers.get(layer as usize)?.arena.as_ref().map(|a| a.row(row as usize))
    }

    /// Bytes of a host row, mutably.
    pub fn host_row_mut(&mut self, layer: u32, row: u32) -> Option<&mut [u8]> {
        self.layers.get_mut(layer as usize)?.arena.as_mut().map(|a| a.row_mut(row as usize))
    }

    /// Bytes of a staging row, for a caller that copies through the arena.
    pub fn stage_row(&self, row: u32) -> Option<&[u8]> {
        self.stage_arena.as_ref().map(|a| a.row(row as usize))
    }

    /// `(swap occupants, flip occupants, host rows)` of a layer, as a snapshot for a caller or a test.
    pub fn layout(&self, layer: u32) -> Option<(&[u32], &[u32], &[u32])> {
        let l = self.layers.get(layer as usize)?;
        let s = l.swap_slots as usize;
        Some((&l.vram_expert[..s], &l.vram_expert[s..], &l.host_expert))
    }

    /// Staging rows currently free.
    pub fn staging_free(&self) -> usize {
        self.stage_free.len()
    }

    /// Writes the score map and the layout back to `cfg.map_path`, atomically.
    pub fn save(&self) -> core::result::Result<(), Error> {
        map::save(&self.cfg.map_path, &self.scores, &self.layers, self.cfg.row_bytes).map_err(Error::Map)
    }

    pub fn stats(&self) -> Stats {
        let p = Price::new(&self.cfg, self.cfg.routes_per_score(), self.sm_miss, self.sm_util);
        Stats {
            steps: self.steps,
            rebalances: self.rebalances,
            swaps: self.swaps,
            flips: self.flips,
            reswaps: self.thrash,
            miss_last: self.miss_last,
            miss_worst: self.miss_max,
            sm_miss: self.sm_miss,
            served: self.served,
            budget: self.last_budget,
            moved: self.last_moved,
            link: self.sm_util,
            price: 1.0 / p.lam.max(1e-9),
            hot_keep: self.hot_keep,
            rejected: self.rej,
            inflight: self.layers.iter().map(|l| l.inflight.len() as u32).sum(),
            nonfinite: self.nonfinite,
        }
    }

    /// Bytes the caller has to move for a plan: two rows for a swap, one for a flip.
    pub fn bytes_for(&self, m: &Move) -> u64 {
        match m.kind {
            MoveKind::Swap => 2 * self.cfg.row_bytes,
            MoveKind::Flip => self.cfg.row_bytes,
        }
    }
}
