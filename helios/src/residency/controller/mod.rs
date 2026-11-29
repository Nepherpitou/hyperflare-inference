// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Step-boundary residency: turn routed-expert counts into expert moves.

mod counters;
mod device;
mod entries;
mod layer;
mod moves;
mod span;

pub use device::DeviceIo;
pub use entries::{EXL3_BLOCKS, GraphNode, Rows};
pub use layer::{LayerState, TickReport};
pub use span::{Address, Copy, Region, Span};

use crate::Result;
use crate::residency::{ExpertId, Slot, note};

use moves::{Point, capture, point, write_maps};

/// One of the two publishes a move spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// The victim's rows are being vacated.
    Vacate,
    /// The incoming rows are settling.
    Settle,
}

/// One move in flight.
#[derive(Clone, Debug)]
struct Flow {
    expert: ExpertId,
    victim: ExpertId,
    ticket: u32,
    host_slot: Slot,
    device_slot: Slot,
    graphs: Vec<GraphMove>,
    /// The host rows this move writes.
    free: [Span; EXL3_BLOCKS],
    phase: Phase,
}

/// Moves a layer may hold while one is in flight.
const QUEUE_ROWS: usize = 8;

/// The residency controller: one per rank, driven at step boundaries.
pub struct Controller {
    layers: Vec<LayerState>,
    policy: expert_residency::Residency,
    publish_every: u64,
    steps: u64,
    /// Publishes that moved at least one row.
    publishes: u64,
    /// Decode steps since the controller was built.
    decodes: u64,
    /// The ring slot of the snapshot that opened the current window.
    window: Option<usize>,
    /// The decode-step number the window opened at.
    window_at: u64,
    /// The last window's bytes, kept between samples.
    counts: Vec<u8>,
    /// Whole-run totals, printed when the controller drops.
    total_moves: u64,
    total_bytes: u64,
    quiet: u64,
    /// Per layer, the move in flight.
    flows: Vec<Option<Flow>>,
    /// Moves approved while their layer was still mid-move.
    queue: Vec<Vec<expert_residency::Move>>,
}

impl Drop for Controller {
    fn drop(&mut self) {
        if self.steps == 0 {
            return;
        }
        let per_step = self.total_bytes as f64 / self.steps as f64;
        note(format!(
            "session: {} steps, {} publishes, {} moves, {:.1} MB copied, {:.2} MB per step, {} quiet publishes",
            self.steps,
            self.steps / self.publish_every.max(1),
            self.total_moves,
            self.total_bytes as f64 / 1e6,
            per_step / 1e6,
            self.quiet
        ));
    }
}

impl Controller {
    /// Build the policy for these layers.
    pub fn new(
        mut layers: Vec<LayerState>,
        settings: &crate::residency::layout::Settings,
        publish_every: u64,
        row_bytes: u64,
        map_path: std::path::PathBuf,
    ) -> Result<Self> {
        if layers.is_empty() {
            return Err(invalid("residency controller without layers"));
        }
        let experts = layers[0].plan.count();
        let swap: Vec<u32> = layers
            .iter()
            .map(|state| state.plan.slots_in_vram() as u32)
            .collect();
        let config = expert_residency::Config {
            layers: layers.len(),
            experts,
            swap_slots: 0,
            flip_slots: 0,
            swap_per_layer: swap,
            flip_per_layer: vec![0; layers.len()],
            map_path,
            decay: settings.decay,
            payback: settings.payback,
            z: settings.z,
            margin: expert_residency::Margin::Z,
            hyst: 2.0,
            candidates: settings.candidates,
            actions: settings.actions,
            rows_max: settings.rows_max,
            miss_m0: settings.miss_m0,
            miss_c: settings.miss_c,
            price: if settings.price == "link" {
                expert_residency::PriceMode::Link
            } else {
                expert_residency::PriceMode::Miss
            },
            pcie_gbs: 24.0,
            row_bytes,
            stage_rows: settings.stage_rows,
            churn_window: 8,
            arena: false,
            track_turnover: true,
        };
        let mut policy = expert_residency::Residency::new(config)
            .map_err(|error| invalid(format!("residency policy: {error}")))?;
        // Adopt the pack's slot map as the starting arrangement.
        for (index, state) in layers.iter_mut().enumerate() {
            let residents: Vec<u32> = (0..state.plan.slots_in_vram())
                .filter_map(|slot| state.plan.expert(Slot::of(slot)))
                .map(|expert| expert.raw())
                .collect();
            policy
                .assign(index as u32, &residents, &[], None)
                .map_err(|error| invalid(format!("residency policy adopt: {error}")))?;
        }
        let count = layers.len();
        Ok(Self {
            layers,
            policy,
            publish_every: publish_every.max(1),
            steps: 0,
            publishes: 0,
            decodes: 0,
            window: None,
            window_at: 0,
            counts: Vec::new(),
            total_moves: 0,
            total_bytes: 0,
            quiet: 0,
            flows: (0..count).map(|_| None).collect(),
            queue: (0..count).map(|_| Vec::new()).collect(),
        })
    }

    /// Begin one move for a layer.
    fn start(
        &mut self,
        index: usize,
        step: &expert_residency::Move,
        io: &dyn DeviceIo,
        entries: &[Rows],
        queue: &mut Vec<Copy>,
    ) -> Result<Option<usize>> {
        if self.flows.get(index).is_none_or(|flow| flow.is_some()) {
            return Ok(None);
        }
        let state = self
            .layers
            .get(index)
            .ok_or_else(|| invalid(format!("policy asked for layer {index} it does not have")))?;
        let expert = ExpertId::of(step.expert);
        let victim = ExpertId::of(
            step.victim
                .ok_or_else(|| invalid(format!("layer {}: swap without a victim", step.layer)))?,
        );
        let device_slot = state.plan.slot_of(victim).ok_or_else(|| {
            invalid(format!("layer {}: victim {victim} has no slot", step.layer))
        })?;
        let host_slot = state.plan.slot_of(expert).ok_or_else(|| {
            invalid(format!("layer {}: expert {expert} has no slot", step.layer))
        })?;
        if device_slot.index() >= state.plan.slots_in_vram() {
            return Ok(None);
        }
        let e0 = state.plan.expert(Slot::of(0));
        let e1 = state.plan.expert(Slot::of(1));
        let (Some(e0), Some(e1)) = (e0, e1) else {
            return Ok(None);
        };
        let layer = state.layout.layer;
        if entries.len() != state.tables.len() {
            return Err(invalid(format!(
                "layer {layer}: {} pointer nodes for {} graphs",
                entries.len(),
                state.tables.len()
            )));
        }
        let first = entries
            .first()
            .ok_or_else(|| invalid(format!("layer {layer}: no captured graph")))?;
        let (_, sizes) = capture(first, expert, e0, e1)?;
        // The layer's free host rows.
        let free = match state.free {
            Some(free) => free,
            None => {
                let mut rows = Vec::with_capacity(EXL3_BLOCKS);
                for (block, size) in sizes.iter().enumerate() {
                    let key = ((layer as u64) << 16) | block as u64;
                    rows.push(io.landing(key, *size)?);
                }
                rows.try_into()
                    .map_err(|_| invalid("residency: pointer block count"))?
            }
        };
        let mut graphs = Vec::with_capacity(state.tables.len());
        let mut copies: Vec<Copy> = Vec::new();
        for (node, rows) in state.tables.iter().zip(entries.iter()) {
            let (incoming, _) = capture(rows, expert, e0, e1)?;
            let victim_rows = capture(rows, victim, e0, e1)?.0;
            for block in 0..EXL3_BLOCKS {
                copies.push(Copy::new(victim_rows[block], free[block])?);
            }
            graphs.push(GraphMove {
                node: *node,
                incoming,
                victim: victim_rows,
            });
        }
        // Every captured graph points at the same rows: each pair once.
        copies.sort_unstable();
        copies.dedup();
        queue.extend(copies);
        self.flows[index] = Some(Flow {
            expert,
            victim,
            ticket: step.ticket,
            host_slot,
            device_slot,
            graphs,
            free,
            phase: Phase::Vacate,
        });
        Ok(Some(0))
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// One decode step; true on the step that closes a count window.
    pub fn decode_step(&mut self) -> bool {
        self.decodes += 1;
        self.decodes % self.publish_every == 0
    }

    /// Close the window the last snapshot opened, and open the next one.
    ///
    /// A snapshot that has not landed keeps the window open: the step returns without
    /// zeroing anything, so no traffic is dropped and the next window is wider.
    pub fn sample(
        &mut self,
        io: &dyn DeviceIo,
        stream: crate::runtime_core::driver::Handle,
    ) -> Result<Option<Window>> {
        let closed = match self.window {
            Some(slot) if io.snapshot_ready(slot)? => {
                let mut counts = std::mem::take(&mut self.counts);
                io.snapshot_into(slot, &mut counts)?;
                let window = self.report(&counts)?;
                self.counts = counts;
                Some(window)
            }
            Some(_) => return Ok(None),
            None => None,
        };
        let (region, len) = self.counter_span()?;
        let slot = io.snapshot(region, len, stream)?;
        io.zero_on(region, len, stream)?;
        self.window = Some(slot);
        self.window_at = self.decodes;
        Ok(closed)
    }

    /// Fold one window's bytes into routes and the share that lands outside VRAM.
    fn report(&self, counts: &[u8]) -> Result<Window> {
        let (region, _) = self.counter_span()?;
        let mut window = Window {
            steps: self.decodes - self.window_at,
            routes: 0.0,
            miss: 0.0,
            worst: 0.0,
            worst_layer: 0,
            over: 0,
        };
        let mut miss = 0f64;
        let mut ranked: Vec<(u32, f64)> = Vec::with_capacity(self.layers.len());
        for state in &self.layers {
            let at = state.counts.offset as usize - region.at;
            let row = counts
                .get(at..at + state.count_bytes())
                .ok_or_else(|| invalid("residency window: counters shorter than the layout"))?;
            let resident = state.plan.slots_in_vram();
            let (mut layer_total, mut layer_miss) = (0f64, 0f64);
            for (slot, chunk) in row.chunks_exact(8).enumerate() {
                let weight = i64::from_le_bytes(chunk.try_into().unwrap()).max(0) as f64;
                layer_total += weight;
                if slot >= resident {
                    layer_miss += weight;
                }
            }
            window.routes += layer_total;
            miss += layer_miss;
            if layer_total > 0.0 {
                let share = layer_miss / layer_total;
                if share > window.worst {
                    window.worst = share;
                    window.worst_layer = state.layout.layer;
                }
                if share > 0.05 {
                    window.over += 1;
                }
                ranked.push((state.layout.layer, share));
            }
        }
        ranked.sort_by(|left, right| right.1.total_cmp(&left.1));
        let top: Vec<String> = ranked
            .iter()
            .take(5)
            .map(|(layer, share)| format!("{layer}: {:.1}%", 100.0 * share))
            .collect();
        window.miss = if window.routes > 0.0 { miss / window.routes } else { 0.0 };
        note(format!(
            "window: {} steps, {:.0} routes/layer, miss {:.2}% (worst {:.2}% on layer {}), {} of {} layers above 5% [{}]",
            window.steps,
            window.routes / self.layers.len().max(1) as f64,
            100.0 * window.miss,
            100.0 * window.worst,
            window.worst_layer,
            window.over,
            self.layers.len(),
            top.join(", ")
        ));
        Ok(window)
    }

    pub fn layers(&self) -> &[LayerState] {
        &self.layers
    }

    /// Adopt the captured graphs' pointer tables, one list per plan layer.
    pub fn attach_tables(&mut self, tables: Vec<Vec<GraphNode>>) -> Result<()> {
        if tables.len() != self.layers.len() {
            return Err(invalid(format!(
                "residency tables: {} layers for {} planned",
                tables.len(),
                self.layers.len()
            )));
        }
        for (state, nodes) in self.layers.iter_mut().zip(tables) {
            state.tables = nodes;
        }
        Ok(())
    }

    /// Called after a replayed step completed.
    pub fn tick(&mut self, io: &dyn DeviceIo) -> Result<Option<TickReport>> {
        self.steps += 1;
        if self.steps % self.publish_every != 0 {
            return Ok(None);
        }
        let started = std::time::Instant::now();
        let mut report = TickReport {
            step: self.steps,
            layers: self.layers.len(),
            ..TickReport::default()
        };
        // Fold this window's counts into the policy.
        let audit = std::env::var_os("FLARE_COUNT_STATS").is_some() && self.publishes == 0;
        let dump_path = std::env::var_os("FLARE_COUNT_DUMP");
        let mut dumped: Vec<Vec<f32>> = Vec::new();
        let mut worst_layer = 0u32;
        let mut worst_miss = 0.0f64;
        let counts = self.read_counts(io)?;
        let counts_at = self.counter_span()?.0.at;
        let flat: Vec<f32> = counts
            .chunks_exact(8)
            .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()).max(0) as f32)
            .collect();
        for (index, state) in self.layers.iter_mut().enumerate() {
            let at = (state.counts.offset as usize - counts_at) / 8;
            let scores = &flat[at..at + state.count_bytes() / 8];
            let count = state.plan.count() as usize;
            let slots = state.plan.slots_in_vram();
            let mut resident = vec![false; count];
            for slot in 0..count {
                if let Some(expert) = state.plan.expert(Slot::of(slot)) {
                    resident[expert.raw() as usize] = slot < slots;
                }
            }
            let total: f64 = scores.iter().map(|&s| f64::from(s)).sum();
            if total > 0.0 {
                let miss: f64 = scores
                    .iter()
                    .enumerate()
                    .filter(|(expert, _)| !resident[*expert])
                    .map(|(_, &s)| f64::from(s))
                    .sum();
                let share = miss / total;
                if share > worst_miss {
                    worst_miss = share;
                    worst_layer = state.layout.layer;
                }
            }
            if dump_path.is_some() && self.publishes == 0 {
                dumped.push(scores.to_vec());
            }
            if audit && index < 3 {
                let total: f64 = scores.iter().map(|&s| f64::from(s)).sum();
                let used = scores.iter().filter(|&&s| s > 0.0).count();
                let peak = scores.iter().cloned().fold(0f32, f32::max);
                note(format!(
                    "counts layer {}: {total:.0} routed pairs, {used} experts used, peak {peak:.0}; one token routes to top-k of them, so a window of N tokens sums to N*k",
                    state.layout.layer
                ));
            }
            for (expert, weight) in scores.iter().enumerate() {
                if *weight > 0.0 {
                    self.policy.count_value(index as u32, expert as u32, *weight);
                }
            }
        }
        self.reset_counts(io)?;
        if let (Some(path), false) = (dump_path, dumped.is_empty()) {
            let body = serde_json::json!({ "counts": dumped });
            match serde_json::to_vec(&body) {
                Ok(bytes) => {
                    if let Err(error) = std::fs::write(&path, bytes) {
                        note(format!("counts dump failed: {error}"));
                    } else {
                        note(format!("dumped {} count rows to {}", dumped.len(), path.to_string_lossy()));
                    }
                }
                Err(error) => note(format!("counts dump encode failed: {error}")),
            }
        }
        self.policy.note_step();
        report.counters = started.elapsed();
        // Flush the previous publish's copies.
        let mut applied = 0usize;
        let mut copied = 0usize;
        let drain_at = std::time::Instant::now();
        if self.flows.iter().any(|flow| flow.is_some()) {
            io.flush_copies()?;
        }
        report.drain = drain_at.elapsed();
        let tables_at = std::time::Instant::now();
        self.point_phases(io)?;
        report.tables = tables_at.elapsed();
        let copies_at = std::time::Instant::now();
        // Every row this tick moves, in one batch.
        let mut queue: Vec<Copy> = Vec::new();
        let mut settled: Vec<usize> = Vec::new();
        for index in 0..self.layers.len() {
            let Some(flow) = self.flows[index].take() else {
                continue;
            };
            match flow.phase {
                Phase::Vacate => {
                    queue.extend(
                        flow.graphs
                            .iter()
                            .flat_map(|graph| {
                                graph
                                    .incoming
                                    .iter()
                                    .zip(&graph.victim)
                                    .map(|(&from, &to)| Copy::new(from, to))
                            })
                            .collect::<Result<Vec<_>>>()?,
                    );
                    self.flows[index] = Some(Flow { phase: Phase::Settle, ..flow });
                }
                Phase::Settle => {
                    self.layers[index]
                        .plan
                        .swap(flow.host_slot, flow.device_slot)?;
                    settled.push(index);
                    self.layers[index].free = flow.graphs.first().map(|graph| graph.incoming);
                    self.policy
                        .complete(flow.ticket)
                        .map_err(|error| invalid(format!("residency policy complete: {error}")))?;
                    applied += 1;
                }
            }
        }
        let published: Vec<&LayerState> = settled.iter().map(|&index| &self.layers[index]).collect();
        write_maps(io, &published)?;
        report.copies = copies_at.elapsed();
        let starts_at = std::time::Instant::now();
        // A layer mid-move queues its next move instead of dropping it.
        let planned: Vec<expert_residency::Move> = self.policy.rebalance().to_vec();
        let mut starting: Vec<Option<expert_residency::Move>> =
            (0..self.layers.len()).map(|_| None).collect();
        for step in planned {
            let index = step.layer as usize;
            if index >= self.layers.len() {
                return Err(invalid(format!(
                    "policy asked for layer {} it does not have",
                    step.layer
                )));
            }
            if self.flows[index].is_some() || starting[index].is_some() {
                if self.queue[index].len() < QUEUE_ROWS {
                    self.queue[index].push(step);
                }
                continue;
            }
            starting[index] = Some(step);
        }
        for index in 0..self.layers.len() {
            if self.flows[index].is_some() || starting[index].is_some() {
                continue;
            }
            starting[index] = self.queue[index].pop();
        }
        // One read for every move about to start.
        let mut nodes: Vec<GraphNode> = Vec::new();
        for (index, step) in starting.iter().enumerate() {
            if step.is_some() {
                nodes.extend_from_slice(&self.layers[index].tables);
            }
        }
        let entries = if nodes.is_empty() {
            Vec::new()
        } else {
            io.read_entries(&nodes)?
        };
        let mut offset = 0usize;
        for (index, step) in starting.into_iter().enumerate() {
            let Some(step) = step else {
                continue;
            };
            let count = self.layers[index].tables.len();
            let rows = &entries[offset..offset + count];
            offset += count;
            match self.start(index, &step, io, rows, &mut queue)? {
                Some(bytes) => copied += bytes,
                None => self.queue[index].push(step),
            }
        }
        // The tick's whole row traffic leaves in one batch.
        queue.sort_unstable();
        queue.dedup();
        copied += queue.iter().map(|copy| 2 * copy.from.len).sum::<usize>();
        io.copy_rows_async(&queue)?;
        report.starts = starts_at.elapsed();
        report.moves = applied;
        report.bytes = copied;
        self.total_moves += report.moves as u64;
        self.total_bytes += report.bytes as u64;
        if report.moves == 0 {
            self.quiet += 1;
        }
        report.elapsed = started.elapsed();
        let stats = self.policy.stats();
        note(format!(
            "tick {}: {} layers, {} moves, {} B, served {:.1}% miss {:.1}% (worst {:.1}% on layer {worst_layer}), budget {:.0} sm_miss {:.5} keep {:.2}, moved {} rows, {} B/rebalance, rejected {:?}, split counters {:?} drain {:?} tables {:?} copies {:?} starts {:?} in {:?}",
            report.step,
            report.layers,
            report.moves,
            report.bytes,
            100.0 * stats.served,
            100.0 * stats.miss_last,
            100.0 * stats.miss_worst,
            stats.budget,
            stats.sm_miss,
            stats.hot_keep,
            stats.moved,
            report.bytes,
            stats.rejected,
            report.counters,
            report.drain,
            report.tables,
            report.copies,
            report.starts,
            report.elapsed
        ));
        if report.moves == 0 {
            return Ok(Some(report));
        }
        self.publishes += 1;
        Ok(Some(report))
    }

    /// Point every in-flight expert at the rows its phase's copies landed.
    fn point_phases(&self, io: &dyn DeviceIo) -> Result<()> {
        let mut points: Vec<Point<'_>> = Vec::new();
        for flow in self.flows.iter().flatten() {
            let expert = match flow.phase {
                Phase::Vacate => flow.victim,
                Phase::Settle => flow.expert,
            };
            for graph in &flow.graphs {
                let rows = match flow.phase {
                    Phase::Vacate => &flow.free,
                    Phase::Settle => &graph.victim,
                };
                points.push(Point {
                    node: graph.node,
                    expert,
                    rows,
                });
            }
        }
        point(io, &points)
    }
}

/// One closed count window: the steps it spans and what they routed.
#[derive(Clone, Copy, Debug, Default)]
pub struct Window {
    pub steps: u64,
    /// Routes summed over every layer.
    pub routes: f64,
    /// Share of those routes that landed outside VRAM.
    pub miss: f64,
    /// The least resident layer's share.
    pub worst: f64,
    pub worst_layer: u32,
    /// Layers whose share was above 5 %.
    pub over: usize,
}

/// One graph's share of a move: the two experts' rows and the landing rows, one span
/// per pointer block.
#[derive(Clone, Debug)]
struct GraphMove {
    node: GraphNode,
    /// The incoming expert's rows: its host rows.
    incoming: [Span; EXL3_BLOCKS],
    /// The victim's rows: its device rows.
    victim: [Span; EXL3_BLOCKS],
}

fn invalid(message: impl Into<String>) -> crate::Error {
    crate::Error::from(message.into())
}

#[cfg(test)]
mod tests;


