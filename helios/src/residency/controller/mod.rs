// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Step-boundary residency: turn routed-expert counts into expert moves.
//!
//! One tick reads each parked layer's per-expert counts (the injected kernel already
//! sums them), hands the window to the production policy (`expert-residency`), and
//! performs the row moves it asks for. A move spans two publishes after the tick that
//! starts it — vacate the victim's slot onto the layer's free host rows, then settle
//! the incoming rows into the freed slot — and every pointer flip happens after a
//! flush, so a replay never reads a row a copy is still writing.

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

/// One of the two publishes a move spans after the tick that started it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// The victim's rows are being copied to the layer's free host rows.
    Vacate,
    /// The incoming rows are being copied into the device slot the victim left.
    Settle,
}

/// One move between the publish that starts it and the publish that finishes it.
#[derive(Clone, Debug)]
struct Flow {
    expert: ExpertId,
    victim: ExpertId,
    ticket: u32,
    host_slot: Slot,
    device_slot: Slot,
    graphs: Vec<GraphMove>,
    /// The host rows this move writes: the victim's destination now, and the incoming
    /// expert's old rows once it settles.
    free: [Span; EXL3_BLOCKS],
    phase: Phase,
}

/// Moves a layer may hold while one is in flight. The policy approves at most one per
/// layer per publish, so this only absorbs the two publishes a move now spans.
const QUEUE_ROWS: usize = 8;

/// The residency controller: one per rank, driven at step boundaries.
///
/// The decision mathematics is the production crate `expert-residency`: the same
/// policy the vllm engine loads as `expert_residency.so` (weighted scores, the
/// price of a row copy, the row budget, the margin, and the candidate/victim
/// pairing). This module owns only what the crate deliberately does not: reading
/// the routed counts off the device, the byte moves, and the slot map.
pub struct Controller {
    layers: Vec<LayerState>,
    policy: expert_residency::Residency,
    publish_every: u64,
    steps: u64,
    /// Publishes that moved at least one row; the map is written back every few.
    publishes: u64,
    /// Whole-run totals, printed once when the engine drops the controller: rows
    /// moved, bytes copied and the publishes that moved nothing.
    total_moves: u64,
    total_bytes: u64,
    quiet: u64,
    /// Per layer, the move whose copies are running behind the replays.
    flows: Vec<Option<Flow>>,
    /// Moves the policy approved while their layer was still mid-move.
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
    /// Build the policy for these layers and adopt the layout the pack materialised.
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
        // The pack's own slot map is the only starting arrangement: the engine adopts it and
        // then follows the traffic. Nothing is carried between runs, so no load-time exchange
        // can make one session slower than the next.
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
            total_moves: 0,
            total_bytes: 0,
            quiet: 0,
            flows: (0..count).map(|_| None).collect(),
            queue: (0..count).map(|_| Vec::new()).collect(),
        })
    }

    /// Begin one move: add the victim's rows to the tick's batch and return `Some`, or
    /// `None` while the layer is mid-move. The tick counts the bytes it queues.
    ///
    /// The copies are queued, not waited for: they land behind the replays of this
    /// publication, so the step pays for neither copy, only for the flips that publish
    /// them at the next ticks.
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
            // The victim already lives on the host: nothing to take over.
            return Ok(None);
        }
        // Two experts in adjacent slots give every pointer block its stride, and the
        // addresses of the incoming expert and of the victim are read out of the blocks
        // themselves: their order and their stride are the graph's, not the layout's.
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
        // The row width comes from two experts adjacent in the tables, so the free rows
        // are allocated at the width the pack actually uses.
        let first = entries
            .first()
            .ok_or_else(|| invalid(format!("layer {layer}: no captured graph")))?;
        let (_, sizes) = capture(first, expert, e0, e1)?;
        // The layer's free host rows: nothing addresses them, so the victim's bytes can
        // land there while every replay keeps reading its own rows. The first move takes
        // the rows the engine owns under `landing`; afterwards each move inherits the
        // rows its incoming expert leaves behind at the settle, so the layer reuses one
        // row for every move it ever makes.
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
        // One read of every graph's blocks: the caller reads the nodes of every move it
        // is about to start in a single batch, and the incoming and the victim are
        // decoded from the same entries.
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
        // Every captured graph points at the same rows, so the same copy arrives once per
        // graph: run each pair once. The caller queues the whole tick's rows in one batch.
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
        // The tick accounts the bytes from its own batch; the move only reports that it
        // started.
        Ok(Some(0))
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    pub fn layers(&self) -> &[LayerState] {
        &self.layers
    }

    /// Called after a replayed step completed; moves happen only on publish steps.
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
        // Fold this window's routed counts into the policy's weighted scores. Reading
        // the counters is also the end of their window.
        let audit = std::env::var_os("FLARE_COUNT_STATS").is_some() && self.publishes == 0;
        let dump_path = std::env::var_os("FLARE_COUNT_DUMP");
        let mut dumped: Vec<Vec<f32>> = Vec::new();
        let mut worst_layer = 0u32;
        let mut worst_miss = 0.0f64;
        let counts = self.read_counts(io)?;
        let counts_at = self.counter_span()?.0.at;
        // One parse for the whole table: a ticket used to rebuild 37 `Vec<f32>` and run
        // fourteen thousand conversions, and the policy only needs slices of them.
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
        // A move now spans two publishes. The copies of one half run on the copy
        // stream while the replays of that publication execute, so the step pays for
        // the flip and nothing else. Nothing reads a landing row, and the host slot a
        // victim takes over was vacated by a flip at least one publish ago, so neither
        // copy can race a replay that still needs the bytes.
        let mut applied = 0usize;
        let mut copied = 0usize;
        let drain_at = std::time::Instant::now();
        if self.flows.iter().any(|flow| flow.is_some()) {
            io.flush_copies()?;
        }
        report.drain = drain_at.elapsed();
        let tables_at = std::time::Instant::now();
        // Every layer's phase patch travels as one read and one write: the tables are
        // nine entries per expert per graph, and the price is the round trip, not the
        // entries, so the tick pays for two driver calls whichever layers are in flight.
        self.point_phases(io)?;
        report.tables = tables_at.elapsed();
        let copies_at = std::time::Instant::now();
        // Every row this tick moves, queued as one batch: a batch costs one driver round
        // trip whatever it carries, and one call per layer made the tick pay for thirty.
        let mut queue: Vec<Copy> = Vec::new();
        // The layers that settle here publish their maps together, after the swaps.
        let mut settled: Vec<usize> = Vec::new();
        for index in 0..self.layers.len() {
            let Some(flow) = self.flows[index].take() else {
                continue;
            };
            match flow.phase {
                Phase::Vacate => {
                    // The victim's bytes are on the free rows now: it names them there,
                    // which frees the device slot for the incoming expert.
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
                    // The incoming rows are in the device slot: the expert names it now,
                    // and the plan hands the slots over. The rows it just left are the
                    // layer's free rows for the next move: nothing addresses them.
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
        // Only a layer whose last move has been published can take the next one; the
        // rest wait in `queue` instead of being dropped, so an approved move is never
        // lost and its ticket is never left hanging.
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
        // One read for every move about to start: the incoming and the victim are
        // decoded from the same entries, and the batch costs a round trip, not a layer.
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
        // The tick's whole row traffic — the phases above and the moves started here —
        // leaves in one batch, so thirty layers cost one driver round trip.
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

    /// Point every in-flight expert at the rows its phase's copies have already landed.
    ///
    /// A tick may hold flows in different phases, so each flow names its own target: the
    /// free host rows once the victim's bytes are there, the device slot once the
    /// incoming bytes are. Every one of them goes into the same batch, because a batch
    /// costs one round trip whatever it covers.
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

/// One graph's share of a move: where the two experts' rows live and where the landing
/// rows are, one span per pointer block.
///
/// The nine blocks carry no marker of their order and their stride is the tensor's,
/// not the layout's (`data_ptr + e * step`), so every address here is read from the
/// block itself or kept from the block that held it: nothing is recomputed.
#[derive(Clone, Debug)]
struct GraphMove {
    node: GraphNode,
    /// The incoming expert's rows: its host rows.
    incoming: [Span; EXL3_BLOCKS],
    /// The victim's rows: its device rows.
    victim: [Span; EXL3_BLOCKS],
}

/// Shared handle the replay path ticks between graphs.
///
/// The controller borrows the device through `DeviceIo`, so the executor needs no
/// CUDA knowledge of its own: it only reports that a graph completed.
pub struct Binding {
    io: std::sync::Arc<dyn DeviceIo + Send + Sync>,
    controller: std::sync::Mutex<Controller>,
}

impl Binding {
    pub fn new(io: std::sync::Arc<dyn DeviceIo + Send + Sync>, controller: Controller) -> Self {
        Self {
            io,
            controller: std::sync::Mutex::new(controller),
        }
    }

    /// The transfers the controller drives; a hook may pre-create their paths.
    pub fn io(&self) -> &std::sync::Arc<dyn DeviceIo + Send + Sync> {
        &self.io
    }

    /// Run one tick; returns the report when moves were considered.
    pub fn tick(&self) -> Result<Option<TickReport>> {
        let mut controller = self
            .controller
            .lock()
            .map_err(|_| invalid("residency controller lock poisoned"))?;
        controller.tick(self.io.as_ref())
    }
}

impl std::fmt::Debug for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ResidencyBinding")
    }
}

fn invalid(message: impl Into<String>) -> crate::Error {
    crate::Error::from(message.into())
}

#[cfg(test)]
mod tests;


