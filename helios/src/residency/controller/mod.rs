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
pub use layer::LayerState;
pub use span::{Address, Copy, Region, Span};

use crate::Result;
use crate::residency::{ExpertId, Slot, note};
use crate::runtime_core::driver::Handle;

/// The moves one decision approved, and the tables they were computed against.
struct Decision {
    /// The ring slot the tables were copied into.
    slot: usize,
    /// Each move with the layer it names.
    moves: Vec<(usize, expert_residency::Move)>,
    /// Every pointer table the moves need, layer by layer.
    nodes: Vec<GraphNode>,
    /// Where each move's layer starts in `nodes`.
    starts: Vec<usize>,
}

/// Moves a layer may hold while one is in flight.
const QUEUE_ROWS: usize = 8;

/// What one step's advancement moved.
#[derive(Clone, Copy, Debug, Default)]
pub struct Applied {
    pub moves: usize,
    pub bytes: usize,
}

/// The residency controller: one per rank, driven at step boundaries.
pub struct Controller {
    layers: Vec<LayerState>,
    policy: expert_residency::Residency,
    publish_every: u64,
    /// Decode steps since the controller was built.
    decodes: u64,
    /// The ring slot of the snapshot that opened the current window.
    window: Option<usize>,
    /// The decode-step number the window opened at.
    window_at: u64,
    /// The last window's bytes, kept between samples.
    counts: Vec<u8>,
    /// The decision waiting for its table snapshot.
    decision: Option<Decision>,
    /// Moves approved while their layer already had one in this decision.
    queue: Vec<Vec<expert_residency::Move>>,
    /// Publishes that found a decision or a move still in flight.
    deferred: u64,
    /// Whole-run totals, printed when the controller drops.
    total_moves: u64,
    total_bytes: u64,
}

impl Drop for Controller {
    fn drop(&mut self) {
        if self.decodes == 0 {
            return;
        }
        note(format!(
            "session: {} decode steps, {} moves, {:.1} MB copied, {:.2} MB per step, {} deferred publishes",
            self.decodes,
            self.total_moves,
            self.total_bytes as f64 / 1e6,
            self.total_bytes as f64 / self.decodes as f64 / 1e6,
            self.deferred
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
            decodes: 0,
            window: None,
            window_at: 0,
            counts: Vec::new(),
            decision: None,
            queue: (0..count).map(|_| Vec::new()).collect(),
            deferred: 0,
            total_moves: 0,
            total_bytes: 0,
        })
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

    /// One decode step; true on the step that closes a count window.
    pub fn decode_step(&mut self) -> bool {
        self.decodes += 1;
        self.decodes % self.publish_every == 0
    }

    /// Close the window the last snapshot opened, and open the next one.
    ///
    /// A snapshot that has not landed keeps the window open: the step returns without
    /// zeroing anything, so no traffic is dropped and the next window is wider.
    pub fn sample(&mut self, io: &dyn DeviceIo, stream: Handle) -> Result<Option<Window>> {
        let closed = match self.window {
            Some(slot) if io.snapshot_ready(slot)? => {
                let mut counts = std::mem::take(&mut self.counts);
                io.snapshot_into(slot, &mut counts)?;
                let window = self.fold(&counts)?;
                self.counts = counts;
                self.policy.note_step();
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

    /// Approve at most one move per layer for the next step; extra moves wait in the
    /// layer's queue, so a second move never reads tables the first one rewrote.
    pub fn decide(&mut self, io: &dyn DeviceIo, stream: Handle) -> Result<Option<usize>> {
        if self.decision.is_some() {
            self.deferred += 1;
            return Ok(None);
        }
        let planned: Vec<expert_residency::Move> = self.policy.rebalance().to_vec();
        let mut chosen: Vec<(usize, expert_residency::Move)> = Vec::with_capacity(planned.len());
        let mut taken = vec![false; self.layers.len()];
        for step in planned {
            let index = usize::try_from(step.layer)
                .map_err(|_| invalid("residency: layer out of range"))?;
            if self.layers.get(index).is_none() {
                return Err(invalid(format!(
                    "policy asked for layer {} it does not have",
                    step.layer
                )));
            }
            if std::mem::replace(&mut taken[index], true) {
                let queue = &mut self.queue[index];
                if queue.len() < QUEUE_ROWS {
                    queue.push(step);
                }
                continue;
            }
            chosen.push((index, step));
        }
        // A layer whose earlier move waited out the last decision goes now.
        for (index, queue) in self.queue.iter_mut().enumerate() {
            if taken[index] {
                continue;
            }
            if let Some(step) = queue.pop() {
                taken[index] = true;
                chosen.push((index, step));
            }
        }
        if chosen.is_empty() {
            return Ok(None);
        }
        let mut nodes: Vec<GraphNode> = Vec::new();
        let mut starts = Vec::with_capacity(chosen.len());
        for (index, _) in &chosen {
            starts.push(nodes.len());
            nodes.extend_from_slice(&self.layers[*index].tables);
        }
        if nodes.is_empty() {
            return Ok(None);
        }
        let slot = io.snapshot_tables(&nodes, stream)?;
        let count = chosen.len();
        self.decision = Some(Decision {
            slot,
            moves: chosen,
            nodes,
            starts,
        });
        Ok(Some(count))
    }

    /// Apply the approved moves as soon as their table snapshot has landed.
    ///
    /// Everything the move needs is queued on one stream, so the pointer writes are
    /// ordered after the row copies they publish, and no step has to wait.
    pub fn advance(&mut self, io: &dyn DeviceIo, stream: Handle) -> Result<Applied> {
        let Some(decision) = self.decision.take() else {
            return Ok(Applied::default());
        };
        if !io.snapshot_ready(decision.slot)? {
            self.decision = Some(decision);
            return Ok(Applied::default());
        }
        let entries = io.tables_from(decision.slot, &decision.nodes)?;
        // Two batches, never one: the victim's rows must reach the landing rows before
        // the incoming expert overwrites them, and a batch guarantees no order inside.
        let mut vacate: Vec<Copy> = Vec::new();
        let mut settle: Vec<Copy> = Vec::new();
        let mut restore: Vec<Copy> = Vec::new();
        let mut maps: Vec<(String, usize, Vec<u8>)> = Vec::new();
        let mut settled = 0usize;
        let mut skipped: Vec<u32> = Vec::new();
        for (position, (index, step)) in decision.moves.iter().enumerate() {
            let start = decision.starts[position];
            let state = &mut self.layers[*index];
            let layer = state.layout.layer;
            let expert = ExpertId::of(step.expert);
            let victim = ExpertId::of(step.victim.ok_or_else(|| {
                invalid(format!("layer {layer}: swap without a victim"))
            })?);
            let (Some(device_slot), Some(host_slot)) =
                (state.plan.slot_of(victim), state.plan.slot_of(expert))
            else {
                skipped.push(step.ticket);
                continue;
            };
            if device_slot.index() >= state.plan.slots_in_vram() {
                skipped.push(step.ticket);
                continue;
            }
            if state.tables.is_empty() {
                skipped.push(step.ticket);
                continue;
            }
            // The nine arrays are slot-indexed and one stride apart per slot, so two
            // slots of the untouched arrangement give every block's row size.
            let sizes = match state.sizes {
                Some(sizes) => sizes,
                None => {
                    let measured = moves::sizes(&entries[start], 0, 1)?;
                    if measured.iter().any(|size| *size == 0) {
                        skipped.push(step.ticket);
                        continue;
                    }
                    state.sizes = Some(measured);
                    measured
                }
            };
            let staging = match state.staging {
                Some(staging) => staging,
                None => {
                    let mut rows = Vec::with_capacity(EXL3_BLOCKS);
                    for (block, size) in sizes.iter().enumerate() {
                        let key = ((layer as u64) << 16) | block as u64;
                        rows.push(io.landing(key, *size)?);
                    }
                    let rows: [Span; EXL3_BLOCKS] = rows
                        .try_into()
                        .map_err(|_| invalid("residency: pointer block count"))?;
                    state.staging = Some(rows);
                    rows
                }
            };
            for graph in 0..state.tables.len() {
                let rows = &entries[start + graph];
                let moving = moves::spans(&moves::row(rows, host_slot.index())?, &sizes);
                let victim_rows = moves::spans(&moves::row(rows, device_slot.index())?, &sizes);
                for block in 0..EXL3_BLOCKS {
                    vacate.push(Copy::new(victim_rows[block], staging[block])?);
                    settle.push(Copy::new(moving[block], victim_rows[block])?);
                    restore.push(Copy::new(staging[block], moving[block])?);
                }
            }
            state.plan.swap(host_slot, device_slot)?;
            self.policy
                .complete(step.ticket)
                .map_err(|error| invalid(format!("residency policy complete: {error}")))?;
            match slot_map(state) {
                Some(map) => maps.push((
                    state.layout.hot_map.alloc.clone(),
                    state.layout.hot_map.offset as usize,
                    map,
                )),
                None => eprintln!(
                    "[residency] map: layer {layer} is not a permutation, left as it was"
                ),
            }
            settled += 1;
        }
        // A move this plan cannot place must still leave the policy, or no decision ever
        // follows it.
        for ticket in skipped {
            self.policy
                .complete(ticket)
                .map_err(|error| invalid(format!("residency policy complete: {error}")))?;
        }
        if vacate.is_empty() && settle.is_empty() {
            return Ok(Applied {
                moves: settled,
                bytes: 0,
            });
        }
        vacate.sort_unstable();
        vacate.dedup();
        settle.sort_unstable();
        settle.dedup();
        restore.sort_unstable();
        restore.dedup();
        let bytes = vacate
            .iter()
            .chain(&settle)
            .chain(&restore)
            .map(|copy| copy.from.len)
            .sum::<usize>();
        io.copy_on(&vacate, stream)?;
        io.copy_on(&settle, stream)?;
        io.copy_on(&restore, stream)?;
        // The pointers never change: a swap exchanges what each slot's rows hold, and the
        // map is what names the expert behind a slot.
        let written: Vec<(Region<'_>, &[u8])> = maps
            .iter()
            .map(|(alloc, at, bytes)| (Region::new(alloc.as_str(), *at), bytes.as_slice()))
            .collect();
        if !written.is_empty() {
            io.maps_on(&written, stream)?;
        }
        self.total_moves += settled as u64;
        self.total_bytes += bytes as u64;
        Ok(Applied {
            moves: settled,
            bytes,
        })
    }

    /// Fold one window's bytes into routes and the share that lands outside VRAM, and
    /// hand every expert's weight to the policy.
    fn fold(&mut self, counts: &[u8]) -> Result<Window> {
        let start = {
            let (region, _) = self.counter_span()?;
            region.at
        };
        let mut window = Window {
            steps: self.decodes - self.window_at,
            ..Window::default()
        };
        let mut miss = 0f64;
        let mut ranked: Vec<(u32, f64)> = Vec::with_capacity(self.layers.len());
        for (index, state) in self.layers.iter_mut().enumerate() {
            let at = state.counts.offset as usize - start;
            let row = counts
                .get(at..at + state.count_bytes())
                .ok_or_else(|| invalid("residency window: counters shorter than the layout"))?;
            let scores: Vec<f32> = row
                .chunks_exact(8)
                .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()).max(0) as f32)
                .collect();
            let (total, layer_miss, weights) = fold_layer(&state.plan, &scores);
            window.routes += total;
            miss += layer_miss;
            if total > 0.0 {
                let share = layer_miss / total;
                if share > window.worst {
                    window.worst = share;
                    window.worst_layer = state.layout.layer;
                }
                if share > 0.05 {
                    window.over += 1;
                }
                ranked.push((state.layout.layer, share));
            }
            for (expert, weight) in weights {
                self.policy.count_value(index as u32, expert, weight);
            }
        }
        ranked.sort_by(|left, right| right.1.total_cmp(&left.1));
        let top: Vec<String> = ranked
            .iter()
            .take(5)
            .map(|(layer, share)| format!("{layer}: {:.1}%", 100.0 * share))
            .collect();
        window.miss = if window.routes > 0.0 {
            miss / window.routes
        } else {
            0.0
        };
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
}

/// One layer's slot map: expert id → slot, four bytes each.
///
/// The map is what the kernel routes by, so it may only ever be a permutation: two
/// experts on one slot share a route counter and overflow the job table, and a missing
/// expert silently lands on slot 0. A plan that is not one leaves the map alone.
fn slot_map(state: &LayerState) -> Option<Vec<u8>> {
    let count = state.plan.count();
    let mut map = vec![0u8; count * 4];
    let mut seen = vec![false; count];
    for slot in 0..count {
        let Some(expert) = state.plan.expert(Slot::of(slot)) else {
            continue;
        };
        let expert = expert.raw() as usize;
        if expert >= count || std::mem::replace(&mut seen[expert], true) {
            return None;
        }
        let at = expert * 4;
        map[at..at + 4].copy_from_slice(&(slot as u32).to_le_bytes());
    }
    if seen.iter().any(|mapped| !mapped) {
        return None;
    }
    Some(map)
}

/// One layer's counter row folded by expert: routed pairs, the share that lands outside
/// VRAM, and the weights the policy keeps.
///
/// The row is slot-indexed: slot `s` holds `plan.expert(s)`, and residency is `s` below
/// the plan's VRAM prefix, not the expert's number.
fn fold_layer(plan: &crate::residency::LayerPlan, scores: &[f32]) -> (f64, f64, Vec<(u32, f32)>) {
    let slots = plan.slots_in_vram();
    let (mut total, mut miss) = (0f64, 0f64);
    let mut weights = Vec::with_capacity(scores.len());
    for (slot, &weight) in scores.iter().enumerate() {
        if weight <= 0.0 {
            continue;
        }
        let Some(expert) = plan.expert(Slot::of(slot)) else {
            continue;
        };
        total += f64::from(weight);
        if slot >= slots {
            miss += f64::from(weight);
        }
        weights.push((expert.raw(), weight));
    }
    (total, miss, weights)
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

fn invalid(message: impl Into<String>) -> crate::Error {
    crate::Error::from(message.into())
}

#[cfg(test)]
mod tests;
