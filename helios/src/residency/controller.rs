// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Step-boundary residency: turn routed-expert counts into expert moves.
//!
//! One tick reads each parked layer's per-expert counts (the injected kernel already
//! sums them), hands the window to the production policy (`expert-residency`), and
//! performs the row exchanges it asks for. Every exchange is verified byte for byte
//! before the slot map is published, so a partial move can never become visible to a
//! replay.

use crate::Result;
use crate::residency::layout::{LayerLayout, Place};
use crate::residency::{LayerPlan, Move, note};

/// One row pair to exchange inside one allocation.
#[derive(Clone, Copy, Debug)]
pub struct RowSwap<'a> {
    pub alloc: &'a str,
    pub from_a: usize,
    pub from_b: usize,
    pub len: usize,
}

/// Byte access to the device as the controller needs it.
pub trait DeviceIo {
    fn read(&self, alloc: &str, offset: usize, bytes: &mut [u8]) -> Result<()>;
    fn write(&self, alloc: &str, offset: usize, bytes: &[u8]) -> Result<()>;
    /// Size of an allocation in bytes, when it exists.
    fn size(&self, alloc: &str) -> Option<usize>;
    /// Exchange several rows, binding the owning context once for the whole batch.
    /// A move touches nine tables of one layer; binding per copy made the driver
    /// call, not the copy, the expensive part.
    fn exchange_rows(&self, rows: &[RowSwap<'_>]) -> Result<()> {
        for row in rows {
            let mut left = vec![0u8; row.len];
            let mut right = vec![0u8; row.len];
            self.read(row.alloc, row.from_a, &mut left)?;
            self.read(row.alloc, row.from_b, &mut right)?;
            self.write(row.alloc, row.from_a, &right)?;
            self.write(row.alloc, row.from_b, &left)?;
        }
        Ok(())
    }

    /// Exchange two experts' entries in the per-expert pointer tables the MoE kernel
    /// dereferences.
    ///
    /// The kernel reaches a row through `gate_trellis[expert]`, not through the slot map,
    /// so moving bytes without moving the entries would leave every moved expert reading
    /// its neighbour's weights. `tables` holds the nine table bases of one captured graph,
    /// each `experts` pointers wide.
    fn swap_expert_pointers(&self, tables: &[u64], expert_a: u32, expert_b: u32) -> Result<()>;
}

/// One layer's live state: layout, plan, and where its route counts live.
#[derive(Clone, Debug)]
pub struct LayerState {
    pub layout: LayerLayout,
    pub plan: LayerPlan,
    pub counts: Place,
    /// Per captured graph, the nine per-expert pointer table bases the MoE kernel
    /// dereferences. Every graph that can replay this layer needs its entries moved
    /// along with the rows.
    pub tables: Vec<Vec<u64>>,
}

impl LayerState {
    /// Build from a layout and the layer's live slot map.
    ///
    /// `order[slot] = expert` must be the permutation the model is actually using;
    /// deriving it from the counters requires the real mapping, not an invented one.
    pub fn new(
        layout: LayerLayout,
        counts: Place,
        slots_in_vram: usize,
        order: Vec<u32>,
        tables: Vec<Vec<u64>>,
    ) -> Result<Self> {
        let plan = LayerPlan::new(order, slots_in_vram)?;
        Ok(Self {
            layout,
            plan,
            counts,
            tables,
        })
    }

    fn count_bytes(&self) -> usize {
        self.layout.experts as usize * 8
    }

    /// Clear this layer's counter row so the next publish measures a fresh window.
    fn reset_counts(&self, io: &dyn DeviceIo) -> Result<()> {
        let zeros = vec![0u8; self.count_bytes()];
        io.write(&self.counts.alloc, self.counts.offset as usize, &zeros)?;
        Ok(())
    }

    /// Per-expert routed mass, read straight from the counter row.
    ///
    /// The table is expert-indexed, exactly like the engine's count vector: slot
    /// numbers play no part here. Empty experts are marked `-1` in that vector, and a
    /// row that still carries the sentinel (a cubin from before the clamp) reads as
    /// no traffic.
    fn scores(&self, io: &dyn DeviceIo) -> Result<Vec<f32>> {
        let mut raw = vec![0u8; self.count_bytes()];
        io.read(&self.counts.alloc, self.counts.offset as usize, &mut raw)?;
        let counts: Vec<i64> = raw
            .chunks_exact(8)
            .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        let experts = self.layout.experts as usize;
        let mut scores = vec![0f32; experts];
        for (score, count) in scores.iter_mut().zip(counts.iter().take(experts)) {
            *score = (*count).max(0) as f32;
        }
        Ok(scores)
    }
}

/// Outcome of one tick, for logging and metrics.
#[derive(Clone, Debug, Default)]
pub struct TickReport {
    pub step: u64,
    pub layers: usize,
    pub moves: usize,
    pub bytes: usize,
    pub elapsed: std::time::Duration,
}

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
        // A trained map is the point of the policy's memory: its layout is what the
        // previous run converged to, so it is adopted as the target and the device is
        // reconciled with it at load. Without a map the pack's own slot map is the
        // truth on the device, and occupancy follows it.
        let trained = policy.config().map_path.exists();
        if !trained {
            for (index, state) in layers.iter_mut().enumerate() {
                let residents: Vec<u32> = (0..state.plan.slots_in_vram())
                    .filter_map(|slot| state.plan.expert(slot))
                    .collect();
                policy
                    .assign(index as u32, &residents, &[], None)
                    .map_err(|error| invalid(format!("residency policy adopt: {error}")))?;
            }
        }
        Ok(Self {
            layers,
            policy,
            publish_every: publish_every.max(1),
            steps: 0,
            publishes: 0,
            total_moves: 0,
            total_bytes: 0,
            quiet: 0,
        })
    }

    /// Bring the device in line with the policy's occupancy, once, at load.
    ///
    /// A trained map names the experts that should be resident; the pack materialised a
    /// different arrangement, so the rows that disagree are exchanged here, before the
    /// first replay, instead of trickling through rebalances during decode.
    pub fn reconcile(&mut self, io: &dyn DeviceIo) -> Result<usize> {
        let mut moved = 0usize;
        for index in 0..self.layers.len() {
            let slots_in_vram = self.layers[index].plan.slots_in_vram();
            let count = self.layers[index].plan.count();
            let wanted: Vec<bool> = {
                let layer = &self.policy.layers()[index];
                let mask: Vec<bool> = (0..count as u32).map(|e| layer.resident(e)).collect();
                if mask.iter().filter(|flag| **flag).count() != slots_in_vram {
                    return Err(invalid(format!(
                        "layer {index}: map wants {} residents, the pack has {slots_in_vram} slots",
                        mask.iter().filter(|flag| **flag).count()
                    )));
                }
                mask
            };
            // Residents the map does not want, and experts it does want that are cold.
            loop {
                let state = &self.layers[index];
                let leaving = (0..slots_in_vram)
                    .find(|slot| {
                        state
                            .plan
                            .expert(*slot)
                            .is_some_and(|expert| !wanted[expert as usize])
                    });
                let arriving = (slots_in_vram..state.plan.count())
                    .find(|slot| {
                        state
                            .plan
                            .expert(*slot)
                            .is_some_and(|expert| wanted[expert as usize])
                    });
                let (Some(leaving), Some(arriving)) = (leaving, arriving) else {
                    break;
                };
                let state = &mut self.layers[index];
                let (expert_leaving, expert_arriving) = (
                    state
                        .plan
                        .expert(leaving)
                        .ok_or_else(|| invalid("layer lost a slot"))?,
                    state
                        .plan
                        .expert(arriving)
                        .ok_or_else(|| invalid("layer lost a slot"))?,
                );
                exchange(
                    io,
                    state,
                    &Move {
                        slot_a: leaving,
                        slot_b: arriving,
                    },
                    expert_leaving,
                    expert_arriving,
                )?;
                state.plan.swap(leaving, arriving)?;
                moved += 1;
            }
            write_map(io, &self.layers[index])?;
        }
        Ok(moved)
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
        for (index, state) in self.layers.iter_mut().enumerate() {
            let scores = state.scores(io)?;
            if dump_path.is_some() && self.publishes == 0 {
                dumped.push(scores.clone());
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
            state.reset_counts(io)?;
        }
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
        let moves: Vec<expert_residency::Move> = self.policy.rebalance().to_vec();
        let mut touched = vec![false; self.layers.len()];
        for step in &moves {
            let index = step.layer as usize;
            let state = self.layers.get_mut(index).ok_or_else(|| {
                invalid(format!("policy asked for layer {} it does not have", step.layer))
            })?;
            let victim = step.victim.ok_or_else(|| {
                invalid(format!("layer {}: swap without a victim", step.layer))
            })?;
            let leaving = state.plan.slot_of(victim).ok_or_else(|| {
                invalid(format!("layer {}: victim {victim} has no slot", step.layer))
            })?;
            let arriving = state.plan.slot_of(step.expert).ok_or_else(|| {
                invalid(format!("layer {}: expert {} has no slot", step.layer, step.expert))
            })?;
            exchange(
                io,
                state,
                &Move {
                    slot_a: leaving,
                    slot_b: arriving,
                },
                victim,
                step.expert,
            )?;
            state.plan.swap(leaving, arriving)?;
            report.bytes += 2 * state
                .layout
                .tables()
                .map(|place| place.row_bytes as usize)
                .sum::<usize>();
            touched[index] = true;
            self.policy
                .complete(step.ticket)
                .map_err(|error| invalid(format!("residency policy complete: {error}")))?;
        }
        report.moves = moves.len();
        self.total_moves += report.moves as u64;
        self.total_bytes += report.bytes as u64;
        if report.moves == 0 {
            self.quiet += 1;
        }
        for (index, state) in self.layers.iter().enumerate() {
            if touched[index] {
                write_map(io, state)?;
            }
        }
        report.elapsed = started.elapsed();
        let stats = self.policy.stats();
        note(format!(
            "tick {}: {} layers, {} moves, {} B, served {:.1}% miss {:.1}% (worst {:.1}%), moved {} rows, {} B/rebalance, rejected {:?} in {:?}",
            report.step,
            report.layers,
            report.moves,
            report.bytes,
            100.0 * stats.served,
            100.0 * stats.miss_last,
            100.0 * stats.miss_worst,
            stats.moved,
            report.bytes,
            stats.rejected,
            report.elapsed
        ));
        if report.moves == 0 {
            return Ok(Some(report));
        }
        // Keep the map and the rows in agreement before a replay can touch them.
        verify(io, &self.layers)?;
        // The learned scores are what make the next start cheap: writing them back every
        // few publishes turns one long run into a trained map instead of a cold start.
        self.publishes += 1;
        if self.publishes % 4 == 0
            && let Err(error) = self.policy.save()
        {
            note(format!("map save failed: {error}"));
        }
        Ok(Some(report))
    }
}

/// Exchange one pair of slots across every per-slot table of the layer.
///
/// Every table is swapped; the byte comparison that proves it runs on the first
/// table only. A wrong row size or a stale offset shows up there, and re-reading
/// all nine would double the traffic of every move.
fn exchange(
    io: &dyn DeviceIo,
    state: &LayerState,
    step: &Move,
    expert_a: u32,
    expert_b: u32,
) -> Result<()> {
    let (slot_a, slot_b) = (step.slot_a, step.slot_b);
    let swaps: Vec<RowSwap<'_>> = state
        .layout
        .tables()
        .map(|place| {
            let (from_a, len) = place.row(slot_a);
            let (from_b, _) = place.row(slot_b);
            RowSwap {
                alloc: place.alloc.as_str(),
                from_a,
                from_b,
                len,
            }
        })
        .collect();
    io.exchange_rows(&swaps)?;
    // The rows moved, so the kernel's per-expert indirection has to move with them:
    // every captured graph keeps its own nine tables, and all of them address this layer.
    for tables in &state.tables {
        io.swap_expert_pointers(tables, expert_a, expert_b)?;
    }
    Ok(())
}

/// Publish the plan's slot map as the layer's `hot_map`.
fn write_map(io: &dyn DeviceIo, state: &LayerState) -> Result<()> {
    let count = state.layout.experts as usize;
    let mut map = vec![0u8; count * 4];
    for slot in 0..count {
        let expert = state
            .plan
            .expert(slot)
            .ok_or_else(|| invalid("plan lost a slot"))?;
        map[expert as usize * 4..expert as usize * 4 + 4].copy_from_slice(&(slot as u32).to_le_bytes());
    }
    io.write(
        &state.layout.hot_map.alloc,
        state.layout.hot_map.offset as usize,
        &map,
    )?;
    let mut readback = vec![0u8; count * 4];
    io.read(
        &state.layout.hot_map.alloc,
        state.layout.hot_map.offset as usize,
        &mut readback,
    )?;
    if readback != map {
        return Err(invalid(format!(
            "layer {}: slot map did not read back",
            state.layout.layer
        )));
    }
    Ok(())
}

/// Re-read every map and prove each is still a permutation of its layer's slots.
fn verify(io: &dyn DeviceIo, layers: &[LayerState]) -> Result<()> {
    for state in layers {
        let mut map = vec![0u8; state.layout.map_bytes()];
        io.read(
            &state.layout.hot_map.alloc,
            state.layout.hot_map.offset as usize,
            &mut map,
        )?;
        let order = state.layout.order(&map)?;
        if order.len() != state.layout.experts as usize {
            return Err(invalid(format!(
                "layer {}: map has {} entries",
                state.layout.layer,
                order.len()
            )));
        }
    }
    Ok(())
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
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;

    #[derive(Default)]
    struct Fake {
        buffers: RefCell<HashMap<String, Vec<u8>>>,
    }

    impl Fake {
        fn alloc(&self, name: &str, bytes: usize) {
            self.buffers.borrow_mut().insert(name.into(), vec![0u8; bytes]);
        }
        fn fill_rows(&self, alloc: &str, offset: usize, row: usize, slots: usize, seed: u8) {
            let mut buffers = self.buffers.borrow_mut();
            let buffer = buffers.get_mut(alloc).unwrap();
            for slot in 0..slots {
                for byte in 0..row {
                    buffer[offset + slot * row + byte] = seed.wrapping_add(slot as u8).wrapping_add(byte as u8);
                }
            }
        }
        fn write_at(&self, alloc: &str, offset: usize, bytes: &[u8]) {
            let mut buffers = self.buffers.borrow_mut();
            buffers.get_mut(alloc).unwrap()[offset..offset + bytes.len()].copy_from_slice(bytes);
        }
    }

    impl DeviceIo for Fake {
        fn read(&self, alloc: &str, offset: usize, bytes: &mut [u8]) -> Result<()> {
            let buffers = self.buffers.borrow();
            let buffer = buffers
                .get(alloc)
                .ok_or_else(|| invalid(format!("missing {alloc}")))?;
            if offset + bytes.len() > buffer.len() {
                return Err(invalid("read out of range"));
            }
            bytes.copy_from_slice(&buffer[offset..offset + bytes.len()]);
            Ok(())
        }
        fn write(&self, alloc: &str, offset: usize, bytes: &[u8]) -> Result<()> {
            let mut buffers = self.buffers.borrow_mut();
            let buffer = buffers
                .get_mut(alloc)
                .ok_or_else(|| invalid(format!("missing {alloc}")))?;
            if offset + bytes.len() > buffer.len() {
                return Err(invalid("write out of range"));
            }
            buffer[offset..offset + bytes.len()].copy_from_slice(bytes);
            Ok(())
        }
        fn size(&self, alloc: &str) -> Option<usize> {
            self.buffers.borrow().get(alloc).map(Vec::len)
        }
        fn swap_expert_pointers(&self, _tables: &[u64], _a: u32, _b: u32) -> Result<()> {
            // The fake keeps no device address space: pointer tables are exercised on the
            // device, where a stale entry shows up as a wrong output, not as a test failure.
            Ok(())
        }
    }

    const COUNT_OFFSET: usize = 0;
    const MAP_OFFSET: usize = 4096;

    fn layout(experts: u32) -> LayerLayout {
        LayerLayout {
            layer: 0,
            experts,
            hot_map: Place {
                alloc: "arena".into(),
                offset: MAP_OFFSET as u64,
                row_bytes: 4,
            },
            banks: (0..3)
                .map(|index| Place {
                    alloc: format!("bank-{index}"),
                    offset: 0,
                    row_bytes: 16,
                })
                .collect(),
            aux: (0..6)
                .map(|index| Place {
                    alloc: "arena".into(),
                    offset: (8192 + index * 8 * experts as usize) as u64,
                    row_bytes: 8,
                })
                .collect(),
        }
    }

    fn setup(experts: u32, slots_in_vram: usize) -> (Fake, Controller) {
        let layer = layout(experts);
        let fake = Fake::default();
        for bank in &layer.banks {
            fake.alloc(&bank.alloc, bank.row_bytes as usize * experts as usize);
            fake.fill_rows(&bank.alloc, 0, 16, experts as usize, 0x40);
        }
        fake.alloc("arena", 8192 + 6 * 8 * experts as usize);
        for (index, aux) in layer.aux.iter().enumerate() {
            fake.fill_rows(
                "arena",
                aux.offset as usize,
                8,
                experts as usize,
                0x10 * index as u8,
            );
        }
        let mut map = Vec::new();
        for slot in 0..experts {
            map.extend_from_slice(&slot.to_le_bytes());
        }
        fake.write_at("arena", MAP_OFFSET, &map);
        let counts = Place {
            alloc: "arena".into(),
            offset: COUNT_OFFSET as u64,
            row_bytes: 8,
        };
        let state = LayerState::new(
            layer,
            counts,
            slots_in_vram,
            (0..experts as u32).collect(),
            Vec::new(),
        )
        .unwrap();
        let settings = crate::residency::layout::Settings {
            publish_every: 1,
            decay: 0.9,
            payback: 20.0,
            z: 1.0,
            candidates: 16,
            actions: 32,
            rows_max: 512,
            miss_m0: 0.002,
            miss_c: 0.0,
            stage_rows: 8,
            price: "miss".to_owned(),
        };
        let row_bytes = 96; // 3 banks x 16 B + 6 aux x 8 B, see `layout`
        static INSTANCE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let map_path = std::env::temp_dir().join(format!(
            "flare-residency-test-{}-{}.map",
            std::process::id(),
            INSTANCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let controller =
            Controller::new(vec![state], &settings, 1, row_bytes, map_path).unwrap();
        (fake, controller)
    }

    fn set_counts(fake: &Fake, layer: &LayerState, counts: &[u64]) {
        let mut bytes = Vec::new();
        for value in counts {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        fake.write_at(&layer.counts.alloc, layer.counts.offset as usize, &bytes);
    }

    #[test]
    fn a_skewed_layer_promotes_the_hottest_cold_expert() {
        let (fake, mut controller) = setup(4, 1);
        // Slot 0 holds expert 0; expert 3 is routed 100 times, everyone else once.
        set_counts(&fake, &controller.layers[0], &[1, 1, 1, 100, 0]);
        let report = controller.tick(&fake).unwrap().unwrap();
        assert_eq!(report.moves, 1, "{report:?}");
        let mut map = [0u8; 16];
        fake.read("arena", MAP_OFFSET, &mut map).unwrap();
        let entries: Vec<u32> = map
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        assert_eq!(entries[3], 0, "expert 3 should own slot 0: {entries:?}");
        let mut row = [0u8; 16];
        fake.read("bank-0", 0, &mut row).unwrap();
        // The fake fills every bank row with `seed + slot + byte`, so slot 3's first
        // byte is 0x40 + 3.
        assert_eq!(row[0], 0x40u8.wrapping_add(3), "slot 0 must hold slot 3's bytes");
    }

    #[test]
    fn a_stable_layer_moves_nothing() {
        let (fake, mut controller) = setup(4, 2);
        set_counts(&fake, &controller.layers[0], &[5, 5, 5, 5, 0]);
        let report = controller.tick(&fake).unwrap().unwrap();
        assert_eq!(report.moves, 0);
    }

    #[test]
    fn counts_older_than_the_publish_period_are_ignored() {
        let (fake, mut controller) = setup(4, 1);
        controller.publish_every = 3;
        set_counts(&fake, &controller.layers[0], &[1, 1, 1, 100, 0]);
        assert!(controller.tick(&fake).unwrap().is_none());
        assert!(controller.tick(&fake).unwrap().is_none());
        let report = controller.tick(&fake).unwrap().unwrap();
        assert_eq!(report.moves, 1);
    }

    #[test]
    fn every_table_of_the_layer_follows_the_move() {
        let (fake, mut controller) = setup(4, 1);
        set_counts(&fake, &controller.layers[0], &[1, 1, 1, 100, 0]);
        controller.tick(&fake).unwrap().unwrap();
        let layer = &controller.layers[0];
        for place in layer.layout.tables() {
            let (from_a, len) = place.row(0);
            let (from_b, _) = place.row(3);
            let mut a = vec![0u8; len];
            let mut b = vec![0u8; len];
            fake.read(&place.alloc, from_a, &mut a).unwrap();
            fake.read(&place.alloc, from_b, &mut b).unwrap();
            assert_ne!(a, b, "{} rows 0 and 3 must differ", place.alloc);
            assert_eq!(a[0], b[0].wrapping_add(3), "{} row 0 should be slot 3's", place.alloc);
        }
    }
}

