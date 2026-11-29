/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! What the engine's lifecycle points mean to parked-layer residency.
//!
//! The trait is one delegation surface; the work sits with the point that does it:
//! `device` builds the counter and the transfer paths, `weights` adopts the pack's
//! arrangement, `graphs` attaches the pointer tables and injects the counter, and
//! `steps` runs the traffic loop.

mod device;
mod graphs;
mod steps;
mod weights;

use std::path::PathBuf;
use std::sync::Arc;

use super::layout::Config;
use crate::hooks::{AssetsCtx, DevicesCtx, Hooks, StepEnd, StepStart};
use crate::residency::controller::{Controller, LayerState};
use crate::residency::io::DriverIo;
use crate::runtime_core::driver::{Driver, Handle};
use crate::{Failure, Result};

/// Allocation name the policy uses for the injected counter table.
const COUNTER_ALLOC: &str = "residency.counters";

/// The integrator the engine registers for this rank.
pub struct Residency {
    config: Arc<Config>,
    /// Directory the pack is served from.
    root: Option<PathBuf>,
    rank: usize,
    /// The transfers, created at the device point.
    io: Option<Arc<DriverIo>>,
    /// The plan the pack's layout implies.
    plan: Option<Plan>,
    /// Where every layer's live slot map sits.
    maps: Vec<(u64, u32)>,
    counters: Option<Counters>,
    /// The policy and its byte moves, built at the weights point.
    controller: Option<Controller>,
    /// The argument block of every injected counter node.
    params: Vec<Box<[u8; 24]>>,
    /// Plans committed, decode plans among them, and step ends that saw the rank idle.
    steps: u64,
    decodes: u64,
    idle: u64,
}

/// One plan for this rank.
struct Plan {
    layers: Vec<LayerState>,
    /// Bytes in one move.
    row_bytes: u64,
    /// File the policy keeps its traffic memory in.
    map_path: PathBuf,
}

/// The injected route-count accumulator.
struct Counters {
    driver: Arc<Driver>,
    module: Handle,
    table: u64,
    table_bytes: usize,
    /// The counter kernel the graph point launches behind every MoE node.
    function: Handle,
}

// SAFETY: the handles only name resources of the rank's context, and the rank that owns
// them serializes every use; nothing here dereferences them on its own.
unsafe impl Send for Counters {}

/// Build this rank's integrator from the layout the pack ships.
pub fn build(source: &crate::hooks::Source<'_>) -> Result<Box<dyn crate::hooks::Hooks>> {
    let config = match source.root {
        Some(root) => {
            let path = root.join("residency.json");
            if path.is_file() {
                Some(Arc::new(super::layout::load_config(&path)?))
            } else {
                None
            }
        }
        None => None,
    };
    if let Some(cfg) = config {
        Ok(Box::new(Residency {
            config: cfg,
            root: source.root.map(std::path::Path::to_path_buf),
            rank: source.rank,
            io: None,
            plan: None,
            maps: Vec::new(),
            counters: None,
            controller: None,
            params: Vec::new(),
            steps: 0,
            decodes: 0,
            idle: 0,
        }))
    } else {
        Err(crate::Error::Admission(crate::AdmissionError::Feature(
            Failure::new("Can't load residency config"),
        )))
    }
}

impl Residency {
    /// Experts per parked layer, from the layout the pack ships.
    fn experts(&self) -> usize {
        self.config
            .layers
            .first()
            .map(|layer| layer.experts as usize)
            .unwrap_or(0)
    }

    /// Position of a layer in the plan: also the row its counts land in.
    fn row_of(&self, layer: u32) -> Option<usize> {
        self.config
            .layers
            .iter()
            .position(|entry| entry.layer == layer)
    }
}

impl Hooks for Residency {
    fn name(&self) -> &'static str {
        "residency"
    }

    fn on_devices_ready(&mut self, ctx: &DevicesCtx<'_>) -> Result<()> {
        self.devices_ready(ctx)
    }

    fn on_weights_loaded(&mut self, ctx: &AssetsCtx<'_>) -> Result<()> {
        self.weights_loaded(ctx)
    }

    fn on_graphs_ready(&mut self, ctx: &mut crate::hooks::GraphsCtx<'_>) -> Result<()> {
        self.graphs_ready(ctx)
    }

    fn on_step_start(&mut self, ctx: &StepStart<'_>) -> Result<()> {
        self.step_start(ctx)
    }

    fn on_step_end(&mut self, ctx: &StepEnd<'_>) -> Result<()> {
        self.step_end(ctx)
    }

    fn on_shutdown(&mut self) {
        self.shutdown()
    }
}

#[cfg(test)]
mod tests;
