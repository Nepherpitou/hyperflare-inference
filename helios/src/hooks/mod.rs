/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Lifecycle hooks for one rank's native resources.
//!
//! One method per point where an integrator has work that is not graph or stream
//! mechanics; every body is a no-op by default. The embedder builds a [`Set`] at its
//! entry point and hands it to the loader, which calls each integrator once per rank,
//! in set order; an error aborts the point.
//!
//! Nothing here may name a type that belongs to an integration: the contract is
//! sized by the engine, not by its add-ons.

use std::collections::HashMap;
use std::sync::Arc;

use crate::execution::GraphKind;
use crate::runtime_core::driver::{Driver, Handle};
use crate::Result;

mod set;

pub use set::{Factory, Set, Source};

#[cfg(test)]
mod tests;

/// One rank's lifecycle.
pub trait Hooks: Send {
    /// Name for the load log.
    fn name(&self) -> &'static str;

    /// The rank's memory is allocated and its context is usable; the payload is not
    /// loaded yet.
    fn on_devices_ready(&mut self, _ctx: &DevicesCtx<'_>) -> Result<()> {
        Ok(())
    }

    /// The payload is loaded and this rank's allocations are known.
    fn on_weights_loaded(&mut self, _ctx: &AssetsCtx<'_>) -> Result<()> {
        Ok(())
    }

    /// Graphs are built and not instantiated; their templates may be edited.
    fn on_graphs_ready(&mut self, _ctx: &mut GraphsCtx<'_>) -> Result<()> {
        Ok(())
    }

    /// A plan is committed and about to launch.
    fn on_step_start(&mut self, _ctx: &StepStart<'_>) -> Result<()> {
        Ok(())
    }

    /// A frame completed, before the plan returns to the scheduler.
    fn on_step_end(&mut self, _ctx: &StepEnd<'_>) -> Result<()> {
        Ok(())
    }

    /// The executor is closing.
    fn on_shutdown(&mut self) {}
}

/// The addresses a hook may resolve on this rank.
pub struct AssetsCtx<'a> {
    /// Allocation name -> (device address, bytes).
    pub allocations: &'a HashMap<String, (u64, usize)>,
    /// The driver this rank resolved; the rank's context is current.
    pub driver: &'a Arc<Driver>,
}

/// One kernel node of a captured graph.
pub struct KernelCtx<'a> {
    /// Position of the node in the graph.
    pub index: usize,
    /// The kernel's symbol.
    pub symbol: &'a str,
    /// One entry per argument: the bytes the graph stores for it.
    pub parameters: &'a [&'a [u8]],
}

/// One captured graph.
pub struct TemplateCtx<'a> {
    /// The graph's name.
    pub name: &'a str,
    /// Every node handle, by position.
    pub nodes: &'a [Handle],
    /// The kernels that carry parameters worth inspecting.
    pub kernels: &'a [KernelCtx<'a>],
}

/// Graph editing over the driver; hooks never touch CUDA calls.
pub trait GraphEditor {
    /// Add a kernel node after `after` and return its handle.
    fn add_kernel(&mut self, graph: usize, after: Handle, kernel: Kernel) -> Result<Handle>;

    /// Make `to` depend on `from`.
    fn add_edge(&mut self, graph: usize, from: Handle, to: Handle) -> Result<()>;
}

/// The kernel a hook asks the editor to add.
pub struct Kernel {
    /// The kernel's function handle.
    pub function: Handle,
    /// Grid dimensions.
    pub grid: [u32; 3],
    /// Block dimensions.
    pub block: [u32; 3],
    /// One entry per argument: the bytes the driver binds for it.
    pub arguments: Vec<Vec<u8>>,
}

/// The captured graphs, and the editor a hook may use on them.
pub struct GraphsCtx<'a> {
    /// Every graph, in capture order.
    pub templates: &'a [TemplateCtx<'a>],
    /// Adds nodes and edges to a template.
    pub editor: &'a mut (dyn GraphEditor + 'a),
}

/// The instantiated device side of this rank.
pub struct DevicesCtx<'a> {
    /// The driver the rank resolved.
    pub driver: &'a Arc<Driver>,
    /// The rank's CUDA context.
    pub context: Handle,
    /// The rank's device ordinal.
    pub device: i32,
    /// Allocation name -> (device address, bytes): every allocation the model made.
    pub allocations: &'a HashMap<String, (u64, usize)>,
}

/// A committed plan, about to be launched.
#[derive(Clone, Copy)]
pub struct StepStart<'a> {
    /// The graph that will replay.
    pub graph: &'a str,
    /// The graph's kind.
    pub kind: GraphKind,
    /// Requests in the round.
    pub batch: usize,
    /// Target width, including the pending token.
    pub width: usize,
    /// Drafts the round offers.
    pub drafts: usize,
    /// The plan's fence.
    pub fence: u64,
}

/// A completed frame, with the round it rehearses.
#[derive(Clone, Copy)]
pub struct StepEnd<'a> {
    /// The plan that completed.
    pub start: StepStart<'a>,
    /// True when no frame of this rank is still in flight.
    pub idle: bool,
    /// Target tokens this round emitted.
    pub tokens: u32,
    /// Wall time from launch to completion.
    pub wall_ns: u64,
    /// The graph's own GPU time.
    pub gpu_ns: u64,
}
