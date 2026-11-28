/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Lifecycle hooks for one rank's native resources.
//!
//! The native runtime has five points where a component has something to do that
//! is not graph or stream mechanics: the pack's layout is known, the captured
//! graphs are built, they are instantiated, a step starts, and a step completes.
//! Each point is one method here, all of them no-ops by default, so a component
//! overrides the points it needs and ignores the rest.
//!
//! Implementors are registered per rank as `Vec<Box<dyn Hooks>>`. The vector is
//! the mechanism; today it holds one implementor, the residency state machine.
//! Hooks run in vector order, and a hook that returns an error aborts the point:
//! load fails, or the executor is poisoned for a step, exactly as if the same
//! work had failed inline.

use std::collections::HashMap;
use std::sync::Arc;

use crate::execution::GraphKind;
use crate::residency::layout::LayerLayout;
use crate::runtime_core::driver::{Driver, Handle};
use crate::Result;

/// One rank's lifecycle. Every method has a no-op body; see the module docs for
/// the call points and their ordering guarantees.
pub trait Hooks: Send {
    /// Name for the load log, so a failing hook is identifiable.
    fn name(&self) -> &'static str;

    /// The pack's layout and this rank's allocation map are known: every address
    /// a hook may want to resolve is available, and nothing has been captured yet.
    fn on_weights_loaded(&mut self, _ctx: &AssetsCtx<'_>) -> Result<()> {
        Ok(())
    }

    /// Every captured graph is built with the pack's own nodes and edges, and none
    /// is instantiated yet. Templates stay alive for the whole call, so a hook may
    /// add nodes and edges; the pack's edges are already in place, which is what
    /// the driver requires before extra kernel nodes join a graph.
    fn on_graphs_ready(&mut self, _ctx: &mut GraphsCtx<'_>) -> Result<()> {
        Ok(())
    }

    /// Every graph is instantiated and uploaded, and the streams exist: this is the
    /// point where a hook builds the device side it will use on later steps.
    fn on_devices_ready(&mut self, _ctx: &DevicesCtx<'_>) -> Result<()> {
        Ok(())
    }

    /// A plan was committed and its graph is about to be launched.
    fn on_step_start(&mut self, _ctx: &StepStart<'_>) -> Result<()> {
        Ok(())
    }

    /// A frame completed and its sidecars are decoded, before the plan returns to
    /// the scheduler. `idle` reports whether every frame of this rank finished, so
    /// a hook that moves device state can tell a drained pipeline from a busy one.
    fn on_step_end(&mut self, _ctx: &StepEnd<'_>) -> Result<()> {
        Ok(())
    }

    /// The executor is closing: streams are about to drain.
    fn on_shutdown(&mut self) {}
}

/// Where the pack's tables live on this rank.
pub struct AssetsCtx<'a> {
    /// Allocation name -> (device address, bytes). The same map the device side
    /// resolves regions through, so a hook never re-reads the manifest.
    pub allocations: &'a HashMap<String, (u64, usize)>,
    /// The parked layers this pack declares, in pack order.
    pub layers: &'a [LayerLayout],
}

/// One kernel node of a captured graph, as the graph was built.
pub struct KernelCtx<'a> {
    /// Position of the node in the graph.
    pub index: usize,
    /// The kernel's symbol, e.g. `exl3_moe_flat_kernel`.
    pub symbol: &'a str,
    /// The node's parameters, one word per pointer-sized argument.
    pub parameters: &'a [u64],
}

/// One captured graph: its name, every node handle, and the kernels that carry
/// parameters a hook may need to inspect.
pub struct TemplateCtx<'a> {
    pub name: &'a str,
    pub nodes: &'a [Handle],
    pub kernels: &'a [KernelCtx<'a>],
}

/// Graph editing, implemented by the runtime over the driver. Kept as a trait so a
/// hook never touches CUDA calls or the template handles' lifetime rules.
pub trait GraphEditor {
    /// Add a kernel node to `graph` that depends on `after`, and return its handle.
    fn add_kernel(&mut self, graph: usize, after: Handle, kernel: Kernel) -> Result<Handle>;

    /// Make `to` depend on `from` inside `graph`.
    fn add_edge(&mut self, graph: usize, from: Handle, to: Handle) -> Result<()>;
}

/// The kernel a hook asks the editor to add.
pub struct Kernel {
    pub function: Handle,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    /// Words the kernel's arguments point at.
    pub arguments: Vec<u64>,
}

/// The captured graphs, and the editor a hook may use on them.
pub struct GraphsCtx<'a> {
    pub templates: &'a [TemplateCtx<'a>],
    pub editor: &'a mut (dyn GraphEditor + 'a),
}

/// The instantiated device side of this rank.
pub struct DevicesCtx<'a> {
    pub driver: &'a Arc<Driver>,
    pub context: Handle,
    pub device: i32,
    pub allocations: &'a HashMap<String, (u64, usize)>,
}

/// A committed plan, about to be launched.
#[derive(Clone, Copy)]
pub struct StepStart<'a> {
    /// The graph that will replay.
    pub graph: &'a str,
    pub kind: GraphKind,
    /// Requests in the round, target width including the pending token, and the
    /// drafts the round offers.
    pub batch: usize,
    pub width: usize,
    pub drafts: usize,
    pub fence: u64,
}

/// A completed frame, with the round it rehearses.
#[derive(Clone, Copy)]
pub struct StepEnd<'a> {
    pub start: StepStart<'a>,
    /// True when no frame of this rank is still in flight.
    pub idle: bool,
    /// Target tokens this round emitted.
    pub tokens: u32,
    /// Wall time from launch to completion, and the graph's own GPU time.
    pub wall_ns: u64,
    pub gpu_ns: u64,
}
