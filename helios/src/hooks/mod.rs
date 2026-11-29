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
pub struct KernelNode {
    /// Position of the node in the graph.
    pub index: usize,
    /// The kernel's symbol.
    pub symbol: String,
    /// One entry per argument: the bytes the graph stores for it.
    pub parameters: Vec<Vec<u8>>,
}

/// One captured graph.
pub struct TemplateCtx<'a> {
    /// The graph's handle, for the driver calls a hook makes on it.
    pub handle: Handle,
    /// The graph's name.
    pub name: &'a str,
    /// Every node handle, by position.
    pub nodes: &'a [Handle],
    /// Every dependency as `(producer, consumer, annotation)`: the positions, and the
    /// port/type bytes the capture stored for that edge. A hook that inserts a node
    /// between them must repeat the annotation, or it lands on a different port.
    pub edges: &'a [(u32, u32, [u8; 8])],
    /// The kernels, in build order, with the arguments the graph stores for each.
    pub kernels: &'a [KernelNode],
}

/// The captured graphs, still editable: a hook adds nodes and edges through the driver it
/// resolved at the device point.
pub struct GraphsCtx<'a> {
    /// Every graph, in capture order.
    pub templates: &'a [TemplateCtx<'a>],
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
    /// Requests the round may hold.
    pub batch: usize,
    /// Target width the graph was captured for.
    pub width: usize,
    /// Drafts the round offers.
    pub drafts: usize,
    /// The planar stream the frame is enqueued on.
    pub stream: Handle,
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
    /// Completion rows this frame reported, one per request it served.
    pub rows: u32,
}

/// One rank's integrators: the set a load installed, shared with the executor that
/// drives the step points.
#[derive(Clone, Default)]
pub struct HooksContainer {
    inner: std::sync::Arc<std::sync::Mutex<Vec<Box<dyn Hooks>>>>,
}

impl std::fmt::Debug for HooksContainer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HooksContainer({} integrators)", self.len())
    }
}

impl HooksContainer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one load's integrators, after the ones already installed.
    pub fn push(&self, hooks: Vec<Box<dyn Hooks>>) {
        self.held().extend(hooks);
    }

    /// Run every integrator in registration order; the first error stops the point.
    pub fn each(&self, mut run: impl FnMut(&mut dyn Hooks) -> Result<()>) -> Result<()> {
        for hook in self.held().iter_mut() {
            run(hook.as_mut())?;
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.held().len()
    }

    pub fn is_empty(&self) -> bool {
        self.held().is_empty()
    }

    fn held(&self) -> std::sync::MutexGuard<'_, Vec<Box<dyn Hooks>>> {
        self.inner.lock().unwrap_or_else(|held| held.into_inner())
    }
}
