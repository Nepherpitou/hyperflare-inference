// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! One parked layer's live state, and what a tick reports.

use crate::Result;
use crate::residency::LayerPlan;
use crate::residency::layout::{LayerLayout, Place};

use super::{EXL3_BLOCKS, GraphNode, Span};

/// One layer's live state: layout, plan, and where its route counts live.
#[derive(Clone, Debug)]
pub struct LayerState {
    pub layout: LayerLayout,
    pub plan: LayerPlan,
    pub counts: Place,
    /// Per captured graph, the node whose nine pointer tables the MoE kernel
    /// dereferences. Every graph that can replay this layer needs its entries moved
    /// along with the rows.
    pub tables: Vec<GraphNode>,
    /// The host rows no pointer names, block by block: where a move parks its victim.
    /// The first move takes the engine's landing rows; afterwards the rows an incoming
    /// expert leaves behind at its settle become the next free rows.
    pub free: Option<[Span; EXL3_BLOCKS]>,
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
        tables: Vec<GraphNode>,
    ) -> Result<Self> {
        let plan = LayerPlan::new(order, slots_in_vram)?;
        Ok(Self {
            layout,
            plan,
            counts,
            tables,
            free: None,
        })
    }

    /// Bytes of one layer's counter row: one 64-bit count per expert.
    pub(super) fn count_bytes(&self) -> usize {
        self.layout.experts as usize * 8
    }
}

/// Outcome of one tick, for logging and metrics.
///
/// The split names what the tick waited for: the counters read, the previous publish's
/// rows, the pointer tables, this publish's rows, and the policy plus the moves it
/// started. Their sum is `elapsed`.
#[derive(Clone, Debug, Default)]
pub struct TickReport {
    pub step: u64,
    pub layers: usize,
    pub moves: usize,
    pub bytes: usize,
    pub counters: std::time::Duration,
    pub drain: std::time::Duration,
    pub tables: std::time::Duration,
    pub copies: std::time::Duration,
    pub starts: std::time::Duration,
    pub elapsed: std::time::Duration,
}
