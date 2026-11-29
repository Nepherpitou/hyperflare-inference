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
    /// Per captured graph, the node whose nine tables name this layer's rows.
    pub tables: Vec<GraphNode>,
    /// The staging rows one layer copies through, block by block. Bytes never stay here:
    /// a parked expert's rows live in its own bank slot.
    pub staging: Option<[Span; EXL3_BLOCKS]>,
    /// Bytes in one expert's row of each block, measured before the layer first moved.
    pub sizes: Option<[usize; EXL3_BLOCKS]>,
}

impl LayerState {
    /// Build from a layout and the layer's live slot map: `order[slot] = expert`.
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
            staging: None,
            sizes: None,
        })
    }

    /// Bytes of one layer's counter row: one 64-bit count per expert.
    pub(super) fn count_bytes(&self) -> usize {
        self.layout.experts as usize * 8
    }
}
