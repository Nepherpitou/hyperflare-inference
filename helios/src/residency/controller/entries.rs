// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! One MoE node's per-expert pointer tables: where the rows of every expert live.
//!
//! The pack names no tensors, so the nine tables of a node are positional: three
//! trellis weight banks and six `suh`/`svh` scale tables, back to back, each holding
//! one `u64` address per expert.

use crate::Result;
use crate::residency::ExpertId;

use super::{Address, invalid};

/// Nine per-expert tables of the EXL3 flat MoE node.
///
/// The count belongs to that kernel, not to MoE: a node of another quantization has
/// its own tables and its own count.
pub const EXL3_BLOCKS: usize = 9;

/// One captured graph's MoE node: the nine tables of one layer in that graph.
///
/// The tables are contiguous and one table is one address per expert, so the node is
/// a single region and the nine bases are just its start.
#[derive(Clone, Copy, Debug)]
pub struct GraphNode {
    pub base: Address,
    pub experts: usize,
}

impl GraphNode {
    /// Bytes between two tables: one address per expert.
    pub const fn stride(self) -> usize {
        self.experts * 8
    }

    /// Bytes of the whole node: nine tables back to back.
    pub const fn len_bytes(self) -> usize {
        EXL3_BLOCKS * self.stride()
    }
}

/// Every expert's nine row addresses, as the tables hold them: `rows[expert][block]`.
#[derive(Clone, Debug)]
pub struct Rows(Vec<[u64; EXL3_BLOCKS]>);

impl Rows {
    pub fn new(rows: Vec<[u64; EXL3_BLOCKS]>) -> Self {
        Self(rows)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// One expert's addresses, block by block.
    pub fn expert(&self, id: ExpertId) -> Option<&[u64; EXL3_BLOCKS]> {
        self.0.get(id.raw() as usize)
    }

    /// Point one expert's row in one block at `at`.
    pub fn set(&mut self, id: ExpertId, block: usize, at: u64) -> Result<()> {
        let row = self
            .0
            .get_mut(id.raw() as usize)
            .ok_or_else(|| invalid(format!("residency: expert {id} has no pointer row")))?;
        let entry = row
            .get_mut(block)
            .ok_or_else(|| invalid(format!("residency: block {block} of {EXL3_BLOCKS}")))?;
        *entry = at;
        Ok(())
    }

    /// Decode the tables' bytes as the kernel lays them out: `[block][expert]`.
    pub fn from_block_major(flat: &[u64], experts: usize) -> Result<Self> {
        if flat.len() != EXL3_BLOCKS * experts {
            return Err(invalid(format!(
                "residency: {} pointer entries for {experts} experts",
                flat.len()
            )));
        }
        let mut rows = Vec::with_capacity(experts);
        for expert in 0..experts {
            let mut row = [0u64; EXL3_BLOCKS];
            for block in 0..EXL3_BLOCKS {
                row[block] = flat[block * experts + expert];
            }
            rows.push(row);
        }
        Ok(Self(rows))
    }

    /// The inverse: the entries as the kernel reads them, `[block][expert]`.
    pub fn to_block_major(&self) -> Vec<u64> {
        let experts = self.0.len();
        let mut flat = Vec::with_capacity(EXL3_BLOCKS * experts);
        for block in 0..EXL3_BLOCKS {
            flat.extend(self.0.iter().map(|row| row[block]));
        }
        flat
    }
}
