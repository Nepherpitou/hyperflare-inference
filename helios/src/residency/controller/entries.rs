// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! One MoE node's nine pointer tables: where the rows of every bank slot live.

use crate::Result;

use super::{Address, invalid};

/// Nine pointer tables of the EXL3 flat MoE node.
pub const EXL3_BLOCKS: usize = 9;

/// One captured graph's MoE node: the nine tables of one layer in that graph, one
/// address per bank slot each, back to back.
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

/// Every bank slot's nine row addresses, as the tables hold them: `rows[slot][block]`.
///
/// The nine arrays the kernels take are indexed by the *bank slot*, not by the router's
/// expert id: `_pointer_table` builds `arange(E) * stride + base`, and the recipe passes
/// slots (`row_exp`) into the kernels.
#[derive(Clone, Debug)]
pub struct Rows(Vec<[u64; EXL3_BLOCKS]>);

impl Rows {
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// One slot's addresses, block by block.
    pub fn slot(&self, slot: usize) -> Option<&[u64; EXL3_BLOCKS]> {
        self.0.get(slot)
    }

    /// Decode the tables' bytes as the kernel lays them out: `[block][slot]`.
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

    /// The inverse.
    pub fn to_block_major(&self) -> Vec<u64> {
        let experts = self.0.len();
        let mut flat = Vec::with_capacity(EXL3_BLOCKS * experts);
        for block in 0..EXL3_BLOCKS {
            flat.extend(self.0.iter().map(|row| row[block]));
        }
        flat
    }
}
