// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! One per-slot table: a trellis bank, a scale table, or a layer's slot map.

use serde::Deserialize;

use crate::residency::Slot;
use crate::residency::controller::Region;

/// One contiguous per-slot table: `experts` rows of `row_bytes`, or a slot map.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct Place {
    pub alloc: String,
    pub offset: u64,
    pub row_bytes: u64,
}

impl Place {
    /// The table's first byte, name-addressed.
    pub fn to_region(&self) -> Region<'_> {
        Region::new(&self.alloc, self.offset as usize)
    }

    /// Byte range of one slot's row inside this table.
    pub fn row(&self, slot: Slot) -> (usize, usize) {
        let start = self.offset as usize + slot.index() * self.row_bytes as usize;
        (start, self.row_bytes as usize)
    }
}
