// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Reading a bank slot's rows out of a graph's pointer tables, and their sizes.

use super::{EXL3_BLOCKS, Rows, Span, invalid};
use crate::Result;

/// One slot's nine row addresses out of a graph's pointer table.
pub(super) fn row(rows: &Rows, slot: usize) -> Result<[Span; EXL3_BLOCKS]> {
    let own = *rows.slot(slot).ok_or_else(|| {
        invalid(format!(
            "residency io: slot {slot} of {} has no pointer row",
            rows.len()
        ))
    })?;
    Ok(std::array::from_fn(|block| {
        Span::new(super::Address::at(own[block]), 0)
    }))
}

/// The row sizes, as the distance between two slots of one block.
///
/// The nine arrays are one stride apart per slot and the bank is one virtual range, so
/// the distance is the row size everywhere: in VRAM and past the prefix alike.
pub(super) fn sizes(rows: &Rows, first: usize, second: usize) -> Result<[usize; EXL3_BLOCKS]> {
    let one = row(rows, first)?;
    let other = row(rows, second)?;
    Ok(std::array::from_fn(|block| {
        one[block].at.raw().abs_diff(other[block].at.raw()) as usize
    }))
}

/// Turn row addresses into spans of the given sizes.
pub(super) fn spans(
    rows: &[Span; EXL3_BLOCKS],
    sizes: &[usize; EXL3_BLOCKS],
) -> [Span; EXL3_BLOCKS] {
    std::array::from_fn(|block| Span::new(rows[block].at, sizes[block]))
}
