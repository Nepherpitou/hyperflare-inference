// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! What the controller needs from the device.

use super::{Copy, GraphNode, Region, Rows, Span};
use crate::Result;
use crate::runtime_core::driver::Handle;

/// Byte access to the device as the controller needs it.
pub trait DeviceIo {
    /// A pinned host row this engine owns under `key`, at least `nbytes` long.
    fn landing(&self, key: u64, nbytes: usize) -> Result<Span>;

    /// Copy the counter span into a pinned slot on `stream`; returns the slot.
    fn snapshot(&self, at: Region<'_>, len: usize, stream: Handle) -> Result<usize>;

    /// True once the slot's copy has landed.
    fn snapshot_ready(&self, slot: usize) -> Result<bool>;

    /// The slot's bytes, copied out of pinned memory.
    fn snapshot_into(&self, slot: usize, out: &mut Vec<u8>) -> Result<()>;

    /// Zero the span in `stream` order, after any snapshot already queued on it.
    fn zero_on(&self, at: Region<'_>, len: usize, stream: Handle) -> Result<()>;

    /// Copy the graphs' pointer tables into a pinned slot on `stream`; returns the slot.
    fn snapshot_tables(&self, nodes: &[GraphNode], stream: Handle) -> Result<usize>;

    /// The slot parsed back into one `Rows` per node, in the same order.
    fn tables_from(&self, slot: usize, nodes: &[GraphNode]) -> Result<Vec<Rows>>;

    /// Queue row copies on `stream`.
    fn copy_on(&self, copies: &[Copy], stream: Handle) -> Result<()>;

    /// Queue every layer's `hot_map` on `stream`.
    fn maps_on(&self, maps: &[(Region<'_>, &[u8])], stream: Handle) -> Result<()>;
}
