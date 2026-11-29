// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! What the controller needs from the device.

use super::{Copy, GraphNode, Region, Rows, Span};
use crate::Result;

/// Byte access to the device as the controller needs it.
pub trait DeviceIo {
    fn read(&self, at: Region<'_>, bytes: &mut [u8]) -> Result<()>;
    fn write(&self, at: Region<'_>, bytes: &[u8]) -> Result<()>;
    /// Zero `len` bytes from the region's first byte in one call.
    fn zero(&self, at: Region<'_>, len: usize) -> Result<()>;
    /// A pinned host row this engine owns under `key`, at least `nbytes` long.
    fn landing(&self, key: u64, nbytes: usize) -> Result<Span>;

    /// Create the copy paths.
    fn warm(&self) -> Result<()> {
        Ok(())
    }

    /// Queue copies of equal-length ranges and return before they land.
    fn copy_rows_async(&self, copies: &[Copy]) -> Result<()>;

    /// Wait for every copy queued by `copy_rows_async`.
    fn flush_copies(&self) -> Result<()>;

    /// Every graph's node, read in one batch as rows per expert.
    fn read_entries(&self, nodes: &[GraphNode]) -> Result<Vec<Rows>>;

    /// The same nodes written in one batch.
    fn write_entries(&self, runs: &[(GraphNode, &Rows)]) -> Result<()>;

    /// Every layer's `hot_map` written and read back in one batch each way.
    fn write_maps(&self, maps: &[(Region<'_>, &[u8])]) -> Result<()>;

    /// Copy the span into pinned host memory on `stream` and record the event that guards
    /// it; returns the ring slot the copy landed in.
    fn snapshot(&self, at: Region<'_>, len: usize, stream: crate::runtime_core::driver::Handle)
        -> Result<usize>;

    /// True once the slot's copy has landed.
    fn snapshot_ready(&self, slot: usize) -> Result<bool>;

    /// The slot's bytes, copied out of pinned memory.
    fn snapshot_into(&self, slot: usize, out: &mut Vec<u8>) -> Result<()>;

    /// Zero the span in `stream` order, after any snapshot already queued on it.
    fn zero_on(&self, at: Region<'_>, len: usize, stream: crate::runtime_core::driver::Handle)
        -> Result<()>;
}
