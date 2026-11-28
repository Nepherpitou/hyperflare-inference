// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! What the controller needs from the device, and nothing else.
//!
//! Every call is required: an implementation decides how it reads, writes, clears,
//! copies and finds rows, and a harness that cannot do one of them has to say so.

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

    /// Create the copy paths now, so no tick pays for them on its first move.
    fn warm(&self) -> Result<()> {
        Ok(())
    }

    /// Queue copies of equal-length ranges and return before they land.
    fn copy_rows_async(&self, copies: &[Copy]) -> Result<()>;

    /// Wait for every copy queued by `copy_rows_async`.
    fn flush_copies(&self) -> Result<()>;

    /// Every graph's node, read in one batch: the nine per-expert tables of each,
    /// decoded into rows per expert.
    fn read_entries(&self, nodes: &[GraphNode]) -> Result<Vec<Rows>>;

    /// The same nodes written in one batch: each node replaces its tables, and the
    /// writes land inside the tick because the next step's kernels dereference them.
    fn write_entries(&self, runs: &[(GraphNode, &Rows)]) -> Result<()>;

    /// Every layer's `hot_map` written and read back in one batch each way.
    ///
    /// The readback proves the device holds the permutation the plan published; skipping
    /// it would make a silent map corruption look like a policy mistake. One batch for
    /// all settled layers keeps the verification off the per-layer path.
    fn write_maps(&self, maps: &[(Region<'_>, &[u8])]) -> Result<()>;
}
