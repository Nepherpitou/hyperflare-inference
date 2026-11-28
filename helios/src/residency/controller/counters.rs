// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! The counter table: one span over every parked layer, read once and cleared once.

use super::{Controller, DeviceIo, Region, invalid};
use crate::Result;

impl Controller {
    /// The counter rows of every parked layer as one span: allocation, first byte,
    /// length.
    ///
    /// The injected kernel adds to `table[layer * experts]`, so the rows of the parked
    /// layers are adjacent and never interleaved. One transfer over the whole span
    /// costs the driver latency once instead of once per layer, which was the entire
    /// counters column of a tick.
    pub(super) fn counter_span(&self) -> Result<(Region<'_>, usize)> {
        let first = self
            .layers()
            .first()
            .ok_or_else(|| invalid("residency controller without layers"))?;
        let mut start = first.counts.offset as usize;
        let mut end = start + first.count_bytes();
        for state in &self.layers()[1..] {
            if state.counts.alloc != first.counts.alloc {
                return Err(invalid(
                    "residency counts: layers are not in one counter allocation",
                ));
            }
            let at = state.counts.offset as usize;
            start = start.min(at);
            end = end.max(at + state.count_bytes());
        }
        Ok((Region::new(&first.counts.alloc, start), end - start))
    }

    /// Read every layer's counter row in one transfer.
    pub(super) fn read_counts(&self, io: &dyn DeviceIo) -> Result<Vec<u8>> {
        let (region, len) = self.counter_span()?;
        let mut raw = vec![0u8; len];
        io.read(region, &mut raw)?;
        Ok(raw)
    }

    /// Clear every layer's counter row in one call.
    pub(super) fn reset_counts(&self, io: &dyn DeviceIo) -> Result<()> {
        let (region, len) = self.counter_span()?;
        io.zero(region, len)
    }
}
