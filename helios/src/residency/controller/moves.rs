// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! The byte side of a move: read a graph's pointer blocks, write them back, publish the
//! slot map.

use super::{Address, DeviceIo, EXL3_BLOCKS, GraphNode, LayerState, Region, Rows, Span, invalid};
use crate::Result;
use crate::residency::{ExpertId, Slot};

/// Capture one expert's addresses out of a graph's nine pointer blocks, and the stride
/// of each block from two experts that sit in adjacent slots.
///
/// The blocks are read once for the whole layer, so this only decodes them.
pub(super) fn capture(
    rows: &Rows,
    expert: ExpertId,
    e0: ExpertId,
    e1: ExpertId,
) -> Result<([Span; EXL3_BLOCKS], [usize; EXL3_BLOCKS])> {
    let own = *rows.expert(expert).ok_or_else(|| {
        invalid(format!("residency io: expert {expert} has no pointer row"))
    })?;
    let near = *rows
        .expert(e0)
        .ok_or_else(|| invalid(format!("residency io: expert {e0} has no pointer row")))?;
    let far = *rows
        .expert(e1)
        .ok_or_else(|| invalid(format!("residency io: expert {e1} has no pointer row")))?;
    let sizes: [usize; EXL3_BLOCKS] =
        std::array::from_fn(|block| near[block].abs_diff(far[block]) as usize);
    let spans: [Span; EXL3_BLOCKS] =
        std::array::from_fn(|block| Span::new(Address::at(own[block]), sizes[block]));
    Ok((spans, sizes))
}

/// One expert's nine entries in one graph's tables, and the rows they must name.
pub(super) struct Point<'a> {
    pub node: GraphNode,
    pub expert: ExpertId,
    pub rows: &'a [Span; EXL3_BLOCKS],
}

/// Point every expert in `points` at its rows: one read and one write for the whole
/// tick, whatever phases the layers are in.
///
/// A batch is one driver round trip however many graphs it covers, and the writes land
/// inside the tick because the next step's kernels dereference these tables.
pub(super) fn point(io: &dyn DeviceIo, points: &[Point<'_>]) -> Result<()> {
    if points.is_empty() {
        return Ok(());
    }
    let nodes: Vec<GraphNode> = points.iter().map(|point| point.node).collect();
    let mut entries = io.read_entries(&nodes)?;
    for (point, entry) in points.iter().zip(entries.iter_mut()) {
        for (block, span) in point.rows.iter().enumerate() {
            entry.set(point.expert, block, span.at.raw())?;
        }
    }
    let runs: Vec<(GraphNode, &Rows)> = nodes.iter().copied().zip(entries.iter()).collect();
    io.write_entries(&runs)
}

/// Publish the plan's slot map as every settled layer's `hot_map`, one batch each way.
pub(super) fn write_maps(io: &dyn DeviceIo, states: &[&LayerState]) -> Result<()> {
    if states.is_empty() {
        return Ok(());
    }
    let mut buffers: Vec<Vec<u8>> = Vec::with_capacity(states.len());
    for state in states {
        let count = state.layout.experts as usize;
        let mut map = vec![0u8; count * 4];
        for slot in 0..count {
            let expert = state.plan.expert(Slot::of(slot)).ok_or_else(|| {
                invalid(format!("layer {}: plan lost a slot", state.layout.layer))
            })?;
            let at = expert.raw() as usize * 4;
            map[at..at + 4].copy_from_slice(&(slot as u32).to_le_bytes());
        }
        buffers.push(map);
    }
    let maps: Vec<(Region<'_>, &[u8])> = states
        .iter()
        .zip(buffers.iter())
        .map(|(state, bytes)| (state.layout.hot_map.to_region(), bytes.as_slice()))
        .collect();
    io.write_maps(&maps)
}
