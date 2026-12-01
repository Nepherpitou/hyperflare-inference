// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! One parked layer's residency surface and its validation.

use serde::Deserialize;

use super::{Place, invalid};
use crate::Result;

/// One parked layer's residency surface.
#[derive(Clone, Debug, Deserialize)]
pub struct LayerLayout {
    pub layer: u32,
    pub experts: u32,
    /// `hot_map`: int32 per expert, expert id → slot.
    pub hot_map: Place,
    /// Trellis weight banks.
    pub banks: Vec<Place>,
    /// `suh`/`svh` tables, one contiguous run of `experts` rows each.
    pub aux: Vec<Place>,
}

impl LayerLayout {
    /// Every table that stores per-slot rows, banks first.
    pub fn tables(&self) -> impl Iterator<Item = &Place> {
        self.banks.iter().chain(self.aux.iter())
    }

    /// Slot map length in bytes.
    pub fn map_bytes(&self) -> usize {
        self.experts as usize * 4
    }

    /// Parse `map_bytes` of the map into slot → expert order.
    pub fn order(&self, map: &[u8]) -> Result<Vec<u32>> {
        if map.len() != self.map_bytes() {
            return Err(invalid(format!(
                "layer {}: map has {} bytes, expected {}",
                self.layer,
                map.len(),
                self.map_bytes()
            )));
        }
        let entries: Vec<u32> = map
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            .collect();
        let mut order = vec![0u32; entries.len()];
        for (expert, &slot) in entries.iter().enumerate() {
            if slot as usize >= entries.len() {
                return Err(invalid(format!(
                    "layer {}: slot {slot} out of range",
                    self.layer
                )));
            }
            order[slot as usize] = expert as u32;
        }
        Ok(order)
    }
}

/// Fail unless every layer is a whole residency surface.
pub(super) fn validate(layers: &[LayerLayout]) -> Result<()> {
    if layers.is_empty() {
        return Err(invalid("layout has no layers"));
    }
    for layer in layers {
        if layer.banks.len() != 3 || layer.aux.len() != 6 {
            return Err(invalid(format!(
                "layout layer {}: {} banks, {} aux tables (expected 3 and 6)",
                layer.layer,
                layer.banks.len(),
                layer.aux.len()
            )));
        }
        if layer.experts == 0 || layer.experts > 4096 {
            return Err(invalid(format!(
                "layout layer {}: {} experts",
                layer.layer, layer.experts
            )));
        }
        if layer.hot_map.row_bytes != 4 {
            return Err(invalid(format!(
                "layout layer {}: map row is {} bytes, expected 4",
                layer.layer, layer.hot_map.row_bytes
            )));
        }
        for place in layer.tables() {
            let rows = layer.experts as u64;
            if place.row_bytes == 0 {
                return Err(invalid(format!(
                    "layout layer {}: zero row in {}",
                    layer.layer, place.alloc
                )));
            }
            if place.row_bytes.saturating_mul(rows) > (1 << 40) {
                return Err(invalid(format!(
                    "layout layer {}: {} row of {} bytes is implausible",
                    layer.layer, place.alloc, place.row_bytes
                )));
            }
        }
    }
    Ok(())
}
