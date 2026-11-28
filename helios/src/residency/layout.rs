// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Pack-derived layer layout: where a parked layer's expert rows and slot map live.
//!
//! The pack carries no tensor names, but its initializers record, per layer payload,
//! every destination range: the three trellis banks (one allocation each), the six
//! `suh`/`svh` tables inside the core arena, and — in the initial-state payload — the
//! layer's `hot_map`. `layout.json` is that join, produced once from the rank body.

use std::path::Path;

use serde::Deserialize;

use crate::Result;

use super::{Slot, note};
use crate::residency::controller::Region;

/// One contiguous per-slot table: `experts` rows of `row_bytes`, or a slot map.
#[derive(Clone, Debug, Deserialize)]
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

/// One parked layer's residency surface.
#[derive(Clone, Debug, Deserialize)]
pub struct LayerLayout {
    pub layer: u32,
    pub experts: u32,
    /// `hot_map`: int32 per expert, expert id → slot.
    pub hot_map: Place,
    /// Trellis weight banks (device prefix + host tail in one allocation).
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

#[derive(Deserialize)]
struct LayoutFile {
    #[serde(default)]
    settings: Settings,
    layers: Vec<LayerLayout>,
}

/// Residency policy knobs, i.e. the production policy of `residency-rs`.
///
/// Defaults are the tuned production values: a score horizon of 25 publishes
/// (`decay 0.96`), a copy that earns itself back over `2/(1-decay)` publishes, a
/// two-sigma margin on the weighted counts, and a row budget that grows with the
/// measured miss. `publish_every` is the only engine-side number: how many decode
/// steps pass between two policy steps.
#[derive(Clone, Debug, Deserialize)]
pub struct Settings {
    #[serde(default = "default_publish_every")]
    pub publish_every: u64,
    #[serde(default = "default_decay")]
    pub decay: f32,
    #[serde(default = "default_payback")]
    pub payback: f32,
    #[serde(default = "default_z")]
    pub z: f32,
    #[serde(default = "default_candidates")]
    pub candidates: usize,
    #[serde(default = "default_actions")]
    pub actions: u32,
    #[serde(default = "default_rows_max")]
    pub rows_max: u32,
    #[serde(default = "default_miss_m0")]
    pub miss_m0: f32,
    #[serde(default = "default_miss_c")]
    pub miss_c: f32,
    #[serde(default = "default_stage_rows")]
    pub stage_rows: usize,
    /// `link` divides a copy's price by the free bandwidth, `miss` lowers it as the
    /// miss grows; the vllm production runs used `miss`.
    #[serde(default = "default_price")]
    pub price: String,
}

fn default_publish_every() -> u64 {
    16
}

fn default_decay() -> f32 {
    0.96
}

fn default_payback() -> f32 {
    2.0 / (1.0 - 0.96)
}

fn default_z() -> f32 {
    1.0
}

fn default_candidates() -> usize {
    16
}

fn default_actions() -> u32 {
    32
}

fn default_rows_max() -> u32 {
    512
}

fn default_miss_m0() -> f32 {
    0.002
}

fn default_miss_c() -> f32 {
    0.0
}

fn default_stage_rows() -> usize {
    64
}

fn default_price() -> String {
    "miss".to_owned()
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            publish_every: default_publish_every(),
            decay: default_decay(),
            payback: default_payback(),
            z: default_z(),
            candidates: default_candidates(),
            actions: default_actions(),
            rows_max: default_rows_max(),
            miss_m0: default_miss_m0(),
            miss_c: default_miss_c(),
            stage_rows: default_stage_rows(),
            price: default_price(),
        }
    }
}

/// A parsed residency configuration: what to move and how often.
#[derive(Clone, Debug)]
pub struct Config {
    pub settings: Settings,
    pub layers: Vec<LayerLayout>,
}

/// Read and validate a layout file.
pub fn load(path: &Path) -> Result<Vec<LayerLayout>> {
    Ok(load_config(path)?.layers)
}

/// Read a layout together with its policy settings.
pub fn load_config(path: &Path) -> Result<Config> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| invalid(format!("layout {}: {error}", path.display())))?;
    let file: LayoutFile = serde_json::from_str(&text)
        .map_err(|error| invalid(format!("layout {}: {error}", path.display())))?;
    validate(&file.layers)?;
    note(format!(
        "layout {}: {} parked layers, publish every {} steps, decay {:.2}, payback {:.0}, z {:.1}, {} candidates, {}..{} rows, price {}",
        path.display(),
        file.layers.len(),
        file.settings.publish_every,
        file.settings.decay,
        file.settings.payback,
        file.settings.z,
        file.settings.candidates,
        file.settings.actions,
        file.settings.rows_max,
        file.settings.price
    ));
    Ok(Config {
        settings: file.settings,
        layers: file.layers,
    })
}

fn validate(layers: &[LayerLayout]) -> Result<()> {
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
            // Keep the table inside what a single bank can address.
            if place.row_bytes.saturating_mul(rows) > (1 << 40) {
                return Err(invalid(format!(
                    "layout layer {}: {} row of {} bytes is implausible",
                    layer.layer, place.alloc, place.row_bytes
                )));
            }
        }
        let bank_row = layer.banks[0].row_bytes;
        let bank_bytes = layer
            .banks
            .iter()
            .map(|bank| bank.row_bytes * layer.experts as u64)
            .sum::<u64>();
        let aux_bytes = layer
            .aux
            .iter()
            .map(|aux| aux.row_bytes * layer.experts as u64)
            .sum::<u64>();
        note(format!(
            "layer {}: {} experts, {} banks x {bank_row} B, {} scale tables, {} B of weights + {} B of scales, map {} +{}",
            layer.layer,
            layer.experts,
            layer.banks.len(),
            layer.aux.len(),
            bank_bytes,
            aux_bytes,
            layer.hot_map.alloc,
            layer.hot_map.offset
        ));
    }
    Ok(())
}

fn invalid(message: impl Into<String>) -> crate::Error {
    crate::Error::from(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAYER: &str = r#"{
        "layer": 2,
        "experts": 4,
        "hot_map": {"alloc": "device-116", "offset": 16, "row_bytes": 4},
        "banks": [
            {"alloc": "mixed-0-64", "offset": 0, "row_bytes": 16},
            {"alloc": "mixed-1-64", "offset": 0, "row_bytes": 16},
            {"alloc": "mixed-2-64", "offset": 0, "row_bytes": 16}
        ],
        "aux": [
            {"alloc": "device-116", "offset": 0, "row_bytes": 8},
            {"alloc": "device-116", "offset": 32, "row_bytes": 8},
            {"alloc": "device-116", "offset": 64, "row_bytes": 8},
            {"alloc": "device-116", "offset": 96, "row_bytes": 8},
            {"alloc": "device-116", "offset": 128, "row_bytes": 8},
            {"alloc": "device-116", "offset": 160, "row_bytes": 8}
        ]
    }"#;

    fn parse(text: &str) -> Vec<LayerLayout> {
        let file: LayoutFile = serde_json::from_str(text).unwrap();
        file.layers
    }

    #[test]
    fn rows_follow_the_table_base() {
        let layer = &parse(&format!(r#"{{"layers":[{LAYER}]}}"#))[0];
        assert_eq!(layer.banks[1].row(Slot::of(2)), (32, 16));
        assert_eq!(layer.aux[5].row(Slot::of(1)), (168, 8));
    }

    #[test]
    fn order_is_the_inverse_of_the_map() {
        let layer = &parse(&format!(r#"{{"layers":[{LAYER}]}}"#))[0];
        // slot 0 serves expert 2, slot 1 expert 0, slot 2 expert 3, slot 3 expert 1
        let map: Vec<u8> = [1u32, 3, 0, 2]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(layer.order(&map).unwrap(), vec![2, 0, 3, 1]);
    }

    #[test]
    fn a_truncated_map_is_rejected() {
        let layer = &parse(&format!(r#"{{"layers":[{LAYER}]}}"#))[0];
        assert!(layer.order(&[0, 0, 0, 0]).is_err());
    }

    #[test]
    fn settings_default_when_absent() {
        let file: LayoutFile = serde_json::from_str(&format!(r#"{{"layers":[{LAYER}]}}"#)).unwrap();
        assert_eq!(file.settings.publish_every, 16);
        assert!((file.settings.decay - 0.96).abs() < 1e-6);
        assert!((file.settings.payback - 50.0).abs() < 1e-3);
        assert_eq!(file.settings.price, "miss");
    }

    #[test]
    fn settings_come_from_the_config_file() {
        let text = format!(
            r#"{{"settings":{{"publish_every":4,"decay":0.5,"payback":4,"z":2,"candidates":3,"actions":8,"rows_max":16,"stage_rows":2,"price":"link"}},"layers":[{LAYER}]}}"#
        );
        let file: LayoutFile = serde_json::from_str(&text).unwrap();
        assert_eq!(file.settings.publish_every, 4);
        assert!((file.settings.decay - 0.5).abs() < 1e-6);
        assert_eq!(file.settings.candidates, 3);
        assert_eq!(file.settings.rows_max, 16);
        assert_eq!(file.settings.price, "link");
        validate(&file.layers).unwrap();
    }

    #[test]
    fn the_shipped_pack_config_parses() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../residency.json");
        if !path.is_file() {
            return;
        }
        let config = load_config(&path).unwrap();
        assert_eq!(config.layers.len(), 37);
        assert!(config.settings.publish_every > 0);
        assert!(config.settings.candidates > 0);
        for layer in &config.layers {
            assert_eq!(layer.experts, 384);
            assert_eq!(layer.hot_map.row_bytes, 4);
            assert!(!layer.banks.is_empty());
        }
    }
}
