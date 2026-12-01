// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Layout parsing, derivation, and the refusals both must make.

use super::derive::{self, MAP_ROW, SCALE_NARROW, SCALE_WIDE};
use super::file::LayoutFile;
use super::*;
use crate::core::schema::wire;
use crate::residency::Slot;

fn place(alloc: &str, offset: u64, row_bytes: u64) -> Place {
    Place {
        alloc: alloc.into(),
        offset,
        row_bytes,
    }
}

fn layer() -> LayerLayout {
    LayerLayout {
        layer: 2,
        experts: 4,
        hot_map: place("device-116", 16, 4),
        banks: vec![
            place("mixed-0-64", 0, 16),
            place("mixed-1-64", 0, 16),
            place("mixed-2-64", 0, 16),
        ],
        aux: (0..6)
            .map(|index| place("device-116", 32 * index as u64, 8))
            .collect(),
    }
}

#[test]
fn rows_follow_the_table_base() {
    let layer = layer();
    assert_eq!(layer.banks[1].row(Slot::of(2)), (32, 16));
    assert_eq!(layer.aux[5].row(Slot::of(1)), (168, 8));
}

#[test]
fn order_is_the_inverse_of_the_map() {
    // slot 0 serves expert 2, slot 1 expert 0, slot 2 expert 3, slot 3 expert 1
    let map: Vec<u8> = [1u32, 3, 0, 2].iter().flat_map(|value| value.to_le_bytes()).collect();
    assert_eq!(layer().order(&map).unwrap(), vec![2, 0, 3, 1]);
}

#[test]
fn a_truncated_map_is_rejected() {
    assert!(layer().order(&[0, 0, 0, 0]).is_err());
}

#[test]
fn settings_default_when_absent() {
    let file: LayoutFile = serde_json::from_str("{}").unwrap();
    assert_eq!(file.settings.publish_every, 16);
    assert!((file.settings.decay - 0.96).abs() < 1e-6);
    assert!((file.settings.payback - 50.0).abs() < 1e-3);
    assert_eq!(file.settings.price, "miss");
}

#[test]
fn settings_come_from_the_config_file() {
    let text = r#"{"settings":{"publish_every":4,"decay":0.5,"payback":4,"z":2,"candidates":3,"actions":8,"rows_max":16,"stage_rows":2,"price":"link"}}"#;
    let file: LayoutFile = serde_json::from_str(text).unwrap();
    assert_eq!(file.settings.publish_every, 4);
    assert!((file.settings.decay - 0.5).abs() < 1e-6);
    assert_eq!(file.settings.candidates, 3);
    assert_eq!(file.settings.rows_max, 16);
    assert_eq!(file.settings.price, "link");
}

#[test]
fn a_file_that_carries_places_is_rejected() {
    assert!(serde_json::from_str::<LayoutFile>(r#"{"layers":[]}"#).is_err());
    assert!(serde_json::from_str::<LayoutFile>(r#"{"settings":{},"layers":[]}"#).is_err());
}

const EXPERTS: u64 = 384;
const BANK: u64 = 2_211_840 * EXPERTS;

fn location(id: &[u8], file: &str) -> wire::PayloadLocation {
    wire::PayloadLocation {
        payload_id: id.to_vec(),
        file: file.into(),
        ..Default::default()
    }
}

fn initializer(allocation: &str, destination_offset: u64, nbytes: u64, source: u64, id: &[u8]) -> wire::Initializer {
    wire::Initializer {
        allocation: allocation.into(),
        destination_offset,
        source: Some(wire::PayloadUse {
            slice: Some(wire::PayloadSlice {
                payload_id: id.to_vec(),
                offset: source,
                nbytes,
            }),
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// One parked layer: three mixed banks, six scale tables in the arena, one extra wide
/// table trailing them, and its slot map immediately before the first scale table.
fn pack() -> (wire::RankBody, wire::LocationSet) {
    let locations = wire::LocationSet {
        locations: vec![
            location(b"weights", "weights/tp2/rank-0/layer-002.safetensors"),
            location(b"state", "deployments/gb202-tp2/rank-0/initial-state.safetensors"),
        ],
        ..Default::default()
    };
    let mut initializers = vec![
        initializer("mixed-0-1", 0, BANK, 300, b"weights"),
        initializer("mixed-2-1", 0, BANK, 100, b"weights"),
        initializer("mixed-1-1", 0, BANK, 200, b"weights"),
    ];
    let mut at = 5_001_536;
    let rows = [
        SCALE_WIDE,
        SCALE_NARROW,
        SCALE_WIDE,
        SCALE_NARROW,
        SCALE_WIDE,
        SCALE_NARROW,
        SCALE_WIDE,
    ];
    for (index, width) in rows.iter().enumerate() {
        initializers.push(initializer(
            "device-1",
            at,
            width * EXPERTS,
            10 * (index as u64 + 1),
            b"weights",
        ));
        at += 1_000_000;
    }
    initializers.push(initializer(
        "device-1",
        5_000_000,
        MAP_ROW * EXPERTS,
        0,
        b"state",
    ));
    let allocations = vec![
        wire::Allocation {
            name: "device-1".into(),
            nbytes: 16_000_000_000,
            ..Default::default()
        },
        wire::Allocation {
            name: "mixed-0-1".into(),
            nbytes: 1,
            ..Default::default()
        },
        wire::Allocation {
            name: "mixed-1-1".into(),
            nbytes: 1,
            ..Default::default()
        },
        wire::Allocation {
            name: "mixed-2-1".into(),
            nbytes: 1,
            ..Default::default()
        },
    ];
    (
        wire::RankBody {
            rank: 0,
            allocations,
            initializers,
            ..Default::default()
        },
        locations,
    )
}

#[test]
fn derives_the_parked_layer_in_source_order() {
    let (rank, locations) = pack();
    let layers = derive::derive(&rank, &locations).unwrap();
    assert_eq!(layers.len(), 1);
    let layer = &layers[0];
    assert_eq!(layer.layer, 2);
    assert_eq!(layer.experts, EXPERTS as u32);
    assert_eq!(layer.hot_map, place("device-1", 5_000_000, 4));
    assert_eq!(
        layer.banks.iter().map(|bank| bank.alloc.as_str()).collect::<Vec<_>>(),
        ["mixed-2-1", "mixed-1-1", "mixed-0-1"],
    );
    assert_eq!(layer.aux.len(), 6);
    assert_eq!(layer.aux[0].row_bytes, SCALE_WIDE);
}

#[test]
fn refuses_a_missing_bank() {
    let (mut rank, locations) = pack();
    rank.initializers.remove(0);
    assert!(derive::derive(&rank, &locations).unwrap_err().to_string().contains("expected 3"));
}

#[test]
fn refuses_scale_tables_out_of_pattern() {
    let (mut rank, locations) = pack();
    rank.initializers.remove(4);
    assert!(
        derive::derive(&rank, &locations)
            .unwrap_err()
            .to_string()
            .contains("expected three of each")
    );
}

#[test]
fn refuses_a_slot_map_without_its_layer() {
    let (mut rank, locations) = pack();
    rank.initializers
        .iter_mut()
        .find(|init| init.source.as_ref().unwrap().slice.as_ref().unwrap().nbytes == MAP_ROW * EXPERTS)
        .unwrap()
        .destination_offset += MAP_ROW * EXPERTS;
    assert!(
        derive::derive(&rank, &locations)
            .unwrap_err()
            .to_string()
            .contains("0 layers start there")
    );
}

#[test]
fn refuses_an_ambiguous_slot_map_size() {
    let (mut rank, locations) = pack();
    rank.initializers.push(initializer("device-1", 9_000_000, 128, 0, b"state"));
    assert!(
        derive::derive(&rank, &locations)
            .unwrap_err()
            .to_string()
            .contains("2 slot-map sizes match 1 parked layers")
    );
}
