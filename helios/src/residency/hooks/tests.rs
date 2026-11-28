/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The integrator against a fixed allocation map.

use super::*;
use crate::residency::layout::{LayerLayout, Settings};
use std::collections::HashMap;

fn config() -> Arc<Config> {
    let layer: LayerLayout = serde_json::from_str(
        r#"{"layer":2,"experts":4,
            "hot_map":{"alloc":"maps","offset":0,"row_bytes":4},
            "banks":[{"alloc":"bank","offset":16,"row_bytes":16}],
            "aux":[{"alloc":"aux","offset":0,"row_bytes":8}]}"#,
    )
    .unwrap();
    let settings: Settings = serde_json::from_str("{}").unwrap();
    Arc::new(Config {
        settings,
        layers: vec![layer],
    })
}

fn allocations() -> HashMap<String, (u64, usize)> {
    HashMap::from([
        ("maps".to_owned(), (0x1000u64, 64usize)),
        ("bank".to_owned(), (0x2000u64, 64usize)),
        ("aux".to_owned(), (0x3000u64, 64usize)),
    ])
}

/// The integrator as the factory would build it, without any device work.
fn resident() -> Residency {
    Residency {
        config: config(),
        root: None,
        rank: 0,
        counters: None,
        binding: None,
    }
}

#[test]
fn a_layout_inside_its_allocations_passes() {
    let mut hook = resident();
    let allocations = allocations();
    let ctx = AssetsCtx {
        allocations: &allocations,
    };
    assert!(hook.on_weights_loaded(&ctx).is_ok());
}

#[test]
fn an_unresolved_allocation_or_an_overrun_is_rejected() {
    let allocations = allocations();
    let mut hook = resident();

    let mut short = allocations.clone();
    short.insert("bank".to_owned(), (0x2000u64, 24usize));
    let ctx = AssetsCtx {
        allocations: &short,
    };
    let error = hook.on_weights_loaded(&ctx).unwrap_err().to_string();
    assert!(error.contains("runs past the 24 it has"), "{error}");

    let mut missing = allocations.clone();
    missing.remove("aux");
    let ctx = AssetsCtx {
        allocations: &missing,
    };
    let error = hook.on_weights_loaded(&ctx).unwrap_err().to_string();
    assert!(error.contains("no allocation named aux"), "{error}");
}
