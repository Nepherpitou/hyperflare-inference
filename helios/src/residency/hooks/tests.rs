/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The integrator against a fixed allocation map.

use super::*;
use super::graphs::reach;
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
        io: None,
        plan: None,
        maps: Vec::new(),
        counters: None,
        controller: None,
        params: Vec::new(),
        steps: 0,
        decodes: 0,
        idle: 0,
    }
}

#[test]
fn a_layout_inside_its_allocations_passes() {
    let hook = resident();
    assert!(hook.check_layout(&allocations()).is_ok());
}

#[test]
fn an_unresolved_allocation_or_an_overrun_is_rejected() {
    let allocations = allocations();
    let hook = resident();

    let mut short = allocations.clone();
    short.insert("bank".to_owned(), (0x2000u64, 24usize));
    let error = hook.check_layout(&short).unwrap_err().to_string();
    assert!(error.contains("runs past the 24 it has"), "{error}");

    let mut missing = allocations.clone();
    missing.remove("aux");
    let error = hook.check_layout(&missing).unwrap_err().to_string();
    assert!(error.contains("no allocation named aux"), "{error}");
}

/// A pack kernel's real mangled symbol.
const FLAT: &str = "_Z20exl3_moe_flat_kernelILi3ELi128ELi2EEvPK6__halfPS0_S3_S3_S3_PfPPKtPS2_S8_S7_S8_S8_S7_S8_S8_PKlSA_S2_iiiiiifiiiiPi";

/// The pack's prefill kernel.
const PB: &str = "_Z18exl3_moe_kernel_pbILi3ELi128ELi2ELi4ELb1EEvPK6__halfPS0_S3_S3_S3_PfPPKtPS2_S8_S7_S8_S8_S7_S8_S8_PKlSA_S2_iiiiiifiiiiPi";

/// A MoE node's arguments.
fn moe(index: usize, base: u64, counts: u64) -> crate::hooks::KernelNode {
    let mut arguments: Vec<u64> = (0..30).map(|at| at as u64).collect();
    for at in 6..15 {
        arguments[at] = base + (at as u64 - 6) * 3072;
    }
    arguments[15] = counts;
    crate::hooks::KernelNode {
        index,
        symbol: FLAT.to_owned(),
        parameters: arguments
            .into_iter()
            .map(|value| value.to_le_bytes().to_vec())
            .collect(),
    }
}

/// A node that names the layer's slot map.
fn prep(index: usize, map: u64) -> crate::hooks::KernelNode {
    crate::hooks::KernelNode {
        index,
        symbol: "xmoe_decode_prep_mapped_kernel".to_owned(),
        parameters: vec![map.to_le_bytes().to_vec()],
    }
}

#[test]
fn a_layer_counts_once_but_every_twin_names_its_tables() {
    let maps = vec![(0x5000u64, 7u32)];
    let kernels = vec![
        prep(0, 0x5000),
        moe(1, 0x10_0000, 0x90_0000),
        moe(2, 0x20_0000, 0x91_0000),
    ];
    let reach = reach(&kernels, &maps);
    assert_eq!(reach.len(), 2);
    assert!(reach.iter().all(|node| node.layer == 7));
    assert_eq!(reach[0].base, 0x10_0000);
    assert_eq!(reach[1].base, 0x20_0000);
    assert!(reach[0].counter);
    assert!(!reach[1].counter, "the twin must not count the same routes");
}

#[test]
fn a_prefill_node_is_not_counted() {
    let maps = vec![(0x5000u64, 7u32)];
    let mut prefill = moe(0, 0x10_0000, 0x90_0000);
    prefill.symbol = PB.to_owned();
    let kernels = vec![prep(0, 0x5000), prefill];
    assert!(reach(&kernels, &maps).is_empty());
}

#[test]
fn a_moe_node_before_any_map_names_no_layer() {
    let maps = vec![(0x5000u64, 7u32)];
    let kernels = vec![moe(0, 0x10_0000, 0x90_0000), prep(1, 0x5000)];
    assert!(reach(&kernels, &maps).is_empty());
}

#[test]
fn a_node_without_the_nine_tables_is_not_a_moe_body() {
    let maps = vec![(0x5000u64, 7u32)];
    let mut kernel = moe(0, 0x10_0000, 0x90_0000);
    kernel.parameters[9] = 0u64.to_le_bytes().to_vec();
    let kernels = vec![prep(0, 0x5000), kernel];
    assert!(reach(&kernels, &maps).is_empty());
}

#[test]
fn the_step_points_count_decode_plans_and_idle_ends() {
    use crate::execution::GraphKind;

    let mut hook = resident();
    let start = |kind| {
        crate::hooks::StepStart {
            graph: "decode",
            kind,
            batch: 4,
            width: 6,
            drafts: 5,
            stream: std::ptr::null_mut(),
            fence: 1,
        }
    };
    let end = |start, idle| crate::hooks::StepEnd {
        start,
        idle,
        rows: 6,
    };
    hook.on_step_start(&start(GraphKind::Decode)).unwrap();
    hook.on_step_end(&end(start(GraphKind::Decode), true)).unwrap();
    hook.on_step_start(&start(GraphKind::Speculative)).unwrap();
    hook.on_step_end(&end(start(GraphKind::Speculative), false)).unwrap();
    hook.on_step_start(&start(GraphKind::ScoredPrefill)).unwrap();
    hook.on_step_end(&end(start(GraphKind::ScoredPrefill), true)).unwrap();
    assert_eq!((hook.steps, hook.decodes, hook.idle), (3, 2, 2));
}
