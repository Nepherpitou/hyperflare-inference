// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Residency policy knobs: the pack's layout file carries these and nothing else.

use serde::Deserialize;

/// Residency policy knobs.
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
    /// How a copy's price is measured: `link` or `miss`.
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
