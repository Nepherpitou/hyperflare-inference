/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! What the engine's lifecycle points mean to parked-layer residency.

use std::sync::Arc;

use super::layout::{Config, Place};
use super::{invalid, note};
use crate::hooks::{AssetsCtx, Hooks};
use crate::{Failure, Result};

/// The integrator the engine registers for this rank.
pub struct Residency {
    config: Arc<Config>,
}

pub fn build(source: &crate::hooks::Source<'_>) -> Result<Box<dyn crate::hooks::Hooks>> {
    let config = match source.root {
        Some(root) => {
            let path = root.join("residency.json");
            if path.is_file() {
                Some(Arc::new(super::layout::load_config(&path)?))
            } else {
                None
            }
        }
        None => None,
    };
    if let Some(cfg) = config {
        Ok(Box::new(Residency::new(cfg)))
    } else {
        Err(crate::Error::Admission(crate::AdmissionError::Feature(
            Failure::new("Can't load residency config"),
        )))
    }
}

impl Residency {
    pub fn new(config: Arc<Config>) -> Self {
        Self { config: config }
    }

    /// Fail unless `place` starts inside its allocation and carries `span` bytes.
    fn inside(&self, ctx: &AssetsCtx<'_>, layer: u32, place: &Place, span: u64) -> Result<()> {
        let Some(&(_, bytes)) = ctx.allocations.get(&place.alloc) else {
            return Err(invalid(format!(
                "layer {layer}: no allocation named {}",
                place.alloc
            )));
        };
        if place.offset + span > bytes as u64 {
            return Err(invalid(format!(
                "layer {layer}: {} at {:#x} needs {span} bytes and runs past the {} it has",
                place.alloc, place.offset, bytes
            )));
        }
        Ok(())
    }
}

impl Hooks for Residency {
    fn name(&self) -> &'static str {
        "residency"
    }

    fn on_weights_loaded(&mut self, ctx: &AssetsCtx<'_>) -> Result<()> {
        let config = self.config.clone();
        let mut places = 0;
        for layer in &config.layers {
            self.inside(ctx, layer.layer, &layer.hot_map, layer.map_bytes() as u64)?;
            places += 1;
            for place in layer.tables() {
                self.inside(ctx, layer.layer, place, place.row_bytes)?;
                places += 1;
            }
        }
        note(format!(
            "layout: {} layers, {places} places inside {} allocations",
            config.layers.len(),
            ctx.allocations.len()
        ));
        Ok(())
    }
}

#[cfg(test)]
mod tests;
