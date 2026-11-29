/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The weights point: check the pack's layout and adopt its arrangement.

use std::collections::HashMap;
use std::path::PathBuf;

use super::{Residency, COUNTER_ALLOC};
use crate::hooks::AssetsCtx;
use crate::residency::controller::{Controller, LayerState};
use crate::residency::invalid;
use crate::residency::layout::Place;
use crate::residency::note;
use crate::Result;

impl Residency {
    /// Check the layout against the loaded allocations and adopt the pack's permutation.
    pub(super) fn weights_loaded(&mut self, ctx: &AssetsCtx<'_>) -> Result<()> {
        let places = self.check_layout(ctx.allocations)?;
        // SAFETY: the loader loaded the payload and left this rank's context current.
        unsafe { self.adopt(ctx)? };
        let Some(plan) = self.plan.take() else {
            return Err(invalid("residency: weights point without a plan"));
        };
        if self.io.is_none() {
            return Err(invalid("residency: weights point without the device side"));
        }
        let (layer_count, row_bytes) = (plan.layers.len(), plan.row_bytes);
        let controller = Controller::new(
            plan.layers,
            &self.config.settings,
            self.config.settings.publish_every,
            row_bytes,
            plan.map_path,
        )?;
        self.controller = Some(controller);
        note(format!(
            "on_weights_loaded: layout {} layers, {places} places inside {} allocations; policy {layer_count} layers, {row_bytes} B per expert row, publish every {} steps",
            self.config.layers.len(),
            ctx.allocations.len(),
            self.config.settings.publish_every
        ));
        Ok(())
    }

    /// Fail unless every place of the layout sits inside the allocation it names.
    pub(super) fn check_layout(&self, allocations: &HashMap<String, (u64, usize)>) -> Result<usize> {
        let mut places = 0;
        for layer in &self.config.layers {
            inside(
                allocations,
                layer.layer,
                &layer.hot_map,
                layer.map_bytes() as u64,
            )?;
            places += 1;
            for place in layer.tables() {
                inside(allocations, layer.layer, place, place.row_bytes)?;
                places += 1;
            }
        }
        Ok(places)
    }

    /// Adopt the permutation the pack materialised.
    ///
    /// # Safety
    /// The rank's context must be current and the payload loaded, so every place the
    /// layout names holds the pack's bytes.
    unsafe fn adopt(&mut self, ctx: &AssetsCtx<'_>) -> Result<()> {
        let experts = self.experts() as u64;
        let mut layers = Vec::with_capacity(self.config.layers.len());
        let mut maps = Vec::with_capacity(self.config.layers.len());
        for layout in &self.config.layers {
            let Some(&(address, _)) = ctx.allocations.get(&layout.hot_map.alloc) else {
                return Err(invalid(format!(
                    "layer {}: no allocation named {}",
                    layout.layer, layout.hot_map.alloc
                )));
            };
            maps.push((address + layout.hot_map.offset, layout.layer));
            let mut raw = vec![0u8; layout.map_bytes()];
            ctx.driver
                .check("cuMemcpyDtoH(residency map)", unsafe {
                    (ctx.driver.download)(
                        raw.as_mut_ptr().cast(),
                        address + layout.hot_map.offset,
                        raw.len(),
                    )
                })?;
            // The plan starts from the pack's own expert → slot map.
            let mut order = vec![0u32; layout.experts as usize];
            for (expert, slot) in raw.chunks_exact(4).enumerate() {
                let slot = i32::from_le_bytes(slot.try_into().unwrap());
                let bad = slot < 0 || slot as usize >= order.len();
                if bad {
                    return Err(invalid(format!(
                        "layer {}: live map sends expert {expert} to slot {slot}",
                        layout.layer
                    )));
                }
                order[slot as usize] = expert as u32;
            }
            // The bank name carries its declared VRAM prefix: mixed-<index>-<bytes>.
            let device_bytes = layout
                .banks
                .first()
                .and_then(|bank| bank.alloc.rsplit('-').next())
                .and_then(|bytes| bytes.parse::<u64>().ok())
                .unwrap_or(0);
            let row_bytes = layout.banks.first().map(|bank| bank.row_bytes).unwrap_or(1);
            let slots_in_vram = (device_bytes / row_bytes.max(1)) as usize;
            let counts = Place {
                alloc: COUNTER_ALLOC.to_owned(),
                offset: layout.layer as u64 * experts * 8,
                row_bytes: 8,
            };
            // The graph point fills them.
            layers.push(LayerState::new(
                layout.clone(),
                counts,
                slots_in_vram,
                order,
                Vec::new(),
            )?);
        }
        if layers.is_empty() {
            return Err(invalid("residency: layout without layers"));
        }
        let row_bytes = layers
            .first()
            .map(|state| state.layout.tables().map(|place| place.row_bytes).sum())
            .unwrap_or(1);
        self.plan = Some(super::Plan {
            layers,
            row_bytes,
            map_path: self.map_path(),
        });
        self.maps = maps;
        Ok(())
    }

    /// Where the policy keeps its traffic memory: one file per rank.
    fn map_path(&self) -> PathBuf {
        self.root
            .as_ref()
            .map(|root| root.join(format!("residency-rank{}.map", self.rank)))
            .unwrap_or_else(|| {
                std::env::temp_dir().join(format!(
                    "flare-residency-{}-{}.map",
                    std::process::id(),
                    self.rank
                ))
            })
    }
}

/// Fail unless `place` starts inside its allocation and carries `span` bytes.
fn inside(
    allocations: &HashMap<String, (u64, usize)>,
    layer: u32,
    place: &Place,
    span: u64,
) -> Result<()> {
    let Some(&(_, bytes)) = allocations.get(&place.alloc) else {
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
