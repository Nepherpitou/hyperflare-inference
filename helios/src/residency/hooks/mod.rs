/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! What the engine's lifecycle points mean to parked-layer residency.

use std::path::PathBuf;
use std::sync::Arc;

use super::layout::{Config, Place};
use super::{invalid, note};
use crate::hooks::{AssetsCtx, DevicesCtx, Hooks};
use crate::residency::controller::{Binding, DeviceIo as _};
use crate::runtime_core::driver::{Driver, Handle};
use crate::{Failure, Result};

/// Rows in the injected counter table: one per parked layer.
const COUNTER_ROWS: usize = 64;

/// Allocation name the policy uses for the injected counter table.
const COUNTER_ALLOC: &str = "residency.counters";

/// The integrator the engine registers for this rank.
pub struct Residency {
    config: Arc<Config>,
    /// Directory the pack is served from; the policy map is written beside it.
    root: Option<PathBuf>,
    rank: usize,
    counters: Option<Counters>,
    /// The controller the step points will drive; nothing ticks it until then.
    #[allow(dead_code)]
    binding: Option<Arc<Binding>>,
}

/// The injected route-count accumulator: one module, one kernel, one table.
struct Counters {
    driver: Arc<Driver>,
    module: Handle,
    table: u64,
    table_bytes: usize,
    /// The counter kernel; the graph point launches it once that point exists.
    #[allow(dead_code)]
    function: Handle,
}

// SAFETY: the handles only name resources of the rank's context, and the rank that owns
// them serializes every use; nothing here dereferences them on its own.
unsafe impl Send for Counters {}

/// Build this rank's integrator from the layout the pack ships; a pack without one
/// refuses the factory, and the load runs without residency.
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
        Ok(Box::new(Residency {
            config: cfg,
            root: source.root.map(std::path::Path::to_path_buf),
            rank: source.rank,
            counters: None,
            binding: None,
        }))
    } else {
        Err(crate::Error::Admission(crate::AdmissionError::Feature(
            Failure::new("Can't load residency config"),
        )))
    }
}

impl Residency {
    /// Experts per parked layer, from the layout the pack ships.
    fn experts(&self) -> usize {
        self.config
            .layers
            .first()
            .map(|layer| layer.experts as usize)
            .unwrap_or(0)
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

    /// Load the counter kernel and its zeroed table into this rank's context.
    ///
    /// # Safety
    /// The rank's context must be current and the driver table resolved; every call
    /// below is a documented CUDA entry point.
    unsafe fn load_counters(&self, ctx: &DevicesCtx<'_>, experts: usize) -> Result<Counters> {
        let rows = COUNTER_ROWS;
        let table_bytes = rows * experts * 8;
        let image: &[u8] = include_bytes!("../kernels/residency_count.cubin");
        let driver = ctx.driver;
        let mut module = std::ptr::null_mut();
        driver.check("cuModuleLoadData(residency_count)", unsafe {
            (driver.module_load)(&mut module, image.as_ptr().cast())
        })?;
        let mut function = std::ptr::null_mut();
        driver.check("cuModuleGetFunction(residency_count)", unsafe {
            (driver.function)(&mut function, module, b"residency_count\0".as_ptr().cast())
        })?;
        let mut table = 0u64;
        driver.check("cuMemAlloc(residency counters)", unsafe {
            (driver.allocate)(&mut table, table_bytes)
        })?;
        driver.check("cuMemsetD8(residency counters)", unsafe {
            (driver.zero)(table, 0, table_bytes)
        })?;
        note(format!(
            "counters: {rows} rows x {experts} experts = {table_bytes} B at {table:#x}, {} layers",
            self.config.layers.len()
        ));
        self.spawn_dumps(ctx, table, table_bytes, rows * experts);
        Ok(Counters {
            driver: driver.clone(),
            module,
            table,
            table_bytes,
            function,
        })
    }

    /// Sample the table between replays while `FLARE_DEBUG_COUNTERS` names a prefix.
    fn spawn_dumps(&self, ctx: &DevicesCtx<'_>, table: u64, table_bytes: usize, cells: usize) {
        let Ok(path) = std::env::var("FLARE_DEBUG_COUNTERS") else {
            return;
        };
        // Touch `<path>.go` to dump the table between replays; the engine keeps
        // running, so a live workload can be sampled without restarting it.
        let driver = ctx.driver.clone();
        let context = ctx.context as usize;
        std::thread::spawn(move || {
            let trigger = format!("{path}.go");
            let mut generation = 0u32;
            loop {
                if !std::path::Path::new(&trigger).exists() {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                    continue;
                }
                let mut bytes = vec![0u8; table_bytes];
                // SAFETY: the table belongs to this context for the process lifetime;
                // the copy is synchronous and touches only our own allocation.
                let status = unsafe {
                    (driver.context_set)(context as *mut std::ffi::c_void);
                    (driver.context_sync)();
                    (driver.download)(bytes.as_mut_ptr().cast(), table, table_bytes)
                };
                let outcome = match status {
                    0 => {
                        // Numbered, so a series of triggers yields a trace of windows
                        // instead of overwriting one snapshot.
                        let target = format!("{path}.{generation}");
                        generation += 1;
                        std::fs::write(&target, &bytes)
                            .map(|()| format!("{cells} rows -> {target}"))
                            .map_err(|error| error.to_string())
                    }
                    code => Err(format!("cuMemcpyDtoH failed with {code}")),
                };
                match outcome {
                    Ok(written) => note(format!("counters dumped to {path}: {written}")),
                    Err(error) => note(format!("counters dump to {path} failed: {error}")),
                }
                let _ = std::fs::remove_file(&trigger);
            }
        });
    }

    /// Build the policy over the layout the pack materialised.
    fn prepare_binding(&self, ctx: &DevicesCtx<'_>, experts: usize) -> Result<Binding> {
        let settings = self.config.settings.clone();
        let io = Arc::new(crate::residency::io::DriverIo::new(
            ctx.driver.clone(),
            ctx.context,
            ctx.device,
            ctx.allocations.clone(),
        )?);
        let mut layers = Vec::with_capacity(self.config.layers.len());
        for layout in &self.config.layers {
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
                offset: layout.layer as u64 * experts as u64 * 8,
                row_bytes: 8,
            };
            // The pack ships its own expert -> slot map; the plan must start from that
            // permutation, otherwise every count would be attributed to the wrong expert
            // and the controller would reshuffle rows towards a phantom imbalance.
            let map_len = layout.experts as usize * layout.hot_map.row_bytes as usize;
            let mut raw = vec![0u8; map_len];
            io.read(layout.hot_map.to_region(), &mut raw)?;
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
            // The captured graphs hand over the pointer tables they address rows through
            // at the next point; until then the layer plans without nodes to rewrite.
            layers.push(crate::residency::controller::LayerState::new(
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
        note(format!(
            "binding: {} layers, {row_bytes} B per expert row, publish every {} steps",
            layers.len(),
            settings.publish_every
        ));
        // A map that survives a restart is the point of the policy's memory: the first
        // production run learns the traffic, and later runs start from it. One file per
        // rank, since each rank owns its own copy of the parked layers.
        let map_path = self
            .root
            .as_ref()
            .map(|root| root.join(format!("residency-rank{}.map", self.rank)))
            .unwrap_or_else(|| {
                std::env::temp_dir().join(format!(
                    "flare-residency-{}-{}.map",
                    std::process::id(),
                    self.rank
                ))
            });
        let controller = crate::residency::controller::Controller::new(
            layers,
            &settings,
            settings.publish_every,
            row_bytes,
            map_path,
        )?;
        Ok(Binding::new(io, controller))
    }
}

impl Hooks for Residency {
    fn name(&self) -> &'static str {
        "residency"
    }

    fn on_weights_loaded(&mut self, ctx: &AssetsCtx<'_>) -> Result<()> {
        let mut places = 0;
        for layer in &self.config.layers {
            self.inside(ctx, layer.layer, &layer.hot_map, layer.map_bytes() as u64)?;
            places += 1;
            for place in layer.tables() {
                self.inside(ctx, layer.layer, place, place.row_bytes)?;
                places += 1;
            }
        }
        note(format!(
            "layout: {} layers, {places} places inside {} allocations",
            self.config.layers.len(),
            ctx.allocations.len()
        ));
        Ok(())
    }

    fn on_devices_ready(&mut self, ctx: &mut DevicesCtx<'_>) -> Result<()> {
        let experts = self.experts();
        if experts == 0 {
            return Ok(());
        }
        // SAFETY: the loader prepared this rank's kernels and left its context current.
        let counters = unsafe { self.load_counters(ctx, experts)? };
        ctx.allocations
            .insert(COUNTER_ALLOC.to_owned(), (counters.table, counters.table_bytes));
        self.binding = Some(Arc::new(self.prepare_binding(ctx, experts)?));
        self.counters = Some(counters);
        Ok(())
    }

    fn on_shutdown(&mut self) {
        // SAFETY: the rank destroys every executable before this point, so nothing still
        // names the counter kernel; the rank's context is current and this owner is the
        // only one that frees the table.
        if let Some(counters) = self.counters.take() {
            unsafe {
                (counters.driver.module_unload)(counters.module);
                (counters.driver.free)(counters.table);
            }
        }
    }
}

#[cfg(test)]
mod tests;
