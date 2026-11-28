/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! What the engine's lifecycle points mean to parked-layer residency.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use super::layout::{Config, Place};
use super::{invalid, note};
use crate::hooks::{AssetsCtx, DevicesCtx, Hooks};
use crate::residency::controller::{Binding, DeviceIo as _, LayerState};
use crate::residency::io::DriverIo;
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
    /// The transfers, created at the device point before the payload arrives.
    io: Option<Arc<DriverIo>>,
    /// The plan the pack's own layout implies, adopted once the payload is loaded.
    plan: Option<Plan>,
    /// Where every layer's live slot map sits, so a graph node can be recognised by the
    /// addresses its arguments carry.
    maps: Vec<(u64, u32)>,
    counters: Option<Counters>,
    /// The controller the step points will drive; nothing ticks it until then.
    #[allow(dead_code)]
    binding: Option<Arc<Binding>>,
}

/// One plan for this rank: a layer per parked layer, and where its policy remembers.
struct Plan {
    layers: Vec<LayerState>,
    /// Bytes in one move: every block of a single expert row.
    row_bytes: u64,
    /// File the policy reads its traffic memory from and writes it back to.
    map_path: PathBuf,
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
            io: None,
            plan: None,
            maps: Vec::new(),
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

    /// Fail unless every place of the layout sits inside the allocation it names; the
    /// number of checked places goes back for the log.
    fn check_layout(&self, allocations: &HashMap<String, (u64, usize)>) -> Result<usize> {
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

    /// Adopt the permutation the pack materialised: read each layer's live slot map and
    /// plan the policy from it.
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
            // The pack ships its own expert → slot map; the plan must start from that
            // permutation, otherwise every count would be attributed to the wrong expert
            // and the controller would reshuffle rows towards a phantom imbalance.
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
            // The captured graphs hand over the pointer tables they address rows through
            // at the graph point; until then the layer plans without nodes to rewrite.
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
        self.plan = Some(Plan {
            layers,
            row_bytes,
            map_path: self.map_path(),
        });
        self.maps = maps;
        Ok(())
    }

    /// Where the policy keeps its traffic memory: one file per rank, since each rank owns
    /// its own copy of the parked layers. Without a pack directory it lives in the
    /// temporary directory, so a load from an archive still works.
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
            (driver.function)(
                &mut function,
                module,
                b"residency_count\0".as_ptr().cast(),
            )
        })?;
        let mut table = 0u64;
        driver.check("cuMemAlloc(residency counters)", unsafe {
            (driver.allocate)(&mut table, table_bytes)
        })?;
        driver.check("cuMemsetD8(residency counters)", unsafe {
            (driver.zero)(table, 0, table_bytes)
        })?;
        note(format!(
            "on_devices_ready: counters {rows} rows x {experts} experts = {table_bytes} B at {table:#x}, {} layers",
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

/// First eight bytes of an argument, little endian: a pointer or a size the graph stores.
fn word(bytes: &[u8]) -> u64 {
    let mut buffer = [0u8; 8];
    let take = bytes.len().min(8);
    buffer[..take].copy_from_slice(&bytes[..take]);
    u64::from_le_bytes(buffer)
}

/// Base of a flat MoE node's nine per-expert tables, when the node carries them: three
/// trellis banks and six scale tables, 3072 bytes apart.
fn table_run(words: &[u64]) -> Option<usize> {
    (0..words.len().saturating_sub(8)).find(|start| {
        (0..9).all(|index| words[start + index] == words[*start] + index as u64 * 3072)
    })
}

/// Which of the pack's MoE kernels a symbol is, if it is one.
fn kind_of(symbol: &str) -> Option<&'static str> {
    if symbol.contains("exl3_moe_flat_kernel") {
        Some("flat")
    } else if symbol.contains("exl3_moe_kernel_pb") {
        Some("pb")
    } else if symbol.contains("exl3_moe_kernel") {
        Some("kernel")
    } else {
        None
    }
}

impl Hooks for Residency {
    fn name(&self) -> &'static str {
        "residency"
    }

    fn on_devices_ready(&mut self, ctx: &DevicesCtx<'_>) -> Result<()> {
        let experts = self.experts();
        if experts == 0 {
            return Ok(());
        }
        // SAFETY: the loader allocated this rank's memory and left its context current.
        let counters = unsafe { self.load_counters(ctx, experts)? };
        // The transfers look names up in the model's map, plus the table this point owns.
        let mut allocations = ctx.allocations.clone();
        allocations.insert(
            COUNTER_ALLOC.to_owned(),
            (counters.table, counters.table_bytes),
        );
        let io = Arc::new(DriverIo::new(
            ctx.driver.clone(),
            ctx.context,
            ctx.device,
            allocations,
        )?);
        // Open the copy paths now, while nothing is in flight: the first tick that moves
        // a row then pays for the move only. Landing rows are sized from the layout; a
        // captured table that turns out wider grows the row on first use instead of
        // reading or writing past it.
        io.warm()?;
        let mut landing_bytes = 0usize;
        for layout in &self.config.layers {
            for (block, place) in layout.tables().enumerate() {
                let key = ((layout.layer as u64) << 16) | block as u64;
                io.landing(key, place.row_bytes as usize)?;
                landing_bytes += place.row_bytes as usize;
            }
        }
        note(format!(
            "on_devices_ready: copy paths ready, {} landing rows holding {landing_bytes} B",
            self.config.layers.len() * 9
        ));
        self.io = Some(io);
        self.counters = Some(counters);
        Ok(())
    }

    fn on_weights_loaded(&mut self, ctx: &AssetsCtx<'_>) -> Result<()> {
        let places = self.check_layout(ctx.allocations)?;
        // SAFETY: the loader loaded the payload and left this rank's context current.
        unsafe { self.adopt(ctx)? };
        let Some(plan) = self.plan.take() else {
            return Err(invalid("residency: weights point without a plan"));
        };
        let Some(io) = self.io.take() else {
            return Err(invalid("residency: weights point without the device side"));
        };
        let (layer_count, row_bytes) = (plan.layers.len(), plan.row_bytes);
        let controller = crate::residency::controller::Controller::new(
            plan.layers,
            &self.config.settings,
            self.config.settings.publish_every,
            row_bytes,
            plan.map_path,
        )?;
        self.binding = Some(Arc::new(Binding::new(io, controller)));
        note(format!(
            "on_weights_loaded: layout {} layers, {places} places inside {} allocations; policy {layer_count} layers, {row_bytes} B per expert row, publish every {} steps",
            self.config.layers.len(),
            ctx.allocations.len(),
            self.config.settings.publish_every
        ));
        Ok(())
    }

    fn on_graphs_ready(&mut self, ctx: &mut crate::hooks::GraphsCtx<'_>) -> Result<()> {
        if self.maps.is_empty() {
            return Ok(());
        }
        let (mut graphs, mut moe_total) = (0usize, 0usize);
        let (mut shared, mut split) = (0usize, 0usize);
        let mut totals: std::collections::BTreeMap<&'static str, usize> =
            std::collections::BTreeMap::new();
        for template in ctx.templates {
            graphs += 1;
            let mut current: Option<u32> = None;
            let mut claimed: Vec<u32> = Vec::new();
            let mut kinds: std::collections::BTreeMap<&'static str, usize> =
                std::collections::BTreeMap::new();
            // Every kernel the layer got, in build order, with the buffer it counts from.
            let mut twins: std::collections::BTreeMap<u32, Vec<(&'static str, u64)>> =
                std::collections::BTreeMap::new();
            let mut moe = 0usize;
            for kernel in template.kernels {
                let words: Vec<u64> = kernel.parameters.iter().map(|bytes| word(bytes)).collect();
                if let Some(layer) = words.iter().find_map(|value| {
                    self.maps
                        .iter()
                        .find(|(address, _)| address == value)
                        .map(|(_, layer)| *layer)
                }) {
                    // The MoE node carries no slot map of its own: a node inherits the
                    // layer of the last map reference seen in this graph.
                    current = Some(layer);
                }
                let Some(kind) = kind_of(&kernel.symbol) else {
                    continue;
                };
                if table_run(&words).is_none() {
                    continue;
                }
                *kinds.entry(kind).or_default() += 1;
                *totals.entry(kind).or_default() += 1;
                let counts = words.get(15).copied().unwrap_or(0);
                let Some(layer) = current.filter(|layer| !claimed.contains(layer)) else {
                    if let Some(layer) = current {
                        twins.entry(layer).or_default().push((kind, counts));
                    }
                    continue;
                };
                claimed.push(layer);
                twins.entry(layer).or_default().push((kind, counts));
                moe += 1;
            }
            let groups: Vec<String> = kinds
                .iter()
                .map(|(kind, count)| format!("{kind} x{count}"))
                .collect();
            note(format!(
                "on_graphs_ready: {}: {moe} MoE nodes ({})",
                template.name,
                groups.join(", ")
            ));
            if let Some((layer, nodes)) = twins.iter().find(|(_, nodes)| nodes.len() > 1) {
                let pairs: Vec<String> = nodes
                    .iter()
                    .map(|(kind, counts)| format!("{kind} {counts:#x}"))
                    .collect();
                let same = nodes.iter().all(|(_, counts)| *counts == nodes[0].1);
                if same {
                    shared += 1;
                } else {
                    split += 1;
                }
                note(format!(
                    "on_graphs_ready: {}: layer {layer} twins {}",
                    template.name,
                    pairs.join(", ")
                ));
            }
            moe_total += moe;
        }
        let kinds: Vec<String> = totals
            .iter()
            .map(|(kind, count)| format!("{kind} x{count}"))
            .collect();
        note(format!(
            "on_graphs_ready: {graphs} graphs, {moe_total} MoE nodes; twins share a buffer in {shared} graphs, differ in {split}; all kinds {}",
            kinds.join(", ")
        ));
        Ok(())
    }

    fn on_shutdown(&mut self) {
        // SAFETY: the rank destroys every executable before this point, so nothing still
        // names the counter kernel; the rank's context is current and this owner is the
        // only one that frees the table.
        if let Some(counters) = self.counters.take() {
            note(format!(
                "on_shutdown: counters {:#x} freed with their module",
                counters.table
            ));
            unsafe {
                (counters.driver.module_unload)(counters.module);
                (counters.driver.free)(counters.table);
            }
        }
    }
}

#[cfg(test)]
mod tests;
