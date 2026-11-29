/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! What the engine's lifecycle points mean to parked-layer residency.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use super::layout::{Config, Place};
use super::symbol;
use super::{invalid, note};
use crate::hooks::{AssetsCtx, DevicesCtx, Hooks, StepEnd, StepStart};
use crate::residency::controller::{Address, Controller, DeviceIo as _, GraphNode, LayerState};
use crate::residency::io::DriverIo;
use crate::runtime_core::driver::{Driver, Handle, KernelParams};
use crate::{Failure, Result};

/// Rows in the injected counter table: one per parked layer.
const COUNTER_ROWS: usize = 64;

/// Allocation name the policy uses for the injected counter table.
const COUNTER_ALLOC: &str = "residency.counters";

/// The integrator the engine registers for this rank.
pub struct Residency {
    config: Arc<Config>,
    /// Directory the pack is served from.
    root: Option<PathBuf>,
    rank: usize,
    /// The transfers, created at the device point.
    io: Option<Arc<DriverIo>>,
    /// The plan the pack's layout implies.
    plan: Option<Plan>,
    /// Where every layer's live slot map sits.
    maps: Vec<(u64, u32)>,
    counters: Option<Counters>,
    /// The policy and its byte moves, built at the weights point.
    controller: Option<Controller>,
    /// The argument block of every injected counter node.
    params: Vec<Box<[u8; 24]>>,
    /// Plans committed, decode plans among them, and step ends that saw the rank idle.
    steps: u64,
    decodes: u64,
    idle: u64,
}

/// One plan for this rank.
struct Plan {
    layers: Vec<LayerState>,
    /// Bytes in one move.
    row_bytes: u64,
    /// File the policy keeps its traffic memory in.
    map_path: PathBuf,
}

/// The injected route-count accumulator.
struct Counters {
    driver: Arc<Driver>,
    module: Handle,
    table: u64,
    table_bytes: usize,
    /// The counter kernel the graph point launches behind every MoE node.
    function: Handle,
}

// SAFETY: the handles only name resources of the rank's context, and the rank that owns
// them serializes every use; nothing here dereferences them on its own.
unsafe impl Send for Counters {}

/// Build this rank's integrator from the layout the pack ships.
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
            controller: None,
            params: Vec::new(),
            steps: 0,
            decodes: 0,
            idle: 0,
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

    /// Position of a layer in the plan: also the row its counts land in.
    fn row_of(&self, layer: u32) -> Option<usize> {
        self.config
            .layers
            .iter()
            .position(|entry| entry.layer == layer)
    }

    /// Fail unless every place of the layout sits inside the allocation it names.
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
        self.plan = Some(Plan {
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

    /// Load the counter kernel and its zeroed table into this rank's context.
    ///
    /// # Safety
    /// The rank's context must be current and the driver table resolved.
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
        // Each rank owns its own table, so each writes its own files.
        let path = format!("{path}-r{}", self.rank);
        // Touch `<path>.go` to dump the table between replays.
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
                // SAFETY: the table belongs to this context for the process lifetime.
                let status = unsafe {
                    (driver.context_set)(context as *mut std::ffi::c_void);
                    (driver.context_sync)();
                    (driver.download)(bytes.as_mut_ptr().cast(), table, table_bytes)
                };
                let outcome = match status {
                    0 => {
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

/// First eight bytes of an argument, little endian.
fn word(bytes: &[u8]) -> u64 {
    let mut buffer = [0u8; 8];
    let take = bytes.len().min(8);
    buffer[..take].copy_from_slice(&bytes[..take]);
    u64::from_le_bytes(buffer)
}

/// Base of a flat MoE node's nine per-expert tables, when the node carries them.
fn table_run(words: &[u64]) -> Option<usize> {
    (0..words.len().saturating_sub(8)).find(|start| {
        (0..9).all(|index| words[start + index] == words[*start] + index as u64 * 3072)
    })
}

/// One MoE node of a captured graph, and what it contributes to the plan.
struct Reach<'a> {
    layer: u32,
    /// Base of the node's nine per-expert pointer tables.
    base: u64,
    /// The node's kernel: the counter reads its count vector when `counter` is set.
    kernel: &'a crate::hooks::KernelNode,
    /// First node of its layer in this graph, so this is where the counts are read.
    counter: bool,
}

/// Walk one graph's kernels and attribute every MoE node to a parked layer; only the
/// first node of a layer gets the counter.
fn reach<'a>(kernels: &'a [crate::hooks::KernelNode], maps: &[(u64, u32)]) -> Vec<Reach<'a>> {
    let mut current: Option<u32> = None;
    let mut counted: Vec<u32> = Vec::new();
    let mut out = Vec::new();
    for kernel in kernels {
        let words: Vec<u64> = kernel.parameters.iter().map(|bytes| word(bytes)).collect();
        if let Some(layer) = words.iter().find_map(|value| {
            maps.iter()
                .find(|(address, _)| address == value)
                .map(|(_, layer)| *layer)
        }) {
            current = Some(layer);
        }
        let Some(kind) = kind_of(&kernel.symbol) else {
            continue;
        };
        // Prefill says nothing about the experts decode needs: only decode batches are
        // counted.
        if kind == "pb" {
            continue;
        }
        let Some(start) = table_run(&words) else {
            continue;
        };
        let Some(layer) = current else {
            continue;
        };
        let counter = !counted.contains(&layer);
        if counter {
            counted.push(layer);
        }
        out.push(Reach {
            layer,
            base: words[start],
            kernel,
            counter,
        });
    }
    out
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

/// Insert the counter behind one MoE node, and in front of everything that node feeds.
///
/// # Safety
/// `template.handle` must be an editable graph of the current context, `moe` a position
/// in it, and `arguments` must outlive the graphs' instantiation.
unsafe fn inject(
    driver: &Driver,
    function: Handle,
    template: &crate::hooks::TemplateCtx<'_>,
    moe: usize,
    arguments: &[u8; 24],
    experts: u32,
) -> Result<()> {
    let mut values: [Handle; 4] = [
        arguments[0..8].as_ptr() as *mut std::ffi::c_void,
        arguments[8..16].as_ptr() as *mut std::ffi::c_void,
        arguments[16..20].as_ptr() as *mut std::ffi::c_void,
        arguments[20..24].as_ptr() as *mut std::ffi::c_void,
    ];
    let params = KernelParams {
        function,
        grid: [1, 1, 1],
        block: [experts, 1, 1],
        shared: 0,
        arguments: values.as_mut_ptr(),
        extra: std::ptr::null_mut(),
        kernel: std::ptr::null_mut(),
        context: std::ptr::null_mut(),
    };
    let mut node: Handle = std::ptr::null_mut();
    driver.check(
        "cuGraphAddKernelNode_v2 (residency counts)",
        unsafe { (driver.graph_kernel)(&mut node, template.handle, &template.nodes[moe], 1, &params) },
    )?;
    for &(from, to, annotation) in template.edges {
        if from as usize != moe {
            continue;
        }
        let destination = template.nodes[to as usize];
        let mut data = annotation;
        data[0] = 0;
        driver.check(
            "cuGraphAddDependencies_v2 (residency counts)",
            unsafe { (driver.graph_edges)(template.handle, &node, &destination, &data, 1) },
        )?;
    }
    Ok(())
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
        // The transfers also resolve the counter table this point owns.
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
        // Open the copy paths and size the landing rows from the layout.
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

    fn on_graphs_ready(&mut self, ctx: &mut crate::hooks::GraphsCtx<'_>) -> Result<()> {
        let Some(counters) = self.counters.as_ref() else {
            return Ok(());
        };
        if self.maps.is_empty() {
            return Ok(());
        }
        let (driver, function, table) =
            (counters.driver.clone(), counters.function, counters.table);
        let experts = self.experts();
        let experts_arg = u32::try_from(experts)
            .map_err(|_| invalid("residency: expert count out of range"))?;
        // One entry per plan layer, every graph's copy included.
        let mut tables: Vec<Vec<GraphNode>> = vec![Vec::new(); self.config.layers.len()];
        let (mut graphs, mut moe_total, mut injected) = (0usize, 0usize, 0usize);
        for template in ctx.templates {
            graphs += 1;
            let reach = reach(template.kernels, &self.maps);
            moe_total += reach.len();
            let mut here = 0usize;
            for node in &reach {
                let Some(row) = self.row_of(node.layer) else {
                    continue;
                };
                tables[row].push(GraphNode {
                    base: Address::at(node.base),
                    experts,
                });
                if !node.counter {
                    continue;
                }
                let argument = symbol::counts_argument(&node.kernel.symbol).ok_or_else(|| {
                    invalid(format!(
                        "residency: {} carries no count vector",
                        node.kernel.symbol
                    ))
                })?;
                let counts = node
                    .kernel
                    .parameters
                    .get(argument)
                    .map(|bytes| word(bytes))
                    .unwrap_or(0);
                if counts == 0 {
                    return Err(invalid(format!(
                        "residency: {} stores no count vector at argument {argument}",
                        node.kernel.symbol
                    )));
                }
                let row_arg = i32::try_from(node.layer)
                    .map_err(|_| invalid("residency: layer id out of range"))?;
                // The argument bytes outlive the call.
                let mut arguments = Box::new([0u8; 24]);
                arguments[0..8].copy_from_slice(&counts.to_le_bytes());
                arguments[8..16].copy_from_slice(&table.to_le_bytes());
                arguments[16..20].copy_from_slice(&row_arg.to_le_bytes());
                arguments[20..24].copy_from_slice(&experts_arg.to_le_bytes());
                self.params.push(arguments);
                let arguments = self.params.last().expect("just pushed");
                // SAFETY: the template is an editable graph of the rank whose context is
                // current, and the position is one the capture reported.
                unsafe {
                    inject(
                        &driver,
                        function,
                        template,
                        node.kernel.index,
                        arguments,
                        experts_arg,
                    )?;
                }
                here += 1;
                injected += 1;
            }
            note(format!(
                "on_graphs_ready: {}: {} MoE nodes, {here} counters",
                template.name,
                reach.len()
            ));
        }
        let Some(controller) = self.controller.as_mut() else {
            return Err(invalid("residency: graph point without a controller"));
        };
        controller.attach_tables(tables)?;
        note(format!(
            "on_graphs_ready: {graphs} graphs, {moe_total} MoE nodes, {injected} counters"
        ));
        Ok(())
    }

    fn on_step_start(&mut self, ctx: &StepStart<'_>) -> Result<()> {
        self.steps += 1;
        if matches!(
            ctx.kind,
            crate::execution::GraphKind::Decode | crate::execution::GraphKind::Speculative
        ) {
            self.decodes += 1;
        }
        Ok(())
    }

    fn on_step_end(&mut self, ctx: &StepEnd<'_>) -> Result<()> {
        let at = std::time::Instant::now();
        if ctx.idle {
            self.idle += 1;
        }
        let mut publish = false;
        let mut sampled = 0u128;
        if matches!(
            ctx.start.kind,
            crate::execution::GraphKind::Decode | crate::execution::GraphKind::Speculative
        ) {
            publish = self
                .controller
                .as_mut()
                .is_some_and(|controller| controller.decode_step());
            if publish {
                let sample = std::time::Instant::now();
                if let (Some(io), Some(controller)) = (self.io.clone(), self.controller.as_mut()) {
                    controller.sample(io.as_ref(), ctx.start.stream)?;
                }
                sampled = sample.elapsed().as_nanos();
            }
        }
        if publish {
            let spent = at.elapsed().as_nanos();
            note(format!(
                "publish: on_step_end {:.1} µs, of it sample {:.1} µs, {} rows",
                spent as f64 / 1e3,
                sampled as f64 / 1e3,
                ctx.rows,
            ));
        }
        if self.steps % 200 == 0 {
            note(format!(
                "steps: {} started, {} decode, {} idle ends, {} rows",
                self.steps, self.decodes, self.idle, ctx.rows
            ));
        }
        Ok(())
    }

    fn on_shutdown(&mut self) {
        if self.steps != 0 {
            note(format!(
                "steps: {} started, {} decode, {} idle ends",
                self.steps, self.decodes, self.idle
            ));
        }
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
