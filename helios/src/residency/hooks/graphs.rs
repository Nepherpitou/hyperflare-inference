/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The graph point: attach the per-slot pointer tables and inject the counter.

use super::Residency;
use crate::hooks::GraphsCtx;
use crate::residency::controller::{Address, GraphNode};
use crate::residency::invalid;
use crate::residency::note;
use crate::residency::symbol;
use crate::runtime_core::driver::{Driver, Handle, KernelParams};
use crate::Result;

impl Residency {
    /// Read every template's MoE nodes, hand the pointer tables to the controller and put
    /// the counter behind each layer's first node.
    pub(super) fn graphs_ready(&mut self, ctx: &mut GraphsCtx<'_>) -> Result<()> {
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
}

/// First eight bytes of an argument, little endian.
fn word(bytes: &[u8]) -> u64 {
    let mut buffer = [0u8; 8];
    let take = bytes.len().min(8);
    buffer[..take].copy_from_slice(&bytes[..take]);
    u64::from_le_bytes(buffer)
}

/// Base of a flat MoE node's nine per-slot tables, when the node carries them.
fn table_run(words: &[u64]) -> Option<usize> {
    (0..words.len().saturating_sub(8)).find(|start| {
        (0..9).all(|index| words[start + index] == words[*start] + index as u64 * 3072)
    })
}

/// One MoE node of a captured graph, and what it contributes to the plan.
pub(super) struct Reach<'a> {
    pub(super) layer: u32,
    /// Base of the node's nine per-slot pointer tables.
    pub(super) base: u64,
    /// The node's kernel: the counter reads its count vector when `counter` is set.
    pub(super) kernel: &'a crate::hooks::KernelNode,
    /// First node of its layer in this graph, so this is where the counts are read.
    pub(super) counter: bool,
}

/// Walk one graph's kernels and attribute every MoE node to a parked layer; only the
/// first node of a layer gets the counter.
pub(super) fn reach<'a>(kernels: &'a [crate::hooks::KernelNode], maps: &[(u64, u32)]) -> Vec<Reach<'a>> {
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
