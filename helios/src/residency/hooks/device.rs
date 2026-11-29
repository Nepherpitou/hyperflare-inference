/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The device point: the counter kernel, its table, and the transfer paths.

use std::sync::Arc;

use super::{Counters, Residency, COUNTER_ALLOC};
use crate::hooks::DevicesCtx;
use crate::residency::controller::DeviceIo as _;
use crate::residency::io::DriverIo;
use crate::residency::note;
use crate::Result;

/// Rows in the injected counter table: one per parked layer.
const COUNTER_ROWS: usize = 64;

impl Residency {
    /// Create the rank's transfer paths and size its landing rows.
    pub(super) fn devices_ready(&mut self, ctx: &DevicesCtx<'_>) -> Result<()> {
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
            allocations,
        )?);
        // Size the landing rows from the layout.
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
        Ok(Counters {
            driver: driver.clone(),
            module,
            table,
            table_bytes,
            function,
        })
    }
}
