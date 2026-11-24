// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Name-addressed device IO for the residency controller.
//!
//! The controller speaks in allocation names exactly as the pack does
//! (`mixed-3-761266176`, `device-116`); resolving those names to addresses and
//! moving bytes is this module's job. Every transfer runs between replays, so a
//! replay can never observe a half-moved slot.
//!
//! Transfers stage through one pinned host buffer: `cuMemcpyDtoH`/`HtoD` against
//! pageable memory costs an extra staging copy and fence, which dominated a
//! 2.2 MB row move. Both copies are blocking calls, so no explicit context
//! synchronisation is needed between them.

use std::collections::HashMap;
use std::ptr::null_mut;
use std::sync::{Arc, Mutex};

use crate::Result;
use crate::residency::controller::{DeviceIo, RowSwap};
use crate::runtime_core::driver::{Driver, Handle};

/// Device memory larger than this never goes through the pinned staging buffer.
/// One bank row is 2.2 MB and an exchange holds two of them, so the buffer is
/// split in halves that each fit a row.
const STAGING_BYTES: usize = 16 << 20;

struct Pinned {
    driver: Arc<Driver>,
    ptr: *mut std::ffi::c_void,
    nbytes: usize,
}

// SAFETY: the buffer is owned exclusively by this process and only touched while
// holding the mutex that guards it.
unsafe impl Send for Pinned {}

impl Drop for Pinned {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from cuMemHostAlloc and is freed exactly once.
        unsafe { (self.driver.host_free)(self.ptr) };
    }
}

/// Resolves allocation names and copies against the owning CUDA context.
pub struct DriverIo {
    driver: Arc<Driver>,
    /// Context handle as an integer so the IO stays `Send + Sync`; every transfer
    /// binds it before touching memory.
    context: usize,
    allocs: HashMap<String, (u64, usize)>,
    staging: Mutex<Pinned>,
}

impl DriverIo {
    pub fn new(
        driver: Arc<Driver>,
        context: Handle,
        allocs: HashMap<String, (u64, usize)>,
    ) -> Result<Self> {
        let mut ptr = null_mut();
        driver.check("cuMemHostAlloc(residency staging)", unsafe {
            (driver.host_allocate)(&mut ptr, STAGING_BYTES, 0)
        })?;
        Ok(Self {
            driver: Arc::clone(&driver),
            context: context as usize,
            allocs,
            staging: Mutex::new(Pinned {
                driver,
                ptr: ptr.cast(),
                nbytes: STAGING_BYTES,
            }),
        })
    }

    fn locate(&self, alloc: &str, offset: usize, len: usize) -> Result<u64> {
        let Some(&(address, nbytes)) = self.allocs.get(alloc) else {
            return Err(invalid(format!("residency io: unknown allocation {alloc}")));
        };
        if offset + len > nbytes {
            return Err(invalid(format!("residency io: {len} B past {alloc}")));
        }
        Ok(address + offset as u64)
    }

    fn bind(&self) -> Result<()> {
        self.driver.check(
            "cuCtxSetCurrent",
            unsafe { (self.driver.context_set)(self.context as *mut std::ffi::c_void) },
        )
    }
}

impl DeviceIo for DriverIo {
    fn read(&self, alloc: &str, offset: usize, bytes: &mut [u8]) -> Result<()> {
        let address = self.locate(alloc, offset, bytes.len())?;
        self.bind()?;
        let staging = self
            .staging
            .lock()
            .map_err(|_| invalid("residency io: staging poisoned"))?;
        // SAFETY: both ranges are owned by this process; the destination is the
        // pinned buffer or, when the read is larger, pageable memory.
        unsafe {
            let target = if bytes.len() <= staging.nbytes {
                staging.ptr
            } else {
                bytes.as_mut_ptr().cast()
            };
            self.driver.check(
                "cuMemcpyDtoH_v2 (residency)",
                (self.driver.download)(target, address, bytes.len()),
            )?;
            if bytes.len() <= staging.nbytes {
                std::ptr::copy_nonoverlapping(target.cast::<u8>(), bytes.as_mut_ptr(), bytes.len());
            }
        }
        Ok(())
    }

    fn write(&self, alloc: &str, offset: usize, bytes: &[u8]) -> Result<()> {
        let address = self.locate(alloc, offset, bytes.len())?;
        self.bind()?;
        let staging = self
            .staging
            .lock()
            .map_err(|_| invalid("residency io: staging poisoned"))?;
        // SAFETY: as above; residency runs only between replays.
        unsafe {
            let source = if bytes.len() <= staging.nbytes {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    staging.ptr.cast::<u8>(),
                    bytes.len(),
                );
                staging.ptr as *const std::ffi::c_void
            } else {
                bytes.as_ptr().cast()
            };
            self.driver.check(
                "cuMemcpyHtoD_v2 (residency)",
                (self.driver.upload)(address, source, bytes.len()),
            )?;
        }
        Ok(())
    }

    fn size(&self, alloc: &str) -> Option<usize> {
        self.allocs.get(alloc).map(|(_, nbytes)| *nbytes)
    }

    fn exchange_rows(&self, rows: &[RowSwap<'_>]) -> Result<()> {
        self.bind()?;
        let staging = self
            .staging
            .lock()
            .map_err(|_| invalid("residency io: staging poisoned"))?;
        let half = staging.nbytes / 2;
        let mut heap = Vec::new();
        for row in rows {
            let from_a = self.locate(row.alloc, row.from_a, row.len)?;
            let from_b = self.locate(row.alloc, row.from_b, row.len)?;
            // Two rows of one table travel together: the pinned buffer is split in
            // halves, and only a row larger than a half falls back to pageable memory.
            let (left, right): (*mut u8, *mut u8) = if row.len <= half {
                let left = staging.ptr.cast::<u8>();
                // SAFETY: `right` stays inside the single pinned allocation.
                (left, unsafe { left.add(half) })
            } else {
                heap = vec![0u8; row.len * 2];
                let base = heap.as_mut_ptr();
                // SAFETY: `heap` holds two rows of `row.len` bytes.
                (base, unsafe { base.add(row.len) })
            };
            // SAFETY: every range is owned by this process; the copies are blocking.
            unsafe {
                self.driver.check(
                    "cuMemcpyDtoH_v2 (residency)",
                    (self.driver.download)(left.cast(), from_a, row.len),
                )?;
                self.driver.check(
                    "cuMemcpyDtoH_v2 (residency)",
                    (self.driver.download)(right.cast(), from_b, row.len),
                )?;
                self.driver.check(
                    "cuMemcpyHtoD_v2 (residency)",
                    (self.driver.upload)(from_a, right.cast(), row.len),
                )?;
                self.driver.check(
                    "cuMemcpyHtoD_v2 (residency)",
                    (self.driver.upload)(from_b, left.cast(), row.len),
                )?;
                if rows.first().is_some_and(|first| std::ptr::eq(first.alloc, row.alloc)
                    && first.from_a == row.from_a)
                {
                    // One row per move is read back and compared: a wrong offset or a
                    // stale slot shows up in the first table, and checking all nine
                    // would double the traffic of every move.
                    self.driver.check(
                        "cuMemcpyDtoH_v2 (residency verify)",
                        (self.driver.download)(left.cast(), from_a, row.len),
                    )?;
                    if std::slice::from_raw_parts(left, row.len)
                        != std::slice::from_raw_parts(right, row.len)
                    {
                        return Err(invalid(format!(
                            "{} row {} did not take slot {}'s bytes",
                            row.alloc, row.from_a, row.from_b
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

fn invalid(message: impl Into<String>) -> crate::Error {
    crate::Error::from(message.into())
}
