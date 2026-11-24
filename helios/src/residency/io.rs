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

/// One device row used to rotate two rows, so a swap never leaves the device.
struct Scratch {
    driver: Arc<Driver>,
    address: u64,
    nbytes: usize,
}

// SAFETY: the address is a plain device pointer owned by this process.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        // SAFETY: `address` came from cuMemAlloc and is freed exactly once.
        unsafe { (self.driver.free)(self.address) };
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
    /// Allocated on the first exchange: a row copy through host memory was the only
    /// path that touched the device from the host side, and it cost decode throughput
    /// long after the move finished.
    scratch: Mutex<Option<Scratch>>,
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
            scratch: Mutex::new(None),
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

    fn swap_expert_pointers(&self, tables: &[u64], expert_a: u32, expert_b: u32) -> Result<()> {
        if tables.is_empty() {
            return Ok(());
        }
        self.bind()?;
        // The nine tables of one graph are contiguous (3072 bytes apart, 384 entries each),
        // so one read and one write cover all of them; touching them entry by entry meant 36
        // driver calls per move, which cost more than the row copies themselves.
        let base = *tables.first().unwrap_or(&0);
        let span = *tables.last().unwrap_or(&base) + 3072 - base;
        let mut block = vec![0u8; span as usize];
        // SAFETY: the span covers exactly the tables the caller handed over, which the graph
        // itself dereferences, so it is mapped and writable in this context.
        unsafe {
            self.driver.check(
                "cuMemcpyDtoH_v2 (residency pointers)",
                (self.driver.download)(block.as_mut_ptr().cast(), base, span as usize),
            )?;
        }
        swap_table_entries(&mut block, base, tables, expert_a, expert_b)?;
        // SAFETY: as above; residency runs only between replays.
        unsafe {
            self.driver.check(
                "cuMemcpyHtoD_v2 (residency pointers)",
                (self.driver.upload)(base, block.as_ptr().cast(), span as usize),
            )?;
        }
        Ok(())
    }

    fn exchange_rows(&self, rows: &[RowSwap<'_>]) -> Result<()> {
        self.bind()?;
        let largest = rows.iter().map(|row| row.len).max().unwrap_or(0);
        if largest == 0 {
            return Ok(());
        }
        let mut scratch = self
            .scratch
            .lock()
            .map_err(|_| invalid("residency io: scratch poisoned"))?;
        if scratch.as_ref().is_none_or(|held| held.nbytes < largest) {
            // Replacing the scratch frees the old one, which is a device free, so do it
            // only when a row outgrows what is held.
            *scratch = None;
            let mut address = 0u64;
            let nbytes = largest.next_power_of_two();
            self.driver.check("cuMemAlloc(residency scratch)", unsafe {
                (self.driver.allocate)(&mut address, nbytes)
            })?;
            *scratch = Some(Scratch {
                driver: Arc::clone(&self.driver),
                address,
                nbytes,
            });
        }
        let scratch_address = scratch.as_ref().map(|held| held.address).unwrap_or(0);
        let staging = self
            .staging
            .lock()
            .map_err(|_| invalid("residency io: staging poisoned"))?;
        for row in rows {
            let from_a = self.locate(row.alloc, row.from_a, row.len)?;
            let from_b = self.locate(row.alloc, row.from_b, row.len)?;
            // One device row rotates the pair: b -> scratch, a -> b, scratch -> a. Nothing
            // visits host memory, so a move cannot disturb how the rows are backed.
            //
            // SAFETY: every range belongs to this context and residency runs only between
            // replays, so no kernel is reading the rows mid-rotation.
            unsafe {
                for (to, from) in [
                    (scratch_address, from_b),
                    (from_b, from_a),
                    (from_a, scratch_address),
                ] {
                    self.driver.check(
                        "cuMemcpyDtoD_v2 (residency)",
                        (self.driver.copy_device)(to, from, row.len),
                    )?;
                }
                if rows.first().is_some_and(|first| std::ptr::eq(first.alloc, row.alloc)
                    && first.from_a == row.from_a)
                {
                    // The row that landed in `from_a` must equal the scratch copy it came
                    // from: a wrong offset or a stale slot shows up here, on the first
                    // table only, because checking all nine would double the traffic of
                    // every move.
                    self.driver.check(
                        "cuMemcpyDtoH_v2 (residency verify)",
                        (self.driver.download)(staging.ptr.cast(), from_a, row.len),
                    )?;
                    let half = staging.nbytes / 2;
                    if row.len <= half {
                        self.driver.check(
                            "cuMemcpyDtoH_v2 (residency verify)",
                            (self.driver.download)(
                                staging.ptr.cast::<u8>().add(half).cast(),
                                scratch_address,
                                row.len,
                            ),
                        )?;
                        let arrived = std::slice::from_raw_parts(staging.ptr.cast::<u8>(), row.len);
                        let expected = std::slice::from_raw_parts(
                            staging.ptr.cast::<u8>().add(half),
                            row.len,
                        );
                        if arrived != expected {
                            return Err(invalid(format!(
                                "residency io: {} row {} did not arrive",
                                row.alloc, row.from_a
                            )));
                        }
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

/// Exchange one expert pair's entries in every table of a contiguous run.
///
/// `base` is the address `block` starts at, so a table's slice is found by its own address
/// minus `base`. Pure so a test proves the exchange without a device.
pub(crate) fn swap_table_entries(
    block: &mut [u8],
    base: u64,
    tables: &[u64],
    expert_a: u32,
    expert_b: u32,
) -> Result<()> {
    for &table in tables {
        let at = (table - base) as usize;
        let (start_a, start_b) = (at + expert_a as usize * 8, at + expert_b as usize * 8);
        if start_b + 8 > block.len() {
            return Err(invalid("residency io: pointer table too short"));
        }
        let a: [u8; 8] = block[start_a..start_a + 8].try_into().expect("eight bytes");
        let b: [u8; 8] = block[start_b..start_b + 8].try_into().expect("eight bytes");
        block[start_a..start_a + 8].copy_from_slice(&b);
        block[start_b..start_b + 8].copy_from_slice(&a);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_table_of_the_run_follows_the_pair() {
        // Nine tables of four entries; an entry holds its expert plus a per-table tag, so a
        // swap that misses a table or moves the wrong entry shows up immediately.
        let tables: Vec<u64> = (0..9).map(|table| table as u64 * 3072).collect();
        let mut block = vec![0u8; 9 * 3072];
        for table in 0..9usize {
            for expert in 0..4u64 {
                let at = table * 3072 + expert as usize * 8;
                block[at..at + 8].copy_from_slice(&(expert + table as u64 * 100).to_le_bytes());
            }
        }
        swap_table_entries(&mut block, 0, &tables, 1, 3).unwrap();
        for table in 0..9usize {
            let read = |expert: usize| {
                let at = table * 3072 + expert * 8;
                u64::from_le_bytes(block[at..at + 8].try_into().unwrap())
            };
            assert_eq!(read(1), 3 + table as u64 * 100, "table {table} entry 1");
            assert_eq!(read(3), 1 + table as u64 * 100, "table {table} entry 3");
            assert_eq!(read(0), table as u64 * 100, "table {table} entry 0 untouched");
            assert_eq!(read(2), 2 + table as u64 * 100, "table {table} entry 2 untouched");
        }
    }
}
