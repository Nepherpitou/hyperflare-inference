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
use crate::residency::controller::{Address, Copy, DeviceIo, GraphNode, Region, Rows, Span};
use crate::runtime_core::driver::{Driver, Handle};

/// Device memory larger than this never goes through the pinned staging buffer.
/// One bank row is 2.2 MB and an exchange holds two of them, so the buffer is
/// split in halves that each fit a row.
const STAGING_BYTES: usize = 16 << 20;

/// The pinned staging arena: one buffer, addressed from both sides.
///
/// `cuMemHostAlloc` returns host bytes and `cuMemHostGetDevicePointer_v2` returns the
/// device address of those same bytes, so a batched copy fills the arena through
/// `device` and the host reads the result through `host`.
///
/// The arena holds one transfer at a time: its contents are valid only until the next
/// `read`, `write`, `read_entries` or `write_entries`. Those calls therefore have to be
/// serialized by the caller — `Binding` does it with the mutex around its controller —
/// which is also what makes the device writes into a shared buffer sound.
struct Staging {
    driver: Arc<Driver>,
    host: *mut std::ffi::c_void,
    /// Device address of the same bytes.
    device: u64,
    nbytes: usize,
}

// SAFETY: the addresses are immutable after construction and the bytes are one arena
// the serialized controller owns.
unsafe impl Send for Staging {}
// SAFETY: as above; concurrent use of the arena is excluded by the caller's lock.
unsafe impl Sync for Staging {}

impl Drop for Staging {
    fn drop(&mut self) {
        // SAFETY: `host` came from cuMemHostAlloc and is freed exactly once.
        unsafe { (self.driver.host_free)(self.host) };
    }
}

/// A landing row in pinned host memory: the device is full to the last megabyte, and
/// the copy onto a row nothing addresses is exactly what has to stay off the step. The
/// host allocation is device-addressable, so the pointer tables do not care where it is.
struct Landing {
    driver: Arc<Driver>,
    host: *mut std::ffi::c_void,
    address: u64,
    nbytes: usize,
}

impl Landing {
    fn nbytes(&self) -> usize {
        self.nbytes
    }
}

// SAFETY: the buffer is owned exclusively by this process and freed exactly once.
unsafe impl Send for Landing {}

impl Drop for Landing {
    fn drop(&mut self) {
        // SAFETY: `host` came from cuMemHostAlloc and is freed exactly once.
        unsafe { (self.driver.host_free)(self.host) };
    }
}

/// Resolves allocation names and copies against the owning CUDA context.
pub struct DriverIo {
    driver: Arc<Driver>,
    /// Context handle as an integer so the IO stays `Send + Sync`; every transfer
    /// binds it before touching memory.
    context: usize,
    /// Device the context belongs to, so the copy stream binds to the right one.
    device: i32,
    /// Allocation name -> (device address, bytes), complete when the device point runs.
    allocs: HashMap<String, (u64, usize)>,
    staging: Staging,
    /// Copies queued for the next publish: they run on this stream while replays
    /// continue, so a move costs the step nothing but the flip that publishes it.
    stream: Mutex<Option<crate::cuda::Stream>>,
    /// Pointer-table transfers ride their own stream. They have to wait for their own
    /// copy to land before the host decodes it, and that wait must not cover the row
    /// copies queued on `stream`: a synchronize there would serialize the tick behind
    /// the very transfers it is supposed to hide.
    tables: Mutex<Option<crate::cuda::Stream>>,
    /// One landing row per layer, in pinned host memory: the pack leaves no device row
    /// to spare, and this row only has to be unread, not fast.
    landings: Mutex<HashMap<u64, Landing>>,
}

impl DriverIo {
    pub fn new(
        driver: Arc<Driver>,
        context: Handle,
        device: i32,
        allocs: HashMap<String, (u64, usize)>,
    ) -> Result<Self> {
        let mut ptr = null_mut();
        // CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP: the buffer is both a host
        // read target and a device address a batched copy can write into.
        driver.check("cuMemHostAlloc(residency staging)", unsafe {
            (driver.host_allocate)(&mut ptr, STAGING_BYTES, 0x03)
        })?;
        let mut arena = 0u64;
        if let Err(error) = driver.check("cuMemHostGetDevicePointer_v2 (residency staging)", unsafe {
            (driver.host_device)(&mut arena, ptr, 0)
        }) {
            // SAFETY: the allocation is not handed to anyone yet.
            unsafe { (driver.host_free)(ptr) };
            return Err(error);
        }
        Ok(Self {
            driver: Arc::clone(&driver),
            context: context as usize,
            device,
            allocs,
            staging: Staging {
                driver,
                host: ptr.cast(),
                device: arena,
                nbytes: STAGING_BYTES,
            },
            stream: Mutex::new(None),
            tables: Mutex::new(None),
            landings: Mutex::new(HashMap::new()),
        })
    }

    fn locate(&self, at: Region<'_>, len: usize) -> Result<Address> {
        let Some(&(address, nbytes)) = self.allocs.get(at.alloc) else {
            return Err(invalid(format!(
                "residency io: unknown allocation {}",
                at.alloc
            )));
        };
        if at.at + len > nbytes {
            return Err(invalid(format!(
                "residency io: {len} B past {}",
                at.alloc
            )));
        }
        Ok(Address::at(address + at.at as u64))
    }

    fn bind(&self) -> Result<()> {
        self.driver.check(
            "cuCtxSetCurrent",
            unsafe { (self.driver.context_set)(self.context as *mut std::ffi::c_void) },
        )
    }
}

impl DriverIo {
    /// The copy stream, created on first use. A non-blocking stream keeps the copies
    /// off the context's default stream, so a replay that is already queued does not
    /// order itself behind them.
    fn stream(&self) -> Result<std::sync::MutexGuard<'_, Option<crate::cuda::Stream>>> {
        let mut held = self
            .stream
            .lock()
            .map_err(|_| invalid("residency io: stream poisoned"))?;
        if held.is_none() {
            *held = Some(crate::cuda::Stream::open(self.context, self.device)?);
        }
        Ok(held)
    }

    /// The stream the nine pointer tables travel on, separate from the row copies.
    fn tables_stream(&self) -> Result<std::sync::MutexGuard<'_, Option<crate::cuda::Stream>>> {
        let mut held = self
            .tables
            .lock()
            .map_err(|_| invalid("residency io: table stream poisoned"))?;
        if held.is_none() {
            *held = Some(crate::cuda::Stream::open(self.context, self.device)?);
        }
        Ok(held)
    }

}

impl DeviceIo for DriverIo {
    fn warm(&self) -> Result<()> {
        // Both streams open on first use; opening them here keeps that out of the step
        // that first moves a row.
        let _copies = self.stream()?;
        let _tables = self.tables_stream()?;
        Ok(())
    }

    fn landing(&self, key: u64, nbytes: usize) -> Result<Span> {
        let nbytes = nbytes.max(1);
        {
            let held = self
                .landings
                .lock()
                .map_err(|_| invalid("residency io: landings poisoned"))?;
            if let Some(row) = held.get(&key) {
                if row.address != 0 && row.nbytes() >= nbytes {
                    return Ok(Span::new(Address::at(row.address), nbytes));
                }
            }
        }
        let mut host = null_mut();
        self.bind()?;
        // CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP: the row must be visible to
        // the kernels through a device pointer, because that is what a pointer entry holds.
        // SAFETY: the allocation is owned here and freed by `Landing::drop`.
        self.driver.check("cuMemHostAlloc(residency landing)", unsafe {
            (self.driver.host_allocate)(&mut host, nbytes, 0x03)
        })?;
        let mut address = 0u64;
        // SAFETY: `host` is a live pinned allocation of this context.
        if let Err(error) = self.driver.check("cuMemHostGetDevicePointer_v2 (residency)", unsafe {
            (self.driver.host_device)(&mut address, host, 0)
        }) {
            // SAFETY: the allocation is not handed to anyone yet.
            unsafe { (self.driver.host_free)(host) };
            return Err(error);
        }
        let mut held = self
            .landings
            .lock()
            .map_err(|_| invalid("residency io: landings poisoned"))?;
        held.insert(
            key,
            Landing {
                driver: Arc::clone(&self.driver),
                host,
                address,
                nbytes,
            },
        );
        Ok(Span::new(Address::at(address), nbytes))
    }

    fn copy_rows_async(&self, copies: &[Copy]) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        // One driver call for the whole tick: the price of a batch grows with the
        // entries, not with the calls, so thirty-seven rows cost one round trip instead
        // of thirty-seven.
        let sources: Vec<u64> = copies.iter().map(|copy| copy.from.at.raw()).collect();
        let destinations: Vec<u64> = copies.iter().map(|copy| copy.to.at.raw()).collect();
        let sizes: Vec<usize> = copies.iter().map(|copy| copy.from.len).collect();
        let held = self.stream()?;
        let stream = held
            .as_ref()
            .ok_or_else(|| invalid("residency io: no copy stream"))?;
        // SAFETY: both ranges belong to this context and stay alive until the flush:
        // the caller keeps the landing and the host row reserved.
        unsafe { stream.copy_batch(&destinations, &sources, &sizes) }
    }

    fn flush_copies(&self) -> Result<()> {
        let held = self
            .stream
            .lock()
            .map_err(|_| invalid("residency io: stream poisoned"))?;
        match held.as_ref() {
            Some(stream) => stream.synchronize(),
            None => Ok(()),
        }
    }

    fn read_entries(&self, nodes: &[GraphNode]) -> Result<Vec<Rows>> {
        if nodes.is_empty() {
            return Ok(Vec::new());
        }
        // Every node goes into the staging arena, which is device-addressable: one
        // batched copy fills it and the host then reads the same bytes.
        let mut sources = Vec::with_capacity(nodes.len());
        let mut destinations = Vec::with_capacity(nodes.len());
        let mut sizes = Vec::with_capacity(nodes.len());
        let mut spans = Vec::with_capacity(nodes.len());
        let mut at = 0usize;
        for node in nodes {
            let span = node.len_bytes();
            if at + span > STAGING_BYTES {
                return Err(invalid(format!(
                    "residency io: pointer nodes need {} B, the arena holds {STAGING_BYTES}",
                    at + span
                )));
            }
            sources.push(node.base.raw());
            destinations.push(self.staging.device + at as u64);
            sizes.push(span);
            spans.push(span);
            at += span;
        }
        {
            let held = self.tables_stream()?;
            let stream = held
                .as_ref()
                .ok_or_else(|| invalid("residency io: no table stream"))?;
            // SAFETY: the arena holds every span, and the tables stay alive in this context.
            unsafe { stream.copy_batch(&destinations, &sources, &sizes)? };
            // Only this batch is on the stream, so the wait covers the read and nothing
            // the row copies queued on the other stream are still doing.
            stream.synchronize()?;
        }
        // SAFETY: the arena is this process's pinned buffer, filled by the batch just now.
        let arena = unsafe { std::slice::from_raw_parts(self.staging.host.cast::<u8>(), at) };
        let mut out = Vec::with_capacity(nodes.len());
        let mut offset = 0;
        for (node, span) in nodes.iter().zip(spans) {
            let flat: Vec<u64> = arena[offset..offset + span]
                .chunks_exact(8)
                .map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap()))
                .collect();
            out.push(Rows::from_block_major(&flat, node.experts)?);
            offset += span;
        }
        Ok(out)
    }

    fn write_entries(&self, runs: &[(GraphNode, &Rows)]) -> Result<()> {
        if runs.is_empty() {
            return Ok(());
        }
        let mut destinations = Vec::with_capacity(runs.len());
        let mut sources = Vec::with_capacity(runs.len());
        let mut sizes = Vec::with_capacity(runs.len());
        let mut at = 0usize;
        for (node, rows) in runs {
            let span = node.len_bytes();
            if rows.len() != node.experts {
                return Err(invalid(format!(
                    "residency io: {} pointer rows for {} experts",
                    rows.len(),
                    node.experts
                )));
            }
            if at + span > STAGING_BYTES {
                return Err(invalid(format!(
                    "residency io: pointer nodes need {} B, the arena holds {STAGING_BYTES}",
                    at + span
                )));
            }
            let mut raw = Vec::with_capacity(span);
            for value in rows.to_block_major() {
                raw.extend_from_slice(&value.to_le_bytes());
            }
            // SAFETY: the arena has `span` bytes left at `at`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    raw.as_ptr(),
                    self.staging.host.cast::<u8>().add(at),
                    span,
                );
            }
            destinations.push(node.base.raw());
            sources.push(self.staging.device + at as u64);
            sizes.push(span);
            at += span;
        }
        let held = self.tables_stream()?;
        let stream = held
            .as_ref()
            .ok_or_else(|| invalid("residency io: no table stream"))?;
        // SAFETY: the arena holds every span until the copy lands.
        unsafe { stream.copy_batch(&destinations, &sources, &sizes)? };
        // The next step's kernels dereference these tables, so the writes land in the
        // tick; the wait covers this table batch only.
        stream.synchronize()
    }

    fn write_maps(&self, maps: &[(Region<'_>, &[u8])]) -> Result<()> {
        if maps.is_empty() {
            return Ok(());
        }
        let mut targets = Vec::with_capacity(maps.len());
        let mut sources = Vec::with_capacity(maps.len());
        let mut sizes = Vec::with_capacity(maps.len());
        let mut spans = Vec::with_capacity(maps.len());
        let mut at = 0usize;
        for (region, bytes) in maps {
            let address = self.locate(*region, bytes.len())?;
            if at + bytes.len() > STAGING_BYTES {
                return Err(invalid(format!(
                    "residency io: slot maps need {} B, the arena holds {STAGING_BYTES}",
                    at + bytes.len()
                )));
            }
            // SAFETY: the arena has room for these bytes at `at`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.staging.host.cast::<u8>().add(at),
                    bytes.len(),
                );
            }
            targets.push(address.raw());
            sources.push(self.staging.device + at as u64);
            sizes.push(bytes.len());
            spans.push((at, bytes.len()));
            at += bytes.len();
        }
        {
            let held = self.tables_stream()?;
            let stream = held
                .as_ref()
                .ok_or_else(|| invalid("residency io: no table stream"))?;
            // SAFETY: the arena holds every map until the copy lands.
            unsafe { stream.copy_batch(&targets, &sources, &sizes)? };
            stream.synchronize()?;
            // Read every map back into the same arena slots: the device must hold exactly
            // the permutation the plan published.
            let destinations: Vec<u64> = sources.clone();
            let origins: Vec<u64> = targets.clone();
            // SAFETY: the destinations are the arena slots the writes came from.
            unsafe { stream.copy_batch(&destinations, &origins, &sizes)? };
            stream.synchronize()?;
        }
        // SAFETY: the arena holds `at` bytes, filled by the batch just now.
        let arena = unsafe { std::slice::from_raw_parts(self.staging.host.cast::<u8>(), at) };
        for ((offset, len), (region, bytes)) in spans.iter().zip(maps) {
            if &arena[*offset..*offset + *len] != *bytes {
                return Err(invalid(format!(
                    "residency io: slot map at {} +{} did not read back",
                    region.alloc, region.at
                )));
            }
        }
        Ok(())
    }

    fn read(&self, at: Region<'_>, bytes: &mut [u8]) -> Result<()> {
        let address = self.locate(at, bytes.len())?;
        self.bind()?;
        // SAFETY: both ranges are owned by this process; the destination is the
        // pinned buffer or, when the read is larger, pageable memory.
        unsafe {
            let staged = bytes.len() <= self.staging.nbytes;
            let target = if staged {
                self.staging.host
            } else {
                bytes.as_mut_ptr().cast()
            };
            self.driver.check(
                "cuMemcpyDtoH_v2 (residency)",
                (self.driver.download)(target, address.raw(), bytes.len()),
            )?;
            if staged {
                std::ptr::copy_nonoverlapping(target.cast::<u8>(), bytes.as_mut_ptr(), bytes.len());
            }
        }
        Ok(())
    }

    fn write(&self, at: Region<'_>, bytes: &[u8]) -> Result<()> {
        let address = self.locate(at, bytes.len())?;
        self.bind()?;
        // SAFETY: as above; residency runs only between replays.
        unsafe {
            let source = if bytes.len() <= self.staging.nbytes {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.staging.host.cast::<u8>(),
                    bytes.len(),
                );
                self.staging.host as *const std::ffi::c_void
            } else {
                bytes.as_ptr().cast()
            };
            self.driver.check(
                "cuMemcpyHtoD_v2 (residency)",
                (self.driver.upload)(address.raw(), source, bytes.len()),
            )?;
        }
        Ok(())
    }

    fn zero(&self, at: Region<'_>, len: usize) -> Result<()> {
        let address = self.locate(at, len)?;
        self.bind()?;
        // SAFETY: the range belongs to this context, like every other residency access.
        self.driver.check("cuMemsetD8_v2 (residency counts)", unsafe {
            (self.driver.zero)(address.raw(), 0, len)
        })
    }

}

fn invalid(message: impl Into<String>) -> crate::Error {
    crate::Error::from(message.into())
}


