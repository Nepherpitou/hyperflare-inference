// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Name-addressed device IO for the residency controller: transfers stage through one
//! pinned host buffer.

use std::collections::HashMap;
use std::ptr::null_mut;
use std::sync::{Arc, Mutex};

use crate::Result;
use crate::residency::controller::{Address, Copy, DeviceIo, GraphNode, Region, Rows, Span};
use crate::runtime_core::driver::{Driver, Handle};

/// Transfers larger than this skip the staging buffer.
const STAGING_BYTES: usize = 16 << 20;

/// The pinned staging arena: one buffer, addressed from both sides, holding one transfer
/// at a time.
struct Staging {
    driver: Arc<Driver>,
    host: *mut std::ffi::c_void,
    /// Device address of the same bytes.
    device: u64,
    nbytes: usize,
}

// SAFETY: the addresses are immutable after construction and the caller serializes use.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

impl Drop for Staging {
    fn drop(&mut self) {
        // SAFETY: `host` came from cuMemHostAlloc and is freed exactly once.
        unsafe { (self.driver.host_free)(self.host) };
    }
}

/// A landing row in pinned host memory.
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

/// `cuEventQuery`'s "not yet reached" status.
const CUDA_ERROR_NOT_READY: std::ffi::c_int = 600;

/// One counter snapshot: pinned host bytes and the event that guards their landing.
struct Snapshot {
    driver: Arc<Driver>,
    host: Handle,
    /// Device alias of `host`.
    device: u64,
    event: Handle,
    nbytes: usize,
}

impl Snapshot {
    /// Allocate `nbytes` of pinned, device-visible host memory and the event that gates it.
    fn new(driver: &Arc<Driver>, nbytes: usize) -> Result<Self> {
        let mut host = null_mut();
        driver.check("cuMemHostAlloc(residency snapshot)", unsafe {
            (driver.host_allocate)(&mut host, nbytes, 0x03)
        })?;
        let mut device = 0u64;
        let mut event = null_mut();
        let mapped = driver.check("cuMemHostGetDevicePointer_v2 (residency snapshot)", unsafe {
            (driver.host_device)(&mut device, host, 0)
        });
        let created = mapped.and_then(|()| {
            driver.check("cuEventCreate(residency snapshot)", unsafe {
                (driver.event_create)(&mut event, 0)
            })
        });
        if let Err(error) = created {
            // SAFETY: each handle came from the call just before it.
            unsafe {
                if !event.is_null() {
                    (driver.event_destroy)(event);
                }
                (driver.host_free)(host);
            }
            return Err(error);
        }
        Ok(Self {
            driver: Arc::clone(driver),
            host,
            device,
            event,
            nbytes,
        })
    }

    /// True once the copy the event guards has landed.
    fn ready(&self) -> Result<bool> {
        match unsafe { (self.driver.event_query)(self.event) } {
            0 => Ok(true),
            CUDA_ERROR_NOT_READY => Ok(false),
            code => Err(invalid(format!(
                "cuEventQuery(residency snapshot) failed with {code}"
            ))),
        }
    }
}

impl Drop for Snapshot {
    fn drop(&mut self) {
        // SAFETY: both handles were created by this owner and are freed once.
        unsafe {
            (self.driver.event_destroy)(self.event);
            (self.driver.host_free)(self.host);
        }
    }
}

// SAFETY: the buffer belongs to this process's context and the owner serializes use.
unsafe impl Send for Snapshot {}
// SAFETY: as above.
unsafe impl Sync for Snapshot {}

/// The counter snapshots: two pinned rows, each guarded by its own event.
#[derive(Default)]
struct Snapshots {
    slots: [Option<Snapshot>; 2],
    next: usize,
}

/// Resolves allocation names and copies against the owning CUDA context.
pub struct DriverIo {
    driver: Arc<Driver>,
    /// Context handle as an integer, so the IO stays `Send + Sync`.
    context: usize,
    /// Device the context belongs to.
    device: i32,
    /// Allocation name -> (device address, bytes).
    allocs: HashMap<String, (u64, usize)>,
    staging: Staging,
    /// Copies queued for the next publish.
    stream: Mutex<Option<crate::cuda::Stream>>,
    /// Pointer-table transfers ride their own stream.
    tables: Mutex<Option<crate::cuda::Stream>>,
    /// One landing row per layer, in pinned host memory.
    landings: Mutex<HashMap<u64, Landing>>,
    /// The counter snapshots, taken once per publish.
    snapshots: Mutex<Snapshots>,
}

impl DriverIo {
    pub fn new(
        driver: Arc<Driver>,
        context: Handle,
        device: i32,
        allocs: HashMap<String, (u64, usize)>,
    ) -> Result<Self> {
        let mut ptr = null_mut();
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
            snapshots: Mutex::new(Snapshots::default()),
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
    /// The copy stream, created on first use.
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
            // Only this batch is on the table stream.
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
            // Read every map back into the same arena slots.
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
        // SAFETY: both ranges are owned by this process.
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

    fn snapshot(&self, at: Region<'_>, len: usize, stream: Handle) -> Result<usize> {
        let address = self.locate(at, len)?;
        self.bind()?;
        let mut held = self
            .snapshots
            .lock()
            .map_err(|_| invalid("residency io: snapshots poisoned"))?;
        let slot = held.next % 2;
        let occupied = match &held.slots[slot] {
            Some(snapshot) => snapshot.ready()?,
            None => false,
        };
        if held.slots[slot].is_some() && !occupied {
            return Err(invalid("residency io: snapshot slot still pending"));
        }
        if held.slots[slot].as_ref().is_none_or(|snapshot| snapshot.nbytes < len) {
            held.slots[slot] = Some(Snapshot::new(&self.driver, len)?);
        }
        let snapshot = held.slots[slot].as_mut().expect("just ensured");
        // SAFETY: the pinned row outlives the copy, and the event gates its reuse until
        // the slot is read out.
        unsafe {
            self.driver.check(
                "cuMemcpyDtoDAsync_v2 (residency snapshot)",
                (self.driver.copy_device_async)(snapshot.device, address.raw(), len, stream),
            )?;
            self.driver.check(
                "cuEventRecord (residency snapshot)",
                (self.driver.event_record)(snapshot.event, stream),
            )?;
        }
        held.next += 1;
        Ok(slot)
    }

    fn snapshot_ready(&self, slot: usize) -> Result<bool> {
        let held = self
            .snapshots
            .lock()
            .map_err(|_| invalid("residency io: snapshots poisoned"))?;
        match held.slots.get(slot).and_then(Option::as_ref) {
            Some(snapshot) => snapshot.ready(),
            None => Ok(false),
        }
    }

    fn snapshot_into(&self, slot: usize, out: &mut Vec<u8>) -> Result<()> {
        let held = self
            .snapshots
            .lock()
            .map_err(|_| invalid("residency io: snapshots poisoned"))?;
        let Some(snapshot) = held.slots.get(slot).and_then(Option::as_ref) else {
            return Err(invalid(format!("residency io: no snapshot in slot {slot}")));
        };
        // SAFETY: the bytes belong to this process, and the event says the copy landed.
        let bytes = unsafe {
            std::slice::from_raw_parts(snapshot.host.cast::<u8>(), snapshot.nbytes)
        };
        out.clear();
        out.extend_from_slice(bytes);
        Ok(())
    }

    fn zero_on(&self, at: Region<'_>, len: usize, stream: Handle) -> Result<()> {
        let address = self.locate(at, len)?;
        self.bind()?;
        // SAFETY: the range belongs to this context; the stream orders it after every
        // copy already queued there.
        self.driver.check("cuMemsetD8Async (residency counts)", unsafe {
            (self.driver.fill_async)(address.raw(), 0, len, stream)
        })
    }
}

fn invalid(message: impl Into<String>) -> crate::Error {
    crate::Error::from(message.into())
}


