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

/// Pinned host bytes with a device alias, plus the event that guards their reuse.
struct Guarded {
    driver: Arc<Driver>,
    host: Handle,
    /// Device alias of `host`.
    device: u64,
    event: Handle,
    nbytes: usize,
}

impl Guarded {
    /// Allocate `nbytes` of pinned, device-visible host memory and the event that gates it.
    fn new(driver: &Arc<Driver>, nbytes: usize) -> Result<Self> {
        let mut host = null_mut();
        driver.check("cuMemHostAlloc(residency buffer)", unsafe {
            (driver.host_allocate)(&mut host, nbytes, 0x03)
        })?;
        let mut device = 0u64;
        let mut event = null_mut();
        let mapped = driver.check("cuMemHostGetDevicePointer_v2 (residency buffer)", unsafe {
            (driver.host_device)(&mut device, host, 0)
        });
        let created = mapped.and_then(|()| {
            driver.check("cuEventCreate(residency buffer)", unsafe {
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
                "cuEventQuery(residency buffer) failed with {code}"
            ))),
        }
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: `host` is this owner's pinned allocation of `nbytes`.
        unsafe { std::slice::from_raw_parts(self.host.cast::<u8>(), self.nbytes) }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, and the owner holds the only mutable borrow.
        unsafe { std::slice::from_raw_parts_mut(self.host.cast::<u8>(), self.nbytes) }
    }
}

impl Drop for Guarded {
    fn drop(&mut self) {
        // SAFETY: both handles were created by this owner and are freed once.
        unsafe {
            (self.driver.event_destroy)(self.event);
            (self.driver.host_free)(self.host);
        }
    }
}

// SAFETY: the buffer belongs to this process's context and the owner serializes use.
unsafe impl Send for Guarded {}
// SAFETY: as above.
unsafe impl Sync for Guarded {}

/// Two guarded slots: one the stream is still writing, one being read.
#[derive(Default)]
struct Ring {
    slots: [Option<Guarded>; 2],
    next: usize,
}

impl Ring {
    /// Take the next slot, grown to at least `nbytes`; the slot must have landed.
    fn reserve(&mut self, driver: &Arc<Driver>, nbytes: usize) -> Result<(usize, &mut Guarded)> {
        let slot = self.next % 2;
        let busy = match &self.slots[slot] {
            Some(slot) => !slot.ready()?,
            None => false,
        };
        if self.slots[slot].is_some() && busy {
            return Err(invalid("residency io: buffer slot still in flight"));
        }
        if self.slots[slot].as_ref().is_none_or(|rest| rest.nbytes < nbytes) {
            self.slots[slot] = Some(Guarded::new(driver, nbytes)?);
        }
        self.next += 1;
        Ok((slot, self.slots[slot].as_mut().expect("just ensured")))
    }

    fn at(&self, slot: usize) -> Result<&Guarded> {
        self.slots
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or_else(|| invalid(format!("residency io: no buffer in slot {slot}")))
    }
}

/// Resolves allocation names and copies against the owning CUDA context.
pub struct DriverIo {
    driver: Arc<Driver>,
    /// Context handle as an integer, so the IO stays `Send + Sync`.
    context: usize,
    /// Allocation name -> (device address, bytes).
    allocs: HashMap<String, (u64, usize)>,
    /// One landing row per layer, in pinned host memory.
    landings: Mutex<HashMap<u64, Landing>>,
    /// Counter rows, one window per publish.
    counters: Mutex<Ring>,
    /// Pointer tables a decision was made from.
    table_buffers: Mutex<Ring>,
    /// `hot_map` bytes waiting for their batch.
    maps: Mutex<Ring>,
}

impl DriverIo {
    pub fn new(
        driver: Arc<Driver>,
        context: Handle,
        allocs: HashMap<String, (u64, usize)>,
    ) -> Result<Self> {
        Ok(Self {
            driver,
            context: context as usize,
            allocs,
            landings: Mutex::new(HashMap::new()),
            counters: Mutex::new(Ring::default()),
            table_buffers: Mutex::new(Ring::default()),
            maps: Mutex::new(Ring::default()),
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

    /// One batched async copy on `stream`: `destinations[i] <- sources[i]` for `sizes[i]`
    /// bytes, in stream order.
    fn batch(
        &self,
        destinations: &[u64],
        sources: &[u64],
        sizes: &[usize],
        stream: Handle,
    ) -> Result<()> {
        if sizes.is_empty() {
            return Ok(());
        }
        self.bind()?;
        let attributes = crate::runtime_core::driver::CopyAttributes {
            source_order: crate::runtime_core::driver::SOURCE_ORDER_STREAM,
            source_location: [0; 2],
            destination_location: [0; 2],
            flags: 0,
        };
        let first = [0usize];
        // SAFETY: the arrays carry equal lengths, one attribute applies from entry 0, and
        // every range stays alive until the stream passes the batch.
        self.driver.check("cuMemcpyBatchAsync_v2 (residency)", unsafe {
            (self.driver.memcpy_batch)(
                destinations.as_ptr(),
                sources.as_ptr(),
                sizes.as_ptr(),
                sizes.len(),
                &attributes,
                first.as_ptr(),
                1,
                stream,
            )
        })
    }
}

impl DeviceIo for DriverIo {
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

    fn snapshot(&self, at: Region<'_>, len: usize, stream: Handle) -> Result<usize> {
        let address = self.locate(at, len)?;
        self.bind()?;
        let mut held = self
            .counters
            .lock()
            .map_err(|_| invalid("residency io: counters poisoned"))?;
        let (slot, buffer) = held.reserve(&self.driver, len)?;
        // SAFETY: the pinned row outlives the copy, and the event gates its reuse until
        // the slot is read out.
        unsafe {
            self.driver.check(
                "cuMemcpyDtoDAsync_v2 (residency counters)",
                (self.driver.copy_device_async)(buffer.device, address.raw(), len, stream),
            )?;
            self.driver.check(
                "cuEventRecord (residency counters)",
                (self.driver.event_record)(buffer.event, stream),
            )?;
        }
        Ok(slot)
    }

    fn snapshot_ready(&self, slot: usize) -> Result<bool> {
        let held = self
            .counters
            .lock()
            .map_err(|_| invalid("residency io: counters poisoned"))?;
        match held.slots.get(slot).and_then(Option::as_ref) {
            Some(buffer) => buffer.ready(),
            None => Ok(false),
        }
    }

    fn snapshot_into(&self, slot: usize, out: &mut Vec<u8>) -> Result<()> {
        let held = self
            .counters
            .lock()
            .map_err(|_| invalid("residency io: counters poisoned"))?;
        let bytes = held.at(slot)?.bytes();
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
            (self.driver.memset_d8_async)(address.raw(), 0, len, stream)
        })
    }

    fn snapshot_tables(&self, nodes: &[GraphNode], stream: Handle) -> Result<usize> {
        let len: usize = nodes.iter().map(|node| node.len_bytes()).sum();
        self.bind()?;
        let mut held = self
            .table_buffers
            .lock()
            .map_err(|_| invalid("residency io: tables poisoned"))?;
        let (slot, buffer) = held.reserve(&self.driver, len)?;
        let mut destinations = Vec::with_capacity(nodes.len());
        let mut sources = Vec::with_capacity(nodes.len());
        let mut sizes = Vec::with_capacity(nodes.len());
        let mut at = 0usize;
        for node in nodes {
            let span = node.len_bytes();
            destinations.push(buffer.device + at as u64);
            sources.push(node.base.raw());
            sizes.push(span);
            at += span;
        }
        let event = buffer.event;
        self.batch(&destinations, &sources, &sizes, stream)?;
        // SAFETY: the buffer outlives the batch, and its event gates the next reuse.
        self.driver.check("cuEventRecord (residency tables)", unsafe {
            (self.driver.event_record)(event, stream)
        })?;
        Ok(slot)
    }

    fn tables_from(&self, slot: usize, nodes: &[GraphNode]) -> Result<Vec<Rows>> {
        let held = self
            .table_buffers
            .lock()
            .map_err(|_| invalid("residency io: tables poisoned"))?;
        let bytes = held.at(slot)?.bytes();
        let mut out = Vec::with_capacity(nodes.len());
        let mut at = 0usize;
        for node in nodes {
            let span = node.len_bytes();
            let flat: Vec<u64> = bytes[at..at + span]
                .chunks_exact(8)
                .map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap()))
                .collect();
            out.push(Rows::from_block_major(&flat, node.experts)?);
            at += span;
        }
        Ok(out)
    }

    fn copy_on(&self, copies: &[Copy], stream: Handle) -> Result<()> {
        let mut destinations = Vec::with_capacity(copies.len());
        let mut sources = Vec::with_capacity(copies.len());
        let mut sizes = Vec::with_capacity(copies.len());
        for copy in copies {
            destinations.push(copy.to.at.raw());
            sources.push(copy.from.at.raw());
            sizes.push(copy.from.len);
        }
        self.batch(&destinations, &sources, &sizes, stream)
    }

    fn maps_on(&self, maps: &[(Region<'_>, &[u8])], stream: Handle) -> Result<()> {
        if maps.is_empty() {
            return Ok(());
        }
        let len: usize = maps.iter().map(|(_, bytes)| bytes.len()).sum();
        self.bind()?;
        let mut held = self
            .maps
            .lock()
            .map_err(|_| invalid("residency io: maps poisoned"))?;
        let (_, buffer) = held.reserve(&self.driver, len)?;
        let mut destinations = Vec::with_capacity(maps.len());
        let mut sources = Vec::with_capacity(maps.len());
        let mut sizes = Vec::with_capacity(maps.len());
        let mut at = 0usize;
        for (region, bytes) in maps {
            let address = self.locate(*region, bytes.len())?;
            buffer.bytes_mut()[at..at + bytes.len()].copy_from_slice(bytes);
            destinations.push(address.raw());
            sources.push(buffer.device + at as u64);
            sizes.push(bytes.len());
            at += bytes.len();
        }
        let event = buffer.event;
        self.batch(&destinations, &sources, &sizes, stream)?;
        // SAFETY: the buffer outlives the batch, and its event gates the next reuse.
        // Without it the next publish rewrites the source while this copy still reads it,
        // and a torn map routes two experts at one slot.
        self.driver.check("cuEventRecord (residency maps)", unsafe {
            (self.driver.event_record)(event, stream)
        })
    }
}

fn invalid(message: impl Into<String>) -> crate::Error {
    crate::Error::from(message.into())
}


