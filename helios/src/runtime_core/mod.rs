/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native ownership and reconstruction of prepared CUDA graph cores.

mod archive;
mod cache_memory;
#[cfg(test)]
mod cooperative_tests;
mod describe;
pub use describe::InspectionOptions;
mod device_memory;
pub mod driver;
mod engram;
#[cfg(test)]
mod event_tests;
#[cfg(test)]
mod programmatic_edge_tests;
mod format;
#[cfg(any(windows, test))]
mod host;
mod limits;
mod stack_limit;
pub use stack_limit::{STACK_LIMIT_ENV, parse_stack_limit};
mod metadata;
pub use metadata::{unverified_metadata, unverified_metadata_selected};
mod memory;
mod model;
mod payload;
pub mod plan;
mod peer_access;
mod protection;
mod protobuf;
pub use protobuf::wire;
pub fn validate_sampling_defaults(value: &wire::DefaultSamplingParameters) -> crate::Result<()> {
    protobuf::sampling_defaults(value.clone()).map(|_| ())
}
pub const WIRE_DESCRIPTOR: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/runtime_core_descriptor.bin"));
mod publishers;
#[cfg(any(test, feature = "test-tools"))]
pub mod test_support;
pub use protection::{
    AuthorizedCore, CoreClaim, CoreLicense, PayloadAuthorizedCore, PayloadSource,
    PayloadVerifiedCore, Publisher, VerifiedCore, verify_core_metadata,
};
use std::path::Path;
mod selection;
mod serving;
#[cfg(test)]
mod shared_memory_tests;
pub use archive::{CoreFile, core_companions};
pub use limits::{KvCacheLimit, MemoryLimit};
pub use model::{
    CacheAgreement, ClusterRank, NativeModel, RankNeeds, RoceSpec, core_cluster, rank_needs,
    rank_ranges, reserve_bytes,
};
pub use selection::{EmbeddingTableStorage, EmbeddingTableStorageSpec, LoadOptions, TableSelector};

use std::collections::HashMap;
use std::ffi::CString;
use std::ptr::{null, null_mut};
use std::sync::Arc;

use crate::{
    BufferSpan, GraphBundle, Result,
    startup::{Phase, StartupProgress},
};
use driver::{
    AllocationProperties, CopyEndpoint, CopyParams, Driver, Handle, KernelParams, Location,
    MemsetParams, TensorMap,
};
use format::{Blob, Memory, Node, Core, Reference, Relocation, RelocationKind, invalid};

struct Storage {
    base: u64,
    address: u64,
    nbytes: usize,
    memory: Memory,
    fixed: bool,
    mappings: Vec<(u64, usize)>,
}

/// Owns a CUDA context and every allocation, module, and graph loaded into it.
/// Borrowed handles remain valid until this owner is dropped, after replay drains.
pub struct NativeResources {
    driver: Arc<Driver>,
    context: Handle,
    device: i32,
    rank: usize,
    // Allocation base -> (local rank, CUDA device) readers, including the owner.
    peer_readers: HashMap<u64, Vec<(usize, i32)>>,
    allocations: HashMap<String, Storage>,
    modules: Vec<Handle>,
    functions: HashMap<usize, Handle>,
    templates: Vec<Handle>,
    executables: Vec<Handle>,
    names: Vec<String>,
    reservations: Vec<(u64, usize)>,
    execution: Option<protobuf::wire::Execution>,
    // An integrated GPU (GB10) registers host memory without pinning it.
    integrated: bool,
    events: HashMap<String, Handle>,
    cache: Option<flare_selene::CacheGeometry>,
    /// Largest per-thread stack requirement (bytes, kernel) among the registered kernels, read
    /// from the module images by `prepare_kernels`; consulted only under a stack-limit override.
    kernel_stack: std::result::Result<(u64, String), String>,
    /// Parked-layer residency: the pack-derived layout plus the route counters the
    /// injected kernel accumulates into. Absent when no layout is configured.
    residency: Option<Residency>,
    /// Lifecycle integrators, in registration order.
    hooks: Vec<Box<dyn crate::hooks::Hooks>>,
    #[cfg(windows)]
    host_mappings: Vec<(u64, usize)>,
}

/// Residency state owned by one rank's resources.
struct Residency {
    config: Arc<crate::residency::layout::Config>,
    counters: Counters,
    /// Per layer, the nine per-expert pointer table bases of every captured graph that
    /// can replay it. The MoE kernel addresses rows through these tables, so a move has
    /// to rewrite them next to the bytes.
    tables: HashMap<u32, Vec<Vec<u64>>>,
}

/// Rows in the injected counter table: one per parked layer.
const COUNTER_ROWS: usize = 64;

/// Allocation name the controller uses for the injected counter table.
const COUNTER_ALLOC: &str = "residency.counters";

/// Directory of the pack being served; residency looks for `residency.json` there.
static MODEL_ROOT: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

pub(crate) fn model_root() -> Option<&'static std::path::Path> {
    MODEL_ROOT.get().map(std::path::PathBuf::as_path)
}

/// Record the served pack's directory so the loader can find `residency.json`.
pub fn set_model_root(path: &std::path::Path) {
    let root = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or(path)
    };
    if MODEL_ROOT.set(root.to_path_buf()).is_ok() {
        let path = root.join("residency.json");
        crate::residency::note(match crate::residency::layout::load_config(&path) {
            Ok(config) => format!(
                "config {}: {} layers, decay {:.2}, candidates {}, publish every {}, residency on",
                path.display(),
                config.layers.len(),
                config.settings.decay,
                config.settings.candidates,
                config.settings.publish_every
            ),
            Err(error) => {
                let why = if path.is_file() {
                    format!("unreadable: {error}")
                } else {
                    format!("absent: {}", path.display())
                };
                format!("residency off, {why}")
            }
        });
    }
}

/// The injected route-count accumulator: one module, one kernel, one table.
struct Counters {
    module: Handle,
    function: Handle,
    table: u64,
    table_bytes: usize,
    experts: usize,
}

// SAFETY: CUDA contexts may move between threads. Resource operations bind the
// owning context, and mutable ownership serializes loading and destruction.
unsafe impl Send for NativeResources {}

fn clamp_cooperative_grid(mut grid: [u32; 3], capacity: u64) -> Result<[u32; 3]> {
    let axis = (0..3).max_by_key(|&axis| grid[axis]).unwrap();
    let plane = u64::from(grid[(axis + 1) % 3]) * u64::from(grid[(axis + 2) % 3]);
    let max_workers = capacity / plane;
    if max_workers == 0 {
        return Err(invalid(format!(
            "cooperative kernel grid {grid:?} cannot fit {capacity} resident CTAs by reducing one dimension",
        )));
    }
    grid[axis] = u64::from(grid[axis]).min(max_workers) as u32;
    Ok(grid)
}

/// An accepted core from either on-disk format, ready for a loader entry point.
pub enum ModelCore {
    Legacy(AuthorizedCore),
    Payload(PayloadAuthorizedCore),
}

impl ModelCore {
    /// Open and authorize a core, selecting the deployment and rank to serve.
    pub fn open(
        path: &Path,
        publishers: &[Publisher],
        selection: crate::core::protection::Selection,
        accepted: &str,
        verify_weights: bool,
    ) -> Result<Self> {
        match NativeResources::core_format(path)? {
            CoreFormat::Payload => {
                let verified = PayloadVerifiedCore::open(path, publishers, selection)?;
                Ok(Self::Payload(verified.authorize(accepted, verify_weights)?))
            }
            CoreFormat::Legacy => {
                let rank = match selection {
                    crate::core::protection::Selection::Deployment {
                        rank: Some(rank), ..
                    } => rank as usize,
                    _ => 0,
                };
                let verified = VerifiedCore::open(path, publishers, Some(rank))?;
                Ok(Self::Legacy(verified.authorize(accepted, verify_weights)?))
            }
        }
    }
}

/// On-disk prepared-core formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreFormat {
    /// Signed format-4 and format-6 logical-resource cores read through the archive.
    Legacy,
    /// Payload-identity cores read through pinned payload containers.
    Payload,
}

fn payload_selection(deployment: usize, rank: u32) -> crate::core::protection::Selection {
    crate::core::protection::Selection::Deployment {
        deployment,
        rank: Some(rank),
    }
}

impl NativeResources {
    /// Load compiled code and persistent storage, then bind and instantiate graphs.
    ///
    /// # Safety
    /// The core must be trusted. Its kernels and declared bindings must obey
    /// CUDA's memory and execution contracts, including any mapped host access.
    /// Cooperative kernels must tolerate fewer worker CTAs in the largest grid dimension.
    /// This method makes the owner's context current on the calling thread.
    pub unsafe fn load(authorized: AuthorizedCore, ordinal: i32) -> Result<Self> {
        let (archive, mut index) = match authorized.kind {
            protection::AuthorizedKind::Legacy { archive, index } => (archive, index),
            protection::AuthorizedKind::Payload(payload) => {
                if payload.rank_count() != 1 {
                    return Err(invalid(
                        "payload core holds several ranks; use the model loader",
                    ));
                }
                return unsafe { payload.load(0, ordinal) };
            }
        };
        if index.ranks.len() != 1 || !index.peer_memory.is_empty() || index.engram.is_some() {
            return Err(invalid("resource loader requires one independent rank"));
        }
        let core = protobuf::decode(index.ranks.remove(0))?;
        unsafe { Self::load_prepared(&archive, core, ordinal) }
    }

    /// Load an accepted core from either format.
    ///
    /// # Safety
    /// The core must be trusted and the selected device must match its architecture.
    pub unsafe fn load_any(core: ModelCore, ordinal: i32) -> Result<Self> {
        match core {
            ModelCore::Legacy(authorized) => unsafe { Self::load(authorized, ordinal) },
            ModelCore::Payload(payload) => {
                if payload.rank_count() != 1 {
                    return Err(invalid(
                        "payload core holds several ranks; use the model loader",
                    ));
                }
                unsafe { payload.load(0, ordinal) }
            }
        }
    }

    /// Detect the carrier from the safetensors header before applying its reader.
    /// Logical-resource and payload readers validate their own framing and metadata.
    pub fn core_format(path: &Path) -> Result<CoreFormat> {
        let path = if path.is_dir() {
            path.join("model.safetensors")
        } else {
            path.to_owned()
        };
        match crate::core::reader::declared_format(&path)? {
            Some(format) if format == crate::core::container::PAYLOAD_FORMAT => {
                Ok(CoreFormat::Payload)
            }
            _ => Ok(CoreFormat::Legacy),
        }
    }

    /// Load one rank of the selected deployment from either format.
    ///
    /// Each carrier authenticates the selected rank and validates its prepared
    /// execution contract before replay.
    ///
    /// # Safety
    /// The core must be trusted and the selected device must match its architecture.
    pub unsafe fn load_selected(
        path: &Path,
        publishers: &[Publisher],
        selection: crate::core::protection::Selection,
        accepted: &str,
        verify_weights: bool,
        ordinal: i32,
    ) -> Result<Self> {
        match Self::core_format(path)? {
            CoreFormat::Payload => {
                let selected = match selection {
                    crate::core::protection::Selection::Deployment {
                        deployment,
                        rank: Some(rank),
                    } => payload_selection(deployment, rank),
                    crate::core::protection::Selection::Deployment { rank: None, .. } => {
                        return Err(invalid(
                            "loading one rank requires a selected rank; use the model loader",
                        ));
                    }
                    crate::core::protection::Selection::Catalog => {
                        return Err(invalid("catalog verification cannot be loaded"));
                    }
                };
                let core =
                    ModelCore::open(path, publishers, selected, accepted, verify_weights)?;
                unsafe { Self::load_any(core, ordinal) }
            }
            CoreFormat::Legacy => {
                let rank = match selection {
                    crate::core::protection::Selection::Deployment {
                        rank: Some(rank), ..
                    } => rank as usize,
                    _ => 0,
                };
                let verified = VerifiedCore::open(path, publishers, Some(rank))?;
                let authorized = verified.authorize(accepted, verify_weights)?;
                unsafe { Self::load(authorized, ordinal) }
            }
        }
    }

    /// Load one already-adapted rank description from files the caller opened and pinned.
    ///
    /// This is the payload-format entry point: the description came from an authenticated core
    /// body, and every resource key resolves inside one of the caller's containers.
    ///
    /// # Safety
    /// The core must be trusted and obey the CUDA execution contract, and the files it reads
    /// must stay open for the returned owner's lifetime.
    pub(in crate::runtime_core) unsafe fn load_prepared<F: payload::Files>(
        files: &F,
        core: Core,
        ordinal: i32,
    ) -> Result<Self> {
        core.validate()?;
        if core.allocations.iter().any(|a| a.sizing.is_some()) {
            return Err(invalid(
                "runtime-sized storage requires a memory model plan",
            ));
        }
        let phase = StartupProgress::silent().phase("Load model", None);
        let mut owner = unsafe { Self::initialize(&core, ordinal)? };
        unsafe {
            owner.reserve(&core)?;
            owner.allocate(&core, &phase)?;
            owner.load_payload(files, &core, &phase, 1)?;
            owner.prepare_kernels(files, &core, &phase)?;
            owner.prepare_graphs(files, &core, &phase)?;
            owner.debug_probe()?;
        }
        phase.finish("");
        Ok(owner)
    }

    unsafe fn initialize(core: &Core, ordinal: i32) -> Result<Self> {
        let driver = Arc::new(Driver::load()?);
        // SAFETY: Driver signatures are checked against cuda.h; output storage is
        // valid, and CUDA initialization precedes all context/resource operations.
        unsafe {
            driver.check("cuInit", (driver.init)(0))?;
            let mut device = 0;
            driver.check("cuDeviceGet", (driver.device)(&mut device, ordinal))?;
            for (attribute, expected) in [75, 76].into_iter().zip(core.architecture) {
                let mut value = 0;
                driver.check(
                    "cuDeviceGetAttribute",
                    (driver.device_attribute)(&mut value, attribute, device),
                )?;
                if value != expected {
                    return Err(invalid("core GPU architecture does not match device"));
                }
            }
            let mut integrated = 0;
            driver.check(
                "cuDeviceGetAttribute",
                (driver.device_attribute)(&mut integrated, 18, device),
            )?;
            let mut context = null_mut();
            driver.check(
                "cuCtxCreate_v2",
                (driver.context_create)(&mut context, core.context.flags, device),
            )?;
            let owner = Self {
                driver,
                context,
                device,
                rank: 0,
                peer_readers: HashMap::new(),
                allocations: HashMap::new(),
                modules: vec![],
                functions: HashMap::new(),
                templates: vec![],
                executables: vec![],
                names: vec![],
                reservations: vec![],
                execution: core.execution.clone(),
                integrated: integrated != 0,
                events: HashMap::new(),
                cache: None,
                kernel_stack: Err("kernels are not prepared".into()),
                residency: None,
                hooks: Vec::new(),
                #[cfg(windows)]
                host_mappings: Vec::new(),
            };
            let configured = (|| -> Result<()> {
                for [limit, value] in &core.context.limits {
                    owner.driver.check(
                        "cuCtxSetLimit",
                        (owner.driver.context_limit)(*limit as i32, *value),
                    )?;
                }
                owner.driver.check(
                    "cuCtxSetCacheConfig",
                    (owner.driver.context_cache)(core.context.cache),
                )
            })();
            // Creation pushes the context; later operations bind it without
            // retaining creation-stack entries that could outlive the owner.
            let mut popped = null_mut();
            let restored = owner.driver.check(
                "cuCtxPopCurrent_v2",
                (owner.driver.context_pop)(&mut popped),
            );
            configured?;
            restored?;
            if popped != owner.context {
                return Err(invalid("CUDA context creation stack differs from its owner"));
            }
            Ok(owner)
        }
    }

    fn address(&self, reference: &Reference) -> u64 {
        self.allocations[&reference.allocation].address + reference.offset as u64
    }

    fn relocate(&self, data: &mut [u8], relocation: &Relocation, offset: usize) -> Result<()> {
        let address = self.address(&relocation.target);
        match relocation.kind {
            RelocationKind::Pointer => {
                data[offset..offset + 8].copy_from_slice(&address.to_le_bytes())
            }
            RelocationKind::TensorMap => {
                let mut descriptor = TensorMap(data[offset..offset + 128].try_into().unwrap());
                // SAFETY: TensorMap has CUDA's required 64-byte alignment. The
                // descriptor and replacement allocation were validated before use.
                self.driver.check("cuTensorMapReplaceAddress", unsafe {
                    (self.driver.tensor_map_replace)(&mut descriptor, address as Handle)
                })?;
                data[offset..offset + 128].copy_from_slice(&descriptor.0);
            }
        }
        Ok(())
    }

    fn bind(&self, blob: &Blob) -> Result<Vec<u8>> {
        let mut data = blob.data.clone();
        for relocation in &blob.relocations {
            self.relocate(&mut data, relocation, relocation.offset)?;
        }
        Ok(data)
    }

    unsafe fn reserve(&mut self, core: &Core) -> Result<()> {
        let driver = &self.driver;
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            for reservation in &core.reservations {
                let mut address = 0;
                driver.check(
                    "cuMemAddressReserve",
                    (driver.reserve)(&mut address, reservation.nbytes, 0, reservation.address, 0),
                )?;
                self.reservations.push((address, reservation.nbytes));
                if address != reservation.address {
                    return Err(invalid(format!(
                        "CUDA address collision: requested {:#x}, reserved {address:#x}",
                        reservation.address
                    )));
                }
            }
        }
        Ok(())
    }

    unsafe fn allocate(&mut self, core: &Core, phase: &Phase) -> Result<()> {
        #[cfg(windows)]
        if self.host_mappings.is_empty() {
            unsafe { self.allocate_host(core)? };
        }
        let driver = self.driver.clone();
        // SAFETY: Core validation bounds all indexes and relocation fields.
        // Every CUDA resource is immediately retained by self for error cleanup.
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            let footprint = core
                .allocations
                .iter()
                .filter(|allocation| {
                    matches!(allocation.memory, Memory::Device)
                        && !self
                            .allocations
                            .get(&allocation.name)
                            .is_some_and(|a| a.nbytes > 0)
                })
                .try_fold(0usize, |total, allocation| {
                    total.checked_add(mixed_device_bytes(allocation).unwrap_or(allocation.nbytes))
                })
                .ok_or_else(|| invalid("core device footprint overflows address space"))?;
            let free = self.available_memory()?;
            if footprint > free {
                return Err(invalid(format!(
                    "core needs {footprint} device bytes; only {free} are free"
                )));
            }
            for allocation in &core.allocations {
                if self
                    .allocations
                    .get(&allocation.name)
                    .is_some_and(|a| a.nbytes > 0)
                {
                    continue;
                }
                if allocation.sizing.is_some() {
                    self.allocations.insert(
                        allocation.name.clone(),
                        Storage {
                            base: 0,
                            address: allocation.address.unwrap(),
                            nbytes: 0,
                            memory: allocation.memory,
                            fixed: true,
                            mappings: Vec::new(),
                        },
                    );
                    continue;
                }
                let mut base = 0;
                let size = allocation.nbytes + allocation.alignment - 1;
                let address = if let Some(address) = allocation.address {
                    match allocation.memory {
                        Memory::Device => {
                            // TP3 merged expert banks (`mixed-<index>-<device bytes>`): the prefix is
                            // device memory and the rest pinned host-NUMA memory, mapped contiguously.
                            let device_bytes = mixed_device_bytes(allocation).unwrap_or(allocation.nbytes);
                            let mut numa = 0;
                            if device_bytes < allocation.nbytes {
                                driver.check(
                                    "cuDeviceGetAttribute",
                                    (driver.device_attribute)(&mut numa, 134, self.device),
                                )?;
                            }
                            for (offset, nbytes, location) in [
                                (0, device_bytes, Location { kind: 1, device: self.device }),
                                (device_bytes, allocation.nbytes - device_bytes, Location { kind: 3, device: numa.max(0) }),
                            ] {
                                if nbytes == 0 {
                                    continue;
                                }
                                let properties = AllocationProperties {
                                    kind: 1,
                                    handles: 0,
                                    location,
                                    windows: null_mut(),
                                    flags: [0; 8],
                                };
                                let mut physical = 0;
                                driver.check(
                                    "cuMemCreate",
                                    (driver.physical_create)(&mut physical, nbytes, &properties, 0),
                                )?;
                                let mapped = (driver.map)(address + offset as u64, nbytes, 0, physical, 0);
                                (driver.physical_release)(physical);
                                driver.check("cuMemMap", mapped)?;
                            }
                        }
                        Memory::MappedHost => {
                            #[cfg(unix)]
                            {
                                let mapped = libc::mmap(
                                    address as Handle,
                                    allocation.nbytes,
                                    libc::PROT_READ | libc::PROT_WRITE,
                                    libc::MAP_PRIVATE
                                        | libc::MAP_ANONYMOUS
                                        | libc::MAP_FIXED_NOREPLACE,
                                    -1,
                                    0,
                                );
                                if mapped != address as Handle {
                                    return Err(invalid(format!(
                                        "host address collision at {address:#x}: {}",
                                        std::io::Error::last_os_error()
                                    )));
                                }
                                // Registration does not pin host memory for an integrated GPU, and a
                                // swapped-out page turns each GPU access during replay into a fault.
                                if self.integrated && libc::mlock(mapped, allocation.nbytes) != 0 {
                                    let error = std::io::Error::last_os_error();
                                    libc::munmap(mapped, allocation.nbytes);
                                    return Err(invalid(format!(
                                        "cannot lock {} bytes of mapped host storage: {error}; raise RLIMIT_MEMLOCK",
                                        allocation.nbytes
                                    )));
                                }
                                let status = (driver.host_register)(mapped, allocation.nbytes, 2);
                                if status != 0 {
                                    libc::munmap(mapped, allocation.nbytes);
                                }
                                driver.check("cuMemHostRegister_v2", status)?;
                            }
                        }
                        // The owning rank maps peer storage and grants this rank access.
                        Memory::Peer => {}
                    }
                    address
                } else {
                    driver.check("cuMemAlloc_v2", (driver.allocate)(&mut base, size))?;
                    (base + allocation.alignment as u64 - 1) & !(allocation.alignment as u64 - 1)
                };
                self.allocations.insert(
                    allocation.name.clone(),
                    Storage {
                        base,
                        address,
                        nbytes: allocation.nbytes,
                        memory: allocation.memory,
                        fixed: allocation.address.is_some(),
                        mappings: if allocation.address.is_some()
                            && matches!(allocation.memory, Memory::Device)
                        {
                            // Each half of a mixed bank is its own VMM mapping, and #286 grants
                            // access per mapping (a zero-byte VRAM prefix maps nothing).
                            match mixed_device_bytes(allocation) {
                                Some(device) if device < allocation.nbytes => [
                                    (address, device),
                                    (address + device as u64, allocation.nbytes - device),
                                ]
                                .into_iter()
                                .filter(|&(_, bytes)| bytes > 0)
                                .collect(),
                                _ => vec![(address, allocation.nbytes)],
                            }
                        } else {
                            Vec::new()
                        },
                    },
                );
                if allocation.address.is_some() {
                    match allocation.memory {
                        Memory::Device => {
                            self.grant_storage_access(&allocation.name)?;
                        }
                        Memory::MappedHost => {
                            #[cfg(unix)]
                            {
                                let mut gpu = 0;
                                driver.check(
                                    "cuMemHostGetDevicePointer_v2",
                                    (driver.host_device)(&mut gpu, address as Handle, 0),
                                )?;
                                if gpu != address {
                                    return Err(invalid(
                                        "mapped host address differs from recorded CUDA address",
                                    ));
                                }
                            }
                        }
                        Memory::Peer => {}
                    }
                }
                if allocation.stored_bytes() < allocation.nbytes {
                    match allocation.memory {
                        Memory::MappedHost => {
                            std::ptr::write_bytes(address as *mut u8, 0, allocation.nbytes)
                        }
                        Memory::Device => driver.check(
                            "cuMemsetD8_v2",
                            (driver.zero)(address, 0, allocation.nbytes),
                        )?,
                        Memory::Peer => {}
                    }
                }
                phase.advance(allocation.nbytes as u64);
            }
            driver.check("cuCtxSynchronize", (driver.context_sync)())?;
        }
        Ok(())
    }

    unsafe fn load_payload<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        phase: &Phase,
        ranks: usize,
    ) -> Result<()> {
        let driver = self.driver.clone();
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            payload::load(self, files, core, phase, ranks)?;
            for allocation in &core.allocations {
                for relocation in &allocation.relocations {
                    let address =
                        self.allocations[&allocation.name].address + relocation.offset as u64;
                    let mut bytes = vec![0u8; relocation.width()];
                    driver.check(
                        "cuMemcpyDtoH_v2",
                        (driver.download)(bytes.as_mut_ptr().cast(), address, bytes.len()),
                    )?;
                    self.relocate(&mut bytes, relocation, 0)?;
                    driver.check(
                        "cuMemcpyHtoD_v2",
                        (driver.upload)(address, bytes.as_ptr().cast(), bytes.len()),
                    )?;
                }
            }
        }
        Ok(())
    }

    unsafe fn prepare_kernels<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        phase: &Phase,
    ) -> Result<()> {
        let driver = self.driver.clone();
        let mut stack_needs = HashMap::new();
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            let mut modules = HashMap::new();
            for module in &core.modules {
                let image = files.read(core, &module.file)?;
                if !image.starts_with(b"\x7fELF") {
                    return Err(invalid("module image is not a compiled cubin"));
                }
                stack_needs.insert(&module.name, stack_limit::kernel_stack_needs(&image));
                let mut handle = null_mut();
                driver.check(
                    "cuModuleLoadData",
                    (driver.module_load)(&mut handle, image.as_ptr().cast()),
                )?;
                self.modules.push(handle);
                modules.insert(&module.name, handle);
                for global in &module.globals {
                    let symbol = CString::new(global.symbol.as_str()).unwrap();
                    let (mut address, mut size) = (0, 0);
                    driver.check(
                        "cuModuleGetGlobal_v2",
                        (driver.module_global)(&mut address, &mut size, handle, symbol.as_ptr()),
                    )?;
                    let mut contents = files.read(core, &global.file)?;
                    if size != global.nbytes || contents.len() != size {
                        return Err(invalid(format!(
                            "module global size mismatch for {}",
                            global.symbol
                        )));
                    }
                    for relocation in &global.relocations {
                        self.relocate(&mut contents, relocation, relocation.offset)?;
                    }
                    driver.check(
                        "cuMemcpyHtoD_v2",
                        (driver.upload)(address, contents.as_ptr().cast(), size),
                    )?;
                }
                phase.advance(1);
            }
            for function in &core.functions {
                let symbol = CString::new(function.symbol.as_str()).unwrap();
                let mut handle = null_mut();
                driver.check(
                    "cuModuleGetFunction",
                    (driver.function)(&mut handle, modules[&function.module], symbol.as_ptr()),
                )?;
                driver.check("cuFuncLoad", (driver.function_load)(handle))?;
                for (index, expected) in function.parameter_sizes.iter().enumerate() {
                    let (mut offset, mut size) = (0, 0);
                    driver.check(
                        "cuFuncGetParamInfo",
                        (driver.parameter_info)(handle, index, &mut offset, &mut size),
                    )?;
                    if size != *expected {
                        return Err(invalid(
                            "loaded kernel parameter layout differs from core",
                        ));
                    }
                }
                let (mut offset, mut size) = (0, 0);
                let status = (driver.parameter_info)(
                    handle,
                    function.parameter_sizes.len(),
                    &mut offset,
                    &mut size,
                );
                if status != 1 {
                    return Err(invalid(
                        "loaded kernel parameter count differs from core",
                    ));
                }
                for [attribute, value] in &function.attributes {
                    driver.check(
                        "cuFuncSetAttribute",
                        (driver.function_attribute)(handle, *attribute, *value),
                    )?;
                }
                self.functions.insert(function.id, handle);
                phase.advance(1);
            }
        }
        self.kernel_stack = stack_limit::registered_stack_need(core.functions.iter().map(|function| {
            (
                function.symbol.as_str(),
                stack_needs[&function.module].as_ref(),
            )
        }));
        Ok(())
    }

    /// Refuse a CUDA stack-limit override below the largest stack of this rank's kernels;
    /// returns that largest stack in bytes.
    pub(super) fn check_stack_limit(&self, limit: usize) -> Result<u64> {
        stack_limit::check_stack_limit(limit, self.rank, &self.kernel_stack)?;
        Ok(self.kernel_stack.as_ref().map(|(bytes, _)| *bytes).unwrap_or(0))
    }

    unsafe fn prepare_graphs<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        phase: &Phase,
    ) -> Result<()> {
        let driver = self.driver.clone();
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            for name in &core.events {
                let mut event = null_mut();
                driver.check("cuEventCreate", (driver.event_create)(&mut event, 2))?;
                self.events.insert(name.clone(), event);
            }
            let mut dynamic_shared = HashMap::new();
            for &function in self.functions.values() {
                let mut bytes = 0;
                driver.check(
                    "cuFuncGetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
                    (driver.function_get_attribute)(&mut bytes, 8, function),
                )?;
                dynamic_shared.insert(function as usize, bytes as u32);
            }
            let symbols: HashMap<Handle, String> =
                if std::env::var("FLARE_DEBUG_GRAPH_ARGS").is_ok() {
                    core.functions
                        .iter()
                        .filter_map(|entry| {
                            self.functions
                                .get(&entry.id)
                                .map(|handle| (*handle, entry.symbol.clone()))
                        })
                        .collect()
                } else {
                    HashMap::new()
                };
            unsafe { self.prepare_residency()? };
            for graph in &core.graphs {
                let mut handle = null_mut();
                driver.check("cuGraphCreate", (driver.graph_create)(&mut handle, 0))?;
                self.templates.push(handle);
                let mut nodes = Vec::with_capacity(graph.node_count);
                let mut records = files.records(core, &graph.resource)?;
                // Layer whose slot map was last seen in this graph; the MoE node that follows
                // belongs to it, so its counts land in that layer's row.
                let mut current_layer: Option<u32> = None;
                // Counter nodes are added only after the pack's own edges: CUDA rejects
                // further dependency batches once extra kernel nodes are in the graph.
                let mut injections: Vec<(Handle, u32, u64)> = Vec::new();
                // The same MoE node also hands over the nine per-expert pointer tables the
                // kernel dereferences; they are collected here so moves can rewrite them.
                let mut pointer_tables: Vec<(u32, Vec<u64>)> = Vec::new();
                for _ in 0..graph.node_count {
                    let node = protobuf::node(records.read()?)?;
                    core.validate_node(&node)?;
                    if let Node::Kernel { function, .. } = &node {
                        if !graph.functions.contains(function) {
                            return Err(invalid(
                                "graph kernel is absent from its dependency index",
                            ));
                        }
                    }
                    let node = &node;
                    let mut result = null_mut();
                    let mut inject: Option<(u32, u64)> = None;
                    match node {
                        Node::Kernel {
                            function,
                            grid,
                            block,
                            shared,
                            arguments,
                            attributes,
                        } => {
                            let function_handle = self.functions[function];
                            let allowance =
                                dynamic_shared.get_mut(&(function_handle as usize)).unwrap();
                            // Captured nodes retain their launch requirements even if later
                            // preparation lowers the function's dynamic shared-memory allowance.
                            if *shared > *allowance {
                                let bytes = i32::try_from(*shared).map_err(|_| {
                                    invalid(
                                        "kernel shared-memory size exceeds CUDA's attribute range",
                                    )
                                })?;
                                driver.check(
                                    "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
                                    (driver.function_attribute)(function_handle, 8, bytes),
                                )?;
                                *allowance = *shared;
                            }
                            let mut storage = arguments
                                .iter()
                                .map(|a| self.bind(a))
                                .collect::<Result<Vec<_>>>()?;
                            // Track the parked layer this node belongs to: the slot map
                            // appears in its routing nodes, and the MoE node that follows
                            // carries that layer's routed counts.
                            if let Some(residency) = self.residency.as_ref() {
                                let words: Vec<u64> = storage
                                    .iter()
                                    .map(|blob| {
                                        let mut buffer = [0u8; 8];
                                        let take = blob.len().min(8);
                                        buffer[..take].copy_from_slice(&blob[..take]);
                                        u64::from_le_bytes(buffer)
                                    })
                                    .collect();
                                // The MoE node that follows a reference to a layer's slot map is
                                // that layer's. The nine per-expert pointer tables the node carries
                                // are not in the pack's layout, so the map is the only key.
                                let maps: Vec<(u64, u32)> = residency
                                    .config
                                    .layers
                                    .iter()
                                    .filter_map(|layer| {
                                        self.allocations.get(&layer.hot_map.alloc).map(|entry| {
                                            (
                                                entry.address as u64 + layer.hot_map.offset,
                                                layer.layer,
                                            )
                                        })
                                    })
                                    .collect();
                                // The MoE node does not carry its own slot-map pointer: the map is
                                // referenced by a node that precedes it, so a node inherits the layer
                                // of the last map seen in this graph. The inherited label is only
                                // trustworthy while one MoE node follows each map reference, which is
                                // counted per graph below and reported when it does not hold.
                                if let Some(layer) = words.iter().find_map(|value| {
                                    maps.iter()
                                        .find(|(address, _)| address == value)
                                        .map(|(_, layer)| *layer)
                                }) {
                                    current_layer = Some(layer);
                                }
                                let symbol = core
                                    .functions
                                    .iter()
                                    .find(|entry| entry.id == *function)
                                    .map(|entry| entry.symbol.as_str())
                                    .unwrap_or("");
                                // Nine per-expert pointer tables 3072 bytes apart identify the
                                // flat MoE node; arguments 15 and 16 are its int64 inputs, one
                                // of which is the routed-count vector.
                                let table_run = (0..words.len().saturating_sub(8))
                                    .find(|start| {
                                        (0..9).all(|index| {
                                            words[start + index]
                                                == words[*start] + index as u64 * 3072
                                        })
                                    });
                                if symbol.contains("exl3_moe_flat_kernel")
                                    && table_run.is_some()
                                {
                                    if let (Some(layer), Some(&counts)) = (current_layer, words.get(15))
                                    {
                                        // One map reference owns one MoE node. A graph with 38 MoE
                                        // nodes and 37 maps has one node that references no map: it
                                        // is the drafter, and inheriting the previous layer would merge
                                        // its routes into that layer's row and rewrite its tables.
                                        let claimed = pointer_tables.iter().any(|(owner, _)| *owner == layer);
                                        if !claimed {
                                            if let Some(start) = table_run {
                                                let bases = words[start..start + 9].to_vec();
                                                pointer_tables.push((layer, bases));
                                            }
                                            inject = Some((layer, counts));
                                        }
                                    }
                                }
                            }
                            let mut pointers: Vec<_> =
                                storage.iter_mut().map(|a| a.as_mut_ptr().cast()).collect();
                            let mut params = KernelParams {
                                function: function_handle,
                                grid: *grid,
                                block: *block,
                                shared: *shared,
                                arguments: pointers.as_mut_ptr(),
                                extra: null_mut(),
                                kernel: null_mut(),
                                context: null_mut(),
                            };
                            let status =
                                (driver.graph_kernel)(&mut result, handle, null(), 0, &params);
                            if status != 0 {
                                let symbol = core
                                    .functions
                                    .iter()
                                    .find(|entry| entry.id == *function)
                                    .map(|entry| entry.symbol.as_str())
                                    .unwrap_or("unknown");
                                driver.check(
                                    &format!(
                                        "cuGraphAddKernelNode_v2 for graph {} node {} kernel {symbol} (grid {grid:?}, block {block:?}, shared {shared})",
                                        graph.name, nodes.len()
                                    ),
                                    status,
                                )?;
                            }
                            for attribute in attributes {
                                let bytes = self.bind(&attribute.value)?;
                                let mut value = [0u64; 8];
                                std::ptr::copy_nonoverlapping(
                                    bytes.as_ptr(),
                                    value.as_mut_ptr().cast(),
                                    64,
                                );
                                let mut status = (driver.graph_attribute)(
                                    result,
                                    attribute.id,
                                    value.as_ptr().cast(),
                                );
                                if attribute.id == 2 && value[0] as u32 != 0 && status == 720 {
                                    self.clamp_cooperative_launch(&mut params)?;
                                    driver.check(
                                        "cuGraphKernelNodeSetParams_v2",
                                        (driver.graph_kernel_params)(result, &params),
                                    )?;
                                    status = (driver.graph_attribute)(
                                        result,
                                        attribute.id,
                                        value.as_ptr().cast(),
                                    );
                                }
                                driver.check("cuGraphKernelNodeSetAttribute", status)?;
                            }
                        }
                        Node::Memset {
                            destination,
                            pitch,
                            value,
                            element_size,
                            width,
                            height,
                        } => {
                            let params = MemsetParams {
                                destination: self.address(destination),
                                pitch: *pitch,
                                value: *value,
                                element_size: *element_size,
                                width: *width,
                                height: *height,
                            };
                            driver.check(
                                "cuGraphAddMemsetNode",
                                (driver.graph_memset)(
                                    &mut result,
                                    handle,
                                    null(),
                                    0,
                                    &params,
                                    self.context,
                                ),
                            )?;
                        }
                        Node::Empty => {
                            driver.check(
                                "cuGraphAddEmptyNode",
                                (driver.graph_empty)(&mut result, handle, null(), 0),
                            )?;
                        }
                        Node::EventWait { event } => {
                            driver.check(
                                "cuGraphAddEventWaitNode",
                                (driver.graph_event_wait)(
                                    &mut result,
                                    handle,
                                    null(),
                                    0,
                                    self.events[event],
                                ),
                            )?;
                        }
                        Node::Copy {
                            source,
                            destination,
                            nbytes,
                        } => {
                            let endpoint = |reference| CopyEndpoint {
                                memory_type: 2,
                                device: self.address(reference),
                                pitch: *nbytes,
                                height: 1,
                                ..CopyEndpoint::default()
                            };
                            let params = CopyParams {
                                source: endpoint(source),
                                destination: endpoint(destination),
                                width: *nbytes,
                                height: 1,
                                depth: 1,
                            };
                            driver.check(
                                "cuGraphAddMemcpyNode",
                                (driver.graph_copy)(
                                    &mut result,
                                    handle,
                                    null(),
                                    0,
                                    &params,
                                    self.context,
                                ),
                            )?;
                        }
                    }
                    nodes.push(result);
                    if let Some((layer, first)) = inject.take() {
                        injections.push((result, layer, first));
                    }
                    phase.advance(1);
                }
                let mut dependencies = format::Dependencies::new(graph.node_count);
                let add_dependencies = |sources: &mut Vec<Handle>,
                                        destinations: &mut Vec<Handle>,
                                        data: &mut Vec<[u8; 8]>|
                 -> Result<()> {
                    if sources.is_empty() {
                        return Ok(());
                    }
                    let pairs: Vec<(u64, u64)> = sources
                        .iter()
                        .zip(destinations.iter())
                        .map(|(source, destination)| (*source as u64, *destination as u64))
                        .collect();
                    driver.check(
                        &format!(
                            "cuGraphAddDependencies_v2 for graph {} ({} edges, {} nodes, first {:?})",
                            graph.name,
                            sources.len(),
                            nodes.len(),
                            &pairs[..pairs.len().min(4)]
                        ),
                        (driver.graph_edges)(
                            handle,
                            sources.as_ptr(),
                            destinations.as_ptr(),
                            data.as_ptr(),
                            data.len(),
                        ),
                    )?;
                    sources.clear();
                    destinations.clear();
                    data.clear();
                    Ok(())
                };
                for begin in (0..graph.edge_count).step_by(4096) {
                    let mut sources = Vec::new();
                    let mut destinations = Vec::new();
                    let mut data = Vec::new();
                    for _ in begin..(begin + 4096).min(graph.edge_count) {
                        let edge = protobuf::edge(records.read()?)?;
                        dependencies.add(&edge)?;
                        if data.last().is_some_and(|previous| previous != &edge.data) {
                            // A mixed batch can apply its first annotation to every
                            // edge. Flush at each change so programmatic ports and
                            // types survive without changing captured edge order.
                            add_dependencies(&mut sources, &mut destinations, &mut data)?;
                        }
                        sources.push(nodes[edge.source]);
                        destinations.push(nodes[edge.destination]);
                        data.push(edge.data);
                    }
                    add_dependencies(&mut sources, &mut destinations, &mut data)?;
                }
                dependencies.finish()?;
                records.finish()?;
                for (dependency, layer, first) in &injections {
                    // Argument 15 of the flat MoE node is the routed-count vector: reading
                    // it right after the layer's MoE node keeps that layer's popularity
                    // before the shared scratch is overwritten by the next layer.
                    let (dependency, layer, first) = (*dependency, *layer, *first);
                    let counters = &self.residency.as_ref().expect("residency prepared").counters;
                    let function = counters.function;
                    let (table, experts) = (counters.table, counters.experts as u32);
                    let mut values = [
                        first.to_ne_bytes().to_vec(),
                        table.to_ne_bytes().to_vec(),
                        layer.to_ne_bytes().to_vec(),
                        experts.to_ne_bytes().to_vec(),
                    ];
                    let mut pointers: Vec<_> =
                        values.iter_mut().map(|bytes| bytes.as_mut_ptr().cast()).collect();
                    let mut params = KernelParams {
                        function,
                        grid: [1, 1, 1],
                        block: [experts, 1, 1],
                        shared: 0,
                        arguments: pointers.as_mut_ptr(),
                        extra: null_mut(),
                        kernel: null_mut(),
                        context: null_mut(),
                    };
                    let mut node = null_mut();
                    let status =
                        (driver.graph_kernel)(&mut node, handle, &dependency, 1, &params);
                    driver.check(
                        &format!(
                            "cuGraphAddKernelNode_v2 (residency counter, graph {} layer {layer})",
                            graph.name
                        ),
                        status,
                    )?;
                    crate::residency::note(format!(
                        "graph {}: counts for layer {layer} hooked at {first:#x}",
                        graph.name
                    ));
                }
                if !pointer_tables.is_empty()
                    && let Some(residency) = self.residency.as_mut()
                {
                    for (layer, bases) in pointer_tables.drain(..) {
                        // The same layer appears in every graph, so one set per graph is the norm.
                        // A layer with two MoE nodes hands over two sets per graph, and a move then
                        // rewrites tables of a node that is not the layer's own.
                        let sets = residency.tables.entry(layer).or_default();
                        if sets.iter().any(|seen| *seen == bases) {
                            continue;
                        }
                        sets.push(bases);
                    }
                }
                if std::env::var("FLARE_DEBUG_GRAPH_ARGS").is_ok() {
                    // The handle is destroyed right after instantiation, so the walk
                    // must happen here, with the template still alive.
                    unsafe { self.debug_graph_arguments(&graph.name, handle, &symbols)? };
                }
                let mut executable = null_mut();
                driver.check(
                    "cuGraphInstantiateWithFlags",
                    (driver.graph_instantiate)(&mut executable, handle, graph.flags),
                )?;
                self.executables.push(executable);
                self.names.push(graph.name.clone());
                driver.check(
                    "cuGraphUpload",
                    (driver.graph_upload)(executable, null_mut()),
                )?;
                driver.check("cuCtxSynchronize", (driver.context_sync)())?;
                driver.check("cuGraphDestroy", (driver.graph_destroy)(handle))?;
                self.templates.pop();
                phase.advance(1);
            }
            self.functions.clear();
            driver.check("cuCtxSynchronize", (driver.context_sync)())?;
            if let Some(residency) = self.residency.as_ref() {
                let mut sets: Vec<(u32, usize)> = residency
                    .tables
                    .iter()
                    .map(|(layer, seen)| (*layer, seen.len()))
                    .collect();
                sets.sort_unstable();
                let doubled: Vec<u32> = sets
                    .iter()
                    .filter(|(_, count)| *count > 1)
                    .map(|(layer, _)| *layer)
                    .collect();
                crate::residency::note(format!(
                    "pointer tables: {} layers, sets per layer {:?}..{:?}, doubled {doubled:?}",
                    sets.len(),
                    sets.iter().map(|(_, count)| *count).min(),
                    sets.iter().map(|(_, count)| *count).max()
                ));
            }
        }
        Ok(())
    }

    unsafe fn clamp_cooperative_launch(&self, params: &mut KernelParams) -> Result<()> {
        let threads = params
            .block
            .iter()
            .try_fold(1i32, |n, &dim| n.checked_mul(i32::try_from(dim).ok()?))
            .ok_or_else(|| invalid("cooperative kernel block size overflow"))?;
        let (mut blocks_per_sm, mut sms) = (0, 0);
        unsafe {
            self.driver.check(
                "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                (self.driver.occupancy)(
                    &mut blocks_per_sm,
                    params.function,
                    threads,
                    params.shared as usize,
                ),
            )?;
            self.driver.check(
                "cuDeviceGetAttribute",
                (self.driver.device_attribute)(&mut sms, 16, self.device),
            )?;
        }
        if blocks_per_sm <= 0 || sms <= 0 {
            return Err(invalid("cooperative kernel has no resident CTA capacity"));
        }
        let capacity = blocks_per_sm as u64 * sms as u64;
        params.grid = clamp_cooperative_grid(params.grid, capacity)?;
        Ok(())
    }

    pub fn graph_names(&self) -> &[String] {
        &self.names
    }

    /// The rank's prefix checkpoint storage, present after cache allocation.
    pub fn cache_geometry(&self) -> Option<&flare_selene::CacheGeometry> {
        self.cache.as_ref()
    }

    pub(super) fn context_handle(&self) -> (usize, i32) {
        (self.context as usize, self.device)
    }

    pub fn graph_bundle(&self) -> GraphBundle {
        GraphBundle {
            context: self.context as usize,
            device: self.device,
            graph_execs: self.executables.iter().map(|v| *v as usize).collect(),
            buffers: self
                .allocations
                .values()
                .filter(|a| !matches!(a.memory, Memory::Peer))
                .map(|a| BufferSpan {
                    address: a.address as usize,
                    nbytes: a.nbytes,
                })
                .collect(),
        }
    }

    pub fn allocation(&self, name: &str) -> Result<BufferSpan> {
        let a = self
            .allocations
            .get(name)
            .ok_or_else(|| invalid(format!("unknown allocation {name:?}")))?;
        Ok(BufferSpan {
            address: a.address as usize,
            nbytes: a.nbytes,
        })
    }

    /// Copy an allocation after the caller has drained every replay that uses it.
    pub fn download(&self, name: &str) -> Result<Vec<u8>> {
        let a = self.allocation(name)?;
        let mut bytes = vec![0u8; a.nbytes];
        // SAFETY: The allocation remains owned by self and the output is sized to it.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver
                .check("cuCtxSynchronize", (self.driver.context_sync)())?;
            self.driver.check(
                "cuMemcpyDtoH_v2",
                (self.driver.download)(bytes.as_mut_ptr().cast(), a.address as u64, bytes.len()),
            )?;
        }
        Ok(bytes)
    }

    /// Copy `len` bytes at `offset` inside a named allocation.
    pub fn download_range(&self, name: &str, offset: usize, len: usize) -> Result<Vec<u8>> {
        let span = self.allocation(name)?;
        if offset + len > span.nbytes {
            return Err(invalid(format!(
                "download_range {name:?}: {offset}+{len} exceeds {} bytes",
                span.nbytes
            )));
        }
        let mut bytes = vec![0u8; len];
        // SAFETY: the range is checked against the allocation's own extent.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver
                .check("cuCtxSynchronize", (self.driver.context_sync)())?;
            self.driver.check(
                "cuMemcpyDtoH_v2",
                (self.driver.download)(
                    bytes.as_mut_ptr().cast(),
                    span.address as u64 + offset as u64,
                    len,
                ),
            )?;
        }
        Ok(bytes)
    }

    /// Replace allocation contents after draining replay on the owned context.
    pub fn upload(&self, name: &str, bytes: &[u8]) -> Result<()> {
        let a = self.allocation(name)?;
        if bytes.len() != a.nbytes {
            return Err(invalid("upload size differs from allocation"));
        }
        // SAFETY: The owned allocation and input span have equal validated sizes.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver
                .check("cuCtxSynchronize", (self.driver.context_sync)())?;
            self.driver.check(
                "cuMemcpyHtoD_v2",
                (self.driver.upload)(a.address as u64, bytes.as_ptr().cast(), bytes.len()),
            )?;
        }
        Ok(())
    }

    /// Diagnostic: write `bytes` at `offset` inside a named allocation.
    pub fn upload_at(&self, name: &str, offset: usize, bytes: &[u8]) -> Result<()> {
        let span = self.allocation(name)?;
        if offset + bytes.len() > span.nbytes {
            return Err(invalid(format!(
                "upload_at {name:?}: {offset}+{} exceeds {} bytes",
                bytes.len(),
                span.nbytes
            )));
        }
        // SAFETY: bounds are checked against the allocation's own extent.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver
                .check("cuCtxSynchronize", (self.driver.context_sync)())?;
            self.driver.check(
                "cuMemcpyHtoD_v2",
                (self.driver.upload)(
                    span.address as u64 + offset as u64,
                    bytes.as_ptr().cast(),
                    bytes.len(),
                ),
            )?;
        }
        Ok(())
    }

    /// Build the step-boundary residency binding from the configured layout and the
    /// injected counters; absent when the core was loaded without a residency layout.
    pub fn residency_binding(
        &self,
    ) -> Result<Option<Arc<crate::residency::controller::Binding>>> {
        let Some(residency) = self.residency.as_ref() else {
            return Ok(None);
        };
        use crate::residency::controller::DeviceIo as _;
        let mut allocs: HashMap<String, (u64, usize)> = self
            .allocations
            .iter()
            .map(|(name, storage)| (name.clone(), (storage.address, storage.nbytes)))
            .collect();
        allocs.insert(
            COUNTER_ALLOC.to_owned(),
            (residency.counters.table, residency.counters.table_bytes),
        );
        let experts = residency.counters.experts as u64;
        let settings = residency.config.settings.clone();
        let io = Arc::new(crate::residency::io::DriverIo::new(
            self.driver.clone(),
            self.context,
            self.device,
            allocs,
        )?);
        let mut layers = Vec::with_capacity(residency.config.layers.len());
        for layout in &residency.config.layers {
            // The bank name carries its declared VRAM prefix: mixed-<index>-<bytes>.
            let device_bytes = layout
                .banks
                .first()
                .and_then(|bank| bank.alloc.rsplit('-').next())
                .and_then(|bytes| bytes.parse::<u64>().ok())
                .unwrap_or(0);
            let row_bytes = layout.banks.first().map(|bank| bank.row_bytes).unwrap_or(1);
            let slots_in_vram = (device_bytes / row_bytes.max(1)) as usize;
            let counts = crate::residency::layout::Place {
                alloc: COUNTER_ALLOC.to_owned(),
                offset: layout.layer as u64 * experts * 8,
                row_bytes: 8,
            };
            // The pack ships its own expert → slot map; the plan must start from that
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
            // Nine per-expert tables, one address per expert each: a node is one region
            // of `EXL3_BLOCKS * experts * 8` bytes, so the bases must be exactly that
            // far apart. The graph walk checked the same stride against 3072; here the
            // layer's own expert count holds the tables to it.
            let stride = layout.experts as u64 * 8;
            let mut nodes = Vec::new();
            for bases in residency
                .tables
                .get(&layout.layer)
                .cloned()
                .unwrap_or_default()
            {
                let base = *bases
                    .first()
                    .ok_or_else(|| invalid("residency: pointer set without tables"))?;
                for (index, at) in bases.iter().enumerate() {
                    let want = base + index as u64 * stride;
                    if *at != want {
                        return Err(invalid(format!(
                            "layer {}: pointer table {index} at {at:#x}, expected {want:#x}",
                            layout.layer
                        )));
                    }
                }
                nodes.push(crate::residency::controller::GraphNode {
                    base: crate::residency::controller::Address::at(base),
                    experts: layout.experts as usize,
                });
            }
            layers.push(crate::residency::controller::LayerState::new(
                layout.clone(),
                counts,
                slots_in_vram,
                order,
                nodes,
            )?);
        }
        if layers.is_empty() {
            return Ok(None);
        }
        let row_bytes = layers
            .first()
            .map(|state| state.layout.tables().map(|place| place.row_bytes).sum())
            .unwrap_or(1);
        crate::residency::note(format!(
            "binding: {} layers, {row_bytes} B per expert row, publish every {} steps",
            layers.len(),
            settings.publish_every
        ));
        // A map that survives a restart is the point of the policy's memory: the first
        // production run learns the traffic, and later runs start from it. One file per
        // rank, since each rank owns its own copy of the parked layers.
        let map_path = model_root()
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
        Ok(Some(Arc::new(crate::residency::controller::Binding::new(
            io, controller,
        ))))
    }

    /// Register this rank's integrators, in the order the caller wants them run.
    pub(crate) fn attach(&mut self, hooks: Vec<Box<dyn crate::hooks::Hooks>>) {
        self.hooks.extend(hooks);
    }

    /// Every allocation is known and no graph is captured yet.
    pub(crate) fn run_weights_hooks(&mut self) -> Result<()> {
        let allocations: HashMap<String, (u64, usize)> = self
            .allocations
            .iter()
            .map(|(name, storage)| (name.clone(), (storage.address, storage.nbytes)))
            .collect();
        for hook in &mut self.hooks {
            hook.on_weights_loaded(&crate::hooks::AssetsCtx {
                allocations: &allocations,
            })?;
        }
        Ok(())
    }

    /// Load the injected route-count kernel and its table when a residency layout is
    /// configured. The table holds two candidacy rows per layer so the run can tell
    /// which MoE argument really carries the routed counts.
    unsafe fn prepare_residency(&mut self) -> Result<()> {
        let Some(root) = model_root() else {
            crate::residency::note("off: the pack root is unknown");
            return Ok(());
        };
        let path = root.join("residency.json");
        if !path.is_file() {
            crate::residency::note(format!("off: no {}", path.display()));
            return Ok(());
        }
        let config = Arc::new(crate::residency::layout::load_config(&path)?);
        let experts = config
            .layers
            .first()
            .map(|layer| layer.experts as usize)
            .unwrap_or(0);
        if experts == 0 {
            return Ok(());
        }
        let rows = COUNTER_ROWS;
        let table_bytes = rows * experts * 8;
        let image: &[u8] = include_bytes!("../residency/kernels/residency_count.cubin");
        let mut module = null_mut();
        self.driver
            .check("cuModuleLoadData(residency_count)", unsafe {
                (self.driver.module_load)(&mut module, image.as_ptr().cast())
            })?;
        let mut function = null_mut();
        self.driver
            .check("cuModuleGetFunction(residency_count)", unsafe {
                (self.driver.function)(&mut function, module, b"residency_count\0".as_ptr().cast())
            })?;
        let mut table = 0u64;
        self.driver
            .check("cuMemAlloc(residency counters)", unsafe {
                (self.driver.allocate)(&mut table, table_bytes)
            })?;
        self.driver
            .check("cuMemsetD8(residency counters)", unsafe {
                (self.driver.zero)(table, 0, table_bytes)
            })?;
        self.modules.push(module);
        crate::residency::note(format!(
            "counters: {rows} rows x {experts} experts = {table_bytes} B at {table:#x}, {} layers",
            config.layers.len()
        ));
        if let Ok(path) = std::env::var("FLARE_DEBUG_COUNTERS") {
            // Touch `<path>.go` to dump the table between replays; the engine keeps
            // running, so a live workload can be sampled without restarting it.
            let driver = self.driver.clone();
            let context = self.context as usize;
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
                            let target = format!("{path}.{}", generation);
                            generation += 1;
                            std::fs::write(&target, &bytes)
                                .map(|()| format!("{} rows -> {target}", rows * experts))
                                .map_err(|error| error.to_string())
                        }
                        code => Err(format!("cuMemcpyDtoH failed with {code}")),
                    };
                    match outcome {
                        Ok(written) => crate::residency::note(format!(
                            "counters dumped to {path}: {written}"
                        )),
                        Err(error) => crate::residency::note(format!(
                            "counters dump to {path} failed: {error}"
                        )),
                    }
                    let _ = std::fs::remove_file(&trigger);
                }
            });
        }
        self.residency = Some(Residency {
            config,
            counters: Counters {
                module,
                function,
                table,
                table_bytes,
                experts,
            },
            tables: HashMap::new(),
        });
        Ok(())
    }

    /// Record kernel nodes whose arguments name a parked layer's `hot_map`, with the
    /// whole argument signature. Needs `FLARE_DEBUG_LAYOUT`; appends one line per hit
    /// to the file named by `FLARE_DEBUG_GRAPH_ARGS`.
    ///
    /// # Safety
    /// `graph` must be a live kernel-node graph in the current context; every cast
    /// below resolves optional driver symbols whose signatures CUDA documents.
    unsafe fn debug_graph_arguments(
        &self,
        name: &str,
        graph: Handle,
        symbols: &HashMap<Handle, String>,
    ) -> Result<()> {
        type GetNodes = unsafe extern "C" fn(Handle, *mut Handle, *mut usize) -> c_int;
        type GetType = unsafe extern "C" fn(Handle, *mut c_int) -> c_int;
        type GetParams = unsafe extern "C" fn(Handle, *mut KernelParams) -> c_int;
        use std::os::raw::{c_int, c_void};
        let (Ok(path), Ok(layout_path)) = (
            std::env::var("FLARE_DEBUG_GRAPH_ARGS"),
            std::env::var("FLARE_DEBUG_LAYOUT"),
        ) else {
            return Ok(());
        };
        let layers = crate::residency::layout::load(std::path::Path::new(&layout_path))?;
        let maps: Vec<(u64, u32)> = layers
            .iter()
            .filter_map(|layer| {
                self.allocations.get(&layer.hot_map.alloc).map(|storage| {
                    (storage.address as u64 + layer.hot_map.offset, layer.layer)
                })
            })
            .collect();
        let resolve = |symbol: &str| self.driver.optional(symbol);
        let (Some(get_nodes), Some(get_type), Some(get_params)) = (
            resolve("cuGraphGetNodes")
                .map(|raw| std::mem::transmute::<*const c_void, GetNodes>(raw)),
            resolve("cuGraphNodeGetType")
                .map(|raw| std::mem::transmute::<*const c_void, GetType>(raw)),
            resolve("cuGraphKernelNodeGetParams")
                .map(|raw| std::mem::transmute::<*const c_void, GetParams>(raw)),
        ) else {
            crate::residency::note("graph walk skipped: driver lacks the graph node API");
            return Ok(());
        };
        let mut count = 0usize;
        self.driver
            .check("cuGraphGetNodes", get_nodes(graph, null_mut(), &mut count))?;
        let mut nodes = vec![0 as Handle; count];
        self.driver
            .check("cuGraphGetNodes", get_nodes(graph, nodes.as_mut_ptr(), &mut count))?;
        let mut hits = 0usize;
        let mut report = String::new();
        for (node_index, node) in nodes.iter().enumerate() {
            let mut kind = 0i32;
            if get_type(*node, &mut kind) != 0 || kind != 0 {
                continue;
            }
            let mut params: KernelParams = std::mem::zeroed();
            if get_params(*node, &mut params) != 0 || params.arguments.is_null() {
                continue;
            }
            let mut values = Vec::new();
            let mut index = 0usize;
            while index < 64 {
                let (mut size, mut offset) = (0usize, 0usize);
                if (self.driver.parameter_info)(params.function, index, &mut size, &mut offset) != 0
                {
                    break;
                }
                let location = *params.arguments.add(index) as *const u8;
                if location.is_null() {
                    values.push(0);
                } else {
                    let mut buffer = [0u8; 8];
                    std::ptr::copy_nonoverlapping(location, buffer.as_mut_ptr(), size.min(8));
                    values.push(u64::from_le_bytes(buffer));
                }
                index += 1;
            }
            let layer = values
                .iter()
                .find_map(|value| {
                    maps.iter()
                        .find(|(address, _)| address == value)
                        .map(|(_, layer)| *layer)
                })
                .map(|layer| layer.to_string())
                .unwrap_or_else(|| "-".to_owned());
            if layer != "-" {
                hits += 1;
            }
            let symbol = symbols
                .get(&params.function)
                .map(String::as_str)
                .unwrap_or("?");
            report.push_str(&format!(
                "{name}\t{node_index}\t{layer}\t{symbol}\t{}\n",
                values
                    .iter()
                    .map(|value| format!("{value:#x}"))
                    .collect::<Vec<_>>()
                    .join(",")
            ));
            // A MoE node carries nine per-expert pointer tables, 3072 bytes apart: three
            // trellis banks and six scale tables. Reading their first two entries recovers
            // each table's base address and row stride, i.e. the layer's real layout.
            let locate = |va: u64| -> Option<(String, usize)> {
                self.allocations
                    .iter()
                    .find(|(_, storage)| {
                        let base = storage.address as u64;
                        base <= va && va < base + storage.nbytes as u64
                    })
                    .map(|(name, storage)| (name.clone(), (va - storage.address as u64) as usize))
            };
            let arena = layers
                .first()
                .map(|layer| layer.hot_map.alloc.clone())
                .unwrap_or_default();
            let tables = (0..values.len().saturating_sub(8)).find(|start| {
                (0..9).all(|index| {
                    let va = values[start + index];
                    let Some((name, _)) = locate(va) else {
                        return false;
                    };
                    name == arena && (index == 0 || va - values[start + index - 1] == 3072)
                })
            });
            if let Some(start) = tables {
                let mut line = String::new();
                for index in 0..9 {
                    let va = values[start + index];
                    let Some((name, offset)) = locate(va) else {
                        continue;
                    };
                    let Ok(header) = self.download_range(&name, offset, 16) else {
                        continue;
                    };
                    let base = u64::from_le_bytes(header[0..8].try_into().unwrap());
                    let next = u64::from_le_bytes(header[8..16].try_into().unwrap());
                    line.push_str(&format!(
                        "{index}:{name}:{offset}:{base:#x}:{:#x} ",
                        next.wrapping_sub(base)
                    ));
                }
                report.push_str(&format!(
                    "{name}\ttables\t{node_index}\t{layer}\t{symbol}\t{line}\n"
                ));
            }
        }
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|error| invalid(format!("FLARE_DEBUG_GRAPH_ARGS {path}: {error}")))?;
        file.write_all(report.as_bytes())
            .map_err(|error| invalid(format!("FLARE_DEBUG_GRAPH_ARGS write: {error}")))?;
        crate::residency::note(format!(
            "graph {name}: {count} nodes, {hits} mention a parked map, {} maps known",
            maps.len()
        ));
        Ok(())
    }

    /// Diagnostic hooks (experiments only):
    /// `FLARE_DEBUG_ALLOCS=<path>` dumps `name<TAB>bytes<TAB>address<TAB>memory`,
    /// `FLARE_DEBUG_POKE=<name>:<offset>:<u32>,...` writes little-endian u32 words.
    pub fn debug_probe(&self) -> Result<()> {
        if let Ok(path) = std::env::var("FLARE_DEBUG_ALLOCS") {
            if !path.is_empty() {
                let mut entries: Vec<(&String, &Storage)> = self.allocations.iter().collect();
                entries.sort_by_key(|(name, _)| name.to_string());
                let mut out = String::new();
                for (name, storage) in entries {
                    let memory = match storage.memory {
                        Memory::Device => "device",
                        Memory::MappedHost => "host",
                        Memory::Peer => "peer",
                    };
                    out.push_str(&format!(
                        "{}\t{}\t{:#x}\t{}\n",
                        name, storage.nbytes, storage.address, memory
                    ));
                }
                std::fs::write(&path, out)
                    .map_err(|error| invalid(format!("FLARE_DEBUG_ALLOCS {path}: {error}")))?;
            }
        }
        if let Ok(spec) = std::env::var("FLARE_DEBUG_DUMP") {
            // "<alloc>:<offset>:<len>:<path>[;<alloc>:<offset>:<len>:<path>]": raw bytes
            // of device ranges, several per run.
            for item in spec.split(';').filter(|item| !item.is_empty()) {
                let parts: Vec<&str> = item.split(':').collect();
                if parts.len() != 4 {
                    return Err(invalid(format!("FLARE_DEBUG_DUMP {item:?}")));
                }
                let offset: usize = parts[1]
                    .parse()
                    .map_err(|_| invalid("FLARE_DEBUG_DUMP offset"))?;
                let len: usize = parts[2]
                    .parse()
                    .map_err(|_| invalid("FLARE_DEBUG_DUMP len"))?;
                let mut file = std::fs::File::create(parts[3])
                    .map_err(|error| invalid(format!("FLARE_DEBUG_DUMP {}: {error}", parts[3])))?;
                let started = std::time::Instant::now();
                let chunk = 64 << 20;
                let mut written = 0usize;
                while written < len {
                    let take = chunk.min(len - written);
                    let bytes = self.download_range(parts[0], offset + written, take)?;
                    use std::io::Write;
                    file.write_all(&bytes)
                        .map_err(|error| invalid(format!("FLARE_DEBUG_DUMP write: {error}")))?;
                    written += take;
                }
                crate::residency::note(format!(
                    "dumped {written} bytes of {} +{offset} to {} in {:?}",
                    parts[0],
                    parts[3],
                    started.elapsed()
                ));
            }
        }
        if let Ok(path) = std::env::var("FLARE_DEBUG_LAYOUT") {
            // Layout-driven residency experiments (see `residency::layout`):
            // `FLARE_DEBUG_SWAP_SLOTS=<layer>:<slotA>:<slotB>` swaps the map entries only;
            // `FLARE_DEBUG_ROTATE_LAYER=<layer>:<slotA>:<slotB>` exchanges the experts that
            // own both slots — every per-slot row (three banks, six scale tables) and the map
            // — which must leave the model output identical.
            let layers = crate::residency::layout::load(std::path::Path::new(&path))?;
            let rotate = std::env::var("FLARE_DEBUG_ROTATE_LAYER").ok();
            let swap = std::env::var("FLARE_DEBUG_SWAP_SLOTS").ok();
            let spec = rotate.as_deref().or(swap.as_deref()).unwrap_or_default();
            if !spec.is_empty() {
                let fields: Vec<&str> = spec.split(':').collect();
                if fields.len() != 3 {
                    return Err(invalid(format!("residency hook {spec:?}")));
                }
                let layer: u32 = fields[0]
                    .parse()
                    .map_err(|_| invalid("residency hook layer"))?;
                let slot_a: usize = fields[1]
                    .parse()
                    .map_err(|_| invalid("residency hook slotA"))?;
                let slot_b: usize = fields[2]
                    .parse()
                    .map_err(|_| invalid("residency hook slotB"))?;
                let plan = layers
                    .iter()
                    .find(|plan| plan.layer == layer)
                    .ok_or_else(|| invalid(format!("no parked layer {layer} in the layout")))?;
                let experts = plan.experts as usize;
                if slot_a >= experts || slot_b >= experts || slot_a == slot_b {
                    return Err(invalid("residency hook slot out of range or equal"));
                }
                let map_offset = plan.hot_map.offset as usize;
                let map_len = plan.map_bytes();
                let mut map = self.download_range(&plan.hot_map.alloc, map_offset, map_len)?;
                let order = plan.order(&map)?;
                let (expert_a, expert_b) = (order[slot_a], order[slot_b]);
                crate::residency::note(format!(
                    "layer {layer}: slot {slot_a} holds expert {expert_a}, slot {slot_b} holds expert {expert_b}, action {}",
                    if rotate.is_some() { "rotate" } else { "map-only" }
                ));
                if rotate.is_some() {
                    let started = std::time::Instant::now();
                    let mut bytes = 0usize;
                    let mut verified = 0usize;
                    for place in plan.tables() {
                        let (source, len) =
                            place.row(crate::residency::Slot::of(slot_a));
                        let (target, _) = place.row(crate::residency::Slot::of(slot_b));
                        let table = std::time::Instant::now();
                        // Read both rows first: the swap is then two writes and the
                        // readback below proves the exchange byte for byte.
                        let from_source = self.download_range(&place.alloc, source, len)?;
                        let from_target = self.download_range(&place.alloc, target, len)?;
                        self.upload_at(&place.alloc, source, &from_target)?;
                        self.upload_at(&place.alloc, target, &from_source)?;
                        let check_source = self.download_range(&place.alloc, source, len)?;
                        let check_target = self.download_range(&place.alloc, target, len)?;
                        if check_source != from_target || check_target != from_source {
                            return Err(invalid(format!(
                                "layer {layer}: {} rows {slot_a}/{slot_b} did not exchange",
                                place.alloc
                            )));
                        }
                        verified += 1;
                        bytes += 2 * len;
                        crate::residency::note(format!(
                            "layer {layer}: {} +{source} <-> +{target} ({len} B, exchanged) in {:?}",
                            place.alloc,
                            table.elapsed()
                        ));
                    }
                    crate::residency::note(format!(
                        "layer {layer}: rotated {verified}/{} tables, {} B between slots {slot_a} and {slot_b} in {:?}",
                        plan.banks.len() + plan.aux.len(),
                        bytes,
                        started.elapsed()
                    ));
                }
                let (entry_a, entry_b) = (expert_a as usize * 4, expert_b as usize * 4);
                for byte in 0..4 {
                    map.swap(entry_a + byte, entry_b + byte);
                }
                self.upload_at(&plan.hot_map.alloc, map_offset, &map)?;
                let readback = self.download_range(&plan.hot_map.alloc, map_offset, map_len)?;
                let check = plan.order(&readback)?;
                if check[slot_a] != expert_b || check[slot_b] != expert_a {
                    return Err(invalid(format!(
                        "layer {layer}: map did not swap slots {slot_a} and {slot_b}"
                    )));
                }
                crate::residency::note(format!(
                    "layer {layer}: map now puts expert {expert_b} at slot {slot_a} and expert {expert_a} at slot {slot_b}, permutation intact"
                ));
            }
        }
        
        if let Ok(spec) = std::env::var("FLARE_DEBUG_POKE") {
            for item in spec.split(',').filter(|item| !item.is_empty()) {
                let mut parts = item.split(':');
                let (Some(name), Some(offset), Some(value)) =
                    (parts.next(), parts.next(), parts.next())
                else {
                    return Err(invalid(format!("FLARE_DEBUG_POKE entry {item:?}")));
                };
                let offset: usize = offset
                    .parse()
                    .map_err(|_| invalid(format!("FLARE_DEBUG_POKE offset {offset:?}")))?;
                let value: u32 = value
                    .parse()
                    .map_err(|_| invalid(format!("FLARE_DEBUG_POKE value {value:?}")))?;
                self.upload_at(name, offset, &value.to_le_bytes())?;
                eprintln!("flare: poked {name} +{offset} = {value}");
            }
        }
        if let Ok(spec) = std::env::var("FLARE_DEBUG_COPY_ROWS") {
            // "<bank>:<slotA>:<slotB>;..." exchanges whole expert rows between two
            // slots of one bank, moving data across the VRAM/host boundary.
            for item in spec.split(';').filter(|item| !item.is_empty()) {
                let parts: Vec<&str> = item.split(':').collect();
                if parts.len() != 3 {
                    return Err(invalid(format!("FLARE_DEBUG_COPY_ROWS {item:?}")));
                }
                let (name, slot_a, slot_b) = (parts[0], parts[1], parts[2]);
                let slot_a: usize = slot_a
                    .parse()
                    .map_err(|_| invalid("FLARE_DEBUG_COPY_ROWS slotA"))?;
                let slot_b: usize = slot_b
                    .parse()
                    .map_err(|_| invalid("FLARE_DEBUG_COPY_ROWS slotB"))?;
                let nbytes = self.allocations[name].nbytes;
                let row = nbytes / 384;
                if slot_a >= 384 || slot_b >= 384 {
                    return Err(invalid("FLARE_DEBUG_COPY_ROWS slot out of range"));
                }
                eprintln!(
                    "flare: copy rows {name}: slot {slot_a} <-> {slot_b}, row {row} bytes, total {nbytes}"
                );
                let started = std::time::Instant::now();
                let left = self.download_range(name, slot_a * row, row)?;
                let right = self.download_range(name, slot_b * row, row)?;
                self.upload_at(name, slot_a * row, &right)?;
                self.upload_at(name, slot_b * row, &left)?;
                eprintln!("flare: rows copied in {:?}", started.elapsed());
            }
        }
        
        
        
        
        
        Ok(())
    }
}

impl Drop for NativeResources {
    fn drop(&mut self) {
        // SAFETY: This owner is the sole resource destroyer. On a failed drain,
        // retain the driver and all GPU resources until process termination.
        unsafe {
            let mut previous = null_mut();
            (self.driver.context_get)(&mut previous);
            if (self.driver.context_set)(self.context) != 0 || (self.driver.context_sync)() != 0 {
                std::mem::forget(self.driver.clone());
                return;
            }
            for executable in self.executables.iter().rev() {
                (self.driver.executable_destroy)(*executable);
            }
            for graph in self.templates.iter().rev() {
                (self.driver.graph_destroy)(*graph);
            }
            for event in self.events.values() {
                (self.driver.event_destroy)(*event);
            }
            for module in self.modules.iter().rev() {
                (self.driver.module_unload)(*module);
            }
            for allocation in self.allocations.values() {
                if allocation.nbytes == 0 {
                    continue;
                }
                match (allocation.memory, allocation.fixed) {
                    (Memory::Device, false) => {
                        (self.driver.free)(allocation.base);
                    }
                    (Memory::Device, true) => {
                        for &(address, bytes) in &allocation.mappings {
                            (self.driver.unmap)(address, bytes);
                        }
                    }
                    (Memory::MappedHost, _) => {
                        #[cfg(unix)]
                        {
                            (self.driver.host_unregister)(allocation.address as Handle);
                            libc::munmap(allocation.address as Handle, allocation.nbytes);
                        }
                    }
                    (Memory::Peer, _) => {}
                }
            }
            #[cfg(windows)]
            for &(address, bytes) in self.host_mappings.iter().rev() {
                (self.driver.unmap)(address, bytes);
            }
            for (address, size) in self.reservations.iter().rev() {
                (self.driver.release_address)(*address, *size);
            }
            (self.driver.context_destroy)(self.context);
            if previous != self.context {
                (self.driver.context_set)(previous);
            }
        }
    }
}

/// TP3 merged expert bank (`mixed-<index>-<device bytes>`): device bytes of a VRAM/host-NUMA allocation.
pub(super) fn mixed_device_bytes(allocation: &format::Allocation) -> Option<usize> {
    mixed_device_bytes_named(&allocation.name, allocation.nbytes as u64).map(|bytes| bytes as usize)
}

/// Same, from an allocation name and size (wire bundle indexes carry names, not `format::Allocation`s).
/// A declared device prefix larger than the allocation is rejected (treated as a plain device allocation)
/// instead of underflowing the host tail size.
pub(super) fn mixed_device_bytes_named(name: &str, nbytes: u64) -> Option<u64> {
    let rest = name.strip_prefix("mixed-")?;
    let bytes: u64 = rest.rsplit_once('-')?.1.parse().ok()?;
    (bytes <= nbytes).then_some(bytes)
}
