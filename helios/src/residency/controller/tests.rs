// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! The controller against an in-memory device.

use super::*;
use crate::residency::layout::{LayerLayout, Place};
use std::cell::RefCell;
use std::collections::HashMap;

/// An in-memory device: every allocation sits at its own base address.
#[derive(Default)]
struct Fake {
    buffers: RefCell<HashMap<String, Vec<u8>>>,
    bases: RefCell<HashMap<String, u64>>,
    next_base: std::cell::Cell<u64>,
    /// Table batches, and the largest one.
    reads: std::cell::Cell<usize>,
    writes: std::cell::Cell<usize>,
    widest: std::cell::Cell<usize>,
    /// Row batches, and the rows they carried.
    batches: std::cell::Cell<usize>,
    rows: std::cell::Cell<usize>,
    /// Map batches.
    maps: std::cell::Cell<usize>,
    /// Counter snapshots: the range each slot copies when its event lands.
    snapshots: RefCell<[Option<(String, usize, usize)>; 2]>,
    next_snapshot: std::cell::Cell<usize>,
    /// Set when a snapshot must look unfinished.
    pending: std::cell::Cell<bool>,
    /// The order the window asked for its transfers.
    journal: RefCell<Vec<&'static str>>,
}

impl Fake {
    fn alloc(&self, name: &str, bytes: usize) -> u64 {
        // Bases start clear of zero and stay far apart.
        let base = self.next_base.get().max(0x10_0000);
        self.next_base.set(base + bytes as u64 + 0x10_0000);
        self.bases.borrow_mut().insert(name.into(), base);
        self.buffers.borrow_mut().insert(name.into(), vec![0u8; bytes]);
        base
    }
    fn resolve(&self, address: u64, len: usize) -> Result<(String, usize)> {
        let buffers = self.buffers.borrow();
        for (name, base) in self.bases.borrow().iter() {
            let Some(offset) = address.checked_sub(*base).map(|offset| offset as usize) else {
                continue;
            };
            if let Some(buffer) = buffers.get(name) {
                if offset + len <= buffer.len() {
                    return Ok((name.clone(), offset));
                }
            }
        }
        Err(invalid(format!(
            "fake: nothing covers {address:#x}..{:#x}",
            address + len as u64
        )))
    }
    fn move_bytes(&self, from: u64, to: u64, len: usize) -> Result<()> {
        let (source, at) = self.resolve(from, len)?;
        let (destination, into) = self.resolve(to, len)?;
        let bytes = self.buffers.borrow()[&source][at..at + len].to_vec();
        let mut buffers = self.buffers.borrow_mut();
        let target = buffers
            .get_mut(&destination)
            .ok_or_else(|| invalid(format!("fake: no allocation {destination}")))?;
        target[into..into + len].copy_from_slice(&bytes);
        Ok(())
    }
    fn fill_rows(&self, alloc: &str, offset: usize, row: usize, slots: usize, seed: u8) {
        let mut buffers = self.buffers.borrow_mut();
        let buffer = buffers.get_mut(alloc).unwrap();
        for slot in 0..slots {
            for byte in 0..row {
                buffer[offset + slot * row + byte] = seed.wrapping_add(slot as u8).wrapping_add(byte as u8);
            }
        }
    }
    fn write_at(&self, alloc: &str, offset: usize, bytes: &[u8]) {
        let mut buffers = self.buffers.borrow_mut();
        buffers.get_mut(alloc).unwrap()[offset..offset + bytes.len()].copy_from_slice(bytes);
    }
    /// Address of one row, which is how the pointer tables name it.
    fn at(&self, alloc: &str, offset: usize) -> Result<u64> {
        let base = self
            .bases
            .borrow()
            .get(alloc)
            .copied()
            .ok_or_else(|| invalid(format!("fake: no allocation {alloc}")))?;
        Ok(base + offset as u64)
    }
    /// One graph's node, read from the buffer that holds its tables.
    fn read_tables(&self, node: GraphNode) -> Result<Rows> {
        let len = node.len_bytes();
        let (name, at) = self.resolve(node.base.raw(), len)?;
        let flat: Vec<u64> = self.buffers.borrow()[&name][at..at + len]
            .chunks_exact(8)
            .map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        Rows::from_block_major(&flat, node.experts)
    }
    /// Replace them in place.
    fn write_tables(&self, node: GraphNode, rows: &Rows) -> Result<()> {
        let flat = rows.to_block_major();
        let mut raw = Vec::with_capacity(flat.len() * 8);
        for value in flat {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        let (name, at) = self.resolve(node.base.raw(), raw.len())?;
        let mut buffers = self.buffers.borrow_mut();
        let target = buffers
            .get_mut(&name)
            .ok_or_else(|| invalid(format!("fake: no allocation {name}")))?;
        target[at..at + raw.len()].copy_from_slice(&raw);
        Ok(())
    }
}

impl DeviceIo for Fake {
    fn read(&self, at: Region<'_>, bytes: &mut [u8]) -> Result<()> {
        let (alloc, start) = (at.alloc, at.at);
        let buffers = self.buffers.borrow();
        let buffer = buffers
            .get(alloc)
            .ok_or_else(|| invalid(format!("missing {alloc}")))?;
        if start + bytes.len() > buffer.len() {
            return Err(invalid("read out of range"));
        }
        bytes.copy_from_slice(&buffer[start..start + bytes.len()]);
        Ok(())
    }
    fn write(&self, at: Region<'_>, bytes: &[u8]) -> Result<()> {
        let (alloc, start) = (at.alloc, at.at);
        let mut buffers = self.buffers.borrow_mut();
        let buffer = buffers
            .get_mut(alloc)
            .ok_or_else(|| invalid(format!("missing {alloc}")))?;
        if start + bytes.len() > buffer.len() {
            return Err(invalid("write out of range"));
        }
        buffer[start..start + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
    fn zero(&self, at: Region<'_>, len: usize) -> Result<()> {
        self.write(at, &vec![0u8; len])
    }
    fn landing(&self, key: u64, nbytes: usize) -> Result<Span> {
        let name = format!("landing-{key}");
        let held = self.bases.borrow().get(&name).copied();
        let base = match held {
            Some(base) => base,
            None => self.alloc(&name, nbytes),
        };
        Ok(Span::new(Address::at(base), nbytes))
    }
    fn copy_rows_async(&self, copies: &[Copy]) -> Result<()> {
        if !copies.is_empty() {
            self.batches.set(self.batches.get() + 1);
            self.rows.set(self.rows.get() + copies.len());
        }
        for copy in copies {
            self.move_bytes(copy.from.at.raw(), copy.to.at.raw(), copy.from.len)?;
        }
        Ok(())
    }
    fn flush_copies(&self) -> Result<()> {
        Ok(())
    }
    /// A batch is a loop over the runs: the harness has no arena.
    fn read_entries(&self, nodes: &[GraphNode]) -> Result<Vec<Rows>> {
        self.reads.set(self.reads.get() + 1);
        self.widest.set(self.widest.get().max(nodes.len()));
        nodes.iter().map(|node| self.read_tables(*node)).collect()
    }
    fn write_entries(&self, runs: &[(GraphNode, &Rows)]) -> Result<()> {
        self.writes.set(self.writes.get() + 1);
        self.widest.set(self.widest.get().max(runs.len()));
        for (node, rows) in runs {
            self.write_tables(*node, rows)?;
        }
        Ok(())
    }
    fn write_maps(&self, maps: &[(Region<'_>, &[u8])]) -> Result<()> {
        if maps.is_empty() {
            return Ok(());
        }
        self.maps.set(self.maps.get() + 1);
        for (region, bytes) in maps {
            self.write(*region, bytes)?;
            let mut readback = vec![0u8; bytes.len()];
            self.read(*region, &mut readback)?;
            if readback != *bytes {
                return Err(invalid(format!(
                    "fake: slot map at {} +{} did not read back",
                    region.alloc, region.at
                )));
            }
        }
        Ok(())
    }
    fn snapshot(
        &self,
        at: Region<'_>,
        len: usize,
        _stream: crate::runtime_core::driver::Handle,
    ) -> Result<usize> {
        let slot = self.next_snapshot.get() % 2;
        self.next_snapshot.set(slot + 1);
        // The copy lands later, as the stream reaches it.
        self.snapshots.borrow_mut()[slot] = Some((at.alloc.to_owned(), at.at, len));
        self.journal.borrow_mut().push("snapshot");
        Ok(slot)
    }
    fn snapshot_ready(&self, _slot: usize) -> Result<bool> {
        Ok(!self.pending.get())
    }
    fn snapshot_into(&self, slot: usize, out: &mut Vec<u8>) -> Result<()> {
        let held = self.snapshots.borrow();
        let (alloc, at, len) = held[slot]
            .as_ref()
            .ok_or_else(|| invalid(format!("fake: no snapshot in slot {slot}")))?;
        out.clear();
        out.resize(*len, 0);
        self.read(Region::new(alloc.as_str(), *at), out)
    }
    fn zero_on(
        &self,
        at: Region<'_>,
        len: usize,
        _stream: crate::runtime_core::driver::Handle,
    ) -> Result<()> {
        self.zero(at, len)?;
        self.journal.borrow_mut().push("zero");
        Ok(())
    }
}

const MAP_OFFSET: usize = 4096;

/// One layer's layout, with its own allocations after the first layer.
fn layout_at(layer: u32, experts: u32) -> LayerLayout {
    let name = |base: &str| {
        if layer == 0 {
            base.to_owned()
        } else {
            format!("{base}-{layer}")
        }
    };
    LayerLayout {
        layer,
        experts,
        hot_map: Place {
            alloc: name("arena"),
            offset: MAP_OFFSET as u64,
            row_bytes: 4,
        },
        banks: (0..3)
            .map(|index| Place {
                alloc: name(&format!("bank-{index}")),
                offset: 0,
                row_bytes: 16,
            })
            .collect(),
        aux: (0..6)
            .map(|index| Place {
                alloc: name("arena"),
                offset: (8192 + index * 8 * experts as usize) as u64,
                row_bytes: 8,
            })
            .collect(),
    }
}

fn setup(experts: u32, slots_in_vram: usize) -> (Fake, Controller) {
    setup_layers(1, experts, slots_in_vram)
}

fn setup_layers(count: u32, experts: u32, slots_in_vram: usize) -> (Fake, Controller) {
    let fake = Fake::default();
    let mut layers = Vec::with_capacity(count as usize);
    // One counter table for every layer, rows back to back, one extra cell each.
    fake.alloc("counts", count as usize * (experts as usize + 1) * 8);
    for index in 0..count {
        let layer = layout_at(index, experts);
        for bank in &layer.banks {
            fake.alloc(&bank.alloc, bank.row_bytes as usize * experts as usize);
            fake.fill_rows(&bank.alloc, 0, 16, experts as usize, 0x40);
        }
        let arena = layer.hot_map.alloc.clone();
        fake.alloc(&arena, 8192 + 6 * 8 * experts as usize);
        for (aux_index, aux) in layer.aux.iter().enumerate() {
            fake.fill_rows(
                &aux.alloc,
                aux.offset as usize,
                8,
                experts as usize,
                0x10 * aux_index as u8,
            );
        }
        let mut map = Vec::new();
        for slot in 0..experts {
            map.extend_from_slice(&slot.to_le_bytes());
        }
        fake.write_at(&arena, MAP_OFFSET, &map);
        // One graph's nine pointer tables, back to back.
        let pointers_name = format!("pointers-{index}");
        let pointers = fake.alloc(&pointers_name, 9 * experts as usize * 8);
        let mut tables = Vec::with_capacity(9 * experts as usize * 8);
        for place in layer.banks.iter().chain(layer.aux.iter()) {
            for expert in 0..experts as usize {
                let (offset, _) = place.row(Slot::of(expert));
                let address = fake.at(&place.alloc, offset).unwrap();
                tables.extend_from_slice(&address.to_le_bytes());
            }
        }
        fake.write_at(&pointers_name, 0, &tables);
        let counts = Place {
            alloc: "counts".to_owned(),
            offset: (index as usize * (experts as usize + 1) * 8) as u64,
            row_bytes: 8,
        };
        layers.push(
            LayerState::new(
                layer,
                counts,
                slots_in_vram,
                (0..experts as u32).collect(),
                vec![GraphNode {
                    base: Address::at(pointers),
                    experts: experts as usize,
                }],
            )
            .unwrap(),
        );
    }
    let settings = crate::residency::layout::Settings {
        publish_every: 1,
        decay: 0.9,
        payback: 20.0,
        z: 1.0,
        candidates: 16,
        actions: 32,
        rows_max: 512,
        miss_m0: 0.002,
        miss_c: 0.0,
        stage_rows: 8,
        price: "miss".to_owned(),
    };
    let row_bytes = 96; // 3 banks x 16 B + 6 aux x 8 B, see `layout`
    static INSTANCE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let map_path = std::env::temp_dir().join(format!(
        "flare-residency-test-{}-{}.map",
        std::process::id(),
        INSTANCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let controller = Controller::new(layers, &settings, 1, row_bytes, map_path).unwrap();
    (fake, controller)
}

fn set_counts(fake: &Fake, layer: &LayerState, counts: &[u64]) {
    let mut bytes = Vec::new();
    for value in counts {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fake.write_at(&layer.counts.alloc, layer.counts.offset as usize, &bytes);
}

#[test]
fn a_skewed_layer_promotes_the_hottest_cold_expert() {
    let (fake, mut controller) = setup(4, 1);
    // Slot 0 holds expert 0; expert 3 is routed 100 times, everyone else once.
    set_counts(&fake, &controller.layers[0], &[1, 1, 1, 100, 0]);
    // One move spans three publications.
    for _ in 0..2 {
        assert_eq!(controller.tick(&fake).unwrap().unwrap().moves, 0);
    }
    let report = controller.tick(&fake).unwrap().unwrap();
    assert_eq!(report.moves, 1, "{report:?}");
    let mut map = [0u8; 16];
    fake.read(Region::new("arena", MAP_OFFSET), &mut map).unwrap();
    let entries: Vec<u32> = map
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    assert_eq!(entries[3], 0, "expert 3 should own slot 0: {entries:?}");
    let mut row = [0u8; 16];
    fake.read(Region::new("bank-0", 0), &mut row).unwrap();
    // The fake fills every bank row with `seed + slot + byte`.
    assert_eq!(row[0], 0x40u8.wrapping_add(3), "slot 0 must hold slot 3's bytes");
}

#[test]
fn one_batch_points_every_layer_of_the_tick() {
    let (fake, mut controller) = setup_layers(2, 4, 1);
    for layer in 0..2 {
        set_counts(&fake, &controller.layers[layer], &[1, 1, 1, 100, 0]);
    }
    for _ in 0..4 {
        controller.tick(&fake).unwrap().unwrap();
    }
    // Two phases write tables, and two layers settle in one write.
    assert_eq!(fake.writes.get(), 2, "one write per phase, not per layer");
    assert_eq!(fake.widest.get(), 2, "the batch carried both layers' nodes");
    assert_eq!(fake.maps.get(), 1, "both layers' maps in one batch");
    assert!(fake.reads.get() <= 5, "{} reads for four steps", fake.reads.get());
}

#[test]
fn a_move_queues_two_row_transfers() {
    let (fake, mut controller) = setup(4, 1);
    set_counts(&fake, &controller.layers[0], &[1, 1, 1, 100, 0]);
    for _ in 0..3 {
        controller.tick(&fake).unwrap().unwrap();
    }
    // A move copies each block twice, never host to host.
    assert_eq!(fake.batches.get(), 2, "two row batches per move");
    assert_eq!(fake.rows.get(), 2 * EXL3_BLOCKS, "two transfers per block");
}

#[test]
fn a_stable_layer_moves_nothing() {
    let (fake, mut controller) = setup(4, 2);
    set_counts(&fake, &controller.layers[0], &[5, 5, 5, 5, 0]);
    let report = controller.tick(&fake).unwrap().unwrap();
    assert_eq!(report.moves, 0);
}

#[test]
fn counts_older_than_the_publish_period_are_ignored() {
    let (fake, mut controller) = setup(4, 2);
    controller.publish_every = 3;
    set_counts(&fake, &controller.layers[0], &[1, 1, 1, 100, 0]);
    // Only every third step is a publish.
    for _ in 0..2 {
        assert!(controller.tick(&fake).unwrap().is_none());
        assert!(controller.tick(&fake).unwrap().is_none());
        assert!(controller.tick(&fake).unwrap().is_some());
    }
}

#[test]
fn every_table_of_the_layer_follows_the_move() {
    let (fake, mut controller) = setup(4, 1);
    set_counts(&fake, &controller.layers[0], &[1, 1, 1, 100, 0]);
    for _ in 0..3 {
        controller.tick(&fake).unwrap().unwrap();
    }
    let layer = &controller.layers[0];
    let rows = fake.read_tables(layer.tables[0]).unwrap();
    let candidate = rows.expert(ExpertId::of(3)).unwrap();
    let victim = rows.expert(ExpertId::of(0)).unwrap();
    let places: Vec<_> = layer.layout.tables().collect();
    assert_eq!(places.len(), EXL3_BLOCKS, "nine pointer blocks");
    for (block, place) in places.iter().enumerate() {
        let (offset, _) = place.row(Slot::of(0));
        let device = fake.at(&place.alloc, offset).unwrap();
        let (parked, _) = place.row(Slot::of(3));
        let old = fake.at(&place.alloc, parked).unwrap();
        assert_eq!(candidate[block], device, "block {block}: the expert names its slot");
        assert_ne!(victim[block], device, "block {block}: the victim left the slot");
        assert_ne!(victim[block], old, "block {block}: the victim sits on the free rows");
        fake.resolve(victim[block], 8).expect("the victim names a live row");
    }
    // The rows the incoming expert left behind are the free rows for the next move.
    assert!(layer.free.is_some(), "the settle must hand over the rows it vacated");
}

#[test]
fn a_window_snapshots_before_it_zeroes() {
    let (fake, mut controller) = setup(4, 2);
    assert!(controller.decode_step());
    assert!(controller.sample(&fake, std::ptr::null_mut()).unwrap().is_none());
    assert_eq!(*fake.journal.borrow(), ["snapshot", "zero"]);
}

#[test]
fn a_pending_snapshot_keeps_the_window_open() {
    let (fake, mut controller) = setup(4, 2);
    assert!(controller.decode_step());
    controller.sample(&fake, std::ptr::null_mut()).unwrap();
    fake.pending.set(true);
    assert!(controller.decode_step());
    assert!(controller.sample(&fake, std::ptr::null_mut()).unwrap().is_none());
    assert_eq!(
        *fake.journal.borrow(),
        ["snapshot", "zero"],
        "an unfinished snapshot must not be read out or zeroed"
    );
    fake.pending.set(false);
    assert!(controller.decode_step());
    let window = controller.sample(&fake, std::ptr::null_mut()).unwrap();
    assert!(window.is_some(), "the widened window closes once it lands");
    assert_eq!(*fake.journal.borrow(), ["snapshot", "zero", "snapshot", "zero"]);
}

#[test]
fn a_window_counts_only_the_traffic_inside_it() {
    // Two of four slots are resident, so slots 2 and 3 land outside VRAM.
    let (fake, mut controller) = setup(4, 2);
    assert!(controller.decode_step());
    assert!(controller.sample(&fake, std::ptr::null_mut()).unwrap().is_none());
    set_counts(&fake, &controller.layers[0], &[1, 1, 3, 5, 0]);
    assert!(controller.decode_step());
    let window = controller
        .sample(&fake, std::ptr::null_mut())
        .unwrap()
        .expect("a closed window");
    assert_eq!(window.steps, 1);
    assert_eq!(window.routes, 10.0);
    assert!((window.miss - 0.8).abs() < 1e-9, "{window:?}");
    assert!((window.worst - 0.8).abs() < 1e-9, "{window:?}");
    // The zero that closed it leaves the next window empty.
    assert!(controller.decode_step());
    let empty = controller
        .sample(&fake, std::ptr::null_mut())
        .unwrap()
        .expect("a closed window");
    assert_eq!(empty.routes, 0.0);
}
