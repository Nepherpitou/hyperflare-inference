// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! The controller against an in-memory device.

use super::*;
use crate::residency::layout::{LayerLayout, Place};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

/// An in-memory device: every allocation sits at its own base address.
#[derive(Default)]
struct Fake {
    buffers: RefCell<HashMap<String, Vec<u8>>>,
    bases: RefCell<HashMap<String, u64>>,
    next_base: Cell<u64>,
    /// Counter snapshots: the range each slot copies when its event lands.
    counters: RefCell<[Option<(String, usize, usize)>; 2]>,
    next_counter: Cell<usize>,
    /// Table snapshots: the nodes each slot copies.
    tables: RefCell<[Option<Vec<GraphNode>>; 2]>,
    next_table: Cell<usize>,
    /// Set when a snapshot must look unfinished.
    pending: Cell<bool>,
    /// The order the controller asked for its transfers.
    journal: RefCell<Vec<&'static str>>,
}

impl Fake {
    fn alloc(&self, name: &str, bytes: usize) -> u64 {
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
                buffer[offset + slot * row + byte] =
                    seed.wrapping_add(slot as u8).wrapping_add(byte as u8);
            }
        }
    }

    fn write_at(&self, alloc: &str, offset: usize, bytes: &[u8]) {
        let mut buffers = self.buffers.borrow_mut();
        buffers.get_mut(alloc).unwrap()[offset..offset + bytes.len()].copy_from_slice(bytes);
    }

    fn read(&self, at: Region<'_>, bytes: &mut [u8]) -> Result<()> {
        let buffers = self.buffers.borrow();
        let buffer = buffers
            .get(at.alloc)
            .ok_or_else(|| invalid(format!("fake: missing {}", at.alloc)))?;
        let range = buffer
            .get(at.at..at.at + bytes.len())
            .ok_or_else(|| invalid("fake: read out of range"))?;
        bytes.copy_from_slice(range);
        Ok(())
    }

    fn write(&self, at: Region<'_>, bytes: &[u8]) -> Result<()> {
        let mut buffers = self.buffers.borrow_mut();
        let buffer = buffers
            .get_mut(at.alloc)
            .ok_or_else(|| invalid(format!("fake: missing {}", at.alloc)))?;
        buffer
            .get_mut(at.at..at.at + bytes.len())
            .ok_or_else(|| invalid("fake: write out of range"))?
            .copy_from_slice(bytes);
        Ok(())
    }

    fn zero(&self, at: Region<'_>, len: usize) -> Result<()> {
        self.write(at, &vec![0u8; len])
    }

    fn at(&self, alloc: &str, offset: usize) -> Result<u64> {
        let base = self
            .bases
            .borrow()
            .get(alloc)
            .copied()
            .ok_or_else(|| invalid(format!("fake: no allocation {alloc}")))?;
        Ok(base + offset as u64)
    }

    fn read_tables(&self, node: GraphNode) -> Result<Rows> {
        let len = node.len_bytes();
        let (name, at) = self.resolve(node.base.raw(), len)?;
        let flat: Vec<u64> = self.buffers.borrow()[&name][at..at + len]
            .chunks_exact(8)
            .map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        Rows::from_block_major(&flat, node.experts)
    }

}

impl DeviceIo for Fake {
    fn landing(&self, key: u64, nbytes: usize) -> Result<Span> {
        let name = format!("landing-{key}");
        let held = self.bases.borrow().get(&name).copied();
        let base = match held {
            Some(base) => base,
            None => self.alloc(&name, nbytes),
        };
        Ok(Span::new(Address::at(base), nbytes))
    }

    fn snapshot(&self, at: Region<'_>, len: usize, _stream: Handle) -> Result<usize> {
        let slot = self.next_counter.get() % 2;
        self.next_counter.set(slot + 1);
        // The copy lands later, as the stream reaches it.
        self.counters.borrow_mut()[slot] = Some((at.alloc.to_owned(), at.at, len));
        self.journal.borrow_mut().push("snapshot");
        Ok(slot)
    }

    fn snapshot_ready(&self, _slot: usize) -> Result<bool> {
        Ok(!self.pending.get())
    }

    fn snapshot_into(&self, slot: usize, out: &mut Vec<u8>) -> Result<()> {
        let held = self.counters.borrow();
        let (alloc, at, len) = held[slot]
            .as_ref()
            .ok_or_else(|| invalid(format!("fake: no snapshot in slot {slot}")))?;
        out.clear();
        out.resize(*len, 0);
        self.read(Region::new(alloc.as_str(), *at), out)
    }

    fn zero_on(&self, at: Region<'_>, len: usize, _stream: Handle) -> Result<()> {
        self.zero(at, len)?;
        self.journal.borrow_mut().push("zero");
        Ok(())
    }

    fn snapshot_tables(&self, nodes: &[GraphNode], _stream: Handle) -> Result<usize> {
        let slot = self.next_table.get() % 2;
        self.next_table.set(slot + 1);
        self.tables.borrow_mut()[slot] = Some(nodes.to_vec());
        self.journal.borrow_mut().push("tables");
        Ok(slot)
    }

    fn tables_from(&self, slot: usize, nodes: &[GraphNode]) -> Result<Vec<Rows>> {
        let held = self.tables.borrow();
        let stored = held[slot]
            .as_ref()
            .ok_or_else(|| invalid(format!("fake: no tables in slot {slot}")))?;
        if stored.len() != nodes.len() {
            return Err(invalid("fake: table snapshot covers other nodes"));
        }
        nodes.iter().map(|node| self.read_tables(*node)).collect()
    }

    fn copy_on(&self, copies: &[Copy], _stream: Handle) -> Result<()> {
        for copy in copies {
            self.move_bytes(copy.from.at.raw(), copy.to.at.raw(), copy.from.len)?;
        }
        self.journal.borrow_mut().push("copy");
        Ok(())
    }

    fn maps_on(&self, maps: &[(Region<'_>, &[u8])], _stream: Handle) -> Result<()> {
        for (region, bytes) in maps {
            self.write(*region, bytes)?;
        }
        self.journal.borrow_mut().push("map");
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
    let row_bytes = 96; // 3 banks x 16 B + 6 aux x 8 B, see `layout_at`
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
fn counts_are_folded_by_expert_not_by_slot() {
    let identity = crate::residency::LayerPlan::new((0..4).collect(), 2).unwrap();
    let reversed = crate::residency::LayerPlan::new(vec![3, 2, 1, 0], 2).unwrap();
    let scores = [10.0f32, 0.0, 0.0, 5.0];
    let (total, miss, weights) = fold_layer(&identity, &scores);
    assert_eq!((total, miss), (15.0, 5.0), "slot 3 sits outside the two resident slots");
    assert_eq!(weights, vec![(0, 10.0), (3, 5.0)]);
    let (total, miss, weights) = fold_layer(&reversed, &scores);
    assert_eq!(
        (total, miss),
        (15.0, 5.0),
        "residency is the slot boundary, not the expert number"
    );
    assert_eq!(weights, vec![(3, 10.0), (0, 5.0)], "slot 0 holds expert 3");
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
    assert!(controller.sample(&fake, std::ptr::null_mut()).unwrap().is_some());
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

/// Feed the policy skewed traffic until it asks for a move.
fn decide_with(fake: &Fake, controller: &mut Controller) -> bool {
    for _ in 0..8 {
        assert!(controller.decode_step());
        set_counts(fake, &controller.layers[0], &[1, 1, 1, 100, 0]);
        controller.sample(fake, std::ptr::null_mut()).unwrap();
        if controller.decide(fake, std::ptr::null_mut()).unwrap().is_some() {
            return true;
        }
        controller.advance(fake, std::ptr::null_mut()).unwrap();
    }
    false
}

#[test]
fn a_promotion_swaps_both_slots_rows_and_map() {
    // Three of four slots in VRAM: the policy promotes the parked expert 3 over the
    // resident expert 0. Rows are addressed by bank slot, never by router id.
    let (fake, mut controller) = setup(4, 3);
    assert!(decide_with(&fake, &mut controller), "the policy must ask for a move");
    let node = controller.layers[0].tables[0];
    let before = fake.read_tables(node).unwrap();
    fake.pending.set(false);
    let applied = controller.advance(&fake, std::ptr::null_mut()).unwrap();
    assert_eq!(applied.moves, 1, "one promotion applied");
    assert!(applied.bytes > 0, "the move copied rows");
    let after = fake.read_tables(node).unwrap();
    for block in 0..EXL3_BLOCKS {
        for slot in 0..4usize {
            // A slot keeps its own rows: a move exchanges the bytes they hold, and the
            // slot map is what tells the kernel whose bytes are where.
            assert_eq!(
                after.slot(slot).unwrap()[block],
                before.slot(slot).unwrap()[block],
                "slot {slot} block {block} keeps its rows"
            );
        }
    }
    let layer = &controller.layers[0];
    assert_eq!(layer.plan.expert(Slot::of(0)), Some(ExpertId::of(3)), "the plan swapped");
    assert_eq!(layer.plan.expert(Slot::of(3)), Some(ExpertId::of(0)), "the plan swapped");
    let mut map = vec![0u8; 16];
    fake.read(Region::new("arena", MAP_OFFSET), &mut map).unwrap();
    let slot_of = |expert: usize| u32::from_le_bytes(map[expert * 4..expert * 4 + 4].try_into().unwrap());
    assert_eq!(slot_of(3), 0, "expert 3 is routed to slot 0");
    assert_eq!(slot_of(0), 3, "expert 0 is routed to slot 3");
    let journal = fake.journal.borrow();
    let tail: Vec<&str> = journal[journal.len() - 4..].to_vec();
    assert_eq!(
        tail,
        ["copy", "copy", "copy", "map"],
        "rows land before the map names them"
    );
}
