// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Where a parked layer's expert rows and slot map live, derived from the pack's
//! weight metadata alone: the rank's allocations and initializers plus `flare.locations`.
//!
//! - a layer's three trellis banks are the widest initializers written from
//!   `weights/.../layer-NNN.safetensors`, ordered by payload source offset;
//! - its six scale tables sit in the device arena with row widths of 10 240 and
//!   2 304 bytes per expert; the layer file writes a fourth wide table after them,
//!   which residency does not move;
//! - each parked layer has one slot map from `initial-state.safetensors`, four bytes
//!   per expert, and `map offset + size` is the layer's lowest scale-table offset;
//! - mixed banks mark a parked layer: layers whose banks stay in the arena are not.

use std::collections::{BTreeMap, HashMap};

use super::{LayerLayout, Place, invalid};
use crate::Result;
use crate::core::schema::wire;

/// One expert's row in a layer's slot map.
pub(super) const MAP_ROW: u64 = 4;
/// Row widths of this recipe's scale tables, bytes per expert.
pub(super) const SCALE_WIDE: u64 = 10_240;
pub(super) const SCALE_NARROW: u64 = 2_304;
/// Payload that carries the slot maps.
const INITIAL_STATE: &str = "initial-state.safetensors";

struct Entry<'a> {
    init: &'a wire::Initializer,
    file: &'a str,
    nbytes: u64,
    source: u64,
}

pub fn derive(rank: &wire::RankBody, locations: &wire::LocationSet) -> Result<Vec<LayerLayout>> {
    let files: HashMap<&[u8], &str> = locations
        .locations
        .iter()
        .map(|location| (location.payload_id.as_slice(), location.file.as_str()))
        .collect();
    let mut entries = Vec::with_capacity(rank.initializers.len());
    for init in &rank.initializers {
        let slice = init
            .source
            .as_ref()
            .and_then(|source| source.slice.as_ref())
            .ok_or_else(|| {
                invalid(format!(
                    "initializer at {} carries no payload slice",
                    init.destination_offset
                ))
            })?;
        let file = files.get(slice.payload_id.as_slice()).copied().ok_or_else(|| {
            invalid(format!(
                "initializer at {} names a payload without a location",
                init.destination_offset
            ))
        })?;
        entries.push(Entry {
            init,
            file,
            nbytes: slice.nbytes,
            source: slice.offset,
        });
    }
    let arena = rank
        .allocations
        .iter()
        .filter(|allocation| allocation.name.starts_with("device-"))
        .max_by_key(|allocation| allocation.nbytes)
        .ok_or_else(|| invalid("the rank has no device arena"))?;

    let mut by_layer: BTreeMap<u32, Vec<&Entry>> = BTreeMap::new();
    for entry in &entries {
        if let Some(layer) = layer_of(entry.file) {
            by_layer.entry(layer).or_default().push(entry);
        }
    }
    if by_layer.is_empty() {
        return Err(invalid("no layer payloads in the pack"));
    }

    // Banks first: they tell which layers are parked, which pins the slot-map size.
    let mut banks: BTreeMap<u32, Vec<&Entry>> = BTreeMap::new();
    for (&layer, list) in &by_layer {
        let widest = list.iter().map(|entry| entry.nbytes).max().unwrap_or(0);
        let mut found: Vec<&Entry> = list.iter().copied().filter(|entry| entry.nbytes == widest).collect();
        found.sort_by_key(|entry| entry.source);
        if found.len() != 3 {
            return Err(invalid(format!(
                "layer {layer}: {} bank initializers, expected 3",
                found.len()
            )));
        }
        banks.insert(layer, found);
    }
    let parked: Vec<u32> = banks
        .iter()
        .filter(|(_, list)| list[0].init.allocation.starts_with("mixed-"))
        .map(|(&layer, _)| layer)
        .collect();
    if parked.is_empty() {
        return Err(invalid(
            "no layer keeps its banks in mixed allocations; nothing is parked",
        ));
    }

    let mut sizes: BTreeMap<u64, usize> = BTreeMap::new();
    for entry in &entries {
        if entry.init.allocation == arena.name
            && entry.file.ends_with(INITIAL_STATE)
            && entry.nbytes % MAP_ROW == 0
        {
            *sizes.entry(entry.nbytes).or_default() += 1;
        }
    }
    let matches: Vec<u64> = sizes
        .iter()
        .filter(|(_, count)| **count == parked.len())
        .map(|(&size, _)| size)
        .collect();
    let [map_size] = matches[..] else {
        return Err(invalid(format!(
            "{} slot-map sizes match {} parked layers, expected 1",
            matches.len(),
            parked.len()
        )));
    };
    let experts = map_size / MAP_ROW;
    if experts == 0 || experts > 4096 {
        return Err(invalid(format!(
            "a slot map of {map_size} bytes names {experts} experts"
        )));
    }

    let wide = experts * SCALE_WIDE;
    let narrow = experts * SCALE_NARROW;
    let mut scales: BTreeMap<u32, (Vec<&Entry>, u64)> = BTreeMap::new();
    for (&layer, list) in &by_layer {
        let mut found: Vec<&Entry> = list
            .iter()
            .copied()
            .filter(|entry| {
                entry.init.allocation == arena.name && (entry.nbytes == wide || entry.nbytes == narrow)
            })
            .collect();
        found.sort_by_key(|entry| entry.source);
        let kept = found.get(..6).ok_or_else(|| {
            invalid(format!(
                "layer {layer}: {} scale tables in the arena, expected 6",
                found.len()
            ))
        })?;
        if found[6..].iter().any(|entry| entry.nbytes != wide) {
            return Err(invalid(format!(
                "layer {layer}: the trailing extra table is not the wide scale table"
            )));
        }
        let wide_rows = kept.iter().filter(|entry| entry.nbytes == wide).count();
        let narrow_rows = kept.iter().filter(|entry| entry.nbytes == narrow).count();
        if wide_rows != 3 || narrow_rows != 3 {
            return Err(invalid(format!(
                "layer {layer}: first six scale tables are {wide_rows} wide and {narrow_rows} narrow, expected three of each"
            )));
        }
        let lowest = kept
            .iter()
            .map(|entry| entry.init.destination_offset)
            .min()
            .unwrap_or(u64::MAX);
        scales.insert(layer, (kept.to_vec(), lowest));
    }

    let mut maps: Vec<&Entry> = entries
        .iter()
        .filter(|entry| {
            entry.init.allocation == arena.name
                && entry.file.ends_with(INITIAL_STATE)
                && entry.nbytes == map_size
        })
        .collect();
    maps.sort_by_key(|entry| entry.init.destination_offset);

    let mut layers = Vec::with_capacity(maps.len());
    for map in &maps {
        let adjacent = map.init.destination_offset + map_size;
        let hits: Vec<u32> = scales
            .iter()
            .filter(|(_, (_, lowest))| *lowest == adjacent)
            .map(|(&layer, _)| layer)
            .collect();
        let [layer] = hits[..] else {
            return Err(invalid(format!(
                "slot map at {}: {} layers start there, expected 1",
                map.init.destination_offset,
                hits.len()
            )));
        };
        if !parked.contains(&layer) {
            return Err(invalid(format!(
                "layer {layer}: a slot map precedes an unparked layer"
            )));
        }
        let (kept, _) = &scales[&layer];
        layers.push(LayerLayout {
            layer,
            experts: u32::try_from(experts).map_err(|_| invalid("expert count out of range"))?,
            hot_map: Place {
                alloc: map.init.allocation.clone(),
                offset: map.init.destination_offset,
                row_bytes: MAP_ROW,
            },
            banks: banks[&layer]
                .iter()
                .map(|entry| place(entry, experts))
                .collect::<Result<Vec<_>>>()?,
            aux: kept
                .iter()
                .map(|entry| place(entry, experts))
                .collect::<Result<Vec<_>>>()?,
        });
    }
    for layer in &parked {
        if !layers.iter().any(|entry| entry.layer == *layer) {
            return Err(invalid(format!("layer {layer}: mixed banks without a slot map")));
        }
    }
    if layers.len() != parked.len() {
        return Err(invalid(format!(
            "{} slot maps for {} parked layers",
            layers.len(),
            parked.len()
        )));
    }
    layers.sort_by_key(|layer| layer.layer);
    Ok(layers)
}

fn place(entry: &Entry<'_>, experts: u64) -> Result<Place> {
    if entry.nbytes % experts != 0 {
        return Err(invalid(format!(
            "initializer at {}: {} bytes is not a whole number of expert rows",
            entry.init.destination_offset, entry.nbytes
        )));
    }
    Ok(Place {
        alloc: entry.init.allocation.clone(),
        offset: entry.init.destination_offset,
        row_bytes: entry.nbytes / experts,
    })
}

fn layer_of(file: &str) -> Option<u32> {
    let name = file.rsplit('/').next()?;
    let digits = name.strip_prefix("layer-")?.strip_suffix(".safetensors")?;
    if digits.len() != 3 || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}
