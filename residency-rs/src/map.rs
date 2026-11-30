//! The hot map file: the score map and the residency layout it was measured against, in one artifact.
//!
//! The same file is the initial layout and the update target: the caller names the path at initialisation, `load`
//! adopts the stored layout, and `save` writes the decayed scores and the current layout back atomically (write, sync,
//! rename), so a crash leaves either the previous map or the new one, never a torn one.
//!
//! ```text
//! magic      b"RSPM"
//! version    u32 = 2
//! layers     u32
//! experts    u32
//! row_bytes  u64
//! scores     f32 * layers * experts     (little endian, row-major)
//! layouts    per layer: swap_slots u32, flip_slots u32, swap occupants u32 * swap_slots, flip occupants
//!            u32 * flip_slots, and host rows u32 * (experts - swap_slots)  (NONE = an empty flip slot; host rows are
//!            stored, not derived, because the row order is what the caller's host pointers were built from)
//! crc32      u32 over every preceding byte
//! ```
//!
//! Version 1 stored one `swap_slots`/`flip_slots` pair for every layer; version 2 stores the pair per layer, which is
//! what lets a layer hold more or fewer VRAM rows than its neighbours. Both versions decode, so a map written before
//! per-layer capacities keeps loading as a uniform geometry.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::layout::Layer;
use crate::policy::NONE;

const MAGIC: &[u8; 4] = b"RSPM";
const VERSION: u32 = 2;
/// `magic, version, layers, experts, row_bytes`.
const HEADER_LEN: usize = 4 + 4 + 4 + 4 + 8;

/// Why a map could not be read or written.
#[derive(Debug)]
pub enum MapError {
    Io(io::Error),
    Truncated,
    BadMagic,
    BadVersion(u32),
    CrcMismatch { stored: u32, computed: u32 },
    DimMismatch { what: &'static str, stored: u64, config: u64 },
    LayerGeometry { layer: u32, what: &'static str, stored: u32, config: u32 },
    BadLayout(&'static str),
}

impl core::fmt::Display for MapError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MapError::Io(e) => write!(f, "map i/o: {}", e),
            MapError::Truncated => f.write_str("map truncated"),
            MapError::BadMagic => f.write_str("map magic is not RSPM"),
            MapError::BadVersion(v) => write!(f, "map version {} unsupported", v),
            MapError::CrcMismatch { stored, computed } => {
                write!(f, "map crc mismatch: stored {:08x}, computed {:08x}", stored, computed)
            }
            MapError::DimMismatch { what, stored, config } => {
                write!(f, "map {} is {}, the configuration says {}", what, stored, config)
            }
            MapError::BadLayout(s) => write!(f, "map layout invalid: {}", s),
            MapError::LayerGeometry { layer, what, stored, config } => write!(
                f,
                "map {} of layer {} is {}, the configuration says {}",
                what, layer, stored, config
            ),
        }
    }
}

impl From<io::Error> for MapError {
    fn from(e: io::Error) -> Self {
        MapError::Io(e)
    }
}

/// A map decoded in memory: the scores and the per-layer occupant lists.
#[derive(Debug)]
pub struct MapData {
    pub layers: u32,
    pub experts: u32,
    /// Swap slots per layer, in layer order (version 1 repeated one pair for every layer).
    pub swap: Vec<u32>,
    /// Flip slots per layer.
    pub flip: Vec<u32>,
    pub row_bytes: u64,
    pub scores: Vec<f32>,
    /// `(swap occupants, flip occupants, host rows)` per layer.
    pub layout: Vec<(Vec<u32>, Vec<u32>, Vec<u32>)>,
}

/// crc32 (IEEE), table-free: the map is a few hundred kilobytes, so the bitwise form costs microseconds and removes a
/// dependency.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn read_u32(bytes: &[u8], at: &mut usize) -> core::result::Result<u32, MapError> {
    let end = at.checked_add(4).ok_or(MapError::Truncated)?;
    let s = bytes.get(*at..end).ok_or(MapError::Truncated)?;
    *at = end;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_f32(bytes: &[u8], at: &mut usize) -> core::result::Result<f32, MapError> {
    Ok(f32::from_bits(read_u32(bytes, at)?))
}

/// Encodes a map. Public so a caller can hand the bytes to another process without a file.
pub fn encode(scores: &[f32], layers: &[Layer], row_bytes: u64) -> Vec<u8> {
    let n = layers.len();
    let experts = layers.first().map(|l| l.n_experts).unwrap_or(0);
    let body: usize = layers
        .iter()
        .map(|l| {
            8 + 4 * (l.swap_slots as usize + l.flip_slots as usize + (l.n_experts - l.swap_slots) as usize)
        })
        .sum();
    let mut out = Vec::with_capacity(HEADER_LEN + scores.len() * 4 + body + 4);
    out.extend_from_slice(MAGIC);
    push_u32(&mut out, VERSION);
    push_u32(&mut out, n as u32);
    push_u32(&mut out, experts);
    out.extend_from_slice(&row_bytes.to_le_bytes());
    out.reserve(scores.len() * 4);
    for &s in scores {
        push_f32(&mut out, s);
    }
    for l in layers {
        push_u32(&mut out, l.swap_slots);
        push_u32(&mut out, l.flip_slots);
        for &e in &l.vram_expert[..l.swap_slots as usize] {
            push_u32(&mut out, e);
        }
        for &e in &l.vram_expert[l.swap_slots as usize..] {
            push_u32(&mut out, e);
        }
        for &e in &l.host_expert {
            push_u32(&mut out, e);
        }
    }
    let crc = crc32(&out);
    push_u32(&mut out, crc);
    out
}

/// Decodes a map and validates it against the shape the configuration expects.
pub fn decode(bytes: &[u8], cfg: &crate::config::Config) -> core::result::Result<MapData, MapError> {
    if bytes.len() < HEADER_LEN + 4 {
        return Err(MapError::Truncated);
    }
    let (body, tail) = bytes.split_at(bytes.len() - 4);
    let stored = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
    let computed = crc32(body);
    if stored != computed {
        return Err(MapError::CrcMismatch { stored, computed });
    }
    if &body[..4] != MAGIC {
        return Err(MapError::BadMagic);
    }
    let mut at = 4usize;
    let version = read_u32(body, &mut at)?;
    if version != 1 && version != VERSION {
        return Err(MapError::BadVersion(version));
    }
    let layers = read_u32(body, &mut at)?;
    let experts = read_u32(body, &mut at)?;
    // version 1 wrote one geometry for every layer; version 2 writes it per layer, below the scores
    let uniform = if version == 1 {
        Some((read_u32(body, &mut at)?, read_u32(body, &mut at)?))
    } else {
        None
    };
    let e = body.get(at..at + 8).ok_or(MapError::Truncated)?;
    at += 8;
    let row_bytes = u64::from_le_bytes([e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7]]);
    if layers as u64 != cfg.layers as u64 {
        return Err(MapError::DimMismatch { what: "layers", stored: layers as u64, config: cfg.layers as u64 });
    }
    if experts as u64 != cfg.experts as u64 {
        return Err(MapError::DimMismatch { what: "experts", stored: experts as u64, config: cfg.experts as u64 });
    }
    let n_scores = layers as usize * experts as usize;
    let mut scores = Vec::with_capacity(n_scores);
    for _ in 0..n_scores {
        scores.push(read_f32(body, &mut at)?);
    }
    let mut swap_counts = Vec::with_capacity(layers as usize);
    let mut flip_counts = Vec::with_capacity(layers as usize);
    let mut layout = Vec::with_capacity(layers as usize);
    for li in 0..layers {
        let (swap_slots, flip_slots) = match uniform {
            Some(pair) => pair,
            None => (read_u32(body, &mut at)?, read_u32(body, &mut at)?),
        };
        // the slots were created from the configuration before this file was read, so the file must name the same
        // geometry: adopting a different one would repoint every row
        if swap_slots != cfg.swap_of(li as usize) {
            return Err(MapError::LayerGeometry {
                layer: li,
                what: "swap_slots",
                stored: swap_slots,
                config: cfg.swap_of(li as usize),
            });
        }
        if flip_slots != cfg.flip_of(li as usize) {
            return Err(MapError::LayerGeometry {
                layer: li,
                what: "flip_slots",
                stored: flip_slots,
                config: cfg.flip_of(li as usize),
            });
        }
        if swap_slots == 0 || swap_slots.checked_add(flip_slots).map_or(true, |n| n >= experts) {
            return Err(MapError::BadLayout("swap + flip must leave a host row"));
        }
        let mut swap = Vec::with_capacity(swap_slots as usize);
        for _ in 0..swap_slots {
            swap.push(read_u32(body, &mut at)?);
        }
        let mut flip = Vec::with_capacity(flip_slots as usize);
        for _ in 0..flip_slots {
            flip.push(read_u32(body, &mut at)?);
        }
        let host_rows = experts as usize - swap_slots as usize;
        let mut host = Vec::with_capacity(host_rows);
        for _ in 0..host_rows {
            host.push(read_u32(body, &mut at)?);
        }
        for &x in swap.iter().chain(flip.iter()).chain(host.iter()) {
            if x != NONE && x >= experts {
                return Err(MapError::BadLayout("an occupant names an expert outside the map"));
            }
        }
        swap_counts.push(swap_slots);
        flip_counts.push(flip_slots);
        layout.push((swap, flip, host));
    }
    if at != body.len() {
        return Err(MapError::Truncated);
    }
    Ok(MapData { layers, experts, swap: swap_counts, flip: flip_counts, row_bytes, scores, layout })
}

/// Reads a map from disk.
pub fn load(path: &Path, cfg: &crate::config::Config) -> core::result::Result<MapData, MapError> {
    let bytes = fs::read(path)?;
    decode(&bytes, cfg)
}

/// Writes a map atomically: a temporary file in the same directory, synced, then renamed over the target.
pub fn save(path: &Path, scores: &[f32], layers: &[Layer], row_bytes: u64) -> core::result::Result<(), MapError> {
    let bytes = encode(scores, layers, row_bytes);
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from("."));
    let tmp = dir.join(format!(
        ".{}.tmp.{}",
        path.file_name().map(|s| s.to_string_loss_os()).unwrap_or_else(|| "map".into()),
        std::process::id()
    ));
    fs::write(&tmp, &bytes)?;
    {
        let f = fs::File::open(&tmp)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

// `path.file_name()` is an OsStr; keep the conversion explicit rather than lossy for non-UTF-8 paths.
trait ToStringLossy {
    fn to_string_loss_os(&self) -> String;
}

impl ToStringLossy for std::ffi::OsStr {
    fn to_string_loss_os(&self) -> String {
        self.to_string_lossy().into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    fn tmp(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("residency-map-{}-{}.map", name, std::process::id()));
        let _ = fs::remove_file(&p);
        p
    }

    fn per_layer(path: &Path, swap: Vec<u32>, flip: Vec<u32>) -> Config {
        let mut c = Config::default();
        c.layers = swap.len();
        c.experts = 8;
        c.arena = false;
        c.map_path = path.to_path_buf();
        c.swap_slots = swap[0] as usize;
        c.flip_slots = flip[0] as usize;
        c.swap_per_layer = swap;
        c.flip_per_layer = flip;
        c
    }

    fn layered(n: u32, swap: u32, flip: u32) -> Layer {
        let mut l = Layer::new(n, swap, flip, false, 0);
        let occupants: Vec<u32> = (0..swap).collect();
        l.assign(&occupants, &vec![NONE; flip as usize], None);
        l
    }

    /// A version 1 map: one geometry for every layer, in the old header position.
    fn encode_v1(scores: &[f32], layers: &[Layer], swap: u32, flip: u32, row_bytes: u64) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        push_u32(&mut out, 1);
        push_u32(&mut out, layers.len() as u32);
        push_u32(&mut out, layers.first().map(|l| l.n_experts).unwrap_or(0));
        push_u32(&mut out, swap);
        push_u32(&mut out, flip);
        out.extend_from_slice(&row_bytes.to_le_bytes());
        for &s in scores {
            push_f32(&mut out, s);
        }
        for l in layers {
            for &e in &l.vram_expert[..swap as usize] {
                push_u32(&mut out, e);
            }
            for &e in &l.vram_expert[swap as usize..swap as usize + flip as usize] {
                push_u32(&mut out, e);
            }
            for &e in &l.host_expert {
                push_u32(&mut out, e);
            }
        }
        let crc = crc32(&out);
        push_u32(&mut out, crc);
        out
    }

    #[test]
    fn a_per_layer_geometry_round_trips() {
        let path = tmp("per-layer");
        let c = per_layer(&path, vec![6, 4], vec![1, 2]);
        let r = crate::Residency::new(c.clone()).unwrap();
        assert_eq!(r.layout(0).unwrap().0.len(), 6);
        assert_eq!(r.layout(1).unwrap().0.len(), 4);
        r.save().unwrap();
        let data = load(&path, &c).unwrap();
        assert_eq!(data.swap, vec![6, 4]);
        assert_eq!(data.flip, vec![1, 2]);
        // a residency restarted on the file adopts the same holes and the same rows
        let r2 = crate::Residency::new(c).unwrap();
        assert_eq!(r2.layout(1).unwrap().0, &data.layout[1].0[..]);
        assert_eq!(r2.layout(1).unwrap().2, &data.layout[1].2[..]);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn a_geometry_the_caller_did_not_create_is_refused() {
        let path = tmp("mismatch");
        let written = per_layer(&path, vec![6, 4], vec![1, 2]);
        crate::Residency::new(written).unwrap().save().unwrap();
        let c = per_layer(&path, vec![6, 5], vec![1, 2]);
        match load(&path, &c) {
            Err(MapError::LayerGeometry { layer, what, stored, config }) => {
                assert_eq!((layer, what, stored, config), (1, "swap_slots", 4, 5));
            }
            other => panic!("expected a geometry mismatch, got {:?}", other),
        }
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn a_version_1_map_still_decodes_as_a_uniform_geometry() {
        let path = tmp("v1");
        let bytes = encode_v1(&vec![0.0; 16], &[layered(8, 5, 2), layered(8, 5, 2)], 5, 2, 0);
        fs::write(&path, &bytes).unwrap();
        let mut c = Config::default();
        c.layers = 2;
        c.experts = 8;
        c.map_path = path.clone();
        c.swap_slots = 5;
        c.flip_slots = 2;
        let data = load(&path, &c).unwrap();
        assert_eq!(data.swap, vec![5, 5]);
        assert_eq!(data.flip, vec![2, 2]);
        assert_eq!(data.layout[1].0, (0..5).collect::<Vec<u32>>());
        let _ = fs::remove_file(&path);
    }
}
