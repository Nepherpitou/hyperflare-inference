//! The map file: the initial layout and the update target, so a round trip must preserve the row order and a torn or
//! foreign file must be refused instead of silently adopted.

use std::path::{Path, PathBuf};

use expert_residency::layout::Layer;
use expert_residency::map::{self, MapError};
use expert_residency::{Config, Residency, NONE};

fn tmp(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("residency-map-{}-{}.map", name, std::process::id()));
    let _ = std::fs::remove_file(&p);
    p
}

fn cfg(path: &Path) -> Config {
    Config {
        layers: 2,
        experts: 16,
        swap_slots: 5,
        flip_slots: 2,
        map_path: path.to_path_buf(),
        arena: false,
        ..Config::default()
    }
}

#[test]
fn a_round_trip_preserves_scores_and_the_exact_row_order() {
    let path = tmp("roundtrip");
    let c = cfg(&path);
    let mut layers = Vec::new();
    for _ in 0..2 {
        let mut l = Layer::new(16, 5, 2, false, 0);
        l.assign(&[3, 7, 11, 13, NONE], &[NONE, NONE], None);
        layers.push(l);
    }
    let scores: Vec<f32> = (0..32).map(|i| i as f32 * 0.5).collect();
    map::save(&path, &scores, &layers, c.row_bytes).unwrap();
    let data = map::load(&path, &c).unwrap();
    assert_eq!(data.scores, scores);
    assert_eq!(data.layout.len(), 2);
    for (l, (swap, flip, host)) in layers.iter().zip(data.layout.iter()) {
        assert_eq!(swap, &l.vram_expert[..5]);
        assert_eq!(flip, &l.vram_expert[5..]);
        assert_eq!(host, &l.host_expert, "the host row order is part of the layout");
    }
    // a residency built from the file reproduces the same pointers
    let r = Residency::new(c.clone()).unwrap();
    let (swap, _, host) = r.layout(0).unwrap();
    assert_eq!(swap, &layers[0].vram_expert[..5]);
    assert_eq!(host, &layers[0].host_expert[..]);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_corrupt_byte_is_refused() {
    let path = tmp("corrupt");
    let c = cfg(&path);
    let mut l = Layer::new(16, 5, 2, false, 0);
    l.assign(&[0, 1, 2, 3, 4], &[NONE, NONE], None);
    map::save(&path, &[0.0f32; 32], &[l], c.row_bytes).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xFF;
    std::fs::write(&path, &bytes).unwrap();
    match map::load(&path, &c) {
        Err(MapError::CrcMismatch { .. }) => {}
        other => panic!("expected a crc mismatch, got {:?}", other.map(|d| d.layers)),
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_map_of_another_shape_is_refused() {
    let path = tmp("shape");
    let mut c = cfg(&path);
    let mut l = Layer::new(16, 5, 2, false, 0);
    l.assign(&[0, 1, 2, 3, 4], &[NONE, NONE], None);
    map::save(&path, &[0.0f32; 32], &[l], c.row_bytes).unwrap();
    c.swap_slots = 6;
    match map::load(&path, &c) {
        Err(MapError::DimMismatch { what, stored, config }) => {
            assert!(stored != config, "{} reported equal sizes", what);
        }
        other => panic!("expected a shape mismatch, got {:?}", other.map(|d| d.layers)),
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn saving_leaves_no_temporary_file() {
    let path = tmp("atomic");
    let c = cfg(&path);
    let mut l = Layer::new(16, 5, 2, false, 0);
    l.assign(&[0, 1, 2, 3, 4], &[NONE, NONE], None);
    map::save(&path, &[0.0f32; 32], std::slice::from_ref(&l), c.row_bytes).unwrap();
    map::save(&path, &[1.0f32; 32], std::slice::from_ref(&l), c.row_bytes).unwrap();
    let dir = path.parent().unwrap();
    let leftovers: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
        .collect();
    assert!(leftovers.is_empty(), "temporary files left: {:?}", leftovers.len());
    let _ = std::fs::remove_file(&path);
}
