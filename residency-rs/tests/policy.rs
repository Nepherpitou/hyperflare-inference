//! The policy against the scenarios the Python overlay was measured with, plus the gates and the refusals.

use std::path::PathBuf;

use expert_residency::layout::Layer;
use expert_residency::{map, Config, Margin, MoveKind, PriceMode, Residency};

fn tmp(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("residency-test-{}-{}.map", name, std::process::id()));
    let _ = std::fs::remove_file(&p);
    p
}

/// Builds a residency whose score map and first layout come from a written map file, so the test exercises the loader as
/// well as the policy.
fn build(name: &str, scores: &[f32], experts: usize, swap: usize, flip: usize, tune: impl FnOnce(&mut Config)) -> Residency {
    let path = tmp(name);
    let mut cfg = Config {
        layers: 1,
        experts,
        swap_slots: swap,
        flip_slots: flip,
        map_path: path.clone(),
        arena: false,
        rows_max: 128,
        actions: 32,
        ..Config::default()
    };
    tune(&mut cfg);
    let residents: Vec<u32> = (0..swap as u32).collect();
    let mut layers = Vec::new();
    for _ in 0..cfg.layers {
        let mut layer = Layer::new(experts as u32, swap as u32, flip as u32, false, 0);
        layer.assign(&residents, &[], None);
        layers.push(layer);
    }
    let mut sc = scores.to_vec();
    sc.resize(cfg.layers * experts, 0.0);
    map::save(&path, &sc, &layers, cfg.row_bytes).expect("map saved");
    Residency::new(cfg).expect("residency")
}

fn plan_of(moves: &[expert_residency::Move]) -> Vec<(MoveKind, u32, Option<u32>)> {
    moves.iter().map(|m| (m.kind, m.expert, m.victim)).collect()
}

#[test]
fn three_swaps_with_distinct_cold_victims() {
    // the Python stub's first case: residents 0..2, the hot experts 3..5 on the host side
    let vals: [f32; 7] = [1.0, 0.5, 0.2, 50.0, 40.0, 30.0, 5.0];
    let mut scores = vec![0.0f32; 384];
    scores[..7].copy_from_slice(&vals);
    let mut r = build("swaps", &scores, 384, 3, 0, |_| {});
    for (e, v) in vals.iter().enumerate() {
        for _ in 0..(*v as u32).min(60) {
            r.count(0, e as u32);
        }
    }
    let moves: Vec<_> = r.rebalance_after(0.4).to_vec();
    assert_eq!(moves.len(), 3, "one swap per pair: {:?}", plan_of(&moves));
    let victims: Vec<u32> = moves.iter().map(|m| m.victim.unwrap()).collect();
    assert_eq!(victims.len(), victims.iter().collect::<std::collections::BTreeSet<_>>().len(), "victims must be distinct");
    assert!(moves.iter().all(|m| m.kind == MoveKind::Swap));
    // coldest victim first, hottest candidate first
    assert_eq!(victims, vec![2, 1, 0]);
    let experts: Vec<u32> = moves.iter().map(|m| m.expert).collect();
    assert_eq!(experts, vec![3, 4, 5]);
    // the gain is the score difference against the decayed resident score
    // gain = candidate score (0.85*50 + 50) minus the victim's decayed score (0.85*0.2)
    assert!((moves[0].gain - (92.5 - 0.17)).abs() < 0.01, "gain {}", moves[0].gain);
    assert!((moves[1].gain - (74.0 - 0.425)).abs() < 0.01, "gain {}", moves[1].gain);
    assert_eq!(r.stats().rejected.no_victim, 0);
    for m in &moves {
        r.complete(m.ticket).unwrap();
    }
    for m in &moves {
        assert_eq!(r.layers()[0].expert_vram[m.expert as usize], m.vram_row, "candidate must be resident");
        assert!(r.layers()[0].host_row(m.victim.unwrap()).is_some(), "victim must hold a host row");
    }
}

#[test]
fn a_free_flip_row_is_used_before_any_victim() {
    let vals: [f32; 7] = [1.0, 0.5, 0.2, 50.0, 40.0, 30.0, 5.0];
    let mut scores = vec![0.0f32; 384];
    scores[..7].copy_from_slice(&vals);
    let mut r = build("flipfree", &scores, 384, 3, 1, |_| {});
    for (e, v) in vals.iter().enumerate() {
        let n = (*v as u32).min(60);
        for _ in 0..n {
            r.count(0, e as u32);
        }
    }
    let moves: Vec<_> = r.rebalance_after(0.4).to_vec();
    assert!(!moves.is_empty());
    assert_eq!(moves[0].kind, MoveKind::Flip);
    assert_eq!(moves[0].victim, None, "an empty flip row needs no victim");
    assert_eq!(r.stats().rejected.free, 1);
    // the flip keeps the candidate's host row, which is what makes its eviction free
    r.complete(moves[0].ticket).unwrap();
    let l = &r.layers()[0];
    assert_eq!(l.expert_vram[moves[0].expert as usize], moves[0].vram_row);
    assert!(l.host_row(moves[0].expert).is_some(), "a flip occupant must keep its host row");
}

#[test]
fn a_weak_gap_is_refused_by_the_floor() {
    let scores: Vec<f32> = (0..64).map(|i| if i < 4 { 10.0 } else { 10.05 }).collect();
    let mut r = build("floor", &scores, 64, 4, 0, |_| {});
    for e in 0..8u32 {
        r.count(0, e);
    }
    let moves: Vec<_> = r.rebalance_after(0.4).to_vec();
    assert!(moves.is_empty(), "a gap below the price of a copy must not move: {:?}", plan_of(&moves));
    assert!(r.stats().rejected.floor >= 1, "the floor must be the recorded reason");
}

#[test]
fn the_statistical_margin_refuses_what_the_multiplier_refuses_and_vice_versa() {
    // a hot-over-warm exchange with a real gap: the multiplier needs 2x, the z test only a two-sigma gap
    let make = |name: &str, margin: Margin| {
        let mut scores = vec![0.0f32; 64];
        // after the decay and the counts below: victim 50, candidate 80 -- a real gap of 30 that is only 1.6x
        for s in scores[..4].iter_mut() {
            *s = 50.0 / 0.85; // residents: after the decay each scores 50
        }
        scores[4] = (80.0 - 20.0) / 0.85; // candidate, on the host side, with 20 counts
        build(name, &scores, 64, 4, 0, |c| {
            c.margin = margin;
            c.decay = 0.85;
            c.payback = 2.0 / (1.0 - 0.85);
            c.price = PriceMode::Miss;
        })
    };
    let mut z = make("zgate", Margin::Z);
    for _ in 0..40 {
        z.count(0, 4);
    }
    let zmoves: Vec<_> = z.rebalance_after(0.4).to_vec();
    assert_eq!(zmoves.len(), 1, "the z test must accept a real gap");
    assert_eq!(z.stats().rejected.noise, 0);

    let mut h = make("hystgate", Margin::Hyst);
    for _ in 0..40 {
        h.count(0, 4);
    }
    let hmoves: Vec<_> = h.rebalance_after(0.4).to_vec();
    assert!(hmoves.is_empty(), "38 is not 2x 20, so the multiplier must refuse");
    assert_eq!(h.stats().rejected.hyst, 1);
}

#[test]
fn the_noise_gate_refuses_a_gap_inside_the_score_noise() {
    let mut scores = vec![0.0f32; 64];
    for s in scores[..4].iter_mut() {
        *s = 60.0; // warm residents: after the decay each scores 51
    }
    scores[4] = 61.0; // candidate barely above it
    let mut r = build("noise", &scores, 64, 4, 0, |c| {
        c.decay = 0.85;
        c.payback = 2.0 / (1.0 - 0.85);
        c.price = PriceMode::Miss;
    });
    for _ in 0..3 {
        r.count(0, 4);
    }
    for _ in 0..3 {
        r.count(0, 0);
    }
    let moves: Vec<_> = r.rebalance_after(0.4).to_vec();
    assert!(moves.is_empty(), "a two-sigma gate must not chase noise: {:?}", plan_of(&moves));
    assert_eq!(r.stats().rejected.noise, 1, "the noise gate is the recorded reason");
}

#[test]
fn the_budget_and_the_staging_rows_bound_a_burst() {
    let mut scores = vec![0.0f32; 64];
    for i in 0..4 {
        scores[i] = 10.0;
        scores[8 + i] = 90.0;
    }
    let mut r = build("budget", &scores, 64, 4, 0, |c| {
        c.layers = 2;
        c.actions = 2;
        c.rows_max = 2;
        c.stage_rows = 1;
        c.price = PriceMode::Miss;
    });
    for li in 0..2u32 {
        for e in 8..12u32 {
            for _ in 0..20 {
                r.count(li, e);
            }
        }
    }
    let moves: Vec<_> = r.rebalance_after(0.4).to_vec();
    let st = r.stats();
    assert_eq!(st.budget, 2.0, "the budget floor funds exactly one swap");
    assert_eq!(r.staging_free(), 0, "the open swap holds its staging row");
    assert_eq!(moves.len(), 1, "one row of budget cannot fund two swaps");
    assert!(st.rejected.budget >= 1, "the second plan must be refused by the budget");
    r.complete(moves[0].ticket).unwrap();
    assert_eq!(r.staging_free(), 1, "completing the swap must return its staging row");

    // with a budget for both, staging is the constraint: one row of staging cannot host two swaps
    let mut r = build("stage", &scores, 64, 4, 0, |c| {
        c.layers = 2;
        c.actions = 8;
        c.rows_max = 8;
        c.stage_rows = 1;
        c.price = PriceMode::Miss;
    });
    for li in 0..2u32 {
        for e in 8..12u32 {
            for _ in 0..20 {
                r.count(li, e);
            }
        }
    }
    let moves: Vec<_> = r.rebalance_after(0.4).to_vec();
    assert_eq!(moves.len(), 1, "one staging row means one swap in flight");
    assert!(r.stats().rejected.stage >= 1, "every later swap must be refused by staging");
    assert_eq!(r.staging_free(), 0);
    r.complete(moves[0].ticket).unwrap();
    assert_eq!(r.staging_free(), 1, "completing a swap must return its staging row");
}

#[test]
fn a_layer_with_a_move_in_flight_takes_no_second_one() {
    let mut scores = vec![0.0f32; 64];
    for i in 0..4 {
        scores[i] = 10.0;
        scores[8 + i] = 90.0;
    }
    let mut r = build("inflight", &scores, 64, 4, 0, |c| {
        c.actions = 32;
        c.rows_max = 32;
        c.price = PriceMode::Miss;
    });
    for e in 8..12u32 {
        for _ in 0..20 {
            r.count(0, e);
        }
    }
    let first = r.rebalance_after(0.4).len();
    assert!(first > 0);
    let second = r.rebalance_after(0.4).len();
    assert_eq!(second, 0, "a layer with a swap in flight must not be planned twice");
    assert!(r.stats().inflight >= 1, "the layer's moves are outstanding");
}

#[test]
fn the_score_decays_and_the_miss_is_measured_from_the_counts() {
    let scores = vec![0.0f32; 32];
    let mut r = build("miss", &scores, 32, 4, 0, |c| {
        c.actions = 1;
        c.rows_max = 1;
    });
    // every route goes to a host-side expert: the miss has to read 100 %
    for _ in 0..100 {
        r.count(0, 20);
    }
    r.rebalance_after(0.4);
    let st = r.stats();
    assert!((st.miss_last - 1.0).abs() < 1e-4, "miss {}", st.miss_last);
    assert!((st.served - 0.0).abs() < 1e-4);
    assert!((st.miss_worst - 1.0).abs() < 1e-4);
}

#[test]
fn turnover_measures_how_fast_the_hot_set_moves() {
    let scores = vec![0.0f32; 32];
    let mut r = build("turnover", &scores, 32, 4, 0, |_| {});
    for e in 0..4u32 {
        r.count(0, e);
    }
    r.rebalance_after(0.4);
    // a completely new hot set: the turnover must collapse
    for e in 4..8u32 {
        for _ in 0..50 {
            r.count(0, e);
        }
    }
    r.rebalance_after(0.4);
    assert!(r.stats().hot_keep < 0.5, "hot_keep {}", r.stats().hot_keep);
}

#[test]
fn saving_and_reloading_keeps_the_layout_and_the_scores() {
    let vals: [f32; 7] = [1.0, 0.5, 0.2, 50.0, 40.0, 30.0, 5.0];
    let mut scores = vec![0.0f32; 64];
    scores[..7].copy_from_slice(&vals);
    let mut r = build("reload", &scores, 64, 3, 1, |_| {});
    for e in [3u32, 4, 5] {
        for _ in 0..30 {
            r.count(0, e);
        }
    }
    let moves: Vec<_> = r.rebalance_after(0.4).to_vec();
    for m in &moves {
        r.complete(m.ticket).unwrap();
    }
    let before = r.scores().to_vec();
    let (swap_b, flip_b, host_b) = {
        let (a, b, c) = r.layout(0).unwrap();
        (a.to_vec(), b.to_vec(), c.to_vec())
    };
    r.save().expect("saved");
    let cfg = r.config().clone();
    let r2 = Residency::new(cfg).expect("reloaded");
    assert_eq!(r2.scores(), &before[..], "scores must survive the file");
    let (a, b, c) = r2.layout(0).unwrap();
    assert_eq!(a, &swap_b[..]);
    assert_eq!(b, &flip_b[..]);
    assert_eq!(c, &host_b[..]);
    let _ = std::fs::remove_file(&r2.config().map_path);
}

/// A count that arrives NaN or infinite must never reach the score map: `s*d + NaN` stays NaN for the rest of the run,
/// freezes the miss sum (every comparison against NaN is false) and reads as a passing margin test. It is dropped and
/// counted instead, so the window still produces the moves its finite counts justify.
#[test]
fn a_non_finite_count_is_dropped_and_counted() {
    let mut r = build("nonfinite", &[0.0; 32], 32, 12, 4, |c| c.layers = 2);
    for e in 0..12u32 {
        r.count_value(0, e, 1.0); // residents, so a miss is measurable
        r.count_value(1, e, 1.0);
    }
    r.count_value(0, 20, 40.0);
    r.count_value(0, 20, f32::NAN);
    r.count_value(0, 21, 30.0);
    r.count_value(0, 21, f32::INFINITY);
    r.count_value(1, 5, f32::NEG_INFINITY);

    let moves: Vec<(u32, f32)> = r.rebalance_after(0.224).iter().map(|m| (m.expert, m.gain)).collect();
    let s = r.stats();
    assert_eq!(s.nonfinite, 3, "three non-finite counts dropped, got {}", s.nonfinite);
    assert_eq!(r.scores()[20], 40.0, "the finite part of the window survives, the NaN does not");
    assert_eq!(r.scores()[21], 30.0);
    for (i, &score) in r.scores().iter().enumerate() {
        assert!(score.is_finite(), "score {} is {}", i, score);
    }
    assert!(!moves.is_empty(), "the hot candidates still get moved");
    for &(expert, gain) in &moves {
        assert!(gain.is_finite(), "move on expert {} has gain {}", expert, gain);
    }
    assert!(s.miss_last.is_finite() && s.miss_last > 0.0, "miss_last {} is not measured", s.miss_last);

    // and a second window keeps everything finite, i.e. nothing was left poisoned behind
    let again: Vec<f32> = r.rebalance_after(0.224).iter().map(|m| m.gain).collect();
    assert!(again.iter().all(|g| g.is_finite()), "second rebalance gains {:?}", again);
    assert!(r.scores().iter().all(|s| s.is_finite()));
}

/// The engine places the bytes at load time and owns the pointer tables, so its arrangement is the truth: `assign`
/// adopts it without touching the scores the map carried over.
#[test]
fn a_layout_materialised_by_the_caller_is_adopted() {
    let mut r = build("assign", &[1.0; 32], 32, 12, 4, |_| {});
    let scores = r.scores().to_vec();
    let swap: Vec<u32> = (20..32).collect();
    let host: Vec<u32> = (0..20).rev().collect();          // the caller's own host-row order
    r.assign(0, &swap, &[], Some(&host)).expect("adopted");
    let (a, b, c) = r.layout(0).unwrap();
    assert_eq!(a, &swap[..], "swap occupants follow the caller");
    assert_eq!(b.iter().filter(|&&e| e != expert_residency::NONE).count(), 0, "no flip occupant yet");
    assert_eq!(c, &host[..], "the host-row order is the caller's, not re-derived");
    assert_eq!(r.scores(), &scores[..], "adopting a layout must not touch the scores");
    assert!(r.assign(9, &swap, &[], None).is_err(), "an unknown layer is refused");

    // a move in flight makes the adoption a refusal: repointing under a live copy would corrupt the pointers
    for e in 20..32u32 {
        for _ in 0..40 {
            r.count_value(0, e, 1.0);
        }
    }
    for e in 0..8u32 {
        for _ in 0..1 {
            r.count(0, e);
        }
    }
    let moves: Vec<u32> = r.rebalance_after(0.4).iter().map(|m| m.ticket).collect();
    assert!(!moves.is_empty(), "expected a move to hold the layout");
    assert!(r.assign(0, &swap, &[], Some(&host)).is_err(), "assign must refuse while a move is in flight");
    for t in moves {
        r.complete(t).expect("completed");
    }
    r.assign(0, &swap, &[], Some(&host)).expect("adopted once idle");
}
