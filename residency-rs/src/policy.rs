//! The decision mathematics, in one place and with no I/O: the score, its price, the budget, the two margins, and the
//! pairing of candidates against victims.
//!
//! Every formula here is the one the Python overlay measured in production, rewritten for a flat `f32` score map and a
//! single pass per layer. The comments name the measurement each constant came from, because a policy whose numbers are
//! folklore cannot be re-tuned.

use crate::config::{Config, Margin, PriceMode};
use crate::layout::Layer;

/// Marks an empty slot or a missing index.
pub const NONE: u32 = u32::MAX;

/// The largest number of candidates or victims a single layer tracks in one pass. `Config::candidates` is clamped to it.
const MAX_TRACK: usize = 16;

/// What a move does to the memory of the slot it lands in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoveKind {
    /// `H2D(staging) + D2H(host) + D2D(vram)`: two rows of traffic, and a staging row until it completes.
    Swap,
    /// `H2D(vram)`: one row of traffic. The candidate keeps its host row, so eviction later is a pointer flip.
    Flip,
}

/// One move the caller must perform, with every index it needs.
///
/// Order matters: for a swap, copy `host_row -> stage_row`, then `vram_row -> host_row`, then `stage_row -> vram_row`,
/// and only then call `Residency::complete`. For a flip, copy `host_row -> vram_row` (repointing the victim to its own
/// host row first when `victim` is set) and complete.
#[derive(Debug, Clone, Copy)]
pub struct Move {
    pub ticket: u32,
    pub layer: u32,
    pub kind: MoveKind,
    /// The expert that becomes resident.
    pub expert: u32,
    /// The expert that leaves, if the slot was occupied.
    pub victim: Option<u32>,
    /// The VRAM row that receives the candidate (swap: the victim's row, flip: the flip row).
    pub vram_row: u32,
    /// The host row holding the candidate's bytes.
    pub host_row: u32,
    /// The staging row reserved for a swap.
    pub stage_row: Option<u32>,
    /// The score difference the move was chosen for.
    pub gain: f32,
}

/// A plan before the budget is spent on it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Plan {
    pub gain: f32,
    pub cost: u8,
    pub layer: u32,
    pub kind: MoveKind,
    pub expert: u32,
    pub victim: Option<u32>,
}

/// Why a candidate did not become a move. Counted per rebalance; the counts name the binding constraint.
#[derive(Debug, Clone, Copy, Default)]
pub struct Rejected {
    /// An empty flip row was used, so the candidate needed no victim.
    pub free: u32,
    /// The gap did not cover the economic floor of the copy.
    pub floor: u32,
    /// The gap did not exceed `z` standard deviations of the score noise.
    pub noise: u32,
    /// The multiplicative margin was not satisfied.
    pub hyst: u32,
    /// Every resident was too hot to give up: the pool is saturated, not the budget.
    pub no_victim: u32,
    /// The row budget was already spent.
    pub budget: u32,
    /// No staging row was free for a swap.
    pub stage: u32,
}

/// The outcome of the margin test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    Pass,
    Floor,
    Noise,
    Hyst,
}

/// Does admitting `s_c` over evicting `s_a` pay by more than the noise can explain?
///
/// The floor prices the copy in score units: the traffic of one row divided by the routes the score map has left, times
/// the payback. The statistical margin uses `Var(s) = s/(1+decay)` for an EMA of Poisson counts (the weights decay as
/// `decay^(2k)`), so the noise of a difference is `sqrt((s_c + s_a)/(1+decay))` and `z` multiplies it.
#[inline]
pub(crate) fn verdict(cfg: &Config, s_c: f32, s_a: f32, floor: f32) -> Verdict {
    let diff = s_c - s_a;
    if diff < floor {
        return Verdict::Floor;
    }
    match cfg.margin {
        Margin::Hyst => {
            if s_c > cfg.hyst * s_a {
                Verdict::Pass
            } else {
                Verdict::Hyst
            }
        }
        Margin::Z => {
            if cfg.z <= 0.0 {
                return Verdict::Pass;
            }
            // squared comparison: no sqrt on the hot path
            if diff * diff * (1.0 + cfg.decay) < (cfg.z * cfg.z) * (s_c + s_a) {
                Verdict::Noise
            } else {
                Verdict::Pass
            }
        }
    }
}

/// Price of one row of traffic in score units, and therefore the floor of a flip (one row) and a swap (two).
#[derive(Debug, Clone, Copy)]
pub struct Price {
    /// Score units one row copy has to earn back.
    pub lam: f32,
}

impl Price {
    #[inline]
    pub fn flip(&self) -> f32 {
        self.lam
    }
    #[inline]
    pub fn swap(&self) -> f32 {
        2.0 * self.lam
    }

    /// `per` is routes per rebalance per score unit times the payback; `util` is the share of the link already used.
    pub fn new(cfg: &Config, per: f32, sm_miss: f32, sm_util: f32) -> Self {
        let lam = match cfg.price {
            // a copy queued behind a saturated link costs more, not less
            PriceMode::Link => (1.0 / per) / (1.0 - sm_util.min(0.95)),
            // the older proxy: a higher miss lowered the price
            PriceMode::Miss => (1.0 / per) / (1.0 + cfg.miss_c * sm_miss),
        };
        Self { lam }
    }
}

/// Rows the control allows this rebalance: a floor of `actions`, rising to `rows_max` as the smoothed miss grows.
#[inline]
pub fn budget(cfg: &Config, sm_miss: f32) -> f32 {
    let x = if sm_miss + cfg.miss_m0 > 0.0 { sm_miss / (sm_miss + cfg.miss_m0) } else { 0.0 };
    cfg.actions as f32 + (cfg.rows_max - cfg.actions) as f32 * x
}

/// One pass over a layer for the `k` largest non-resident scores, descending. No sort and no allocation: `k` is at most
/// `Config::candidates`, and a layer has `experts` of them, so a partial selection beats an argpartition.
#[inline]
fn top_candidates(sc: &[f32], layer: &Layer, k: usize, out_e: &mut [u32; MAX_TRACK], out_s: &mut [f32; MAX_TRACK]) -> usize {
    let mut m = 0usize;
    let n = layer.n_experts as usize;
    for (e, (&s, &vram)) in sc[..n].iter().zip(layer.expert_vram[..n].iter()).enumerate() {
        if vram != NONE {
            continue;
        }
        if m == k {
            if s <= out_s[k - 1] {
                continue;
            }
            m = k - 1;
        }
        // insert e into the descending prefix
        let mut j = m;
        while j > 0 && out_s[j - 1] < s {
            out_s[j] = out_s[j - 1];
            out_e[j] = out_e[j - 1];
            j -= 1;
        }
        out_s[j] = s;
        out_e[j] = e as u32;
        m += 1;
    }
    m
}

/// The same for the `k` smallest scores among the VRAM occupants, ascending: the coldest victims.
#[inline]
fn coldest_victims(sc: &[f32], layer: &Layer, k: usize, out_e: &mut [u32; MAX_TRACK], out_s: &mut [f32; MAX_TRACK]) -> usize {
    let mut m = 0usize;
    for (slot, &e) in layer.vram_expert.iter().enumerate() {
        if e == NONE {
            continue;
        }
        let _ = slot;
        let s = sc[e as usize];
        if m == k {
            if s >= out_s[k - 1] {
                continue;
            }
            m = k - 1;
        }
        let mut j = m;
        while j > 0 && out_s[j - 1] > s {
            out_s[j] = out_s[j - 1];
            out_e[j] = out_e[j - 1];
            j -= 1;
        }
        out_s[j] = s;
        out_e[j] = e;
        m += 1;
    }
    m
}

/// Builds this rebalance's plans into `out`. `scores` is one layer's slice; `turn` is the tie-break that keeps every
/// layer served instead of the first ones.
pub(crate) fn select(cfg: &Config, sc: &[f32], layer: &Layer, li: u32, price: &Price, out: &mut Vec<Plan>, rej: &mut Rejected) {
    let k = cfg.candidates.min(MAX_TRACK);
    let mut cand_e = [0u32; MAX_TRACK];
    let mut cand_s = [0.0f32; MAX_TRACK];
    let n_cand = top_candidates(sc, layer, k, &mut cand_e, &mut cand_s);
    if n_cand == 0 {
        return;
    }
    let mut vic_e = [0u32; MAX_TRACK];
    let mut vic_s = [0.0f32; MAX_TRACK];
    let n_vic = coldest_victims(sc, layer, k.max(1), &mut vic_e, &mut vic_s);
    let mut free_left = layer.flip_free.len() as u32;
    let mut vi = 0usize;
    for ci in 0..n_cand {
        let c = cand_e[ci];
        let s_c = cand_s[ci];
        if free_left > 0 && s_c > 0.0 {
            out.push(Plan { gain: s_c, cost: 1, layer: li, kind: MoveKind::Flip, expert: c, victim: None });
            free_left -= 1;
            rej.free += 1;
            continue;
        }
        if vi >= n_vic {
            rej.no_victim += 1;
            break;
        }
        let a = vic_e[vi];
        let s_a = vic_s[vi];
        let is_flip = layer.expert_vram[a as usize] >= layer.swap_slots;
        let floor = if is_flip { price.flip() } else { price.swap() };
        match verdict(cfg, s_c, s_a, floor) {
            Verdict::Pass => {
                out.push(Plan {
                    gain: s_c - s_a,
                    cost: if is_flip { 1 } else { 2 },
                    layer: li,
                    kind: if is_flip { MoveKind::Flip } else { MoveKind::Swap },
                    expert: c,
                    victim: Some(a),
                });
                vi += 1;
            }
            Verdict::Floor => {
                rej.floor += 1;
                break;
            }
            Verdict::Noise => {
                rej.noise += 1;
                break;
            }
            Verdict::Hyst => {
                rej.hyst += 1;
                break;
            }
        }
    }
}

/// Orders plans by gain per row of traffic, then by the layer that waited longest, then by layer index.
pub(crate) fn rank(plans: &mut [Plan], turn: &[u32]) {
    plans.sort_unstable_by(|a, b| {
        let ka = a.gain / a.cost as f32;
        let kb = b.gain / b.cost as f32;
        kb.partial_cmp(&ka)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then_with(|| turn[a.layer as usize].cmp(&turn[b.layer as usize]))
            .then_with(|| a.layer.cmp(&b.layer))
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(n: u32, swap: u32, flip: u32) -> Layer {
        let mut l = Layer::new(n, swap, flip, false, 0);
        let residents: Vec<u32> = (0..swap).collect();
        l.assign(&residents, &[], None);
        l
    }

    #[test]
    fn the_top_k_is_the_k_largest_non_residents() {
        let mut sc = vec![0.0f32; 48];
        // ranks: 15 > 47 > 34 > 11 > 8
        sc[15] = 10.0;
        sc[47] = 9.0;
        sc[34] = 7.0;
        sc[11] = 4.0;
        sc[8] = 1.0;
        let l = layer(48, 7, 0);
        let mut e = [0u32; MAX_TRACK];
        let mut s = [0.0f32; MAX_TRACK];
        let m = top_candidates(&sc, &l, 3, &mut e, &mut s);
        assert_eq!(&e[..m], &[15, 47, 34], "top candidates {:?}", &e[..m]);
        assert_eq!(&s[..m], &[10.0, 9.0, 7.0]);
    }

    #[test]
    fn the_top_k_ignores_residents_and_keeps_the_order() {
        let mut sc = vec![0.0f32; 16];
        for (i, v) in sc.iter_mut().enumerate() {
            *v = i as f32;
        }
        let l = layer(16, 3, 0);
        let mut e = [0u32; MAX_TRACK];
        let mut s = [0.0f32; MAX_TRACK];
        let m = top_candidates(&sc, &l, 3, &mut e, &mut s);
        assert_eq!(&e[..m], &[15, 14, 13], "residents must not be candidates: {:?}", &e[..m]);
        let m = coldest_victims(&sc, &l, 3, &mut e, &mut s);
        assert_eq!(&e[..m], &[0, 1, 2], "coldest victims {:?}", &e[..m]);
    }
}
