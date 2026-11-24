// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Expert residency planning for parked MoE banks.
//!
//! A parked layer keeps its experts in one mixed allocation: slots
//! `[0, slots_in_vram)` are device-backed and the rest are host-backed. The
//! router id → slot map (`hot_map` in the recipe) is the only thing that
//! decides which expert is served from VRAM, so residency changes are data
//! moves plus a map rewrite — no graph capture, no allocation.
//!
//! This module owns the plan and its invariants. Applying a plan (device
//! copies and map writes) belongs to the runtime, which calls [`apply_order`]
//! and then performs the moves in the order it returns.

use crate::Result;

#[cfg(feature = "runtime-core")]
pub mod controller;

#[cfg(feature = "runtime-core")]
pub mod io;

#[cfg(feature = "runtime-core")]
pub mod layout;

#[cfg(feature = "runtime-core")]
pub mod symbol;

fn invalid(message: impl Into<String>) -> crate::Error {
    crate::Error::from(message.into())
}

/// One line of residency diagnostics on the engine's stderr.
///
/// Every residency action logs what it touched, how much it moved and how long it
/// took, so a stalled or silent move is visible in the engine log rather than
/// inferred from timing.
pub fn note(message: impl std::fmt::Display) {
    eprintln!("[residency] {message}");
}

/// One parked layer's slot assignment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerPlan {
    /// `experts[slot] = router id`; a permutation of `0..experts.len()`.
    experts: Vec<u32>,
    /// Slots below this index are device-backed.
    slots_in_vram: usize,
}

impl LayerPlan {
    /// Validate that `experts` is a permutation and that the VRAM prefix fits.
    pub fn new(experts: Vec<u32>, slots_in_vram: usize) -> Result<Self> {
        let count = experts.len();
        if slots_in_vram > count {
            return Err(invalid(format!(
                "slots_in_vram {slots_in_vram} exceeds {count} experts"
            )));
        }
        let mut seen = vec![false; count];
        for &expert in &experts {
            let index = expert as usize;
            if index >= count || seen[index] {
                return Err(invalid(format!(
                    "expert {expert} is out of range or duplicated"
                )));
            }
            seen[index] = true;
        }
        Ok(Self {
            experts,
            slots_in_vram,
        })
    }

    pub fn count(&self) -> usize {
        self.experts.len()
    }

    pub fn slots_in_vram(&self) -> usize {
        self.slots_in_vram
    }

    pub fn expert(&self, slot: usize) -> Option<u32> {
        self.experts.get(slot).copied()
    }

    pub fn slot_of(&self, expert: u32) -> Option<usize> {
        self.experts.iter().position(|&entry| entry == expert)
    }

    pub fn is_vram(&self, slot: usize) -> bool {
        slot < self.slots_in_vram
    }

    /// Experts currently served from device memory.
    pub fn resident(&self) -> impl Iterator<Item = u32> + '_ {
        self.experts[..self.slots_in_vram].iter().copied()
    }

    /// Exchange the experts that own two slots, keeping the plan a permutation.
    pub fn swap(&mut self, slot_a: usize, slot_b: usize) -> Result<()> {
        if slot_a >= self.experts.len() || slot_b >= self.experts.len() {
            return Err(invalid("swap slot out of range"));
        }
        self.experts.swap(slot_a, slot_b);
        Ok(())
    }
}

/// One residency change: the experts at two slots trade places.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Move {
    pub slot_a: usize,
    pub slot_b: usize,
}

impl Move {
    pub fn new(slot_a: usize, slot_b: usize) -> Result<Self> {
        if slot_a == slot_b {
            return Err(invalid("move with equal slots"));
        }
        Ok(Self { slot_a, slot_b })
    }
}

/// Rank the layer's experts by mass and describe the moves that put the top
/// `slots_in_vram` of them into device memory.
///
/// The result never exceeds the byte budget and never proposes a move that
/// would not change the resident set. Ties keep the current residency, so a
/// stable workload produces no moves.
/// Rank the layer's experts by mass and describe the moves that put the top
/// `slots_in_vram` of them into device memory.
///
/// The result never exceeds the byte budget and never proposes a move that
/// would not change the resident set. Ties keep the current residency, so a
/// stable workload produces no moves.


/// Apply planned moves to the plan, refusing anything that would break the
/// permutation or the VRAM prefix contract.


#[cfg(test)]
mod tests {
    use super::*;

    fn layer(slots_in_vram: usize, count: usize) -> LayerPlan {
        LayerPlan::new((0..count as u32).collect(), slots_in_vram).unwrap()
    }

    #[test]
    fn rejects_non_permutations() {
        assert!(LayerPlan::new(vec![0, 0, 2], 1).is_err());
        assert!(LayerPlan::new(vec![0, 1, 3], 1).is_err());
        assert!(LayerPlan::new(vec![0, 1, 2], 4).is_err());
    }

    #[test]
    fn a_swap_keeps_the_permutation() {
        let mut plan = layer(2, 4);
        plan.swap(0, 3).unwrap();
        let mut seen = vec![false; 4];
        for slot in 0..4 {
            let expert = plan.expert(slot).unwrap() as usize;
            assert!(!seen[expert]);
            seen[expert] = true;
        }
        assert_eq!(plan.slot_of(3), Some(0));
    }
}
