// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Expert residency for parked MoE banks: the slot plan, its expert ids, and the log
//! line every residency action writes.

use crate::Result;

#[cfg(feature = "runtime-core")]
pub mod controller;

#[cfg(feature = "runtime-core")]
pub mod hooks;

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
pub fn note(message: impl std::fmt::Display) {
    eprintln!("[residency] {message}");
}

/// Index of a slot in a layer's slot stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Slot(usize);

impl Slot {
    pub const fn of(index: usize) -> Self {
        Self(index)
    }

    pub const fn index(self) -> usize {
        self.0
    }
}

/// Router id of one expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertId(u32);

impl ExpertId {
    pub const fn of(id: u32) -> Self {
        Self(id)
    }

    pub const fn raw(self) -> u32 {
        self.0
    }
}

impl std::fmt::Display for ExpertId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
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

    pub fn expert(&self, slot: Slot) -> Option<ExpertId> {
        self.experts.get(slot.index()).copied().map(ExpertId::of)
    }

    pub fn slot_of(&self, expert: ExpertId) -> Option<Slot> {
        self.experts
            .iter()
            .position(|&entry| entry == expert.raw())
            .map(Slot::of)
    }

    /// Exchange the experts of two slots.
    pub fn swap(&mut self, slot_a: Slot, slot_b: Slot) -> Result<()> {
        if slot_a.index() >= self.experts.len() || slot_b.index() >= self.experts.len() {
            return Err(invalid("swap slot out of range"));
        }
        self.experts.swap(slot_a.index(), slot_b.index());
        Ok(())
    }
}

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
        plan.swap(Slot::of(0), Slot::of(3)).unwrap();
        let mut seen = vec![false; 4];
        for slot in 0..4 {
            let expert = plan.expert(Slot::of(slot)).unwrap().raw() as usize;
            assert!(!seen[expert]);
            seen[expert] = true;
        }
        assert_eq!(plan.slot_of(ExpertId::of(3)), Some(Slot::of(0)));
    }
}
