//! The memory model: which expert occupies which VRAM slot, which host row, and which staging row is in flight.
//!
//! The library never issues a copy itself, but it owns every index the copy needs and every byte of the host side, so
//! the model is verifiable end to end without a GPU (`Config::arena`). The invariants below are what makes an exchange
//! well-formed; they are checked on every transition in debug builds and by the tests.
//!
//! * every expert is either resident in a VRAM slot or owns exactly one host row;
//! * an expert in a *swap* slot has no host row: its bytes are in VRAM, and the host row it left behind now belongs to
//!   the expert that took its place;
//! * an expert in a *flip* slot keeps its host row: the flip row is a copy, so eviction is a pointer flip with no
//!   traffic;
//! * swap slots are always occupied -- the initial layout is normalised to fill them -- which is what makes the exchange
//!   a two-way move rather than an admission;
//! * staging rows are a rank-wide resource (one staging tensor in the engine), so they live in `Residency`, not here.

use crate::policy::{MoveKind, NONE};

/// Identifies one move in flight. Moves are asynchronous on the caller's side, so the state transition is applied on
/// `complete` rather than when the plan is handed out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd)]
pub struct Ticket(pub u32);

/// A move that has been handed to the caller and not yet completed.
#[derive(Debug, Clone)]
pub struct InFlight {
    pub ticket: Ticket,
    pub kind: MoveKind,
    pub expert: u32,
    pub victim: Option<u32>,
    pub vram_row: u32,
    pub host_row: u32,
    pub stage_row: Option<u32>,
}

/// A page-aligned arena of fixed-size rows. Not `Vec<Row>`: the point is one flat allocation whose rows can be handed
/// out as pointers, which is what an `H2D` copy needs.
#[derive(Debug)]
pub struct RowArena {
    rows: usize,
    row_bytes: usize,
    buf: Vec<u8>,
    base: usize,
}

impl RowArena {
    pub fn new(rows: usize, row_bytes: usize) -> Self {
        let len = rows.saturating_mul(row_bytes);
        let pad = if len == 0 { 0 } else { 4096 };
        let buf = vec![0u8; len + pad];
        let base = if len == 0 { 0 } else { (4096 - (buf.as_ptr() as usize & 4095)) & 4095 };
        Self { rows, row_bytes, buf, base }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn row(&self, i: usize) -> &[u8] {
        assert!(i < self.rows, "row {} of {}", i, self.rows);
        let s = self.base + i * self.row_bytes;
        &self.buf[s..s + self.row_bytes]
    }

    pub fn row_mut(&mut self, i: usize) -> &mut [u8] {
        assert!(i < self.rows, "row {} of {}", i, self.rows);
        let s = self.base + i * self.row_bytes;
        &mut self.buf[s..s + self.row_bytes]
    }

    /// Address of a row, for a copy the caller issues.
    pub fn ptr(&self, i: usize) -> *const u8 {
        assert!(i < self.rows, "row {} of {}", i, self.rows);
        if self.row_bytes == 0 {
            core::ptr::null()
        } else {
            unsafe { self.buf.as_ptr().add(self.base + i * self.row_bytes) }
        }
    }

    pub fn copy_row(&mut self, from: usize, to: usize) {
        assert!(from < self.rows && to < self.rows, "rows {} -> {} of {}", from, to, self.rows);
        if from == to {
            return;
        }
        let src = self.base + from * self.row_bytes;
        let dst = self.base + to * self.row_bytes;
        self.buf.copy_within(src..src + self.row_bytes, dst);
    }
}

/// One layer's slots. Index maps in both directions, so both "who is in this slot" and "where is this expert" are O(1).
#[derive(Debug)]
pub struct Layer {
    pub n_experts: u32,
    pub swap_slots: u32,
    pub flip_slots: u32,
    /// VRAM row -> expert (rows `0..swap_slots` are swaps, `swap_slots..swap_slots+flip_slots` are flips).
    pub vram_expert: Vec<u32>,
    /// Expert -> VRAM row, `NONE` when not resident.
    pub expert_vram: Vec<u32>,
    /// Expert -> host row, `NONE` for an expert resident in a swap slot.
    pub expert_host: Vec<u32>,
    /// Host row -> expert.
    pub host_expert: Vec<u32>,
    /// Free flip slots, last-in first-out.
    pub flip_free: Vec<u32>,
    /// The move in flight for this layer (at most one, so two plans cannot race on the same host row).
    /// Moves of this layer that the caller has not completed. Several may be in flight from one rebalance -- the pair
    /// selection guarantees distinct candidates and distinct victims, so their host rows and VRAM rows cannot collide --
    /// and a layer with any of them outstanding is skipped by the next plan selection.
    pub inflight: Vec<InFlight>,
    /// The last rebalance that acted here; the tie-break that keeps every layer served instead of the first ones.
    pub turn: u32,
    /// The host side of this layer, when the library owns the bytes.
    pub arena: Option<RowArena>,
}

impl Layer {
    pub fn new(n_experts: u32, swap_slots: u32, flip_slots: u32, arena: bool, row_bytes: usize) -> Self {
        let host_rows = n_experts - swap_slots;
        let l = Self {
            n_experts,
            swap_slots,
            flip_slots,
            vram_expert: vec![NONE; (swap_slots + flip_slots) as usize],
            expert_vram: vec![NONE; n_experts as usize],
            expert_host: vec![NONE; n_experts as usize],
            host_expert: vec![NONE; host_rows as usize],
            flip_free: (0..flip_slots).rev().collect(),
            inflight: Vec::new(),
            turn: 0,
            arena: if arena { Some(RowArena::new(host_rows as usize, row_bytes)) } else { None },
        };
        // no `check` yet: every expert is on the host side only after `assign`, which is what fills the rows
        l
    }

    /// Adopts a stored layout. Missing swap occupants are filled from the host experts in ascending order, because a
    /// half-filled swap slot would make the exchange one-sided; missing flip occupants stay empty (a free flip row is
    /// the normal state of a freshly seeded layout).
    pub fn assign(&mut self, swap_occupants: &[u32], flip_occupants: &[u32], host_rows: Option<&[u32]>) {
        for v in self.vram_expert.iter_mut() {
            *v = NONE;
        }
        for v in self.expert_vram.iter_mut() {
            *v = NONE;
        }
        for v in self.expert_host.iter_mut() {
            *v = NONE;
        }
        for v in self.host_expert.iter_mut() {
            *v = NONE;
        }
        for (i, &e) in swap_occupants.iter().take(self.swap_slots as usize).enumerate() {
            if e != NONE {
                self.place_swap(i as u32, e);
            }
        }
        // a map that leaves a swap slot empty is filled from the stored host order first, then from the expert order,
        // because a half-filled swap slot would make the exchange one-sided
        let mut fill: Vec<u32> = host_rows.map(|h| h.iter().copied().filter(|&e| e != NONE && e < self.n_experts).collect()).unwrap_or_default();
        fill.extend(0..self.n_experts);
        for slot in 0..self.swap_slots {
            if self.vram_expert[slot as usize] != NONE {
                continue;
            }
            if let Some(pos) = fill.iter().position(|&e| self.expert_vram[e as usize] == NONE) {
                let e = fill[pos];
                self.place_swap(slot, e);
            }
        }
        for (i, &e) in flip_occupants.iter().take(self.flip_slots as usize).enumerate() {
            if e != NONE {
                self.place_flip(self.swap_slots + i as u32, e);
            }
        }
        // host rows: the stored order when the map has one -- the row order is what the caller's host pointers were
        // built from, so re-deriving it would silently repoint every expert -- and ascending order only for an invented
        // layout
        let mut row = 0usize;
        if let Some(h) = host_rows {
            for &e in h {
                if row == self.host_expert.len() {
                    break;
                }
                if e == NONE || (e as usize) >= self.expert_vram.len() {
                    continue;
                }
                let slot = self.expert_vram[e as usize];
                let in_swap = slot != NONE && slot < self.swap_slots;
                if in_swap || self.expert_host[e as usize] != NONE {
                    continue;
                }
                self.host_expert[row] = e;
                self.expert_host[e as usize] = row as u32;
                row += 1;
            }
        }
        for e in 0..self.n_experts {
            if row == self.host_expert.len() {
                break;
            }
            let slot = self.expert_vram[e as usize];
            let in_swap = slot != NONE && slot < self.swap_slots;
            if !in_swap && self.expert_host[e as usize] == NONE {
                self.host_expert[row] = e;
                self.expert_host[e as usize] = row as u32;
                row += 1;
            }
        }
        assert_eq!(row, self.host_expert.len(), "host rows {} != {}", row, self.host_expert.len());
        assert_eq!(
            self.vram_expert[..self.swap_slots as usize].iter().filter(|&&e| e != NONE).count(),
            self.swap_slots as usize,
            "swap slots must be full after a layout is adopted"
        );
        self.flip_free = (0..self.flip_slots)
            .map(|i| self.swap_slots + i)
            .filter(|&s| self.vram_expert[s as usize] == NONE)
            .collect();
        self.flip_free.reverse();
        self.check();
    }

    fn place_swap(&mut self, slot: u32, e: u32) {
        assert!(slot < self.swap_slots, "swap slot {} out of range", slot);
        assert!(e < self.n_experts, "expert {} out of range", e);
        assert_eq!(self.expert_vram[e as usize], NONE, "expert {} already resident", e);
        self.vram_expert[slot as usize] = e;
        self.expert_vram[e as usize] = slot;
        self.expert_host[e as usize] = NONE;
    }

    fn place_flip(&mut self, slot: u32, e: u32) {
        assert!(slot >= self.swap_slots && slot < self.swap_slots + self.flip_slots, "flip slot {} out of range", slot);
        assert_eq!(self.expert_vram[e as usize], NONE, "expert {} already resident", e);
        self.vram_expert[slot as usize] = e;
        self.expert_vram[e as usize] = slot;
    }

    /// Turnover cap: the size of the ideal hot set this layer can hold, which is what the score top-k is measured over.
    pub fn capacity(&self) -> u32 {
        let occupied_flips = self.flip_slots as usize - self.flip_free.len();
        self.swap_slots + occupied_flips as u32
    }

    pub fn resident(&self, e: u32) -> bool {
        self.expert_vram[e as usize] != NONE
    }

    pub fn host_row(&self, e: u32) -> Option<u32> {
        let r = self.expert_host[e as usize];
        if r == NONE {
            None
        } else {
            Some(r)
        }
    }

    /// True when the layer may accept a new move.
    pub fn idle(&self) -> bool {
        self.inflight.is_empty()
    }

    /// Opens a swap: the candidate's host row goes to staging, the victim's VRAM row comes back to that host row, and
    /// the staged bytes then take the victim's place. The staging row belongs to the rank, so the caller reserves it.
    pub fn begin_swap(&mut self, ticket: Ticket, expert: u32, victim: u32, stage_row: u32) -> Option<InFlight> {
        let host_row = self.host_row(expert)?;
        let vram_row = self.expert_vram[victim as usize];
        if vram_row == NONE || vram_row >= self.swap_slots {
            return None;
        }
        let f = InFlight {
            ticket,
            kind: MoveKind::Swap,
            expert,
            victim: Some(victim),
            vram_row,
            host_row,
            stage_row: Some(stage_row),
        };
        self.inflight.push(f.clone());
        Some(f)
    }

    /// Opens a flip: the candidate's host row is copied into a flip row. With a victim, that victim leaves its flip row
    /// by a pointer flip first (its host row stays intact, so nothing is copied out).
    pub fn begin_flip(&mut self, ticket: Ticket, expert: u32, victim: Option<u32>) -> Option<InFlight> {
        let host_row = self.host_row(expert)?;
        let slot = match victim {
            Some(v) => {
                let s = self.expert_vram[v as usize];
                if s == NONE || s < self.swap_slots {
                    return None;
                }
                s
            }
            // reserve the slot now: two flips of one layer may be in flight, and a peek would let the second take the
            // row the first is already copying into
            None => self.flip_free.pop()?,
        };
        let f = InFlight {
            ticket,
            kind: MoveKind::Flip,
            expert,
            victim,
            vram_row: slot,
            host_row,
            stage_row: None,
        };
        self.inflight.push(f.clone());
        Some(f)
    }

    /// Applies the transition of the move in flight. Called once the caller has issued the copies in the order
    /// documented on `Move`: nothing is published before the bytes are in place. The staging row, if any, is returned so
    /// the rank can release it.
    pub fn complete(&mut self, ticket: Ticket) -> core::result::Result<InFlight, &'static str> {
        let pos = match self.inflight.iter().position(|f| f.ticket == ticket) {
            Some(i) => i,
            None => return Err("no move in flight with that ticket on this layer"),
        };
        let f = self.inflight.remove(pos);
        match f.kind {
            MoveKind::Swap => {
                let victim = f.victim.ok_or("swap without a victim")?;
                debug_assert_eq!(self.host_row(f.expert), Some(f.host_row));
                debug_assert_eq!(self.expert_vram[victim as usize], f.vram_row);
                self.expert_host[f.expert as usize] = NONE;
                self.host_expert[f.host_row as usize] = victim;
                self.expert_host[victim as usize] = f.host_row;
                self.expert_vram[victim as usize] = NONE;
                self.vram_expert[f.vram_row as usize] = f.expert;
                self.expert_vram[f.expert as usize] = f.vram_row;
            }
            MoveKind::Flip => {
                if let Some(v) = f.victim {
                    debug_assert_eq!(self.expert_vram[v as usize], f.vram_row);
                    debug_assert!(self.host_row(v).is_some(), "a flip victim must keep its host row");
                    debug_assert!(!self.flip_free.contains(&f.vram_row), "an occupied slot cannot be free");
                    self.expert_vram[v as usize] = NONE;
                }
                // the slot was reserved at begin (or taken from an occupant), so the free list needs no change here
                self.vram_expert[f.vram_row as usize] = f.expert;
                self.expert_vram[f.expert as usize] = f.vram_row;
                // the host row stays: the flip row is a copy
            }
        }
        self.check();
        Ok(f)
    }

    /// Drops the move in flight without touching the layout.
    pub fn abort(&mut self, ticket: Ticket) -> core::result::Result<InFlight, &'static str> {
        match self.inflight.iter().position(|f| f.ticket == ticket) {
            Some(i) => {
                let f = self.inflight.remove(i);
                if f.kind == MoveKind::Flip && f.victim.is_none() {
                    // an aborted flip releases the row it had reserved
                    self.flip_free.push(f.vram_row);
                }
                Ok(f)
            }
            None => Err("no move in flight with that ticket on this layer"),
        }
    }

    /// The invariants. Cheap enough to run on every transition in debug builds, and run unconditionally by the tests.
    pub fn check(&self) {
        let s = self.swap_slots as usize;
        let f = self.flip_slots as usize;
        assert_eq!(self.vram_expert.len(), s + f);
        assert_eq!(self.expert_vram.len(), self.n_experts as usize);
        assert_eq!(self.expert_host.len(), self.n_experts as usize);
        assert_eq!(self.host_expert.len(), self.n_experts as usize - s);
        let mut seen = vec![false; self.n_experts as usize];
        let mut swaps = 0usize;
        for (slot, &e) in self.vram_expert.iter().enumerate() {
            if e == NONE {
                continue;
            }
            assert!((e as usize) < seen.len(), "slot {} names expert {} out of range", slot, e);
            assert!(!seen[e as usize], "expert {} occupies two VRAM slots", e);
            seen[e as usize] = true;
            assert_eq!(self.expert_vram[e as usize], slot as u32, "inverse map broken for expert {}", e);
            assert!(self.flip_free.iter().all(|&x| x != slot as u32), "slot {} is occupied and free at once", slot);
            if slot < s {
                swaps += 1;
                assert_eq!(self.expert_host[e as usize], NONE, "swap occupant {} still holds a host row", e);
            } else {
                assert!(self.expert_host[e as usize] != NONE, "flip occupant {} lost its host row", e);
            }
        }
        assert!(swaps <= s, "more swap occupants than slots");
        let mut host_seen = 0usize;
        for (row, &e) in self.host_expert.iter().enumerate() {
            if e == NONE {
                continue;
            }
            host_seen += 1;
            assert!(self.expert_host[e as usize] == row as u32, "host row {} does not match expert {}", row, e);
            let slot = self.expert_vram[e as usize];
            let in_swap = slot != NONE && slot < self.swap_slots;
            assert!(!in_swap, "expert {} is in a swap slot and on the host side", e);
            // a flip occupant is legitimately in both places: the flip row is a copy and the host row stays
        }
        assert_eq!(
            host_seen,
            self.n_experts as usize - s,
            "host rows {} != experts {} - swap slots {}",
            host_seen,
            self.n_experts,
            s
        );
        let occupied_flips = self.vram_expert[s..].iter().filter(|&&e| e != NONE).count();
        // a flip of a free row that has not completed yet holds its row reserved: it is neither free nor occupied
        let reserved = self.inflight.iter().filter(|m| m.kind == MoveKind::Flip && m.victim.is_none()).count();
        assert_eq!(
            occupied_flips + self.flip_free.len() + reserved,
            f,
            "flip occupancy {} + free {} + reserved {} != {}",
            occupied_flips,
            self.flip_free.len(),
            reserved,
            f
        );
    }
}
