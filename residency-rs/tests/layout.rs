//! The memory model at byte level: a swap must move the candidate's bytes into VRAM and the victim's bytes into the
//! host row the candidate came from, and a flip must leave the candidate's host row untouched.

use expert_residency::layout::{Layer, RowArena, Ticket};
use expert_residency::{MoveKind, NONE};

const ROW: usize = 16;

fn layer() -> Layer {
    let mut l = Layer::new(8, 3, 1, true, ROW);
    l.assign(&[0, 1, 2], &[NONE], None);
    l
}

/// One byte per row is enough to follow a move; the rest of the row is padded with the expert id too, so a partial copy
/// would show up.
fn paint(l: &mut Layer) {
    let mut arena = l.arena.take().unwrap();
    for r in 0..arena.rows() {
        let e = l.host_expert[r] as u8;
        arena.row_mut(r).fill(e);
    }
    l.arena = Some(arena);
}

fn row_of(l: &Layer, r: usize) -> Vec<u8> {
    l.arena.as_ref().unwrap().row(r).to_vec()
}

#[test]
fn a_swap_exchanges_the_bytes_of_the_two_experts() {
    let mut l = layer();
    paint(&mut l);
    let expert = 5u32;
    let victim = 1u32;
    let host_row = l.host_row(expert).unwrap();
    let vram_row = l.expert_vram[victim as usize];
    let mut stage = RowArena::new(1, ROW);
    let mut vram = RowArena::new(4, ROW);
    for s in 0..vram.rows() {
        vram.row_mut(s).fill(0xA0 + s as u8);
    }
    let candidate_before = row_of(&l, host_row as usize);
    assert_eq!(candidate_before[0], expert as u8, "the host row starts out holding the candidate's bytes");
    let victim_before = vram.row(vram_row as usize).to_vec();

    // the caller's three copies, in the order the library documents
    let ticket = Ticket(1);
    l.begin_swap(ticket, expert, victim, 0).expect("swap opens");
    // host -> staging (across arenas, so the bytes are copied explicitly)
    let candidate_bytes = l.arena.as_ref().unwrap().row(host_row as usize).to_vec();
    stage.row_mut(0).copy_from_slice(&candidate_bytes);
    let victim_vram_bytes = vram.row(vram_row as usize).to_vec();
    l.arena.as_mut().unwrap().row_mut(host_row as usize).copy_from_slice(&victim_vram_bytes);
    let staged = stage.row(0).to_vec();
    vram.row_mut(vram_row as usize).copy_from_slice(&staged);
    l.complete(ticket).expect("swap completes");

    assert_eq!(
        l.arena.as_ref().unwrap().row(host_row as usize),
        &victim_before[..],
        "the victim's bytes must land in the host row the candidate came from"
    );
    assert_eq!(
        vram.row(vram_row as usize),
        &candidate_before[..],
        "the candidate's bytes must land in the VRAM row the victim occupied"
    );
    assert_eq!(l.expert_vram[expert as usize], vram_row, "the candidate must be resident where the victim was");
    assert_eq!(l.expert_vram[victim as usize], NONE);
    assert_eq!(l.host_row(victim), Some(host_row));
    assert_eq!(l.host_row(expert), None, "a swap occupant holds no host row");
}

#[test]
fn a_flip_keeps_the_host_row_and_holds_one_row_of_traffic() {
    let mut l = layer();
    paint(&mut l);
    let expert = 6u32;
    let host_row = l.host_row(expert).unwrap();
    let before = row_of(&l, host_row as usize);
    let mut vram = RowArena::new(4, ROW);
    let ticket = Ticket(2);
    let f = l.begin_flip(ticket, expert, None).expect("a free flip slot is enough");
    assert_eq!(f.kind, MoveKind::Flip);
    assert_eq!(f.stage_row, None, "a flip needs no staging row: it is one H2D");
    let bytes = l.arena.as_ref().unwrap().row(host_row as usize).to_vec();
    vram.row_mut(f.vram_row as usize).copy_from_slice(&bytes);
    l.complete(ticket).unwrap();

    assert_eq!(vram.row(f.vram_row as usize)[0], expert as u8);
    assert_eq!(l.expert_vram[expert as usize], f.vram_row);
    assert_eq!(row_of(&l, host_row as usize), before, "the host row of a flip occupant must stay intact");
    assert_eq!(l.host_row(expert), Some(host_row));
    assert_eq!(l.flip_free.len(), 0);
}

#[test]
fn a_flip_over_an_occupant_releases_that_slot_without_a_copy_out() {
    let mut l = layer();
    paint(&mut l);
    // occupy the one flip row, then displace its occupant
    let first = l.begin_flip(Ticket(3), 6, None).unwrap();
    l.complete(Ticket(3)).unwrap();
    let host_row = l.host_row(7).unwrap();
    let f = l.begin_flip(Ticket(4), 7, Some(6)).expect("a flip occupant can be displaced by a pointer flip");
    assert_eq!(f.vram_row, first.vram_row, "the same slot is reused");
    assert!(l.host_row(6).is_some(), "the evicted occupant keeps its host row");
    l.complete(Ticket(4)).unwrap();
    assert_eq!(l.expert_vram[7], f.vram_row);
    assert_eq!(l.expert_vram[6], NONE);
    assert_eq!(l.host_row(6), Some(l.expert_host[6]), "eviction is a pointer flip, not a copy");
    assert_eq!(l.host_row(7), Some(host_row), "the new occupant keeps its own host row too");
}

#[test]
fn invariants_survive_a_long_mixed_sequence() {
    let mut l = Layer::new(16, 5, 2, true, 8);
    l.assign(&[0, 1, 2, 3, 4], &[NONE, NONE], None);
    let mut seed = 12345u64;
    let mut next = || {
        seed = seed.wrapping_mul(636413983).wrapping_add(1442699945);
        (seed >> 33) as u32
    };
    let mut ticket = 100u32;
    for _ in 0..2000 {
        let host_side: Vec<u32> = (0..l.n_experts).filter(|&e| l.host_row(e).is_some() && l.expert_vram[e as usize] == NONE).collect();
        if host_side.is_empty() {
            break;
        }
        let expert = host_side[(next() as usize) % host_side.len()];
        let roll = next() % 3;
        if (roll == 0 || roll == 1) && !l.flip_free.is_empty() {
            // a flip, either into a free row or over an occupant
            let victim = l.vram_expert[l.swap_slots as usize..]
                .iter()
                .copied()
                .find(|&e| e != NONE && next() % 2 == 0);
            ticket += 1;
            if l.begin_flip(Ticket(ticket), expert, victim).is_some() {
                if next() % 4 == 0 {
                    l.abort(Ticket(ticket)).unwrap();
                } else {
                    l.complete(Ticket(ticket)).unwrap();
                }
            }
        } else {
            let victims: Vec<u32> = l.vram_expert[..l.swap_slots as usize].to_vec();
            let victim = victims[(next() as usize) % victims.len()];
            ticket += 1;
            if l.begin_swap(Ticket(ticket), expert, victim, 0).is_some() {
                l.complete(Ticket(ticket)).unwrap();
            }
        }
        l.check();
    }
}

#[test]
fn a_layout_is_normalised_to_fill_its_swap_slots() {
    let mut l = Layer::new(10, 4, 2, false, 0);
    // a map that only names two occupants of the four swap slots
    l.assign(&[7, 9], &[NONE, NONE], None);
    l.check();
    assert!(l.vram_expert[..4].iter().all(|&e| e != NONE), "every swap slot must be filled");
    assert_eq!(l.host_expert.len(), 6);
    let mut seen = std::collections::BTreeSet::new();
    for &e in l.vram_expert[..4].iter().chain(l.host_expert.iter()) {
        assert!(seen.insert(e), "expert {} appears twice", e);
    }
    assert_eq!(seen.len(), 10);
}
