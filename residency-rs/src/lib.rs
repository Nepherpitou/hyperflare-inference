//! Adaptive expert-residency policy for a two-rank MoE engine, as a standalone library.
//!
//! The library owns three things and nothing else:
//!
//! * **the mathematics** -- the exponentially weighted score of every expert, the price of a row copy, the row budget,
//!   the two margins that decide whether a move pays, and the pairing of candidates against victims;
//! * **the memory of the slots** -- which expert occupies which VRAM row or host row, which flip row or staging row is
//!   free, and optionally the bytes of the host and staging rows themselves (`Config::arena`);
//! * **the hot map** -- the score map and the layout it was measured against, in one file that is both the initial
//!   layout and the update target.
//!
//! It issues no copies: a `Move` carries every index a copy needs, and `Residency::complete` publishes the transition
//! once the caller has moved the bytes. That split is deliberate -- the engine owns its streams and its kernels -- and
//! it is what makes the whole thing testable on a workstation with no GPU.
//!
//! ```
//! use expert_residency::{Config, Residency};
//!
//! let mut cfg = Config::default();
//! cfg.layers = 2;
//! cfg.experts = 8;
//! cfg.swap_slots = 3;
//! cfg.flip_slots = 1;
//! cfg.map_path = std::env::temp_dir().join("residency-doc.map");
//! cfg.arena = false;
//! let mut r = Residency::new(cfg).unwrap();
//! for e in [5u32, 6, 7] {
//!     r.count(0, e);
//! }
//! let moves: Vec<_> = r.rebalance_after(0.4).to_vec();
//! assert!(!moves.is_empty(), "hot experts on the host side must be admitted");
//! for m in &moves {
//!     r.complete(m.ticket).unwrap();
//! }
//! ```

pub mod config;
pub mod layout;
pub mod map;
pub mod policy;
pub mod residency;

#[cfg(feature = "python")]
mod py;

pub use config::{Config, ConfigError, Margin, PriceMode};
pub use layout::{InFlight, Layer, RowArena, Ticket};
pub use map::{MapData, MapError};
pub use policy::{Move, MoveKind, Rejected, NONE};
pub use residency::{Error, Residency, Stats};
