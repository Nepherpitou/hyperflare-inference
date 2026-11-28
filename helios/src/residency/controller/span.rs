// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Device addresses, ranges and copies.
//!
//! The residency speaks in addresses: a row lives at an address whatever backs it, and
//! a copy is two ranges of equal length. A [`Region`] is the other half of the
//! vocabulary — where something lives *by name*, the way the pack's layout states it,
//! before [`DeviceIo`](super::DeviceIo) resolves the name to an address.

use super::invalid;
use crate::Result;

/// Bytes that start at one offset of one allocation, named the way the layout names it.
///
/// The length is never part of a region: a read takes it from the buffer it fills, a
/// write from the bytes it copies, so the same region serves a whole table and one row
/// of it.
#[derive(Clone, Copy, Debug)]
pub struct Region<'a> {
    pub alloc: &'a str,
    pub at: usize,
}

impl<'a> Region<'a> {
    pub const fn new(alloc: &'a str, at: usize) -> Self {
        Self { alloc, at }
    }
}

/// An address in the device's unified space: one number covers VRAM and the host rows
/// the pack maps into it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Address(u64);

impl Address {
    pub const fn at(raw: u64) -> Self {
        Self(raw)
    }

    /// The number a pointer entry stores.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// A range: an address and the bytes that follow it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Span {
    pub at: Address,
    pub len: usize,
}

impl Span {
    pub const fn new(at: Address, len: usize) -> Self {
        Self { at, len }
    }
}

/// One queued copy: equal-length ranges, a source and a destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Copy {
    pub from: Span,
    pub to: Span,
}

impl Copy {
    pub fn new(from: Span, to: Span) -> Result<Self> {
        if from.len != to.len {
            return Err(invalid(format!(
                "residency copy from {} B to {} B",
                from.len, to.len
            )));
        }
        Ok(Self { from, to })
    }
}
