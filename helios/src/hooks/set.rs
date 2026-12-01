/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! What a load installs: the factories, and the source they build from.

use std::path::Path;

use super::{HooksContainer, Hooks};
use crate::Result;
use crate::startup::Phase;

/// What a factory needs to build one rank's integrator.
pub struct Source<'a> {
    /// The pack's directory, when the loader knows it.
    pub root: Option<&'a Path>,
    /// The rank this instance serves.
    pub rank: usize,
    /// The served rank's signed body, when the core is a payload core.
    pub rank_body: Option<&'a crate::core::schema::wire::RankBody>,
    /// Payload locations of the served deployment, when the core is a payload core.
    pub locations: Option<&'a crate::core::schema::wire::LocationSet>,
}

/// Builds one rank's integrator.
pub type Factory = Box<dyn Fn(&Source<'_>) -> Result<Box<dyn Hooks>> + Send + Sync>;

/// The integrators one load installs, one instance per rank.
#[derive(Default)]
pub struct Set {
    factories: Vec<(&'static str, Factory)>,
}

impl Set {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add an integrator under `name`. The embedder builds the set at its entry
    /// point and hands it to the loader, which calls it once per rank.
    pub fn with(
        mut self,
        name: &'static str,
        factory: impl Fn(&Source<'_>) -> Result<Box<dyn Hooks>> + Send + Sync + 'static,
    ) -> Self {
        self.factories.push((name, Box::new(factory)));
        self
    }

    /// How many integrators the set names.
    pub(crate) fn len(&self) -> usize {
        self.factories.len()
    }

    /// One instance per integrator for the rank `source` names; an integrator that
    /// refuses to build is reported and left out.
    pub(crate) fn build(&self, phase: &Phase, source: &Source<'_>) -> HooksContainer {
        let hooks = HooksContainer::new();
        for (name, factory) in &self.factories {
            match factory(source) {
                Ok(hook) => hooks.push(vec![hook]),
                Err(error) => phase.detail(format!("{name}: {error}")),
            }
        }
        hooks
    }
}
