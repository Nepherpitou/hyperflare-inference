// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Pack-derived layer layout: where a parked layer's expert rows and slot map live.
//!
//! The pack's layout file carries the policy settings and nothing else; the places
//! are derived from the pack's own weight metadata, so every rank names the
//! allocations it actually loaded.

mod derive;
mod file;
mod layer;
mod place;
mod settings;

#[cfg(test)]
mod tests;

pub use layer::LayerLayout;
pub use place::Place;
pub use settings::Settings;

use std::path::Path;

use crate::Result;
use crate::core::schema::wire;
use crate::residency::note;

/// A parsed residency configuration.
#[derive(Clone, Debug)]
pub struct Config {
    pub settings: Settings,
    pub layers: Vec<LayerLayout>,
}

/// This rank's layout: settings from `<pack>/residency.json`, places from the pack's
/// weight metadata. An absent file leaves residency off; a pack without payload
/// metadata cannot name its places, so it is refused rather than guessed.
pub fn resolve(
    root: Option<&Path>,
    rank: Option<&wire::RankBody>,
    locations: Option<&wire::LocationSet>,
) -> Result<Config> {
    let Some(root) = root else {
        return Err(invalid("residency off: the pack directory is unknown"));
    };
    let path = root.join("residency.json");
    if !path.is_file() {
        return Err(invalid(format!("residency off, absent: {}", path.display())));
    }
    let settings = file::load(&path)?;
    let (Some(rank), Some(locations)) = (rank, locations) else {
        return Err(invalid(format!(
            "layout {}: residency needs a payload core; places are derived from its weights",
            path.display()
        )));
    };
    let layers = derive::derive(rank, locations)?;
    validate(&layers)?;
    note(format!(
        "layout {}: {} parked layers derived from rank {} weights, publish every {} steps, decay {:.2}, payback {:.0}, z {:.1}, {} candidates, {}..{} rows, price {}",
        path.display(),
        layers.len(),
        rank.rank,
        settings.publish_every,
        settings.decay,
        settings.payback,
        settings.z,
        settings.candidates,
        settings.actions,
        settings.rows_max,
        settings.price
    ));
    Ok(Config { settings, layers })
}

pub(super) fn validate(layers: &[LayerLayout]) -> Result<()> {
    layer::validate(layers)
}

pub(super) fn invalid(message: impl Into<String>) -> crate::Error {
    crate::Error::from(message.into())
}
