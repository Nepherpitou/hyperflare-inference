// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! The pack's residency file: policy settings only. Places come from the weights.

use std::path::Path;

use serde::Deserialize;

use super::{Settings, invalid};
use crate::Result;

/// A pack's residency policy. A file that still carries places is rejected: places
/// name one pack's allocations, and another pack would resolve them to the wrong bytes.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct LayoutFile {
    #[serde(default)]
    pub settings: Settings,
}

/// Read the policy settings of `<pack>/residency.json`.
pub(super) fn load(path: &Path) -> Result<Settings> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| invalid(format!("layout {}: {error}", path.display())))?;
    let file: LayoutFile = serde_json::from_str(&text).map_err(|error| {
        invalid(format!(
            "layout {}: {error}; places are derived from the pack, keep settings only",
            path.display()
        ))
    })?;
    Ok(file.settings)
}
