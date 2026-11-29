/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The step loop: counts, the sample/publish cadence, and shutdown.

use super::Residency;
use crate::hooks::{StepEnd, StepStart};
use crate::residency::note;
use crate::Result;

impl Residency {
    /// Count the step and how many of them are decode.
    pub(super) fn step_start(&mut self, ctx: &StepStart<'_>) -> Result<()> {
        self.steps += 1;
        if matches!(
            ctx.kind,
            crate::execution::GraphKind::Decode | crate::execution::GraphKind::Speculative
        ) {
            self.decodes += 1;
        }
        Ok(())
    }

    /// Apply whatever move landed, sample every `publish_every` steps, and decide.
    pub(super) fn step_end(&mut self, ctx: &StepEnd<'_>) -> Result<()> {
        let at = std::time::Instant::now();
        if ctx.idle {
            self.idle += 1;
        }
        let mut publish = false;
        let mut sampled = 0u128;
        let mut moved = 0u128;
        let mut decided = 0usize;
        if matches!(
            ctx.start.kind,
            crate::execution::GraphKind::Decode | crate::execution::GraphKind::Speculative
        ) {
            publish = self
                .controller
                .as_mut()
                .is_some_and(|controller| controller.decode_step());
            if let (Some(io), Some(controller)) = (self.io.clone(), self.controller.as_mut()) {
                // Every step advances whatever is ready; the decision waits for a publish.
                let advance = std::time::Instant::now();
                let applied = controller.advance(io.as_ref(), ctx.start.stream)?;
                moved = advance.elapsed().as_nanos();
                if applied.moves != 0 {
                    note(format!(
                        "move: {} applied, {} B queued",
                        applied.moves, applied.bytes
                    ));
                }
                if publish {
                    let sample = std::time::Instant::now();
                    controller.sample(io.as_ref(), ctx.start.stream)?;
                    sampled = sample.elapsed().as_nanos();
                    decided = controller
                        .decide(io.as_ref(), ctx.start.stream)?
                        .unwrap_or(0);
                }
            }
        }
        if publish {
            let spent = at.elapsed().as_nanos();
            note(format!(
                "publish: on_step_end {:.1} µs, of it move {:.1} µs, sample {:.1} µs, {decided} decided, {} rows",
                spent as f64 / 1e3,
                moved as f64 / 1e3,
                sampled as f64 / 1e3,
                ctx.rows,
            ));
        }
        if self.steps % 200 == 0 {
            note(format!(
                "steps: {} started, {} decode, {} idle ends, {} rows",
                self.steps, self.decodes, self.idle, ctx.rows
            ));
        }
        Ok(())
    }

    /// Report the run and free the counter kernel and its table.
    pub(super) fn shutdown(&mut self) {
        if self.steps != 0 {
            note(format!(
                "steps: {} started, {} decode, {} idle ends",
                self.steps, self.decodes, self.idle
            ));
        }
        // SAFETY: the rank destroys every executable before this point, so nothing still
        // names the counter kernel; the rank's context is current and this owner is the
        // only one that frees the table.
        if let Some(counters) = self.counters.take() {
            note(format!(
                "on_shutdown: counters {:#x} freed with their module",
                counters.table
            ));
            unsafe {
                (counters.driver.module_unload)(counters.module);
                (counters.driver.free)(counters.table);
            }
        }
    }
}
