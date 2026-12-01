/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Which integrators a load keeps when one refuses to build.

use super::*;

struct Stub;

impl Hooks for Stub {
    fn name(&self) -> &'static str {
        "stub"
    }
}

fn source() -> Source<'static> {
    Source {
        root: None,
        rank: 0,
        rank_body: None,
        locations: None,
    }
}

fn phase() -> crate::startup::Phase {
    crate::startup::StartupProgress::silent().phase("hooks", None)
}

#[test]
fn a_failing_factory_is_left_out() {
    let set = Set::new()
        .with("good", |_| Ok(Box::new(Stub) as Box<dyn Hooks>))
        .with("bad", |_| Err(crate::Error::from(String::from("no layout"))));
    let hooks = set.build(&phase(), &source());
    assert_eq!(hooks.len(), 1);
    let mut names = Vec::new();
    hooks
        .each(|hook| {
            names.push(hook.name());
            Ok(())
        })
        .unwrap();
    assert_eq!(names, ["stub"]);
    assert_eq!(set.len(), 2);
}

#[test]
fn an_empty_set_builds_nothing() {
    assert!(Set::new().build(&phase(), &source()).is_empty());
}
