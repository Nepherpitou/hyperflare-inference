// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Where the routed-count vector sits in a kernel's argument list.
//!
//! The pack ships several instantiations of the flat MoE kernel, and their
//! parameter lists differ: one has an extra `void*` before the count vector, so a
//! fixed index would read an activation buffer and turn the counters into noise.
//! The mangled symbol states the true list; the count vector is the one
//! `const int64_t*` (`PKl`) parameter.

/// Index of the `const int64_t*` parameter, i.e. the routed-count vector.
///
/// Returns `None` for symbols that do not carry one, so a kernel without counts
/// is never mistaken for the MoE body.
pub fn counts_argument(symbol: &str) -> Option<usize> {
    let body = parameters(symbol)?;
    let types = tokenize(body)?;
    types.iter().position(|kind| kind == "PKl")
}

/// The parameter-type substring of an Itanium-mangled function symbol.
fn parameters(symbol: &str) -> Option<&str> {
    let mangled = symbol.strip_prefix("_Z")?;
    // Templates close with `E`; the return type follows, then the parameters.
    // Without templates the name is length-prefixed and parameters follow it.
    if let Some(end) = mangled.rfind("EE") {
        let rest = &mangled[end + 2..];
        let rest = rest.strip_prefix('v').unwrap_or(rest);
        return Some(rest);
    }
    let digits = mangled.len() - mangled.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    if digits == 0 {
        return None;
    }
    let length: usize = mangled[..digits].parse().ok()?;
    let start = digits + length;
    let rest = mangled.get(start..)?;
    Some(rest.strip_prefix('v').unwrap_or(rest))
}

/// Split a parameter list into one entry per parameter, spelled as its prefix run
/// plus its base type code.
fn tokenize(parameters: &str) -> Option<Vec<String>> {
    let bytes = parameters.as_bytes();
    let mut types = Vec::new();
    let mut index = 0usize;
    while index < bytes.len() {
        let start = index;
        // Pointer, reference, const and volatile qualifiers wrap the base type.
        while index < bytes.len() && matches!(bytes[index], b'P' | b'K' | b'R' | b'O' | b'V') {
            index += 1;
        }
        let base = *bytes.get(index)?;
        match base {
            b'S' => {
                // Substitution: `S_`, or `S<seq>_` with a base-36 sequence.
                index += 1;
                while index < bytes.len() && bytes[index].is_ascii_alphanumeric() {
                    index += 1;
                }
                if bytes.get(index) != Some(&b'_') {
                    return None;
                }
                index += 1;
            }
            b'N' => {
                index += 1;
                while bytes.get(index) != Some(&b'E') {
                    index += 1;
                    bytes.get(index)?;
                }
                index += 1;
            }
            b'A' => {
                // Array: A<dimension>_<element type>.
                index += 1;
                while bytes.get(index).is_some_and(|c| c.is_ascii_digit()) {
                    index += 1;
                }
                if bytes.get(index) != Some(&b'_') {
                    return None;
                }
                index += 1;
                continue;
            }
            b'F' | b'M' => {
                // Function or member pointer: keep the qualifiers with the base.
                index += 1;
            }
            b'A'..=b'Z' | b'a'..=b'z' => index += 1,
            b'0'..=b'9' => {
                let digits = index;
                while bytes.get(index).is_some_and(|c| c.is_ascii_digit()) {
                    index += 1;
                }
                let length: usize = parameters[digits..index].parse().ok()?;
                let name_start = index;
                let name_end = name_start + length;
                parameters.get(name_start..name_end)?;
                index = name_end;
            }
            _ => return None,
        }
        types.push(parameters[start..index].to_string());
    }
    Some(types)
}

#[cfg(test)]
mod tests {
    use super::*;

    const WITH_EXTRA: &str = "_Z20exl3_moe_flat_kernelILi3ELi128ELi2EEvPK6__halfPS0_S3_S3_S3_PfPPKtPS2_S8_S7_S8_S8_S7_S8_S8_PKlSA_S2_iiiiiifiiiiPi";
    const K2: &str = "_Z20exl3_moe_flat_kernelILi2ELi128ELi1EEvPK6__halfPS0_S3_S3_S3_PfPPKtPS2_S8_S7_S8_S8_S7_S8_S8_PKlSA_S2_iiiiiifiiiiPi";

    #[test]
    fn the_count_vector_is_the_int64_pointer() {
        assert_eq!(counts_argument(WITH_EXTRA), Some(15));
        assert_eq!(counts_argument(K2), Some(15));
    }

    #[test]
    fn the_parameters_before_the_counts_are_pointers_and_floats() {
        let types = tokenize(parameters(WITH_EXTRA).unwrap()).unwrap();
        assert_eq!(types.len(), 30);
        assert_eq!(types[0], "PK6__half");
        assert_eq!(types[5], "Pf");
        assert_eq!(types[6], "PPKt");
        assert_eq!(types[14], "S8_");
        assert_eq!(types[15], "PKl");
        assert_eq!(types[29], "Pi");
    }

    #[test]
    fn a_kernel_without_counts_reports_none() {
        assert_eq!(counts_argument("_ZN2at6native29vectorized_elementwise_kernelILi2EEEviT0_T1_"), None);
        assert_eq!(counts_argument("not_a_symbol"), None);
    }
}
