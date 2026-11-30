#!/bin/sh
# Builds the extension module in place. No packaging, no install: the resulting `expert_residency.so` sits next to this
# script, so a caller puts this directory on `sys.path`.
#
#   ./build.sh              version-exact build for the interpreter that runs cargo (fastest to build)
#   ABI3=1 ./build.sh       one binary for CPython 3.9+ (needed when another interpreter, e.g. a container's, imports it)
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/.."
if [ "${ABI3:-0}" = "1" ]; then
    cargo build --release --features abi3
else
    cargo build --release --features python
fi
# honour CARGO_TARGET_DIR: this box sets it, and a hard-coded `target/` would ship the stale artifact there
target_dir=${CARGO_TARGET_DIR:-$here/../target}
cp -f "$target_dir/release/libexpert_residency.so" "$here/expert_residency.so"
echo "built $here/expert_residency.so (abi3=${ABI3:-0})"
