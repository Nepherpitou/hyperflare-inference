// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Accumulate one layer's routed-expert counts into a persistent table.
//
// The engine's `counts` buffer is a per-step scratch that every layer overwrites,
// so reading it after a step shows only the last layer. The runtime injects one
// node with this kernel per routed layer, right after that layer's MoE node, with
// `row` naming its slot in the table.
//
// Empty experts carry the sentinel `-1` in that buffer, so only positive counts
// are accumulated: adding the sentinel would poison the row and hide the traffic.
//
// Build (the cubin is embedded in helios):
//   nvcc -cubin -arch=sm_120 -o residency_count.cubin residency_count.cu

extern "C" __global__ void residency_count(const long long* __restrict__ counts,
                                           long long* __restrict__ table,
                                           int row,
                                           int experts) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < experts) {
        long long value = counts[index];
        if (value > 0) {
            table[(long long)row * experts + index] += value;
        }
    }
}
