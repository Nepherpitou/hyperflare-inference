// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Accumulate one layer's routed-expert counts into a persistent table and clear them.
//
// Every layer of one captured graph shares a single routed-count buffer, and the pack's
// MoE kernel accumulates into it instead of overwriting: without the clear below, layer N
// reads the sum of layers 1..N and every later layer looks hotter than it is. Consuming
// the counts here makes each node see exactly its own layer's traffic, whatever the order
// the graph runs in.
//
// Empty experts carry the sentinel `-1` in that buffer, so only positive counts are
// accumulated: adding the sentinel would poison the row and hide the traffic.
//
// Build (the cubin is embedded in helios):
//   nvcc -cubin -arch=sm_120 -o residency_count.cubin residency_count.cu

extern "C" __global__ void residency_count(long long* __restrict__ counts,
                                           long long* __restrict__ table,
                                           int row,
                                           int experts) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < experts) {
        long long value = counts[index];
        if (value > 0) {
            table[(long long)row * experts + index] += value;
        }
        if (value != 0) {
            counts[index] = 0;
        }
    }
}
