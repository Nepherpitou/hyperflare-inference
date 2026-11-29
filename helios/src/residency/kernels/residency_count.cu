// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Accumulate one layer's routed-expert counts into a persistent table.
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
        if (value != 0) {
            table[(long long)row * experts + index] += value < 0 ? -value : value;
        }
    }
}
