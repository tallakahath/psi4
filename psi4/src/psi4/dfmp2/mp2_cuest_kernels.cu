/*
 * @BEGIN LICENSE
 *
 * Psi4: an open-source quantum chemistry software package
 *
 * Copyright (c) 2007-2026 The Psi4 Developers.
 *
 * The copyrights for code used from other parties are included in
 * the corresponding files.
 *
 * This file is part of Psi4.
 *
 * Psi4 is free software; you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, version 3.
 *
 * Psi4 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License along
 * with Psi4; if not, write to the Free Software Foundation, Inc.,
 * 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * @END LICENSE
 */

#include "mp2_cuest_kernels.h"

#include <algorithm>

namespace psi {
namespace dfmp2 {
namespace {

constexpr int block_size = 256;
constexpr int tile = 32;

__device__ inline double warp_sum(double v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__global__ void amplitudes_kernel(size_t n1, size_t n2, size_t m, size_t x0, size_t y0, const double* eps_out,
                                  const double* eps_in, double sign, bool triangle, const double* I, double* T,
                                  double* t, double* energy) {
    double ss = 0.0, os = 0.0;
    const size_t total = n1 * m * n2 * m;
    for (size_t e = blockIdx.x * size_t(blockDim.x) + threadIdx.x; e < total; e += size_t(gridDim.x) * blockDim.x) {
        const size_t q = e % m;
        size_t r = e / m;
        const size_t y = r % n2;
        r /= n2;
        const size_t p = r % m;
        const size_t x = r / m;
        const size_t X = x0 + x, Y = y0 + y;
        double w = 1.0;
        if (triangle) w = X > Y ? 2.0 : (X == Y ? 1.0 : 0.0);
        const double pq = I[e];
        const double qp = I[((x * m + q) * n2 + y) * m + p];
        const double denom = -1.0 / (sign * (eps_in[p] + eps_in[q] - eps_out[X] - eps_out[Y]));
        ss += w * (pq * pq - pq * qp) * denom;
        os += w * pq * pq * denom;
        if (T) {
            T[e] = denom * (2.0 * pq - qp);
            t[e] = denom * pq;
        }
    }
    __shared__ double sh[2][block_size / 32];
    ss = warp_sum(ss);
    os = warp_sum(os);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) {
        sh[0][warp] = ss;
        sh[1][warp] = os;
    }
    __syncthreads();
    if (warp == 0) {
        ss = lane < block_size / 32 ? sh[0][lane] : 0.0;
        os = lane < block_size / 32 ? sh[1][lane] : 0.0;
        ss = warp_sum(ss);
        os = warp_sum(os);
        if (lane == 0) {
            atomicAdd(&energy[0], ss);
            atomicAdd(&energy[1], os);
        }
    }
}

__global__ void transpose_kernel(size_t nq, size_t rows, size_t cols, const double* in, double* out) {
    __shared__ double buf[tile][tile + 1];
    for (size_t q = blockIdx.z; q < nq; q += gridDim.z) {
        const double* src = in + q * rows * cols;
        double* dst = out + q * rows * cols;
        const size_t c = blockIdx.x * size_t(tile) + threadIdx.x;
        for (int k = threadIdx.y; k < tile; k += blockDim.y) {
            const size_t r = blockIdx.y * size_t(tile) + k;
            if (r < rows && c < cols) buf[k][threadIdx.x] = src[r * cols + c];
        }
        __syncthreads();
        const size_t r = blockIdx.y * size_t(tile) + threadIdx.x;
        for (int k = threadIdx.y; k < tile; k += blockDim.y) {
            const size_t cc = blockIdx.x * size_t(tile) + k;
            if (cc < cols && r < rows) dst[cc * rows + r] = buf[threadIdx.x][k];
        }
        __syncthreads();
    }
}

}  // namespace

cudaError_t dfmp2_amplitudes(size_t n1, size_t n2, size_t m, size_t x0, size_t y0, const double* eps_out,
                             const double* eps_in, double sign, bool triangle, const double* I, double* T,
                             double* t, double* energy, cudaStream_t stream) {
    const size_t total = n1 * m * n2 * m;
    if (!total) return cudaSuccess;
    const size_t blocks = std::min<size_t>((total + block_size - 1) / block_size, 65536);
    amplitudes_kernel<<<static_cast<unsigned>(blocks), block_size, 0, stream>>>(n1, n2, m, x0, y0, eps_out, eps_in,
                                                                               sign, triangle, I, T, t, energy);
    return cudaGetLastError();
}

cudaError_t dfmp2_batched_transpose(size_t nq, size_t rows, size_t cols, const double* in, double* out,
                                    cudaStream_t stream) {
    if (!nq || !rows || !cols) return cudaSuccess;
    dim3 threads(tile, 8);
    dim3 grid(static_cast<unsigned>((cols + tile - 1) / tile), static_cast<unsigned>((rows + tile - 1) / tile),
              static_cast<unsigned>(std::min<size_t>(nq, 65535)));
    transpose_kernel<<<grid, threads, 0, stream>>>(nq, rows, cols, in, out);
    return cudaGetLastError();
}

}  // namespace dfmp2
}  // namespace psi
