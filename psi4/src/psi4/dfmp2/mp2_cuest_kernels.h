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

#ifndef DFMP2_MP2_CUEST_KERNELS_H
#define DFMP2_MP2_CUEST_KERNELS_H

#include <cstddef>

#include <cuda_runtime.h>

namespace psi {
namespace dfmp2 {

/*! Amplitudes and energy terms on one block of (ia|jb).
 *
 *  I holds the block [n1][m][n2][m]: outer indices x (global x0 + x) and y (global y0 + y),
 *  inner indices p and q. With outer = occupied and inner = virtual (sign = +1) the element is
 *  (ia|jb); with outer = virtual and inner = occupied (sign = -1) it is (ai|bj). Either way the
 *  exchange partner swaps the inner indices, and D = sign (e_in[p] + e_in[q] - e_out[x] - e_out[y]).
 *
 *  energy[0] += sum w (I_pq^2 - I_pq I_qp) / -D (same spin), energy[1] += sum w I_pq^2 / -D
 *  (opposite spin), with w = 2, 1, 0 for x > y, x == y, x < y if triangle, else w = 1.
 *  If T is not null, T = (2 I_pq - I_qp) / -D and t = I_pq / -D are written.
 */
cudaError_t dfmp2_amplitudes(size_t n1, size_t n2, size_t m, size_t x0, size_t y0, const double* eps_out,
                             const double* eps_in, double sign, bool triangle, const double* I, double* T,
                             double* t, double* energy, cudaStream_t stream);

/// out[q][c][r] = in[q][r][c] for q < nq, an r x c transpose of every slab.
cudaError_t dfmp2_batched_transpose(size_t nq, size_t rows, size_t cols, const double* in, double* out,
                                    cudaStream_t stream);

}  // namespace dfmp2
}  // namespace psi

#endif
