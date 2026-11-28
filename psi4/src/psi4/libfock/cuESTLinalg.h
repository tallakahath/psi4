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

#ifndef CUEST_LINALG_H
#define CUEST_LINALG_H

/*! \file cuESTLinalg.h
 *  \brief Small cuBLAS/cuSOLVER helpers for the dense SCF and gradient linear algebra.
 *
 *  All matrices are row-major as in psi4::Matrix, and dgemm takes C_DGEMM's
 *  argument convention, so a call site switches backends without re-deriving
 *  transposes. Host Matrix objects stay authoritative; data crosses the bus
 *  as O(N^2) copies at the call boundaries.
 */

#ifdef USING_cuEST

#include <cstddef>
#include <memory>

namespace psi {

class Matrix;
class Options;

namespace cuest_linalg {

/// USE_CUEST and CUEST_DEVICE_LINALG are both on.
bool enabled(Options& options);

/// Owning device array of doubles.
class DeviceBuffer {
   public:
    explicit DeviceBuffer(size_t n = 0);
    ~DeviceBuffer();
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    double* get() const { return ptr_; }
    size_t size() const { return n_; }
    /// Reallocates (contents discarded) only when n exceeds the current size.
    void reserve(size_t n);
    void upload(const double* host, size_t n);
    void download(double* host, size_t n) const;
    /// Uploads irrep h of M (rows x cols contiguous).
    void upload(const Matrix& M, int h = 0);
    void download(Matrix& M, int h = 0) const;

   private:
    double* ptr_ = nullptr;
    size_t n_ = 0;
};

/// Row-major C = alpha op(A) op(B) + beta C on the device, C_DGEMM's argument convention.
void dgemm(char transa, char transb, int m, int n, int k, double alpha, const double* A, int lda, const double* B,
           int ldb, double beta, double* C, int ldc);

/// Host-in, host-out C = alpha op(A) op(B) + beta C for C1 matrices.
void gemm(bool transa, bool transb, double alpha, const Matrix& A, const Matrix& B, double beta, Matrix& C);

/// In-place ascending eigendecomposition of a symmetric n x n device matrix. On return
/// A holds the eigenvectors as rows (row-major view), i.e. A^T has them as columns.
void syevd(int n, double* A, double* w);

/// Blocks the host until queued device work on the psi4 cuEST stream completes.
void synchronize();

}  // namespace cuest_linalg
}  // namespace psi

#endif  // USING_cuEST
#endif  // CUEST_LINALG_H
