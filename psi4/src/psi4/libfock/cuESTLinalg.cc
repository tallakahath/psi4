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

#ifdef USING_cuEST

#include "cuESTLinalg.h"

#include <algorithm>
#include <string>
#include <utility>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libmints/matrix.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libpsi4util/exception.h"

extern cublasHandle_t cublas_handle;
extern cusolverDnHandle_t cusolver_handle;
extern cudaStream_t stream_handle;

namespace psi {
namespace cuest_linalg {

namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw PSIEXCEPTION(std::string("cuEST linalg: ") + what + " failed: " + cudaGetErrorString(err));
    }
}

void check_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw PSIEXCEPTION(std::string("cuEST linalg: ") + what + " failed with cuBLAS status " +
                           std::to_string(static_cast<int>(st)));
    }
}

void check_cusolver(cusolverStatus_t st, const char* what) {
    if (st != CUSOLVER_STATUS_SUCCESS) {
        throw PSIEXCEPTION(std::string("cuEST linalg: ") + what + " failed with cuSOLVER status " +
                           std::to_string(static_cast<int>(st)));
    }
}

cublasOperation_t op(char t) { return (t == 'T' || t == 't') ? CUBLAS_OP_T : CUBLAS_OP_N; }

void require_c1(const Matrix& M, const char* what) {
    if (M.nirrep() != 1) throw PSIEXCEPTION(std::string("cuEST linalg: ") + what + " requires a C1 matrix");
}

}  // namespace

bool enabled(Options& options) { return options.get_bool("USE_CUEST") && options.get_bool("CUEST_DEVICE_LINALG"); }

DeviceBuffer::DeviceBuffer(size_t n) { reserve(n); }

DeviceBuffer::~DeviceBuffer() {
    if (ptr_) cudaFree(ptr_);
}

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : ptr_(std::exchange(other.ptr_, nullptr)), n_(std::exchange(other.n_, 0)) {}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        if (ptr_) cudaFree(ptr_);
        ptr_ = std::exchange(other.ptr_, nullptr);
        n_ = std::exchange(other.n_, 0);
    }
    return *this;
}

void DeviceBuffer::reserve(size_t n) {
    if (n <= n_) return;
    cuest_common::ensure_cuest_initialized();
    if (ptr_) cudaFree(ptr_);
    ptr_ = nullptr;
    n_ = 0;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&ptr_), n * sizeof(double)), "cudaMalloc");
    n_ = n;
}

void DeviceBuffer::upload(const double* host, size_t n) {
    reserve(n);
    if (n) check_cuda(cudaMemcpy(ptr_, host, n * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
}

void DeviceBuffer::download(double* host, size_t n) const {
    if (n > n_) throw PSIEXCEPTION("cuEST linalg: download larger than the device buffer");
    if (n) check_cuda(cudaMemcpy(host, ptr_, n * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
}

void DeviceBuffer::upload(const Matrix& M, int h) {
    size_t n = size_t(M.rowdim(h)) * M.coldim(h ^ M.symmetry());
    upload(n ? M.get_pointer(h) : nullptr, n);
}

void DeviceBuffer::download(Matrix& M, int h) const {
    size_t n = size_t(M.rowdim(h)) * M.coldim(h ^ M.symmetry());
    download(n ? M.get_pointer(h) : nullptr, n);
}

void dgemm(char transa, char transb, int m, int n, int k, double alpha, const double* A, int lda, const double* B,
           int ldb, double beta, double* C, int ldc) {
    if (m == 0 || n == 0) return;
    cuest_common::ensure_cuest_initialized();
    // cuBLAS rejects a zero leading dimension even when k == 0 leaves the operand unread.
    lda = std::max(lda, 1);
    ldb = std::max(ldb, 1);
    // Row-major C = op(A) op(B) is column-major C^T = op(B)^T op(A)^T.
    check_cublas(cublasDgemm(cublas_handle, op(transb), op(transa), n, m, k, &alpha, B, ldb, A, lda, &beta, C, ldc),
                 "cublasDgemm");
}

void gemm(bool transa, bool transb, double alpha, const Matrix& A, const Matrix& B, double beta, Matrix& C) {
    require_c1(A, "gemm");
    require_c1(B, "gemm");
    require_c1(C, "gemm");
    int m = C.rowdim();
    int n = C.coldim();
    int k = transa ? A.rowdim() : A.coldim();
    if ((transa ? A.coldim() : A.rowdim()) != m || (transb ? B.rowdim() : B.coldim()) != n ||
        (transb ? B.coldim() : B.rowdim()) != k) {
        throw PSIEXCEPTION("cuEST linalg: gemm dimension mismatch");
    }
    if (m == 0 || n == 0) return;
    DeviceBuffer dA, dB, dC(size_t(m) * n);
    dA.upload(A);
    dB.upload(B);
    if (beta != 0.0) dC.upload(C);
    dgemm(transa ? 'T' : 'N', transb ? 'T' : 'N', m, n, k, alpha, dA.get(), A.coldim(), dB.get(), B.coldim(), beta,
          dC.get(), n);
    dC.download(C);
}

void syevd(int n, double* A, double* w) {
    if (n == 0) return;
    cuest_common::ensure_cuest_initialized();
    int lwork = 0;
    check_cusolver(cusolverDnDsyevd_bufferSize(cusolver_handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n,
                                               A, n, w, &lwork),
                   "cusolverDnDsyevd_bufferSize");
    DeviceBuffer work(lwork);
    int* d_info = nullptr;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_info), sizeof(int)), "cudaMalloc info");
    cusolverStatus_t st = cusolverDnDsyevd(cusolver_handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, A, n,
                                           w, work.get(), lwork, d_info);
    int info = 0;
    cudaError_t err = cudaMemcpy(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_info);
    check_cusolver(st, "cusolverDnDsyevd");
    check_cuda(err, "cudaMemcpy info");
    if (info != 0) throw PSIEXCEPTION("cuEST linalg: cusolverDnDsyevd info = " + std::to_string(info));
}

void synchronize() { check_cuda(cudaStreamSynchronize(stream_handle), "cudaStreamSynchronize"); }

}  // namespace cuest_linalg
}  // namespace psi

#endif  // USING_cuEST
