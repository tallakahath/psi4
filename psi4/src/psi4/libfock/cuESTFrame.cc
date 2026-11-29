/*
 * @BEGIN LICENSE
 *
 * Psi4: an open-source quantum chemistry software package
 *
 * Copyright (c) 2007-2025 The Psi4 Developers.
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

#include "cuESTFrame.h"

#ifdef USING_cuEST

#include "cubature.h"

#include "psi4/libmints/basisset.h"
#include "psi4/libmints/integral.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/molecule.h"
#include "psi4/libpsi4util/exception.h"

#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <vector>

namespace psi {
namespace cuest_frame {

namespace {

using Monomial = std::array<int, 3>;
/// A homogeneous polynomial as (coefficient, exponents) terms.
using Polynomial = std::vector<std::pair<double, Monomial>>;

/// The angular polynomials of a shell in psi4's AO order.
std::vector<Polynomial> shell_polynomials(int l, bool pure) {
    if (!pure || l == 0) {
        std::vector<Polynomial> polys;
        for (int i = 0; i <= l; i++)
            for (int j = 0; j <= i; j++) polys.push_back({{1.0, {l - i, i - j, j}}});
        return polys;
    }
    SphericalTransform st(l);
    std::vector<Polynomial> polys(2 * l + 1);
    for (int i = 0; i < st.n(); i++) polys[st.pureindex(i)].push_back({st.coef(i), {st.a(i), st.b(i), st.c(i)}});
    return polys;
}

double evaluate(const Polynomial& p, const double* u) {
    double v = 0.0;
    for (const auto& term : p)
        v += term.first * std::pow(u[0], term.second[0]) * std::pow(u[1], term.second[1]) * std::pow(u[2], term.second[2]);
    return v;
}

/// M = T^-1 for one shell, where P_m(Q^T u) = sum_n P_n(u) T_nm, fitted on points of the unit sphere.
SharedMatrix shell_block(int l, bool pure, const Matrix& Q) {
    const auto polys = shell_polynomials(l, pure);
    const int n = polys.size();
    const int npts = 4 * n + 4;
    auto B = std::make_shared<Matrix>(npts, n);
    auto Y = std::make_shared<Matrix>(npts, n);
    const double golden = M_PI * (3.0 - std::sqrt(5.0));
    for (int k = 0; k < npts; k++) {
        const double z = 1.0 - 2.0 * (k + 0.5) / npts;
        const double r = std::sqrt(1.0 - z * z);
        const double u[3] = {r * std::cos(golden * k), r * std::sin(golden * k), z};
        double v[3];
        for (int i = 0; i < 3; i++) v[i] = Q.get(0, i) * u[0] + Q.get(1, i) * u[1] + Q.get(2, i) * u[2];
        for (int m = 0; m < n; m++) {
            B->set(k, m, evaluate(polys[m], u));
            Y->set(k, m, evaluate(polys[m], v));
        }
    }
    auto BtB = std::make_shared<Matrix>(n, n);
    BtB->gemm(true, false, 1.0, B, B, 0.0);
    BtB->general_invert();
    auto BtY = std::make_shared<Matrix>(n, n);
    BtY->gemm(true, false, 1.0, B, Y, 0.0);
    auto T = std::make_shared<Matrix>(n, n);
    T->gemm(false, false, 1.0, BtB, BtY, 0.0);
    T->general_invert();
    return T;
}

}  // namespace

Frame::Frame(std::shared_ptr<BasisSet> basis) : basis_(basis), nbf_(basis->nbf()) {
    Q_ = grid_standard_orientation(basis->molecule());
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) active_ = active_ || std::fabs(Q_->get(i, j) - (i == j ? 1.0 : 0.0)) > 1.0e-14;
    if (!active_) return;

    Matrix M("M", nbf_, nbf_);
    for (int s = 0; s < basis->nshell(); s++) {
        const auto& shell = basis->shell(s);
        const int off = shell.function_index();
        auto block = shell_block(shell.am(), shell.is_pure(), *Q_);
        for (int i = 0; i < block->rowdim(); i++)
            for (int j = 0; j < block->coldim(); j++) M.set(off + i, off + j, block->get(i, j));
    }
    M_.upload(M);
}

SharedMatrix Frame::geometry() const {
    auto geom = std::make_shared<Matrix>(basis_->molecule()->geometry());
    if (!active_) return geom;
    auto rotated = geom->clone();
    rotated->gemm(false, false, 1.0, geom, Q_, 0.0);
    return rotated;
}

void Frame::density_to_frame(double* d_D, size_t n) const {
    if (!active_) return;
    const int N = nbf_;
    cuest_linalg::DeviceBuffer tmp(nbf_ * nbf_);
    for (size_t i = 0; i < n; i++) {
        double* D = d_D + i * nbf_ * nbf_;
        cuest_linalg::dgemm('n', 't', N, N, N, 1.0, D, N, M_.get(), N, 0.0, tmp.get(), N);
        cuest_linalg::dgemm('n', 'n', N, N, N, 1.0, M_.get(), N, tmp.get(), N, 0.0, D, N);
    }
}

void Frame::potential_from_frame(double* d_V, size_t n) const {
    if (!active_) return;
    const int N = nbf_;
    cuest_linalg::DeviceBuffer tmp(nbf_ * nbf_);
    for (size_t i = 0; i < n; i++) {
        double* V = d_V + i * nbf_ * nbf_;
        cuest_linalg::dgemm('n', 'n', N, N, N, 1.0, V, N, M_.get(), N, 0.0, tmp.get(), N);
        cuest_linalg::dgemm('t', 'n', N, N, N, 1.0, M_.get(), N, tmp.get(), N, 0.0, V, N);
    }
}

void Frame::coefficients_to_frame(double* d_Ct, size_t nocc) const {
    if (!active_ || nocc == 0) return;
    const int N = nbf_;
    cuest_linalg::DeviceBuffer tmp(nocc * nbf_);
    cuest_linalg::dgemm('n', 't', nocc, N, N, 1.0, d_Ct, N, M_.get(), N, 0.0, tmp.get(), N);
    cudaMemcpy(d_Ct, tmp.get(), nocc * nbf_ * sizeof(double), cudaMemcpyDeviceToDevice);
}

void Frame::gradient_from_frame(Matrix& grad) const {
    if (!active_) return;
    auto g = grad.clone();
    grad.gemm(false, true, 1.0, g, Q_, 0.0);
}

}  // namespace cuest_frame
}  // namespace psi

#endif  // USING_cuEST
