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

#include "cuESTDirectJK.h"

#ifdef USING_cuEST

#include "cuESTCommon.h"

#include "psi4/libmints/matrix.h"
#include "psi4/libmints/molecule.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libpsi4util/PsiOutStream.h"

#include <chrono>
#include <cmath>
#include <cstring>

namespace psi {

cuESTDirectJK::cuESTDirectJK(std::shared_ptr<BasisSet> primary, Options& options)
    : JK(primary),
      options_(options),
      cuest_basis_(nullptr),
      pair_list_(nullptr),
      pair_list_ws_(nullptr),
      plan_(nullptr),
      plan_ws_(nullptr) {
    cuest_common::ensure_cuest_initialized();
    cuest_basis_ = primary->cuest_basis();
    pq_threshold_ = options.get_double("INTS_TOLERANCE");
    // Leave cuEST's density Schwarz threshold at its default unless the user asked for something else.
    set_schwarz_ = options["INTS_TOLERANCE"].has_changed() || options.get_str("SCREENING") == "NONE";
    schwarz_threshold_ = options.get_str("SCREENING") == "NONE" ? 0.0 : pq_threshold_;
}

cuESTDirectJK::~cuESTDirectJK() { destroy_cuest_objects(); }

void cuESTDirectJK::configure_schwarz(cuestParametersType_t type, void* params, int attribute) {
    if (set_schwarz_)
        CHECK_CUEST(cuestParametersConfigure(type, params, attribute, &schwarz_threshold_, sizeof(double)));
}

void cuESTDirectJK::preiterations() {
    auto mol = primary_->molecule();
    const uint64_t natom = mol->natom();
    cuestWorkspaceDescriptor_t persistent{}, temporary{};

    cuestAOPairListParameters_t pair_params;
    CHECK_CUEST(cuestParametersCreate(CUEST_AOPAIRLIST_PARAMETERS, reinterpret_cast<void**>(&pair_params)));
    CHECK_CUEST(cuestAOPairListCreateWorkspaceQuery(cuest_handle, cuest_basis_, natom, mol->geometry().pointer()[0],
                                                    pq_threshold_, pair_params, &persistent, &temporary, nullptr));
    pair_list_ws_ = cuest_common::allocateWorkspace(&persistent);
    cuestWorkspace_t* temporary_ws = cuest_common::allocateWorkspace(&temporary);
    CHECK_CUEST(cuestAOPairListCreate(cuest_handle, cuest_basis_, natom, mol->geometry().pointer()[0], pq_threshold_,
                                      pair_params, pair_list_ws_, temporary_ws, &pair_list_));
    cuest_common::freeWorkspace(temporary_ws);
    CHECK_CUEST(cuestParametersDestroy(CUEST_AOPAIRLIST_PARAMETERS, pair_params));

    // Same alpha/beta/omega guard as the DF plan in cuESTJK::preiterations.
    double exchange_fraction = omega_alpha_;
    double lrc_exchange_fraction = (omega_ == 0.0) ? 0.0 : omega_beta_;
    double lrc_omega = (lrc_exchange_fraction == 0.0 && std::isfinite(omega_)) ? 0.0 : omega_;

    cuestDirectIntPlanParameters_t plan_params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DIRECTINTPLAN_PARAMETERS, reinterpret_cast<void**>(&plan_params)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_DIRECTINTPLAN_PARAMETERS, plan_params,
                                         CUEST_DIRECTINTPLAN_PARAMETERS_EXCHANGE_FRACTION, &exchange_fraction,
                                         sizeof(double)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_DIRECTINTPLAN_PARAMETERS, plan_params,
                                         CUEST_DIRECTINTPLAN_PARAMETERS_LRC_EXCHANGE_FRACTION,
                                         &lrc_exchange_fraction, sizeof(double)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_DIRECTINTPLAN_PARAMETERS, plan_params,
                                         CUEST_DIRECTINTPLAN_PARAMETERS_LRC_EXCHANGE_OMEGA, &lrc_omega,
                                         sizeof(double)));
    CHECK_CUEST(cuestDirectIntPlanCreateWorkspaceQuery(cuest_handle, cuest_basis_, pair_list_, plan_params,
                                                       &persistent, &temporary, nullptr));
    plan_ws_ = cuest_common::allocateWorkspace(&persistent);
    temporary_ws = cuest_common::allocateWorkspace(&temporary);
    CHECK_CUEST(cuestDirectIntPlanCreate(cuest_handle, cuest_basis_, pair_list_, plan_params, plan_ws_, temporary_ws,
                                         &plan_));
    cuest_common::freeWorkspace(temporary_ws);
    CHECK_CUEST(cuestParametersDestroy(CUEST_DIRECTINTPLAN_PARAMETERS, plan_params));

    CHECK_CUEST(cuestSetMathMode(cuest_handle, options_.get_str("CUEST_MIXED_PRECISION") == "DISABLED"
                                                   ? CUEST_NATIVE_FP64_MATH_MODE
                                                   : CUEST_DEFAULT_MATH_MODE));
}

void cuESTDirectJK::compute_JK() {
    const size_t nD = D_ao_.size();
    if (nD == 0) return;
    if (do_K_ && !lr_symmetric_) {
        throw PSIEXCEPTION("cuESTDirectJK: cuEST direct exchange requires symmetric densities (C_left == C_right).");
    }
    const size_t nbf = primary_->nbf();
    const size_t nbf2 = nbf * nbf;

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<double> host(nD * nbf2);
    for (size_t N = 0; N < nD; N++) std::memcpy(host.data() + N * nbf2, D_ao_[N]->get_pointer(), nbf2 * sizeof(double));
    double* d_D = nullptr;
    double* d_out = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&d_D), nD * nbf2 * sizeof(double));
    cudaMalloc(reinterpret_cast<void**>(&d_out), nD * nbf2 * sizeof(double));
    cudaMemcpy(d_D, host.data(), nD * nbf2 * sizeof(double), cudaMemcpyHostToDevice);

    double ms_J = 0.0, ms_K = 0.0;
    cuestWorkspaceDescriptor_t temporary{};
    if (do_J_) {
        cuestDirectCoulombComputeParameters_t params;
        CHECK_CUEST(cuestParametersCreate(CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS, reinterpret_cast<void**>(&params)));
        configure_schwarz(CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS, params,
                          CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS_DENSITY_SCHWARZ_THRESHOLD);
        CHECK_CUEST(cuestDirectCoulombComputeWorkspaceQuery(cuest_handle, plan_, params, &temporary, nD, d_D, d_out));
        cuestWorkspace_t* temporary_ws = cuest_common::allocateWorkspace(&temporary);
        auto tj0 = std::chrono::high_resolution_clock::now();
        CHECK_CUEST(cuestDirectCoulombCompute(cuest_handle, plan_, params, temporary_ws, nD, d_D, d_out));
        cudaDeviceSynchronize();
        ms_J = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tj0).count();
        cuest_common::freeWorkspace(temporary_ws);
        CHECK_CUEST(cuestParametersDestroy(CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS, params));
        cudaMemcpy(host.data(), d_out, nD * nbf2 * sizeof(double), cudaMemcpyDeviceToHost);
        for (size_t N = 0; N < nD; N++)
            std::memcpy(J_ao_[N]->get_pointer(), host.data() + N * nbf2, nbf2 * sizeof(double));
    }
    if (do_K_) {
        cuestDirectSymmetricExchangeComputeParameters_t params;
        CHECK_CUEST(cuestParametersCreate(CUEST_DIRECTSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                          reinterpret_cast<void**>(&params)));
        configure_schwarz(CUEST_DIRECTSYMMETRICEXCHANGECOMPUTE_PARAMETERS, params,
                          CUEST_DIRECTSYMMETRICEXCHANGECOMPUTE_PARAMETERS_DENSITY_SCHWARZ_THRESHOLD);
        CHECK_CUEST(
            cuestDirectSymmetricExchangeComputeWorkspaceQuery(cuest_handle, plan_, params, &temporary, nD, d_D, d_out));
        cuestWorkspace_t* temporary_ws = cuest_common::allocateWorkspace(&temporary);
        auto tk0 = std::chrono::high_resolution_clock::now();
        CHECK_CUEST(cuestDirectSymmetricExchangeCompute(cuest_handle, plan_, params, temporary_ws, nD, d_D, d_out));
        cudaDeviceSynchronize();
        ms_K = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tk0).count();
        cuest_common::freeWorkspace(temporary_ws);
        CHECK_CUEST(cuestParametersDestroy(CUEST_DIRECTSYMMETRICEXCHANGECOMPUTE_PARAMETERS, params));
        cudaMemcpy(host.data(), d_out, nD * nbf2 * sizeof(double), cudaMemcpyDeviceToHost);
        for (size_t N = 0; N < nD; N++)
            std::memcpy(K_ao_[N]->get_pointer(), host.data() + N * nbf2, nbf2 * sizeof(double));
    }
    cudaFree(d_D);
    cudaFree(d_out);

    if (bench_) {
        outfile->Printf("    cuESTDirectJK compute_JK: total=%8.2fms J=%8.2fms K=%8.2fms\n",
                        std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count(),
                        ms_J, ms_K);
    }
}

namespace {
// One gradient routine for J and K: both take (handle, plan, params, ws, n, D, out).
template <typename Query, typename Compute>
SharedMatrix direct_gradient(cuestDirectIntPlan_t plan, void* params, Query query, Compute compute,
                             const std::vector<SharedMatrix>& D, const std::vector<double>& scale, size_t natom,
                             double& ms) {
    auto grad = std::make_shared<Matrix>("cuEST Direct Gradient", natom, 3);
    const size_t nD = D.size();
    if (nD == 0) return grad;
    const size_t nbf2 = static_cast<size_t>(D[0]->rowspi()[0]) * D[0]->colspi()[0];
    std::vector<double> host(nD * nbf2);
    for (size_t N = 0; N < nD; N++) std::memcpy(host.data() + N * nbf2, D[N]->get_pointer(), nbf2 * sizeof(double));
    double* d_D = nullptr;
    double* d_grad = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&d_D), nD * nbf2 * sizeof(double));
    cudaMalloc(reinterpret_cast<void**>(&d_grad), nD * natom * 3 * sizeof(double));
    cudaMemcpy(d_D, host.data(), nD * nbf2 * sizeof(double), cudaMemcpyHostToDevice);

    cuestWorkspaceDescriptor_t temporary{};
    CHECK_CUEST(query(cuest_handle, plan, params, &temporary, nD, d_D, d_grad));
    cuestWorkspace_t* temporary_ws = cuest_common::allocateWorkspace(&temporary);
    auto t0 = std::chrono::high_resolution_clock::now();
    CHECK_CUEST(compute(cuest_handle, plan, params, temporary_ws, nD, d_D, d_grad));
    cudaDeviceSynchronize();
    ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

    std::vector<double> g(nD * natom * 3);
    cudaMemcpy(g.data(), d_grad, g.size() * sizeof(double), cudaMemcpyDeviceToHost);
    cuest_common::freeWorkspace(temporary_ws);
    cudaFree(d_D);
    cudaFree(d_grad);

    double* gp = grad->get_pointer();
    for (size_t N = 0; N < nD; N++)
        for (size_t k = 0; k < natom * 3; k++) gp[k] += scale[N] * g[N * natom * 3 + k];
    return grad;
}
}  // namespace

SharedMatrix cuESTDirectJK::coulomb_gradient(const std::vector<SharedMatrix>& D, const std::vector<double>& scale) {
    cuestDirectCoulombDerivativeComputeParameters_t params;
    CHECK_CUEST(
        cuestParametersCreate(CUEST_DIRECTCOULOMBDERIVATIVECOMPUTE_PARAMETERS, reinterpret_cast<void**>(&params)));
    configure_schwarz(CUEST_DIRECTCOULOMBDERIVATIVECOMPUTE_PARAMETERS, params,
                      CUEST_DIRECTCOULOMBDERIVATIVECOMPUTE_PARAMETERS_DENSITY_SCHWARZ_THRESHOLD);
    double ms = 0.0;
    auto grad = direct_gradient(plan_, params, cuestDirectCoulombDerivativeComputeWorkspaceQuery,
                                cuestDirectCoulombDerivativeCompute, D, scale, primary_->molecule()->natom(), ms);
    CHECK_CUEST(cuestParametersDestroy(CUEST_DIRECTCOULOMBDERIVATIVECOMPUTE_PARAMETERS, params));
    if (bench_) outfile->Printf("    cuESTDirectJK coulomb_gradient: J=%8.2fms\n", ms);
    return grad;
}

SharedMatrix cuESTDirectJK::exchange_gradient(const std::vector<SharedMatrix>& D, const std::vector<double>& scale) {
    cuestDirectSymmetricExchangeDerivativeComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DIRECTSYMMETRICEXCHANGEDERIVATIVECOMPUTE_PARAMETERS,
                                      reinterpret_cast<void**>(&params)));
    configure_schwarz(CUEST_DIRECTSYMMETRICEXCHANGEDERIVATIVECOMPUTE_PARAMETERS, params,
                      CUEST_DIRECTSYMMETRICEXCHANGEDERIVATIVECOMPUTE_PARAMETERS_DENSITY_SCHWARZ_THRESHOLD);
    double ms = 0.0;
    auto grad = direct_gradient(plan_, params, cuestDirectSymmetricExchangeDerivativeComputeWorkspaceQuery,
                                cuestDirectSymmetricExchangeDerivativeCompute, D, scale,
                                primary_->molecule()->natom(), ms);
    CHECK_CUEST(cuestParametersDestroy(CUEST_DIRECTSYMMETRICEXCHANGEDERIVATIVECOMPUTE_PARAMETERS, params));
    if (bench_) outfile->Printf("    cuESTDirectJK exchange_gradient: K=%8.2fms\n", ms);
    return grad;
}

void cuESTDirectJK::destroy_cuest_objects() {
    if (plan_) {
        CHECK_CUEST(cuestDirectIntPlanDestroy(plan_));
        plan_ = nullptr;
    }
    if (plan_ws_) {
        cuest_common::freeWorkspace(plan_ws_);
        plan_ws_ = nullptr;
    }
    if (pair_list_) {
        CHECK_CUEST(cuestAOPairListDestroy(pair_list_));
        pair_list_ = nullptr;
    }
    if (pair_list_ws_) {
        cuest_common::freeWorkspace(pair_list_ws_);
        pair_list_ws_ = nullptr;
    }
}

void cuESTDirectJK::postiterations() { destroy_cuest_objects(); }

void cuESTDirectJK::print_header() const {
    if (print_) {
        outfile->Printf("  ==> cuESTDirectJK: GPU-Accelerated Direct (4-Center) J/K Matrices <==\n\n");
        outfile->Printf("    J tasked:              %11s\n", (do_J_ ? "Yes" : "No"));
        outfile->Printf("    K tasked:              %11s\n", (do_K_ ? "Yes" : "No"));
        outfile->Printf("    wK tasked:             %11s\n", (do_wK_ ? "Yes" : "No"));
        if (do_wK_) outfile->Printf("    Omega:                 %11.3E\n", omega_);
        outfile->Printf("    Threshold PQ:          %11.1E\n", pq_threshold_);
        if (set_schwarz_)
            outfile->Printf("    Density Schwarz:       %11.1E\n", schwarz_threshold_);
        else
            outfile->Printf("    Density Schwarz:       %11s\n", "cuEST");
        outfile->Printf("    Mixed precision:       %11s\n", options_.get_str("CUEST_MIXED_PRECISION").c_str());
        outfile->Printf("\n");
    }
}

}  // namespace psi

#endif  // USING_cuEST
