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
// The interface to cuEST was contributed by NVIDIA under the following terms:
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: LGPL-3.0-only

#include "cuESTJK.h"

#ifdef USING_cuEST

#include "cuESTCommon.h"

#include "psi4/libmints/molecule.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/integral.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/process.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/psi4-dec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cublas_v2.h>
#include <cusolverDn.h>

extern cublasHandle_t cublas_handle;

namespace psi {

cuESTJK::cuESTJK(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options)
    : JK(primary),
      options_(options),
      auxiliary_(auxiliary),
      condition_(1.0E-12),
      pq_threshold_(1.0E-14),
      cuest_primary_basis_(nullptr),
      cuest_auxiliary_basis_(nullptr),
      cuest_pair_list_(nullptr),
      cuest_df_plan_(nullptr),
      cuest_coulomb_compute_params_(nullptr),
      cuest_exchange_compute_params_(nullptr),
      initialized_(false) 
{
    cuest_common::ensure_cuest_initialized();

    // cuEST's density-fitting integral plan requires a spherical-harmonic
    // auxiliary basis; the orbital (primary) basis may be Cartesian. Without
    // this check, a Cartesian aux basis fails deep inside cuEST with an
    // opaque "status code" error out of preiterations()/cuestDFIntPlan*.
    if (!auxiliary->has_puream()) {
        throw PSIEXCEPTION("cuESTJK requires a spherical-harmonic auxiliary (DF) basis set; "
                           "the auxiliary basis set '" + auxiliary->name() +
                           "' is Cartesian. Set DF_BASIS_SCF/DF_BASIS_MP2 to a basis with spherical "
                           "harmonics, or add 'puream true' scoped to the auxiliary basis if supported; "
                           "the orbital (primary) basis may remain Cartesian.");
    }

    cuest_primary_basis_ = primary->cuest_basis();
    cuest_auxiliary_basis_ = auxiliary->cuest_basis();

    condition_ = options.get_double("DF_FITTING_CONDITION");
    // Modules that leave INTS_TOLERANCE at 0 (DFMP2's CPHF) would get an unscreened pair list.
    pq_threshold_ = std::max(options.get_double("INTS_TOLERANCE"), 1.0E-14);
    dfk_slices_ = options.get_int("CUEST_DFK_SLICES");
    dfk_moduli_ = options.get_int("CUEST_DFK_MODULI");
}

cuESTJK::~cuESTJK() {
    destroy_cuest_objects();
}

void cuESTJK::preiterations()
{
    auto mol = primary_->molecule();
    size_t natom = mol->natom();

    cuestWorkspaceDescriptor_t* persistentWorkspaceDescriptor = (cuestWorkspaceDescriptor_t*) malloc(sizeof(cuestWorkspaceDescriptor_t));
    cuestWorkspaceDescriptor_t* temporaryWorkspaceDescriptor = (cuestWorkspaceDescriptor_t*) malloc(sizeof(cuestWorkspaceDescriptor_t));

    // AO Pair List
    cuestAOPairListParameters_t pair_params;
    CHECK_CUEST(cuestParametersCreate(CUEST_AOPAIRLIST_PARAMETERS, reinterpret_cast<void**>(&pair_params)));

    CHECK_CUEST(cuestAOPairListCreateWorkspaceQuery(cuest_handle, cuest_primary_basis_,
        static_cast<uint64_t>(natom), mol->geometry().pointer()[0], pq_threshold_, pair_params, persistentWorkspaceDescriptor, temporaryWorkspaceDescriptor, nullptr));

    cuest_pair_list_ws_ptr_ = cuest_common::allocateWorkspace(persistentWorkspaceDescriptor);
    cuestWorkspace_t* temporaryPairListWorkspace = cuest_common::allocateWorkspace(temporaryWorkspaceDescriptor);

    CHECK_CUEST(cuestAOPairListCreate(cuest_handle, cuest_primary_basis_,
        static_cast<uint64_t>(natom), mol->geometry().pointer()[0], pq_threshold_, pair_params, cuest_pair_list_ws_ptr_, temporaryPairListWorkspace, &cuest_pair_list_));

    cuest_common::freeWorkspace(temporaryPairListWorkspace);
    CHECK_CUEST(cuestParametersDestroy(CUEST_AOPAIRLIST_PARAMETERS, pair_params));

    // DF Int Plan List
    cuestDFIntPlanParameters_t dfint_params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DFINTPLAN_PARAMETERS, reinterpret_cast<void**>(&dfint_params)));
    
    // Psi4 and cuEST both represent exact exchange as alpha / r + beta erf(omega r) / r.
    // Guard degenerate combinations (omega == 0 with nonzero beta, or beta == 0 with nonzero
    // omega): passing a nonzero LRC parameter into cuEST activates its LRC DF path even though
    // beta * erf(omega r) / r == 0, introducing non-deterministic Coulomb noise on non-LRC plans.
    const bool df_exchange = exchange_from_df_plan();
    double exchange_fraction = df_exchange ? omega_alpha_ : 0.0;
    double lrc_exchange_fraction = (!df_exchange || omega_ == 0.0) ? 0.0 : omega_beta_;
    double lr_exchange_omega = (lrc_exchange_fraction == 0.0 && std::isfinite(omega_)) ? 0.0 : omega_;
    plan_exchange_fraction_ = exchange_fraction;
    plan_lrc_exchange_fraction_ = lrc_exchange_fraction;

    //Set omega params if applicable 
    CHECK_CUEST(cuestParametersConfigure(
        CUEST_DFINTPLAN_PARAMETERS, 
        dfint_params,
        CUEST_DFINTPLAN_PARAMETERS_EXCHANGE_FRACTION,
        &exchange_fraction,
        sizeof(double)));

    CHECK_CUEST(cuestParametersConfigure(
        CUEST_DFINTPLAN_PARAMETERS, 
        dfint_params,
        CUEST_DFINTPLAN_PARAMETERS_LRC_EXCHANGE_FRACTION,
        &lrc_exchange_fraction,
        sizeof(double)));

    CHECK_CUEST(cuestParametersConfigure(
        CUEST_DFINTPLAN_PARAMETERS, 
        dfint_params,
        CUEST_DFINTPLAN_PARAMETERS_LRC_EXCHANGE_OMEGA,
        &lr_exchange_omega,
        sizeof(double)));

    // Fit like psi4's DF JK: drop metric eigenvalues below condition_ x the largest (cuEST defaults to QR at 1e-12).
    auto fitting_algorithm = CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM_MATRIXPOWER;
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params,
                                         CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM, &fitting_algorithm,
                                         sizeof(fitting_algorithm)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params,
                                         CUEST_DFINTPLAN_PARAMETERS_FITTING_CUTOFF, &condition_, sizeof(double)));

    integral_direct_ = choose_integral_direct(dfint_params, df_exchange && (do_K_ || do_wK_));
    int32_t integral_direct = integral_direct_ ? 1 : 0;
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params,
                                         CUEST_DFINTPLAN_PARAMETERS_THREE_INDEX_INTEGRAL_DIRECT, &integral_direct,
                                         sizeof(int32_t)));

    CHECK_CUEST(cuestDFIntPlanCreateWorkspaceQuery(cuest_handle,
        cuest_primary_basis_, cuest_auxiliary_basis_, cuest_pair_list_,
        dfint_params, persistentWorkspaceDescriptor, temporaryWorkspaceDescriptor, nullptr));

    cuest_dfint_plan_ws_ptr_ = cuest_common::allocateWorkspace(persistentWorkspaceDescriptor);;
    cuestWorkspace_t* temporaryDFIntPlanWorkspace = cuest_common::allocateWorkspace(temporaryWorkspaceDescriptor);;

    CHECK_CUEST(cuestDFIntPlanCreate(cuest_handle,
        cuest_primary_basis_, cuest_auxiliary_basis_, cuest_pair_list_,
        dfint_params, cuest_dfint_plan_ws_ptr_, temporaryDFIntPlanWorkspace, &cuest_df_plan_));

    cuest_common::freeWorkspace(temporaryDFIntPlanWorkspace);
    CHECK_CUEST(cuestParametersDestroy(CUEST_DFINTPLAN_PARAMETERS, dfint_params));

    free(persistentWorkspaceDescriptor);
    free(temporaryWorkspaceDescriptor);

    // Create J/K parameters
    CHECK_CUEST(cuestParametersCreate(CUEST_DFCOULOMBCOMPUTE_PARAMETERS, reinterpret_cast<void**>(&cuest_coulomb_compute_params_)));
    CHECK_CUEST(cuestParametersCreate(CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS, reinterpret_cast<void**>(&cuest_exchange_compute_params_)));
    CHECK_CUEST(cuestParametersCreate(CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                      reinterpret_cast<void**>(&cuest_nonsymmetric_exchange_compute_params_)));

    if (options_.get_str("CUEST_MIXED_PRECISION") == "DISABLED") {
        CHECK_CUEST(cuestSetMathMode(
            cuest_handle,
            CUEST_NATIVE_FP64_MATH_MODE
        ));
    } else {
        CHECK_CUEST(cuestSetMathMode(
            cuest_handle,
            CUEST_DEFAULT_MATH_MODE
        ));
    }

    initialized_ = true;
}

bool cuESTJK::choose_integral_direct(cuestDFIntPlanParameters_t dfint_params, bool needs_df_exchange) {
    const std::string mode = options_.get_str("CUEST_DF_INTEGRAL_DIRECT");
    if (mode == "FALSE") return false;
    if (mode == "TRUE" || (!needs_df_exchange && !exchange_from_df_plan())) return true;

    // AUTO: go direct only when the tensor cannot fit. Direct K comes from MO-transformed factors.
    cuestWorkspaceDescriptor_t persistent{}, temporary{};
    CHECK_CUEST(cuestDFIntPlanCreateWorkspaceQuery(cuest_handle, cuest_primary_basis_, cuest_auxiliary_basis_,
                                                   cuest_pair_list_, dfint_params, &persistent, &temporary, nullptr));
    size_t free_bytes = 0, total_bytes = 0;
    cudaMemGetInfo(&free_bytes, &total_bytes);
    return persistent.deviceBufferSizeInBytes + temporary.deviceBufferSizeInBytes > 0.6 * free_bytes;
}

void cuESTJK::destroy_cuest_objects() {
    if (cuest_df_plan_) {
        CHECK_CUEST(cuestDFIntPlanDestroy(cuest_df_plan_));
        cuest_df_plan_ = nullptr;
    }
    if (cuest_pair_list_) {
        CHECK_CUEST(cuestAOPairListDestroy(cuest_pair_list_));
        cuest_pair_list_ = nullptr;
    }
    if (cuest_pair_list_ws_ptr_) {
        cuest_common::freeWorkspace(cuest_pair_list_ws_ptr_);
        cuest_pair_list_ws_ptr_ = nullptr;
    }
    if (cuest_dfint_plan_ws_ptr_) {
        cuest_common::freeWorkspace(cuest_dfint_plan_ws_ptr_);
        cuest_dfint_plan_ws_ptr_ = nullptr;
    }
    if (cuest_coulomb_compute_params_) {
        CHECK_CUEST(cuestParametersDestroy(CUEST_DFCOULOMBCOMPUTE_PARAMETERS, cuest_coulomb_compute_params_));
        cuest_coulomb_compute_params_ = nullptr;
    }
    if (cuest_exchange_compute_params_) {
        CHECK_CUEST(cuestParametersDestroy(CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS, cuest_exchange_compute_params_));
        cuest_exchange_compute_params_ = nullptr;
    }
    if (cuest_nonsymmetric_exchange_compute_params_) {
        CHECK_CUEST(cuestParametersDestroy(CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                           cuest_nonsymmetric_exchange_compute_params_));
        cuest_nonsymmetric_exchange_compute_params_ = nullptr;
    }
}

size_t cuESTJK::memory_estimate() {
    return 0;
}

void cuESTJK::print_header() const {
    if (print_) {
        outfile->Printf("  ==> cuESTJK: GPU-Accelerated Density-Fitted J/K Matrices <==\n\n");
        outfile->Printf("    J tasked:              %11s\n", (do_J_ ? "Yes" : "No"));
        outfile->Printf("    K tasked:              %11s\n", (do_K_ ? "Yes" : "No"));
        outfile->Printf("    wK tasked:             %11s\n", (do_wK_ ? "Yes" : "No"));
        if (do_wK_) 
        outfile->Printf("    Omega:                 %11.3E\n", omega_);
        outfile->Printf("    Pseudoinverse cutoff:  %11.1E\n", condition_);
        if (initialized_) outfile->Printf("    3-index integrals:     %11s\n", (integral_direct_ ? "Direct" : "Stored"));
        outfile->Printf("    Threshold PQ:          %11.1E\n", pq_threshold_);
        const std::string mixed_precision = options_.get_str("CUEST_MIXED_PRECISION");
        outfile->Printf("    Mixed precision:       %11s\n", mixed_precision.c_str());
        if (mixed_precision == "ENABLED") {
            outfile->Printf("    Ozaki-I Slices:        %11d\n", static_cast<int>(dfk_slices_));
            outfile->Printf("    Ozaki-II Moduli:       %11d\n", static_cast<int>(dfk_moduli_));
        } else if (mixed_precision == "VARIABLE") {
            // counts are ramped initial -> final by scf_iterate; per-iteration values print at PRINT > 1
            const std::string slices = std::to_string(options_.get_int("CUEST_DFK_SLICES_INITIAL")) + " -> " +
                                       std::to_string(options_.get_int("CUEST_DFK_SLICES_FINAL"));
            const std::string moduli = std::to_string(options_.get_int("CUEST_DFK_MODULI_INITIAL")) + " -> " +
                                       std::to_string(options_.get_int("CUEST_DFK_MODULI_FINAL"));
            outfile->Printf("    Ozaki-I Slices:        %11s\n", slices.c_str());
            outfile->Printf("    Ozaki-II Moduli:       %11s\n", moduli.c_str());
        }
        outfile->Printf("\n");
    }
}

void cuESTJK::compute_integral_direct_K(size_t nocc, const double* left, const double* right, double* K) {
    // K_mn = sum_{Q,i} B^Q_{i m}[left] B^Q_{i n}[right], B from the MO transform with an identity right side.
    const size_t nao = primary_->nbf();
    const size_t naux = auxiliary_->nbf();
    const size_t count = right ? 2 : 1;
    size_t free_bytes = 0, total_bytes = 0;
    cudaMemGetInfo(&free_bytes, &total_bytes);
    cuestDFMOIntegralsComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, reinterpret_cast<void**>(&params)));
    cuestWorkspaceDescriptor_t variable{};
    variable.deviceBufferSizeInBytes =
        std::max<size_t>(std::max<size_t>(size_t(1) << 30, 4 * naux * nao * sizeof(double)),
                         std::min<size_t>(free_bytes / 10, size_t(4) << 30));
    const size_t fixed = sizeof(double) * nao * nao;
    const size_t per_occ = sizeof(double) * count * naux * nao;
    const size_t budget = static_cast<size_t>(0.85 * free_bytes);
    if (budget <= fixed + per_occ + variable.deviceBufferSizeInBytes)
        throw PSIEXCEPTION("cuESTJK: insufficient device memory for one occupied integral-direct exchange block.");
    size_t block = std::min(nocc, (budget - fixed - variable.deviceBufferSizeInBytes) / per_occ);
    // Start from the last block that worked, so a failing size is not retried on every build.
    if (direct_k_block_) block = std::min(block, direct_k_block_);
    for (; block > 0; block /= 2) {
        const uint64_t nl = block, nr = nao;
        cuestWorkspaceDescriptor_t d{};
        CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(cuest_handle, cuest_df_plan_, params, &variable, &d, 1, &nl,
                                                            &nr, nullptr, nullptr, nullptr));
        // The SDK allocates an intermediate about the size of the output beyond the scratch it reports.
        if (fixed + 2 * block * per_occ + d.deviceBufferSizeInBytes <= budget) break;
    }
    if (!block) throw PSIEXCEPTION("cuESTJK: insufficient device memory for integral-direct exchange.");
    double* identity = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&identity), fixed) != cudaSuccess)
        throw PSIEXCEPTION("cuESTJK: integral-direct exchange allocation failed.");
    cudaMemset(identity, 0, fixed);
    const double one = 1.0;
    std::vector<double> ones(nao, 1.0);
    cudaMemcpy2D(identity, (nao + 1) * sizeof(double), ones.data(), sizeof(double), sizeof(double), nao,
                 cudaMemcpyHostToDevice);
    auto run = [&](size_t blk) {
        const uint64_t ql = blk, qr = nao;
        cuestWorkspaceDescriptor_t d{};
        CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(cuest_handle, cuest_df_plan_, params, &variable, &d, 1, &ql,
                                                            &qr, nullptr, nullptr, nullptr));
        cuestWorkspace_t* scratch = cuest_common::allocateWorkspace(&d);
        double* factors = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&factors), blk * per_occ) != cudaSuccess) {
            cuest_common::freeWorkspace(scratch);
            throw PSIEXCEPTION("cuESTJK: integral-direct exchange allocation failed.");
        }
        try {
            for (size_t start = 0; start < nocc; start += blk) {
                const size_t n = std::min(blk, nocc - start);
                const uint64_t nl = n, nr = nao;
                double* fl = factors;
                double* fr = factors + (count == 2 ? n * naux * nao : 0);
                CHECK_CUEST(cuestDFMOIntegralsCompute(cuest_handle, cuest_df_plan_, params, &variable, scratch, 1, &nl,
                                                      &nr, left + start * nao, identity, fl));
                if (count == 2)
                    CHECK_CUEST(cuestDFMOIntegralsCompute(cuest_handle, cuest_df_plan_, params, &variable, scratch, 1,
                                                          &nl, &nr, right + start * nao, identity, fr));
                const double beta = start ? 1.0 : 0.0;
                // Row-major K = Bl^T Br over the combined (Q, i) index: column-major K^T = Br^T Bl.
                if (cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, nao, nao, naux * n, &one, fr, nao, fl, nao,
                                &beta, K, nao) != CUBLAS_STATUS_SUCCESS)
                    throw PSIEXCEPTION("cuESTJK: integral-direct exchange GEMM failed.");
                cudaDeviceSynchronize();
            }
        } catch (...) {
            cudaFree(factors);
            cuest_common::freeWorkspace(scratch);
            throw;
        }
        cudaFree(factors);
        cuest_common::freeWorkspace(scratch);
    };
    // The SDK can throw on blocks its workspace query accepted (observed after the DF-MP2 CPHF); retry smaller.
    for (;;) {
        try {
            run(block);
            direct_k_block_ = std::max(direct_k_block_, block);
            break;
        } catch (const PsiException&) {
            cudaGetLastError();
            if (block == 1) {
                cudaFree(identity);
                throw;
            }
            block /= 2;
            direct_k_block_ = block;
        }
    }
    cudaFree(identity);
    CHECK_CUEST(cuestParametersDestroy(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, params));
}

void cuESTJK::compute_JK() {
    using clock = std::chrono::high_resolution_clock;
    auto t_total_start = clock::now();
 
    int nbf = primary_->nbf();
    size_t nbf2_bytes = static_cast<size_t>(nbf) * nbf * sizeof(double);
 
    auto t0 = clock::now();
    double* d_D = nullptr;
    double* d_J = nullptr;
    double* d_K = nullptr;
    double* d_C = nullptr;
 
    cudaMalloc(reinterpret_cast<void**>(&d_D), nbf2_bytes);
    cudaMalloc(reinterpret_cast<void**>(&d_J), nbf2_bytes);
    cudaMalloc(reinterpret_cast<void**>(&d_K), nbf2_bytes);
    auto t_alloc = clock::now();
 
    cuestWorkspaceDescriptor_t* j_temp_desc = (cuestWorkspaceDescriptor_t*) malloc(sizeof(cuestWorkspaceDescriptor_t));
    cuestWorkspaceDescriptor_t* k_temp_desc = (cuestWorkspaceDescriptor_t*) malloc(sizeof(cuestWorkspaceDescriptor_t));

    cuestWorkspaceDescriptor_t* variableBufferSize = (cuestWorkspaceDescriptor_t*) malloc(sizeof(cuestWorkspaceDescriptor_t));
    variableBufferSize->hostBufferSizeInBytes = 0;
    variableBufferSize->deviceBufferSizeInBytes = 8000000000;
    
    size_t max_host = 0, max_device = 0;
 
    if (do_J_) {
        CHECK_CUEST(cuestDFCoulombComputeWorkspaceQuery(
            cuest_handle,
            cuest_df_plan_,
            cuest_coulomb_compute_params_,
            j_temp_desc,
            d_D,
            d_J));
        max_host = std::max(max_host, j_temp_desc->hostBufferSizeInBytes);
        max_device = std::max(max_device, j_temp_desc->deviceBufferSizeInBytes);
    }
 
    if (do_K_ && !integral_direct_) {
        // Set K compute parameters prior to workspace query
        dfk_slices_ = options_.get_int("CUEST_DFK_SLICES");
        dfk_moduli_ = options_.get_int("CUEST_DFK_MODULI");

        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
            cuest_exchange_compute_params_,
            CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_SLICE_COUNT,
            &dfk_slices_,
            sizeof(uint64_t)));
    
        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS, 
            cuest_exchange_compute_params_,
            CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_MODULUS_COUNT,
            &dfk_moduli_,
            sizeof(uint64_t)));
        CHECK_CUEST(cuestParametersConfigure(CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                             cuest_nonsymmetric_exchange_compute_params_,
                                             CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_SLICE_COUNT,
                                             &dfk_slices_, sizeof(uint64_t)));
        CHECK_CUEST(cuestParametersConfigure(CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                             cuest_nonsymmetric_exchange_compute_params_,
                                             CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_MODULUS_COUNT,
                                             &dfk_moduli_, sizeof(uint64_t)));
        
        for (size_t N = 0; N < D_ao_.size(); N++) {
            int nocc = C_left_ao_[N]->ncol();
            if (nocc == 0) continue;
 
            if (lr_symmetric_) {
                CHECK_CUEST(cuestDFSymmetricExchangeComputeWorkspaceQuery(
                    cuest_handle,
                    cuest_df_plan_,
                    cuest_exchange_compute_params_,
                    variableBufferSize,
                    k_temp_desc,
                    static_cast<uint64_t>(nocc),
                    nullptr,
                    d_K));
            } else {
                CHECK_CUEST(cuestDFNonsymmetricExchangeComputeWorkspaceQuery(
                    cuest_handle, cuest_df_plan_, cuest_nonsymmetric_exchange_compute_params_, variableBufferSize,
                    k_temp_desc, 1, static_cast<uint64_t>(nocc), nullptr, nullptr, d_K));
            }
            max_host = std::max(max_host, k_temp_desc->hostBufferSizeInBytes);
            max_device = std::max(max_device, k_temp_desc->deviceBufferSizeInBytes);
        }
    }
 
    cuestWorkspaceDescriptor_t* total_desc = (cuestWorkspaceDescriptor_t*) malloc(sizeof(cuestWorkspaceDescriptor_t));
    total_desc->hostBufferSizeInBytes = max_host;
    total_desc->deviceBufferSizeInBytes = max_device;
 
    cuestWorkspace_t* temporaryJKWorkspace = cuest_common::allocateWorkspace(total_desc);

    auto t_ws = clock::now();
    double ms_J_compute = 0.0, ms_K_compute = 0.0;
    double ms_memcpy_h2d = 0.0, ms_memcpy_d2h = 0.0;
    double ms_transpose = 0.0;
 
    for (size_t N = 0; N < D_ao_.size(); N++) {
        if (do_J_) {
            auto tc0 = clock::now();
            cudaMemcpy(d_D, D_ao_[N]->get_pointer(), nbf2_bytes, cudaMemcpyHostToDevice);
            if (!lr_symmetric_) {
                // J[D] = J[(D + D^T) / 2]; cuEST DF Coulomb assumes a symmetric density.
                const double half = 0.5;
                cudaMemcpy(d_J, d_D, nbf2_bytes, cudaMemcpyDeviceToDevice);
                cublasDgeam(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, nbf, nbf, &half, d_J, nbf, &half, d_J, nbf,
                            d_D, nbf);
            }
            auto tc1 = clock::now();
            CHECK_CUEST(cuestDFCoulombCompute(
                cuest_handle,
                cuest_df_plan_,
                cuest_coulomb_compute_params_,
                temporaryJKWorkspace,
                d_D,
                d_J));
            cudaDeviceSynchronize();
            auto tc2 = clock::now();
            cudaMemcpy(J_ao_[N]->get_pointer(), d_J, nbf2_bytes, cudaMemcpyDeviceToHost);
            auto tc3 = clock::now();
            ms_memcpy_h2d += std::chrono::duration<double, std::milli>(tc1 - tc0).count();
            ms_J_compute += std::chrono::duration<double, std::milli>(tc2 - tc1).count();
            ms_memcpy_d2h += std::chrono::duration<double, std::milli>(tc3 - tc2).count();
        }
 
        if (do_K_) {
            int nocc = C_left_ao_[N]->ncol();
            if (nocc > 0) {
                size_t c_bytes = static_cast<size_t>(nocc) * nbf * sizeof(double);
 
                auto tt0 = clock::now();
                const size_t nC = lr_symmetric_ ? 1 : 2;
                std::vector<double> C_row_major(nC * nocc * nbf);
                for (size_t side = 0; side < nC; side++) {
                    double** Cp = (side == 0 ? C_left_ao_[N] : C_right_ao_[N])->pointer();
                    double* dst = C_row_major.data() + side * nocc * nbf;
                    for (int i = 0; i < nocc; i++) {
                        for (int mu = 0; mu < nbf; mu++) {
                            dst[i * nbf + mu] = Cp[mu][i];
                        }
                    }
                }
                auto tt1 = clock::now();
                ms_transpose += std::chrono::duration<double, std::milli>(tt1 - tt0).count();
 
                cudaFree(d_C);
                cudaMalloc(reinterpret_cast<void**>(&d_C), nC * c_bytes);
 
                auto tk0 = clock::now();
                cudaMemcpy(d_C, C_row_major.data(), nC * c_bytes, cudaMemcpyHostToDevice);
                auto tk1 = clock::now();
 
                if (integral_direct_) {
                    compute_integral_direct_K(nocc, d_C, lr_symmetric_ ? nullptr : d_C + size_t(nocc) * nbf, d_K);
                } else if (lr_symmetric_) {
                    CHECK_CUEST(cuestDFSymmetricExchangeCompute(
                        cuest_handle,
                        cuest_df_plan_,
                        cuest_exchange_compute_params_,
                        variableBufferSize,
                        temporaryJKWorkspace,
                        static_cast<uint64_t>(nocc),
                        d_C,
                        d_K));
                } else {
                    CHECK_CUEST(cuestDFNonsymmetricExchangeCompute(
                        cuest_handle, cuest_df_plan_, cuest_nonsymmetric_exchange_compute_params_,
                        variableBufferSize, temporaryJKWorkspace, 1, static_cast<uint64_t>(nocc), d_C,
                        d_C + static_cast<size_t>(nocc) * nbf, d_K));
                }
                cudaDeviceSynchronize();
                auto tk2 = clock::now();
 
                cudaMemcpy(K_ao_[N]->get_pointer(), d_K, nbf2_bytes, cudaMemcpyDeviceToHost);
                auto tk3 = clock::now();
 
                ms_memcpy_h2d += std::chrono::duration<double, std::milli>(tk1 - tk0).count();
                ms_K_compute += std::chrono::duration<double, std::milli>(tk2 - tk1).count();
                ms_memcpy_d2h += std::chrono::duration<double, std::milli>(tk3 - tk2).count();
            }
        }
    }
 
    free(j_temp_desc);
    free(k_temp_desc);
    free(total_desc);
    free(variableBufferSize);

    cuest_common::freeWorkspace(temporaryJKWorkspace);

    auto t_free_start = clock::now();
    cudaFree(d_D);
    cudaFree(d_J);
    cudaFree(d_K);
    if (d_C) cudaFree(d_C);
    auto t_free_end = clock::now();
 
    double ms_alloc = std::chrono::duration<double, std::milli>(t_alloc - t0).count();
    double ms_wsquery = std::chrono::duration<double, std::milli>(t_ws - t_alloc).count();
    double ms_free = std::chrono::duration<double, std::milli>(t_free_end - t_free_start).count();
    double ms_total = std::chrono::duration<double, std::milli>(t_free_end - t_total_start).count();

    if (bench_) {
        outfile->Printf("    cuESTJK compute_JK: total=%7.2fms | alloc=%5.2fms ws=%5.2fms "
                         "J=%6.2fms K=%6.2fms memcpy(H2D)=%5.2fms memcpy(D2H)=%5.2fms "
                         "transpose=%5.2fms free=%5.2fms\n",
                         ms_total, ms_alloc, ms_wsquery, ms_J_compute, ms_K_compute,
                         ms_memcpy_h2d, ms_memcpy_d2h, ms_transpose, ms_free);
    }
}

void cuESTJK::postiterations() 
{
    destroy_cuest_objects();
}

} // namespace psi

#endif // USING_cuEST
