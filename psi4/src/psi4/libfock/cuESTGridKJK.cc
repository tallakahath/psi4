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

#include "cuESTGridKJK.h"

#ifdef USING_cuEST

#include "cuESTCommon.h"
#include "cuESTFrame.h"
#include "cubature.h"

#include "psi4/libmints/matrix.h"
#include "psi4/libmints/molecule.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libpsi4util/PsiOutStream.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace psi {

cuESTGridKJK::cuESTGridKJK(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options)
    : cuESTJK(primary, auxiliary, options),
      current_grid_("Final"),
      oe_plan_(nullptr),
      oe_plan_ws_(nullptr) {
    fitting_algorithm_ = options.get_bool("COSX_OVERLAP_FITTING")
                             ? CUEST_GRIDKINTPLAN_PARAMETERS_FITTING_ALGORITHM_OVERLAP_SYMMETRIC
                             : CUEST_GRIDKINTPLAN_PARAMETERS_FITTING_ALGORITHM_NONE;
    collocation_threshold_ = options.get_double("CUEST_GRIDK_COLLOCATION_THRESHOLD");
    orthogonalization_cutoff_ = options.get_double("CUEST_GRIDK_ORTHOGONALIZATION_CUTOFF");
    fitting_cutoff_ = options.get_double("CUEST_GRIDK_FITTING_CUTOFF");
    variable_buffer_.hostBufferSizeInBytes = 0;
    variable_buffer_.deviceBufferSizeInBytes = 4000000000;
}

cuESTGridKJK::~cuESTGridKJK() { destroy_gridk_objects(); }

void cuESTGridKJK::set_COSX_grid(std::string current_grid) {
    if (current_grid != "Initial" && current_grid != "Final") {
        throw PSIEXCEPTION("cuESTGridKJK::set_COSX_grid: grid must be 'Initial' or 'Final', got '" + current_grid + "'");
    }
    current_grid_ = current_grid;
}

std::string cuESTGridKJK::grid_key(const std::string& grid) const {
    std::string upper = grid;
    std::transform(upper.begin(), upper.end(), upper.begin(), ::toupper);
    return std::to_string(options_.get_int("COSX_RADIAL_POINTS_" + upper)) + "x" +
           std::to_string(options_.get_int("COSX_SPHERICAL_POINTS_" + upper));
}

void cuESTGridKJK::preiterations() {
    cuESTJK::preiterations();

    frame_ = std::make_shared<cuest_frame::Frame>(primary_);
    cuestAOPairList_t pair_list = cuest_pair_list_;
    cuestWorkspaceDescriptor_t persistent{}, temporary{};
    cuestWorkspace_t* temporary_ws = nullptr;
    if (frame_->active()) {
        const uint64_t natom = primary_->molecule()->natom();
        auto geom = frame_->geometry();
        cuestAOPairListParameters_t pair_params;
        CHECK_CUEST(cuestParametersCreate(CUEST_AOPAIRLIST_PARAMETERS, reinterpret_cast<void**>(&pair_params)));
        CHECK_CUEST(cuestAOPairListCreateWorkspaceQuery(cuest_handle, cuest_primary_basis_, natom, geom->pointer()[0],
                                                        pq_threshold_, pair_params, &persistent, &temporary, nullptr));
        frame_pair_list_ws_ = cuest_common::allocateWorkspace(&persistent);
        temporary_ws = cuest_common::allocateWorkspace(&temporary);
        CHECK_CUEST(cuestAOPairListCreate(cuest_handle, cuest_primary_basis_, natom, geom->pointer()[0], pq_threshold_,
                                          pair_params, frame_pair_list_ws_, temporary_ws, &frame_pair_list_));
        cuest_common::freeWorkspace(temporary_ws);
        CHECK_CUEST(cuestParametersDestroy(CUEST_AOPAIRLIST_PARAMETERS, pair_params));
        pair_list = frame_pair_list_;
    }

    cuestOEIntPlanParameters_t oe_params;
    CHECK_CUEST(cuestParametersCreate(CUEST_OEINTPLAN_PARAMETERS, reinterpret_cast<void**>(&oe_params)));
    CHECK_CUEST(cuestOEIntPlanCreateWorkspaceQuery(cuest_handle, cuest_primary_basis_, pair_list, oe_params,
                                                   &persistent, &temporary, nullptr));
    oe_plan_ws_ = cuest_common::allocateWorkspace(&persistent);
    temporary_ws = cuest_common::allocateWorkspace(&temporary);
    CHECK_CUEST(cuestOEIntPlanCreate(cuest_handle, cuest_primary_basis_, pair_list, oe_params, oe_plan_ws_,
                                     temporary_ws, &oe_plan_));
    cuest_common::freeWorkspace(temporary_ws);
    CHECK_CUEST(cuestParametersDestroy(CUEST_OEINTPLAN_PARAMETERS, oe_params));
}

cuestGridKIntPlan_t cuESTGridKJK::plan(const std::string& grid) {
    const std::string key = grid_key(grid);
    auto found = plans_.find(key);
    if (found != plans_.end()) return found->second;

    std::string upper = grid;
    std::transform(upper.begin(), upper.end(), upper.begin(), ::toupper);

    // Same quadrature as COSK, except the partitioning, which cuEST fixes to Stratmann.
    std::map<std::string, std::string> str_options = {
        {"DFT_PRUNING_SCHEME", options_.get_str("COSX_PRUNING_SCHEME")},
        {"DFT_RADIAL_SCHEME", "TREUTLER"},
        {"DFT_NUCLEAR_SCHEME", "STRATMANN"},
        {"DFT_GRID_NAME", ""},
        {"DFT_BLOCK_SCHEME", "OCTREE"},
    };
    std::map<std::string, int> int_options = {
        {"DFT_SPHERICAL_POINTS", options_.get_int("COSX_SPHERICAL_POINTS_" + upper)},
        {"DFT_RADIAL_POINTS", options_.get_int("COSX_RADIAL_POINTS_" + upper)},
        {"DFT_BLOCK_MIN_POINTS", 100},
        {"DFT_BLOCK_MAX_POINTS", 256},
    };
    std::map<std::string, double> float_options = {
        {"DFT_BASIS_TOLERANCE", options_.get_double("COSX_BASIS_TOLERANCE")},
        {"DFT_BS_RADIUS_ALPHA", 1.0},
        {"DFT_PRUNING_ALPHA", 1.0},
        {"DFT_BLOCK_MAX_RADIUS", 3.0},
        {"DFT_WEIGHTS_TOLERANCE", 1e-15},
    };
    auto dft_grid = std::make_shared<DFTGrid>(primary_->molecule(), primary_, int_options, str_options, float_options,
                                              options_, true);

    // Same alpha/beta/omega guard as the DF plan in cuESTJK::preiterations.
    double exchange_fraction = omega_alpha_;
    double lrc_exchange_fraction = (omega_ == 0.0) ? 0.0 : omega_beta_;
    double lrc_omega = (lrc_exchange_fraction == 0.0 && std::isfinite(omega_)) ? 0.0 : omega_;
    auto fitting = static_cast<cuestGridKIntPlanParametersFittingAlgorithm_t>(fitting_algorithm_);

    cuestGridKIntPlanParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_GRIDKINTPLAN_PARAMETERS, reinterpret_cast<void**>(&params)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params,
                                         CUEST_GRIDKINTPLAN_PARAMETERS_THRESHOLD_COLLOCATION,
                                         &collocation_threshold_, sizeof(double)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params,
                                         CUEST_GRIDKINTPLAN_PARAMETERS_EXCHANGE_FRACTION, &exchange_fraction,
                                         sizeof(double)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params,
                                         CUEST_GRIDKINTPLAN_PARAMETERS_LRC_EXCHANGE_FRACTION, &lrc_exchange_fraction,
                                         sizeof(double)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params,
                                         CUEST_GRIDKINTPLAN_PARAMETERS_LRC_EXCHANGE_OMEGA, &lrc_omega,
                                         sizeof(double)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params,
                                         CUEST_GRIDKINTPLAN_PARAMETERS_FITTING_ALGORITHM, &fitting, sizeof(fitting)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params,
                                         CUEST_GRIDKINTPLAN_PARAMETERS_FITTING_ORTHOGONALIZATION_CUTOFF,
                                         &orthogonalization_cutoff_, sizeof(double)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params,
                                         CUEST_GRIDKINTPLAN_PARAMETERS_FITTING_CUTOFF, &fitting_cutoff_,
                                         sizeof(double)));

    auto t0 = std::chrono::high_resolution_clock::now();
    cuestWorkspaceDescriptor_t persistent{}, temporary{};
    CHECK_CUEST(cuestGridKIntPlanCreateWorkspaceQuery(cuest_handle, dft_grid->cuest_grid(), oe_plan_, params,
                                                      &variable_buffer_, &persistent, &temporary, nullptr));
    cuestWorkspace_t* plan_ws = cuest_common::allocateWorkspace(&persistent);
    cuestWorkspace_t* temporary_ws = cuest_common::allocateWorkspace(&temporary);
    cuestGridKIntPlan_t gridk_plan = nullptr;
    CHECK_CUEST(cuestGridKIntPlanCreate(cuest_handle, dft_grid->cuest_grid(), oe_plan_, params, &variable_buffer_,
                                        plan_ws, temporary_ws, &gridk_plan));
    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    cuest_common::freeWorkspace(temporary_ws);
    CHECK_CUEST(cuestParametersDestroy(CUEST_GRIDKINTPLAN_PARAMETERS, params));

    if (print_) {
        outfile->Printf("    Grid-K %s grid: %s (%ld points), plan built in %.3f s\n", grid.c_str(), key.c_str(),
                        dft_grid->cuest_npoints(), std::chrono::duration<double>(t1 - t0).count());
    }

    grids_[key] = dft_grid;
    plans_[key] = gridk_plan;
    plan_ws_[key] = plan_ws;
    return gridk_plan;
}

void cuESTGridKJK::compute_JK() {
    // The parent supplies J only; K comes from the grid below.
    const bool do_K = do_K_;
    do_K_ = false;
    cuESTJK::compute_JK();
    do_K_ = do_K;
    if (!do_K_) return;

    const size_t nD = D_ao_.size();
    if (nD == 0) return;
    const size_t nbf = primary_->nbf();
    const size_t nbf2 = nbf * nbf;
    cuestGridKIntPlan_t gridk_plan = plan(current_grid_);

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<double> host(nD * nbf2);
    for (size_t N = 0; N < nD; N++) std::memcpy(host.data() + N * nbf2, D_ao_[N]->get_pointer(), nbf2 * sizeof(double));

    double* d_D = nullptr;
    double* d_K = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&d_D), nD * nbf2 * sizeof(double));
    cudaMalloc(reinterpret_cast<void**>(&d_K), nD * nbf2 * sizeof(double));
    cudaMemcpy(d_D, host.data(), nD * nbf2 * sizeof(double), cudaMemcpyHostToDevice);
    frame_->density_to_frame(d_D, nD);

    cuestWorkspaceDescriptor_t temporary{};
    cuestWorkspace_t* temporary_ws = nullptr;
    auto t1 = std::chrono::high_resolution_clock::now();
    if (lr_symmetric_) {
        cuestGridKSymmetricExchangeComputeParameters_t params;
        CHECK_CUEST(cuestParametersCreate(CUEST_GRIDKSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                          reinterpret_cast<void**>(&params)));
        CHECK_CUEST(cuestGridKSymmetricExchangeComputeWorkspaceQuery(cuest_handle, gridk_plan, params,
                                                                     &variable_buffer_, &temporary, nD, d_D, d_K));
        temporary_ws = cuest_common::allocateWorkspace(&temporary);
        t1 = std::chrono::high_resolution_clock::now();
        CHECK_CUEST(cuestGridKSymmetricExchangeCompute(cuest_handle, gridk_plan, params, &variable_buffer_,
                                                       temporary_ws, nD, d_D, d_K));
        CHECK_CUEST(cuestParametersDestroy(CUEST_GRIDKSYMMETRICEXCHANGECOMPUTE_PARAMETERS, params));
    } else {
        cuestGridKNonsymmetricExchangeComputeParameters_t params;
        CHECK_CUEST(cuestParametersCreate(CUEST_GRIDKNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                          reinterpret_cast<void**>(&params)));
        CHECK_CUEST(cuestGridKNonsymmetricExchangeComputeWorkspaceQuery(cuest_handle, gridk_plan, params,
                                                                        &variable_buffer_, &temporary, nD, d_D, d_K));
        temporary_ws = cuest_common::allocateWorkspace(&temporary);
        t1 = std::chrono::high_resolution_clock::now();
        CHECK_CUEST(cuestGridKNonsymmetricExchangeCompute(cuest_handle, gridk_plan, params, &variable_buffer_,
                                                          temporary_ws, nD, d_D, d_K));
        CHECK_CUEST(cuestParametersDestroy(CUEST_GRIDKNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS, params));
    }
    cudaDeviceSynchronize();
    auto t2 = std::chrono::high_resolution_clock::now();

    frame_->potential_from_frame(d_K, nD);
    cudaMemcpy(host.data(), d_K, nD * nbf2 * sizeof(double), cudaMemcpyDeviceToHost);
    for (size_t N = 0; N < nD; N++) std::memcpy(K_ao_[N]->get_pointer(), host.data() + N * nbf2, nbf2 * sizeof(double));

    cuest_common::freeWorkspace(temporary_ws);
    cudaFree(d_D);
    cudaFree(d_K);
    auto t3 = std::chrono::high_resolution_clock::now();

    if (bench_) {
        outfile->Printf("    cuESTGridKJK compute_K: total=%8.2fms K=%8.2fms grid=%s\n",
                        std::chrono::duration<double, std::milli>(t3 - t0).count(),
                        std::chrono::duration<double, std::milli>(t2 - t1).count(), current_grid_.c_str());
    }
}

SharedMatrix cuESTGridKJK::exchange_gradient(const std::vector<SharedMatrix>& D, const std::vector<double>& scale) {
    const size_t natom = primary_->molecule()->natom();
    auto grad = std::make_shared<Matrix>("Grid-K Exchange Gradient", natom, 3);
    const size_t nD = D.size();
    if (nD == 0) return grad;
    const size_t nbf = primary_->nbf();
    const size_t nbf2 = nbf * nbf;
    cuestGridKIntPlan_t gridk_plan = plan(current_grid_);

    std::vector<double> host(nD * nbf2);
    for (size_t N = 0; N < nD; N++) std::memcpy(host.data() + N * nbf2, D[N]->get_pointer(), nbf2 * sizeof(double));

    double* d_D = nullptr;
    double* d_grad = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&d_D), nD * nbf2 * sizeof(double));
    cudaMalloc(reinterpret_cast<void**>(&d_grad), nD * natom * 3 * sizeof(double));
    cudaMemcpy(d_D, host.data(), nD * nbf2 * sizeof(double), cudaMemcpyHostToDevice);
    frame_->density_to_frame(d_D, nD);

    cuestGridKSymmetricExchangeDerivativeComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_GRIDKSYMMETRICEXCHANGEDERIVATIVECOMPUTE_PARAMETERS,
                                      reinterpret_cast<void**>(&params)));
    cuestWorkspaceDescriptor_t temporary{};
    CHECK_CUEST(cuestGridKSymmetricExchangeDerivativeComputeWorkspaceQuery(cuest_handle, gridk_plan, params,
                                                                           &variable_buffer_, &temporary, nD, d_D,
                                                                           d_grad));
    cuestWorkspace_t* temporary_ws = cuest_common::allocateWorkspace(&temporary);
    auto t0 = std::chrono::high_resolution_clock::now();
    CHECK_CUEST(cuestGridKSymmetricExchangeDerivativeCompute(cuest_handle, gridk_plan, params, &variable_buffer_,
                                                             temporary_ws, nD, d_D, d_grad));
    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    CHECK_CUEST(cuestParametersDestroy(CUEST_GRIDKSYMMETRICEXCHANGEDERIVATIVECOMPUTE_PARAMETERS, params));

    std::vector<double> g(nD * natom * 3);
    cudaMemcpy(g.data(), d_grad, g.size() * sizeof(double), cudaMemcpyDeviceToHost);
    cuest_common::freeWorkspace(temporary_ws);
    cudaFree(d_D);
    cudaFree(d_grad);

    double* gp = grad->get_pointer();
    for (size_t N = 0; N < nD; N++)
        for (size_t k = 0; k < natom * 3; k++) gp[k] += scale[N] * g[N * natom * 3 + k];
    frame_->gradient_from_frame(*grad);

    if (bench_) {
        outfile->Printf("    cuESTGridKJK exchange_gradient: K=%8.2fms grid=%s\n",
                        std::chrono::duration<double, std::milli>(t1 - t0).count(), current_grid_.c_str());
    }
    return grad;
}

void cuESTGridKJK::destroy_gridk_objects() {
    for (auto& kv : plans_) CHECK_CUEST(cuestGridKIntPlanDestroy(kv.second));
    plans_.clear();
    for (auto& kv : plan_ws_) cuest_common::freeWorkspace(kv.second);
    plan_ws_.clear();
    grids_.clear();
    if (oe_plan_) {
        CHECK_CUEST(cuestOEIntPlanDestroy(oe_plan_));
        oe_plan_ = nullptr;
    }
    if (oe_plan_ws_) {
        cuest_common::freeWorkspace(oe_plan_ws_);
        oe_plan_ws_ = nullptr;
    }
    if (frame_pair_list_) {
        CHECK_CUEST(cuestAOPairListDestroy(frame_pair_list_));
        frame_pair_list_ = nullptr;
    }
    if (frame_pair_list_ws_) {
        cuest_common::freeWorkspace(frame_pair_list_ws_);
        frame_pair_list_ws_ = nullptr;
    }
}

void cuESTGridKJK::postiterations() {
    destroy_gridk_objects();
    cuESTJK::postiterations();
}

void cuESTGridKJK::print_header() const {
    if (print_) {
        outfile->Printf("  ==> cuESTGridKJK: GPU DF-J + Grid-K (seminumerical) Exchange <==\n\n");
        outfile->Printf("    J tasked:              %11s\n", (do_J_ ? "Yes" : "No"));
        outfile->Printf("    K tasked:              %11s\n", (do_K_ ? "Yes" : "No"));
        outfile->Printf("    wK tasked:             %11s\n", (do_wK_ ? "Yes" : "No"));
        if (do_wK_) outfile->Printf("    Omega:                 %11.3E\n", omega_);
        outfile->Printf("    J pseudoinverse cutoff:%11.1E\n", condition_);
        outfile->Printf("    J 3-index integrals:   %11s\n", (integral_direct_ ? "Direct" : "Stored"));
        outfile->Printf("    Initial grid (rad x sph): %8s\n", grid_key("Initial").c_str());
        outfile->Printf("    Final grid (rad x sph):   %8s\n", grid_key("Final").c_str());
        outfile->Printf("    Pruning scheme:        %11s\n", options_.get_str("COSX_PRUNING_SCHEME").c_str());
        outfile->Printf("    Overlap fitting:       %11s\n",
                        (fitting_algorithm_ == CUEST_GRIDKINTPLAN_PARAMETERS_FITTING_ALGORITHM_NONE ? "None"
                                                                                                   : "Symmetric"));
        outfile->Printf("    Collocation threshold: %11.1E\n", collocation_threshold_);
        outfile->Printf("    Orthogonalization cut: %11.1E\n", orthogonalization_cutoff_);
        outfile->Printf("    Fitting cutoff:        %11.1E\n", fitting_cutoff_);
        outfile->Printf("    Mixed precision:       %11s\n", options_.get_str("CUEST_MIXED_PRECISION").c_str());
        outfile->Printf("\n");
    }
}

}  // namespace psi

#endif  // USING_cuEST
