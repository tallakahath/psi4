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

#ifndef CUESTJK_H
#define CUESTJK_H

#include "jk.h"

#ifdef USING_cuEST
#include <cuest.h>
#endif

namespace psi {

class BasisSet;
class Options;

#ifdef USING_cuEST

class PSI_API cuESTJK : public JK {
   protected:
    Options& options_;

    std::shared_ptr<BasisSet> auxiliary_;

    double condition_;
    double pq_threshold_;
    uint64_t dfk_slices_;
    uint64_t dfk_moduli_;

    bool initialized_;

    /// The DF plan stores no 3-index tensor (CUEST_DFINTPLAN_PARAMETERS_THREE_INDEX_INTEGRAL_DIRECT).
    bool integral_direct_ = false;
    /// Exchange fractions the DF plan was built with; both zero for a J-only plan.
    double plan_exchange_fraction_ = 0.0;
    double plan_lrc_exchange_fraction_ = 0.0;

    cuestAOBasis_t cuest_primary_basis_;
    cuestAOBasis_t cuest_auxiliary_basis_;
    cuestAOPairList_t cuest_pair_list_;
    cuestDFIntPlan_t cuest_df_plan_;

    cuestDFCoulombComputeParameters_t cuest_coulomb_compute_params_;
    cuestDFSymmetricExchangeComputeParameters_t cuest_exchange_compute_params_;
    cuestDFNonsymmetricExchangeComputeParameters_t cuest_nonsymmetric_exchange_compute_params_ = nullptr;

    cuestWorkspace_t* cuest_pair_list_ws_ptr_ = nullptr;
    cuestWorkspace_t* cuest_dfint_plan_ws_ptr_ = nullptr;

    std::string name() override { return "cuESTJK"; }
    size_t memory_estimate() override;
    bool C1() const override { return true; }
    void preiterations() override;
    void compute_JK() override;
    void postiterations() override;

    cuestAOBasis_t build_cuest_basis(std::shared_ptr<BasisSet> basis,
                                     std::vector<cuestAOShell_t>& shells_out,
                                     cuestWorkspace_t& persistent_ws);
    void allocate_workspace(cuestWorkspaceDescriptor_t& desc, cuestWorkspace_t& ws);
    void free_workspace(cuestWorkspace_t& ws);
    void destroy_cuest_objects();

    /// Whether K comes from the DF plan. Subclasses that build K elsewhere get a J-only plan.
    virtual bool exchange_from_df_plan() const { return true; }
    /// Largest direct-exchange occupied block known to work; 0 until the first build.
    size_t direct_k_block_ = 0;
    /// K for nocc left (and, if not null, right) occupied rows on the device from an integral-direct plan.
    void compute_integral_direct_K(size_t nocc, const double* left, const double* right, double* K);
    /// Resolves CUEST_DF_INTEGRAL_DIRECT for a plan with the given exchange fractions.
    bool choose_integral_direct(cuestDFIntPlanParameters_t dfint_params, bool needs_df_exchange);

   public:
    cuESTJK(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options);
    ~cuESTJK() override;

    void set_condition(double condition) { condition_ = condition; }
    void set_do_wK(bool do_wK) override {
        do_wK_ = do_wK;
        do_K_ = do_K_ || do_wK;  // cuEST returns full- and long-range exchange together in K.
    }
    void print_header() const override;

    /// cuEST receives alpha, beta and omega with the DF integral plan, so the K
    /// it returns already carries the functional's exchange coefficients and
    /// the long-range term.  See JK::exchange_is_prescaled().
    bool exchange_is_prescaled() const override { return true; }

    cuestDFIntPlan_t cuest_df_plan() { return cuest_df_plan_; }
    bool df_integral_direct() const { return integral_direct_; }
    /// Whether the DF plan carries exact exchange, so its derivative needs coefficient matrices.
    bool df_plan_has_exchange() const { return plan_exchange_fraction_ != 0.0 || plan_lrc_exchange_fraction_ != 0.0; }
};

#endif // USING_cuEST
} // namespace psi
#endif // CUESTJK_H
