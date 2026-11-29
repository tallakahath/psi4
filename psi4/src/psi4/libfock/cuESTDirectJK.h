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

#ifndef CUESTDIRECTJK_H
#define CUESTDIRECTJK_H

#include "jk.h"

#ifdef USING_cuEST
#include <cuest.h>

#include <vector>

namespace psi {

class Options;

/// SCF_TYPE DIRECT under USE_CUEST: exact four-center J and K (and wK) from cuEST.
class PSI_API cuESTDirectJK : public JK {
   protected:
    Options& options_;
    double pq_threshold_;
    double schwarz_threshold_;
    bool set_schwarz_;

    cuestAOBasis_t cuest_basis_;
    cuestAOPairList_t pair_list_;
    cuestWorkspace_t* pair_list_ws_;
    cuestDirectIntPlan_t plan_;
    cuestWorkspace_t* plan_ws_;

    std::string name() override { return "cuESTDirectJK"; }
    size_t memory_estimate() override { return 0; }
    bool C1() const override { return true; }
    void preiterations() override;
    void compute_JK() override;
    void postiterations() override;
    void destroy_cuest_objects();

    void configure_schwarz(cuestParametersType_t type, void* params, int attribute);

   public:
    cuESTDirectJK(std::shared_ptr<BasisSet> primary, Options& options);
    ~cuESTDirectJK() override;

    void set_do_wK(bool do_wK) override {
        do_wK_ = do_wK;
        do_K_ = do_K_ || do_wK;  // the plan returns full- and long-range exchange together in K.
    }
    bool exchange_is_prescaled() const override { return true; }
    void print_header() const override;

    /// sum_i scale[i] * dE_J[D_i]/dR, E_J[D] = D.J[D].
    SharedMatrix coulomb_gradient(const std::vector<SharedMatrix>& D, const std::vector<double>& scale);
    /// sum_i scale[i] * dE_K[D_i]/dR, E_K[D] = D.K[D], with the plan's alpha, beta and omega.
    SharedMatrix exchange_gradient(const std::vector<SharedMatrix>& D, const std::vector<double>& scale);
};

}  // namespace psi

#endif  // USING_cuEST
#endif  // CUESTDIRECTJK_H
