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

#ifndef CUESTGRIDKJK_H
#define CUESTGRIDKJK_H

#include "cuESTJK.h"

#ifdef USING_cuEST

#include <map>
#include <string>
#include <vector>

namespace psi {

class DFTGrid;
class Matrix;
namespace cuest_frame {
class Frame;
}

/**
 * SCF_TYPE DFDIRJ+COSX under USE_CUEST: J from the cuEST DF plan of cuESTJK,
 * K (and wK) from cuEST Grid-K seminumerical exchange on the COSX grids.
 */
class PSI_API cuESTGridKJK : public cuESTJK {
   protected:
    std::string current_grid_;

    int fitting_algorithm_;
    double collocation_threshold_;
    double orthogonalization_cutoff_;
    double fitting_cutoff_;

    cuestOEIntPlan_t oe_plan_;
    cuestWorkspace_t* oe_plan_ws_;

    // Grid-K evaluates AOs on the grid, so its OE plan lives in the grid frame (cuESTFrame.h).
    std::shared_ptr<cuest_frame::Frame> frame_;
    cuestAOPairList_t frame_pair_list_ = nullptr;
    cuestWorkspace_t* frame_pair_list_ws_ = nullptr;

    // Keyed by grid size, so equal Initial and Final grids share one plan.
    std::map<std::string, std::shared_ptr<DFTGrid>> grids_;
    std::map<std::string, cuestGridKIntPlan_t> plans_;
    std::map<std::string, cuestWorkspace_t*> plan_ws_;

    cuestWorkspaceDescriptor_t variable_buffer_;

    std::string name() override { return "cuESTGridKJK"; }
    bool exchange_from_df_plan() const override { return false; }
    void preiterations() override;
    void compute_JK() override;
    void postiterations() override;

    std::string grid_key(const std::string& grid) const;
    cuestGridKIntPlan_t plan(const std::string& grid);
    void destroy_gridk_objects();

   public:
    cuESTGridKJK(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options);
    ~cuESTGridKJK() override;

    void print_header() const override;

    void set_COSX_grid(std::string current_grid);
    std::string get_COSX_grid() const { return current_grid_; }

    /// sum_i scale[i] * dE_K[D_i]/dR on the grid of the last compute, E_K[D] = D.K[D].
    SharedMatrix exchange_gradient(const std::vector<SharedMatrix>& D, const std::vector<double>& scale);
};

}  // namespace psi

#endif  // USING_cuEST
#endif  // CUESTGRIDKJK_H
