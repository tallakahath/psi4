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

#ifndef DFMP2_MP2_CUEST_H
#define DFMP2_MP2_CUEST_H

#ifdef USING_cuEST

#include "mp2.h"

#include <map>
#include <memory>
#include <string>

namespace psi {
namespace dfmp2 {

class CuestDFPlan;

/*! RHF DF-MP2 energy and gradient on the GPU through cuEST.
 *
 *  The fitted (Q|ia) come from cuestDFMOIntegralsCompute and never touch the host; (ia|jb),
 *  the amplitudes, Gamma^Q_ia, P_ij, P_ab and both Lagrangian halves are cuBLAS GEMMs and
 *  kernels on the device. The correlation gradient (3-index and metric derivatives) and the
 *  separable exchange gradient come from cuestDFMOIntegralsDerivativeCompute, the separable
 *  Coulomb gradient from cuestDFSymmetricDerivativeCompute. P, W and the Z-vector reuse the
 *  host bookkeeping of RDFMP2, with the CPHF J/K builds going through the JK object.
 */
class RDFMP2cuEST : public RDFMP2 {
   public:
    RDFMP2cuEST(SharedWavefunction ref_wfn, Options& options, std::shared_ptr<PSIO> psio);
    ~RDFMP2cuEST() override;

    double compute_energy() override;
    SharedMatrix compute_gradient() override;

   protected:
    void print_header() override;
    void form_gradient() override;

   private:
    std::unique_ptr<CuestDFPlan> ri_plan_;
    std::map<std::string, double> phase_s_;

    void build_ri_plan();
    /// Occupied-blocked pass over (ia|jb): energies; for gradients also Gamma, P_ab, the
    /// correlation gradient and the MO Lagrangian halves, written to PSIF_DFMP2_AIA.
    void occupied_pass(bool gradient);
    /// Virtual-blocked pass over (ai|bj) for P_ij.
    SharedMatrix virtual_pass();
    void print_phases() const;
    /// Prints the cuEST plan and scratch sizes this system needs, without the large allocations.
    void probe_memory();
};

}  // namespace dfmp2
}  // namespace psi

#endif  // USING_cuEST
#endif
