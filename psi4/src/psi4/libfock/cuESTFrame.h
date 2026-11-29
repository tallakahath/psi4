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

#ifndef CUEST_FRAME_H
#define CUEST_FRAME_H

/*! \file cuESTFrame.h
 *  \brief The grid frame of cuEST quadratures.
 *
 *  Psi4 rotates every atomic Lebedev grid by the standard orientation Q of
 *  OrientationMgr, so its quadrature turns with the molecule. cuEST lays its
 *  shells along the axes of the coordinates it is given, so cuEST grids are
 *  built from the geometry in the frame x' = Q^T x. Anything evaluated on such
 *  a grid sees AO functions oriented along the frame axes: densities and
 *  occupied orbitals go into that AO representation, potentials and nuclear
 *  gradients come back out.
 *
 *  With T the per-shell matrix taking lab AO functions to frame AO functions
 *  (phi' = phi T) and M = T^-1: D' = M D M^T, C' = M C, V = M^T V' M, and
 *  g = g' Q^T for an natom x 3 gradient.
 */

#ifdef USING_cuEST

#include <memory>

#include "psi4/libfock/cuESTLinalg.h"
#include "psi4/libmints/typedefs.h"

namespace psi {

class BasisSet;
class Matrix;

namespace cuest_frame {

class Frame {
   public:
    explicit Frame(std::shared_ptr<BasisSet> basis);

    /// False when the grid frame is the lab frame, and every transform is a no-op.
    bool active() const { return active_; }
    /// natom x 3 geometry in the grid frame.
    SharedMatrix geometry() const;

    /// In place on n stacked nbf x nbf device matrices.
    void density_to_frame(double* d_D, size_t n = 1) const;
    void potential_from_frame(double* d_V, size_t n = 1) const;
    /// In place on a device [nocc x nbf] row-major block (C^T, the cuEST layout).
    void coefficients_to_frame(double* d_Ct, size_t nocc) const;
    /// In place on a host natom x 3 gradient.
    void gradient_from_frame(Matrix& grad) const;

   private:
    std::shared_ptr<BasisSet> basis_;
    SharedMatrix Q_;
    bool active_ = false;
    size_t nbf_ = 0;
    cuest_linalg::DeviceBuffer M_;
};

}  // namespace cuest_frame
}  // namespace psi

#endif  // USING_cuEST
#endif  // CUEST_FRAME_H
