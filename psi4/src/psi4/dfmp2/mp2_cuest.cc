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

#include "mp2_cuest.h"

#ifdef USING_cuEST

#include "mp2_cuest_kernels.h"

#include "psi4/psi4-dec.h"
#include "psi4/psifiles.h"
#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libfock/cuESTGridKJK.h"
#include "psi4/libfock/jk.h"
#include "psi4/libfock/cuESTLinalg.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/extern.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/mintshelper.h"
#include "psi4/libmints/molecule.h"
#include "psi4/libmints/vector.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/exception.h"
#include "psi4/libpsio/psio.hpp"
#include "psi4/libqt/qt.h"
#include "psi4/liboptions/liboptions.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <vector>

extern cudaStream_t stream_handle;
extern cublasHandle_t cublas_handle;

namespace psi {
namespace dfmp2 {

using cuest_linalg::DeviceBuffer;
using cuest_linalg::dgemm;

namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw PSIEXCEPTION(std::string("cuEST DF-MP2: ") + what + ": " + cudaGetErrorString(err));
}

size_t free_device_bytes() {
    size_t free_bytes = 0, total_bytes = 0;
    check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    return free_bytes;
}

/// Device bytes our buffers plus SDK scratch may use: free memory less a margin for cuBLAS and the context.
size_t device_budget() {
    const size_t free_bytes = free_device_bytes();
    const size_t margin = std::max<size_t>(size_t(2) << 30, free_bytes / 50);
    return free_bytes > margin ? free_bytes - margin : 0;
}

void sync() { check_cuda(cudaStreamSynchronize(stream_handle), "cudaStreamSynchronize"); }

/// cuEST's batching buffer; the MO routines need room for at least one left orbital of [naux, nright].
cuestWorkspaceDescriptor_t variable_buffer(size_t naux, size_t nright) {
    cuestWorkspaceDescriptor_t v{};
    const size_t floor = std::max<size_t>(size_t(1) << 30, 4 * naux * nright * sizeof(double));
    v.deviceBufferSizeInBytes = std::max(floor, std::min<size_t>(free_device_bytes() / 10, size_t(4) << 30));
    return v;
}

/// Rows of C^T (n x nso, row-major) for an AO coefficient block C (nso x n).
std::vector<double> transposed(const Matrix& C) {
    const size_t nso = C.rowdim(), n = C.coldim();
    std::vector<double> out(n * nso);
    for (size_t m = 0; m < nso; m++)
        for (size_t i = 0; i < n; i++) out[i * nso + m] = C.get(m, i);
    return out;
}

DeviceBuffer upload(const std::vector<double>& h) {
    DeviceBuffer d(h.size());
    d.upload(h.data(), h.size());
    return d;
}

DeviceBuffer upload(const Vector& v) {
    DeviceBuffer d(v.dim());
    d.upload(v.pointer(), v.dim());
    return d;
}

void zero(DeviceBuffer& d, size_t n) {
    check_cuda(cudaMemsetAsync(d.get(), 0, n * sizeof(double), stream_handle), "cudaMemsetAsync");
}

template <class F>
double timed(F&& f) {
    auto t0 = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

/// cuEST workspace whose allocation failures throw instead of exiting.
class CuestWorkspace {
   public:
    explicit CuestWorkspace(const cuestWorkspaceDescriptor_t& d) {
        ws_.hostBufferSizeInBytes = d.hostBufferSizeInBytes;
        ws_.deviceBufferSizeInBytes = d.deviceBufferSizeInBytes;
        if (d.hostBufferSizeInBytes) {
            host_.resize(d.hostBufferSizeInBytes);
            ws_.hostBuffer = reinterpret_cast<uintptr_t>(host_.data());
        }
        if (d.deviceBufferSizeInBytes) {
            void* p = nullptr;
            check_cuda(cudaMalloc(&p, d.deviceBufferSizeInBytes), "cuEST workspace allocation");
            ws_.deviceBuffer = reinterpret_cast<uintptr_t>(p);
        }
    }
    ~CuestWorkspace() {
        if (ws_.deviceBuffer) cudaFree(reinterpret_cast<void*>(ws_.deviceBuffer));
    }
    CuestWorkspace(const CuestWorkspace&) = delete;
    CuestWorkspace& operator=(const CuestWorkspace&) = delete;
    cuestWorkspace_t* get() { return &ws_; }

   private:
    cuestWorkspace_t ws_{};
    std::vector<char> host_;
};

/// A cuEST DF integral plan (with its pair list) over one primary/auxiliary basis pair.
class CuestDFPlan {
   public:
    CuestDFPlan(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> aux, double exchange_fraction,
                const std::string& direct_mode, double pair_threshold, double fitting_condition,
                int emulation_bits = 0)
        : nao(primary->nbf()), naux(aux->nbf()) {
        if (!aux->has_puream())
            throw PSIEXCEPTION("cuEST DF-MP2 requires a spherical-harmonic auxiliary basis; '" + aux->name() +
                               "' is Cartesian.");
        auto mol = primary->molecule();
        const uint64_t natom = mol->natom();
        cuestAOBasis_t pbasis = primary->cuest_basis();
        cuestAOBasis_t abasis = aux->cuest_basis();

        cuestWorkspaceDescriptor_t persistent{}, temporary{};
        cuestAOPairListParameters_t pair_params;
        CHECK_CUEST(cuestParametersCreate(CUEST_AOPAIRLIST_PARAMETERS, reinterpret_cast<void**>(&pair_params)));
        CHECK_CUEST(cuestAOPairListCreateWorkspaceQuery(cuest_handle, pbasis, natom, mol->geometry().pointer()[0],
                                                        pair_threshold, pair_params, &persistent, &temporary,
                                                        nullptr));
        pair_ws_ = std::make_unique<CuestWorkspace>(persistent);
        {
            CuestWorkspace tmp(temporary);
            CHECK_CUEST(cuestAOPairListCreate(cuest_handle, pbasis, natom, mol->geometry().pointer()[0],
                                              pair_threshold, pair_params, pair_ws_->get(), tmp.get(), &pairs_));
        }
        CHECK_CUEST(cuestParametersDestroy(CUEST_AOPAIRLIST_PARAMETERS, pair_params));

        cuestDFIntPlanParameters_t params;
        CHECK_CUEST(cuestParametersCreate(CUEST_DFINTPLAN_PARAMETERS, reinterpret_cast<void**>(&params)));
        const double zero = 0.0;
        CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                             CUEST_DFINTPLAN_PARAMETERS_EXCHANGE_FRACTION, &exchange_fraction,
                                             sizeof(double)));
        CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                             CUEST_DFINTPLAN_PARAMETERS_LRC_EXCHANGE_FRACTION, &zero,
                                             sizeof(double)));
        CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                             CUEST_DFINTPLAN_PARAMETERS_LRC_EXCHANGE_OMEGA, &zero, sizeof(double)));
        // psi4's DF fitting drops metric eigenvalues below DF_FITTING_CONDITION x the largest one.
        auto algorithm = CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM_MATRIXPOWER;
        CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                             CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM, &algorithm,
                                             sizeof(algorithm)));
        CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                             CUEST_DFINTPLAN_PARAMETERS_FITTING_CUTOFF, &fitting_condition,
                                             sizeof(double)));
        // 0: native FP64 in the three-index fitting (and the MO transforms built on it)
        auto emulation = emulation_bits > 0 ? CUEST_EMULATION_USAGE_MODE_DEFAULT : CUEST_EMULATION_USAGE_MODE_OFF;
        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFINTPLAN_PARAMETERS, params,
            CUEST_DFINTPLAN_PARAMETERS_DETAIL_THREE_INDEX_FITTING_FIXEDPOINT_EMULATION_USAGE_MODE, &emulation,
            sizeof(emulation)));
        if (emulation_bits > 0) {
            int32_t bits = emulation_bits;
            CHECK_CUEST(cuestParametersConfigure(
                CUEST_DFINTPLAN_PARAMETERS, params,
                CUEST_DFINTPLAN_PARAMETERS_DETAIL_THREE_INDEX_FITTING_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT, &bits,
                sizeof(bits)));
        }
        CHECK_CUEST(cuestDFIntPlanCreateWorkspaceQuery(cuest_handle, pbasis, abasis, pairs_, params, &persistent,
                                                       &temporary, nullptr));
        stored_bytes_ = persistent.deviceBufferSizeInBytes + temporary.deviceBufferSizeInBytes;
        if (direct_mode == "TRUE") {
            direct_ = true;
        } else if (direct_mode == "FALSE") {
            direct_ = false;
        } else {
            // A stored tensor speeds up the repeated MO transforms but must leave room for them.
            direct_ = stored_bytes_ > 0.35 * free_device_bytes();
        }
        int32_t direct = direct_ ? 1 : 0;
        CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                             CUEST_DFINTPLAN_PARAMETERS_THREE_INDEX_INTEGRAL_DIRECT, &direct,
                                             sizeof(int32_t)));
        CHECK_CUEST(cuestDFIntPlanCreateWorkspaceQuery(cuest_handle, pbasis, abasis, pairs_, params, &persistent,
                                                       &temporary, nullptr));
        plan_ws_ = std::make_unique<CuestWorkspace>(persistent);
        {
            CuestWorkspace tmp(temporary);
            CHECK_CUEST(cuestDFIntPlanCreate(cuest_handle, pbasis, abasis, pairs_, params, plan_ws_->get(),
                                             tmp.get(), &plan_));
        }
        CHECK_CUEST(cuestParametersDestroy(CUEST_DFINTPLAN_PARAMETERS, params));
        CHECK_CUEST(cuestParametersCreate(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, &mo_params_));
        auto weighting = CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS_OPERATOR_WEIGHTING_NONE;
        CHECK_CUEST(cuestParametersConfigure(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, mo_params_,
                                             CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS_OPERATOR_WEIGHTING, &weighting,
                                             sizeof(weighting)));
        CHECK_CUEST(cuestParametersCreate(CUEST_DFMOINTEGRALSDERIVATIVECOMPUTE_PARAMETERS, &deriv_params_));
    }

    ~CuestDFPlan() {
        if (deriv_params_) cuestParametersDestroy(CUEST_DFMOINTEGRALSDERIVATIVECOMPUTE_PARAMETERS, deriv_params_);
        if (mo_params_) cuestParametersDestroy(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, mo_params_);
        if (plan_) cuestDFIntPlanDestroy(plan_);
        if (pairs_) cuestAOPairListDestroy(pairs_);
    }

    CuestDFPlan(const CuestDFPlan&) = delete;
    CuestDFPlan& operator=(const CuestDFPlan&) = delete;

    cuestDFIntPlan_t get() const { return plan_; }
    bool direct() const { return direct_; }
    /// Device bytes a plan with a stored 3-index tensor needs to be created.
    size_t stored_bytes() const { return stored_bytes_; }

    /// Device bytes of scratch mo_ints needs for an nl x nr transform.
    size_t mo_ints_scratch(size_t nl, size_t nr) const {
        const uint64_t l = nl, r = nr;
        auto v = variable_buffer(naux, nr);
        cuestWorkspaceDescriptor_t d{};
        CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(cuest_handle, plan_, mo_params_, &v, &d, 1, &l, &r,
                                                            nullptr, nullptr, nullptr));
        return d.deviceBufferSizeInBytes + v.deviceBufferSizeInBytes;
    }

    /// out[Q][l][r] = sum_mn J^{-1/2}_QP (P|mn) L[l][m] R[r][n]; L, R are rows of MO coefficients.
    void mo_ints(size_t nl, const double* L, size_t nr, const double* R, double* out) const {
        const uint64_t l = nl, r = nr;
        auto v = variable_buffer(naux, nr);
        cuestWorkspaceDescriptor_t d{};
        CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(cuest_handle, plan_, mo_params_, &v, &d, 1, &l, &r, L,
                                                            R, out));
        CuestWorkspace ws(d);
        CHECK_CUEST(cuestDFMOIntegralsCompute(cuest_handle, plan_, mo_params_, &v, ws.get(), 1, &l, &r, L, R, out));
        sync();
    }

    size_t mo_deriv_scratch(size_t nl, size_t nr) const {
        const uint64_t l = nl, r = nr;
        auto v = variable_buffer(naux, nr);
        cuestWorkspaceDescriptor_t d{};
        CHECK_CUEST(cuestDFMOIntegralsDerivativeComputeWorkspaceQuery(cuest_handle, plan_, deriv_params_, &v, &d, 1,
                                                                      &l, &r, nullptr, nullptr, nullptr, nullptr));
        return d.deviceBufferSizeInBytes + v.deviceBufferSizeInBytes;
    }

    /// grad += d/dx sum_{Q,lr} B~^Q_lr gamma^Q_lr with the 4-index TPDM held fixed (3-index and metric terms).
    void mo_deriv(size_t nl, const double* L, size_t nr, const double* R, const double* gamma, Matrix& grad) const {
        const size_t natom = grad.rowdim();
        const uint64_t l = nl, r = nr;
        DeviceBuffer dgrad(3 * natom);
        auto v = variable_buffer(naux, nr);
        cuestWorkspaceDescriptor_t d{};
        CHECK_CUEST(cuestDFMOIntegralsDerivativeComputeWorkspaceQuery(cuest_handle, plan_, deriv_params_, &v, &d, 1,
                                                                      &l, &r, L, R, gamma, dgrad.get()));
        CuestWorkspace ws(d);
        CHECK_CUEST(cuestDFMOIntegralsDerivativeCompute(cuest_handle, plan_, deriv_params_, &v, ws.get(), 1, &l, &r,
                                                        L, R, gamma, dgrad.get()));
        sync();
        Matrix g("dgrad", natom, 3);
        dgrad.download(g.get_pointer(), 3 * natom);
        grad.add(g);
    }

    /// grad += d/dx scale * sum D (mn|ls) D over a symmetric AO density on the device.
    void coulomb_deriv(double scale, const double* D, Matrix& grad) const {
        const size_t natom = grad.rowdim();
        DeviceBuffer dgrad(3 * natom);
        cuestDFSymmetricDerivativeComputeParameters_t p;
        CHECK_CUEST(cuestParametersCreate(CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS, &p));
        auto v = variable_buffer(naux, nao);
        cuestWorkspaceDescriptor_t d{};
        CHECK_CUEST(cuestDFSymmetricDerivativeComputeWorkspaceQuery(cuest_handle, plan_, p, &v, &d, scale, D, 0.0, 0,
                                                                    nullptr, nullptr, dgrad.get()));
        {
            CuestWorkspace ws(d);
            CHECK_CUEST(cuestDFSymmetricDerivativeCompute(cuest_handle, plan_, p, &v, ws.get(), scale, D, 0.0, 0,
                                                          nullptr, nullptr, dgrad.get()));
            sync();
        }
        CHECK_CUEST(cuestParametersDestroy(CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS, p));
        Matrix g("dgrad", natom, 3);
        dgrad.download(g.get_pointer(), 3 * natom);
        grad.add(g);
    }

    const size_t nao;
    const size_t naux;

   private:
    bool direct_ = false;
    size_t stored_bytes_ = 0;
    cuestAOPairList_t pairs_ = nullptr;
    cuestDFIntPlan_t plan_ = nullptr;
    cuestDFMOIntegralsComputeParameters_t mo_params_ = nullptr;
    cuestDFMOIntegralsDerivativeComputeParameters_t deriv_params_ = nullptr;
    std::unique_ptr<CuestWorkspace> pair_ws_;
    std::unique_ptr<CuestWorkspace> plan_ws_;
};

namespace {

/// Largest n <= nmax with bytes(n) <= budget, starting from n = nmax and halving.
size_t fit_rows(size_t nmax, size_t budget, const std::function<size_t(size_t)>& bytes) {
    size_t n = nmax;
    while (n > 0 && bytes(n) > budget) n = (n == 1 ? 0 : n / 2);
    if (n == 0)
        throw PSIEXCEPTION("cuEST DF-MP2: insufficient device memory for a single orbital block (" +
                           std::to_string(bytes(1) >> 20) + " MiB needed, " + std::to_string(budget >> 20) +
                           " MiB available).");
    // grow back toward the largest fitting size
    for (size_t step = n / 2; step > 0; step /= 2)
        if (n + step <= nmax && bytes(n + step) <= budget) n += step;
    return n;
}

/// Square sub-block edge b <= cap with k buffers of (b m)^2 doubles in budget bytes.
size_t sub_edge(size_t cap, size_t m, size_t k, size_t budget) {
    size_t b = static_cast<size_t>(std::sqrt(double(budget) / (8.0 * k * m * m)));
    return std::max<size_t>(1, std::min(b, cap));
}

std::vector<std::pair<size_t, size_t>> blocks(size_t n, size_t b) {
    std::vector<std::pair<size_t, size_t>> out;
    for (size_t s = 0; s < n; s += b) out.emplace_back(s, std::min(b, n - s));
    return out;
}

/// cuBLAS fixed-point FP64 emulation for our own GEMMs while in scope; bits <= 0 leaves native FP64.
class GemmEmulation {
   public:
    explicit GemmEmulation(int bits) : on_(bits > 0) {
        if (!on_) return;
#if CUBLAS_VER_MAJOR >= 13
        cublasGetMathMode(cublas_handle, &previous_);
        // EAGER: emulate even where cuBLAS would judge native FP64 faster, so the setting is what runs.
        if (cublasSetMathMode(cublas_handle, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH) != CUBLAS_STATUS_SUCCESS ||
            cublasSetEmulationStrategy(cublas_handle, CUBLAS_EMULATION_STRATEGY_EAGER) != CUBLAS_STATUS_SUCCESS ||
            cublasSetFixedPointEmulationMantissaControl(cublas_handle, CUDA_EMULATION_MANTISSA_CONTROL_FIXED) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasSetFixedPointEmulationMaxMantissaBitCount(cublas_handle, bits) != CUBLAS_STATUS_SUCCESS)
            throw PSIEXCEPTION("cuEST DF-MP2: could not enable cuBLAS FP64 emulation.");
#else
        throw PSIEXCEPTION("cuEST DF-MP2: CUEST_DFMP2_GEMM_EMULATION_BITS needs cuBLAS 13 or newer.");
#endif
    }
    ~GemmEmulation() {
#if CUBLAS_VER_MAJOR >= 13
        if (on_) {
            cublasSetMathMode(cublas_handle, previous_);
            cublasSetEmulationStrategy(cublas_handle, CUBLAS_EMULATION_STRATEGY_DEFAULT);
        }
#endif
    }
    GemmEmulation(const GemmEmulation&) = delete;
    GemmEmulation& operator=(const GemmEmulation&) = delete;

   private:
    bool on_;
    cublasMath_t previous_ = CUBLAS_DEFAULT_MATH;
};

/// Orbital block cap from CUEST_DFMP2_BLOCK_LIMIT (0: limited by device memory only).
size_t block_cap(Options& options, size_t n) {
    const int cap = options.get_int("CUEST_DFMP2_BLOCK_LIMIT");
    return cap > 0 ? std::min<size_t>(n, cap) : n;
}

double pair_threshold(Options& options) { return std::max(options.get_double("INTS_TOLERANCE"), 1.0E-14); }

// Emulation in the MO transforms is opt-in through CUEST_DFMP2_EMULATION_BITS.
void set_math_mode(Options& options) {
    CHECK_CUEST(cuestSetMathMode(cuest_handle, options.get_int("CUEST_DFMP2_EMULATION_BITS") > 0
                                                   ? CUEST_DEFAULT_MATH_MODE
                                                   : CUEST_NATIVE_FP64_MATH_MODE));
}

}  // namespace

RDFMP2cuEST::RDFMP2cuEST(SharedWavefunction ref_wfn, Options& options, std::shared_ptr<PSIO> psio)
    : RDFMP2(ref_wfn, options, psio) {
    if (nirrep_ != 1)
        throw PSIEXCEPTION("cuEST DF-MP2 requires C1 symmetry; add 'symmetry c1' or set CUEST_DFMP2 false.");
    cuest_common::ensure_cuest_initialized();
}

RDFMP2cuEST::~RDFMP2cuEST() {}

void RDFMP2cuEST::print_header() {
    RDFMP2::print_header();
    outfile->Printf("\t cuEST GPU DF-MP2 (CUEST_DFMP2): (Q|ia), (ia|jb), amplitudes and densities on the device\n\n");
}

void RDFMP2cuEST::build_ri_plan() {
    phase_s_["ri_plan"] += timed([&] {
        set_math_mode(options_);
        ri_plan_ = std::make_unique<CuestDFPlan>(basisset_, ribasis_, 1.0, options_.get_str("CUEST_DF_INTEGRAL_DIRECT"),
                                                 pair_threshold(options_), options_.get_double("DF_FITTING_CONDITION"),
                         options_.get_int("CUEST_DFMP2_EMULATION_BITS"));
    });
    outfile->Printf("\t cuEST RI plan: NAUX = %zu, 3-index integrals %s\n\n", ri_plan_->naux,
                    ri_plan_->direct() ? "direct" : "stored");
}

void RDFMP2cuEST::occupied_pass(bool gradient) {
    const size_t nso = basisset_->nbf();
    const size_t o = Caocc_->colspi()[0];
    const size_t v = Cavir_->colspi()[0];
    const size_t Q = ri_plan_->naux;
    auto Call = Ca_subset("AO", "ALL");
    const size_t nmo = Call->colspi()[0];
    const auto& plan = *ri_plan_;

    DeviceBuffer dCo = upload(transposed(*Caocc_));
    DeviceBuffer dCv = upload(transposed(*Cavir_));
    DeviceBuffer deo = upload(*eps_aocc_);
    DeviceBuffer dev = upload(*eps_avir_);
    DeviceBuffer denergy(2);
    zero(denergy, 2);

    // Device bytes per occupied row: B_I and B_J (energy); B_I, Gamma_I and a (Q|i p) slab that
    // also holds B_J (gradient).
    const size_t nsub_buf = gradient ? 3 : 1;
    const size_t budget = device_budget();
    auto main_bytes = [&](size_t n) -> size_t {
        const size_t per_row = gradient ? 2 * v + nmo : (n == o ? 1 : 2) * v;
        return 8 * Q * n * per_row;
    };
    const size_t sub_budget = std::min(budget / 5, size_t(4) << 30);
    auto total_bytes = [&](size_t n) -> size_t {
        size_t scratch = plan.mo_ints_scratch(n, gradient ? nmo : v);
        if (gradient) scratch = std::max(scratch, plan.mo_deriv_scratch(n, v));
        return main_bytes(n) + sub_budget + scratch;
    };
    outfile->Printf("\t cuEST DF-MP2 device memory: %zu MiB free; scratch per call (1 row): MO ints %zu MiB%s\n",
                    free_device_bytes() >> 20, plan.mo_ints_scratch(1, gradient ? nmo : v) >> 20,
                    gradient ? (", derivative " + std::to_string(plan.mo_deriv_scratch(1, v) >> 20) + " MiB").c_str()
                             : "");
    const size_t nI = fit_rows(block_cap(options_, o), budget, total_bytes);
    const size_t bsub = sub_edge(nI, v, nsub_buf, sub_budget);
    const bool single = nI == o;
    const bool gamma_on_host = gradient && !single;
    outfile->Printf("\t cuEST DF-MP2 occupied pass: %zu occupied per block (%zu blocks), %zu x %zu pair tiles%s\n",
                    nI, (o + nI - 1) / nI, bsub, bsub,
                    single ? (gradient ? ", Gamma on the device" : "")
                           : (gradient ? ", B and Gamma staged on the host" : ", B staged on the host"));

    DeviceBuffer BI(Q * nI * v);
    DeviceBuffer W1;  // B_J (multi-block) and, for gradients, (Q|ip)
    if (gradient)
        W1.reserve(Q * nI * nmo);
    else if (!single)
        W1.reserve(Q * nI * v);
    DeviceBuffer GI, Ibuf(bsub * v * bsub * v), Tbuf, tbuf;
    DeviceBuffer dPab, dX, dCall;
    std::vector<double> gamma_host;
    if (gradient) {
        GI.reserve(Q * nI * v);
        Tbuf.reserve(bsub * v * bsub * v);
        tbuf.reserve(bsub * v * bsub * v);
        dPab.reserve(v * v);
        zero(dPab, v * v);
        dX.reserve(nmo * v);
        zero(dX, nmo * v);
        dCall = upload(transposed(*Call));
        if (gamma_on_host) gamma_host.assign(Q * v * o, 0.0);
        gradients_["Correlation"] = std::make_shared<Matrix>("Correlation Gradient", molecule_->natom(), 3);
    }

    auto occ = blocks(o, nI);
    double t_ints = 0.0, t_pairs = 0.0, t_deriv = 0.0, t_lag = 0.0;
    // Several blocks: transform each B_I once and stage it on the host, since a transform from an
    // integral-direct plan recomputes the 3-index integrals and costs far more than the copy back.
    std::vector<double> b_host;
    auto load_b = [&](size_t j0, size_t nj, double* dst) {
        check_cuda(cudaMemcpy2DAsync(dst, nj * v * sizeof(double), b_host.data() + j0 * v, o * v * sizeof(double),
                                     nj * v * sizeof(double), Q, cudaMemcpyHostToDevice, stream_handle),
                   "B upload");
        sync();
    };
    if (!single) {
        b_host.resize(Q * o * v);
        t_ints += timed([&] {
            for (const auto& [j0, nj] : occ) {
                plan.mo_ints(nj, dCo.get() + j0 * nso, v, dCv.get(), BI.get());
                check_cuda(cudaMemcpy2DAsync(b_host.data() + j0 * v, o * v * sizeof(double), BI.get(),
                                             nj * v * sizeof(double), nj * v * sizeof(double), Q,
                                             cudaMemcpyDeviceToHost, stream_handle),
                           "B download");
                sync();
            }
        });
    }
    for (size_t bi = 0; bi < occ.size(); bi++) {
        const auto [i0, ni] = occ[bi];
        t_ints += timed([&] {
            if (single)
                plan.mo_ints(ni, dCo.get() + i0 * nso, v, dCv.get(), BI.get());
            else
                load_b(i0, ni, BI.get());
        });
        if (gradient) zero(GI, Q * ni * v);
        for (size_t bj = 0; bj < occ.size(); bj++) {
            if (!gradient && bj > bi) break;
            const auto [j0, nj] = occ[bj];
            const double* BJ = BI.get();
            if (bj != bi) {
                t_ints += timed([&] { load_b(j0, nj, W1.get()); });
                BJ = W1.get();
            }
            t_pairs += timed([&] {
                GemmEmulation emulation(options_.get_int("CUEST_DFMP2_GEMM_EMULATION_BITS"));
                for (const auto& [is, ns] : blocks(ni, bsub)) {
                    for (const auto& [js, ms] : blocks(nj, bsub)) {
                        if (!gradient && j0 + js > i0 + is + ns - 1) continue;  // all j > i
                        dgemm('T', 'N', ns * v, ms * v, Q, 1.0, BI.get() + is * v, ni * v, BJ + js * v, nj * v,
                              0.0, Ibuf.get(), ms * v);
                        check_cuda(dfmp2_amplitudes(ns, ms, v, i0 + is, j0 + js, deo.get(), dev.get(), 1.0,
                                                    !gradient, Ibuf.get(), gradient ? Tbuf.get() : nullptr,
                                                    gradient ? tbuf.get() : nullptr, denergy.get(), stream_handle),
                                   "amplitude kernel");
                        if (!gradient) continue;
                        // Gamma^Q_ia += 2 sum_jb B~^Q_jb T_ia,jb
                        dgemm('N', 'T', Q, ns * v, ms * v, 2.0, BJ + js * v, nj * v, Tbuf.get(), ms * v, 1.0,
                              GI.get() + is * v, ni * v);
                        // P_ab += 2 sum_ijc T_ic,ja t_ic,jb
                        dgemm('T', 'N', v, v, ns * v * ms, 2.0, Tbuf.get(), v, tbuf.get(), v, 1.0, dPab.get(), v);
                    }
                }
                sync();
            });
        }
        if (!gradient) continue;
        // Gamma_I is complete: correlation gradient, then L_ma (as C^T L_ma) and the transpose for L_mi.
        t_deriv += timed([&] {
            plan.mo_deriv(ni, dCo.get() + i0 * nso, v, dCv.get(), GI.get(), *gradients_["Correlation"]);
        });
        t_lag += timed([&] {
            plan.mo_ints(ni, dCo.get() + i0 * nso, nmo, dCall.get(), W1.get());
            dgemm('T', 'N', nmo, v, Q * ni, 1.0, W1.get(), nmo, GI.get(), v, 1.0, dX.get(), v);
            check_cuda(dfmp2_batched_transpose(Q, ni, v, GI.get(), BI.get(), stream_handle), "transpose kernel");
            if (gamma_on_host) {
                check_cuda(cudaMemcpy2DAsync(gamma_host.data() + i0, o * sizeof(double), BI.get(), ni * sizeof(double),
                                             ni * sizeof(double), Q * v, cudaMemcpyDeviceToHost, stream_handle),
                           "Gamma download");
            }
            sync();
        });
    }
    phase_s_["mo_ints"] += t_ints;
    phase_s_["pairs"] += t_pairs;
    phase_s_["corr_deriv"] += t_deriv;
    phase_s_["lagrangian"] += t_lag;

    std::vector<double> energy(2);
    denergy.download(energy.data(), 2);
    variables_["MP2 SAME-SPIN CORRELATION ENERGY"] = energy[0];
    variables_["MP2 OPPOSITE-SPIN CORRELATION ENERGY"] = energy[1];
    if (!gradient) return;

    // C^T L_mi: Y_pi = sum_{Q,a} (Q|ap) Gamma^Q_ia over virtual blocks, Gamma read as [Q][a][i].
    auto X = std::make_shared<Matrix>("C^T L_ma", nmo, v);
    auto Pab = std::make_shared<Matrix>("P_ab", v, v);
    dX.download(X->get_pointer(), nmo * v);
    dPab.download(Pab->get_pointer(), v * v);
    dX = DeviceBuffer();
    dPab = DeviceBuffer();
    GI = DeviceBuffer();
    Ibuf = DeviceBuffer();
    Tbuf = DeviceBuffer();
    tbuf = DeviceBuffer();
    W1 = DeviceBuffer();
    if (gamma_on_host) BI = DeviceBuffer();
    auto Y = std::make_shared<Matrix>("C^T L_mi", nmo, o);
    phase_s_["lagrangian"] += timed([&] {
        DeviceBuffer dY(nmo * o);
        zero(dY, nmo * o);
        const size_t budget2 = device_budget();
        const bool whole = !gamma_on_host;
        auto vbytes = [&](size_t n) -> size_t {
            return 8 * Q * n * (nmo + ((whole && n == v) ? 0 : o)) + plan.mo_ints_scratch(n, nmo);
        };
        const size_t nA = fit_rows(block_cap(options_, v), budget2, vbytes);
        DeviceBuffer Bt(Q * nA * nmo), GA;
        if (!(whole && nA == v)) GA.reserve(Q * nA * o);
        for (const auto& [a0, na] : blocks(v, nA)) {
            plan.mo_ints(na, dCv.get() + a0 * nso, nmo, dCall.get(), Bt.get());
            const double* G = BI.get();
            if (!(whole && nA == v)) {
                const void* src = whole ? static_cast<const void*>(BI.get() + a0 * o)
                                        : static_cast<const void*>(gamma_host.data() + a0 * o);
                check_cuda(cudaMemcpy2DAsync(GA.get(), na * o * sizeof(double), src, v * o * sizeof(double),
                                             na * o * sizeof(double), Q,
                                             whole ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice,
                                             stream_handle),
                           "Gamma gather");
                G = GA.get();
            }
            dgemm('T', 'N', nmo, o, Q * na, 1.0, Bt.get(), nmo, G, o, 1.0, dY.get(), o);
            sync();
        }
        dY.download(Y->get_pointer(), nmo * o);
    });
    BI = DeviceBuffer();

    // psi4 keeps the Lagrangian in the AO basis and projects it with C^T; C^T S C = 1 gives L = S C (C^T L).
    auto SC = linalg::doublet(S_, Call);
    auto Lmi = linalg::doublet(SC, Y);
    auto Lma = linalg::doublet(SC, X);
    psio_->open(PSIF_DFMP2_AIA, PSIO_OPEN_NEW);
    psio_->write_entry(PSIF_DFMP2_AIA, "P_ab", (char*)Pab->get_pointer(), sizeof(double) * v * v);
    psio_->write_entry(PSIF_DFMP2_AIA, "L_mi", (char*)Lmi->get_pointer(), sizeof(double) * nso * o);
    psio_->write_entry(PSIF_DFMP2_AIA, "L_ma", (char*)Lma->get_pointer(), sizeof(double) * nso * v);
    psio_->close(PSIF_DFMP2_AIA, 1);
}

SharedMatrix RDFMP2cuEST::virtual_pass() {
    const size_t nso = basisset_->nbf();
    const size_t o = Caocc_->colspi()[0];
    const size_t v = Cavir_->colspi()[0];
    const size_t Q = ri_plan_->naux;
    const auto& plan = *ri_plan_;

    DeviceBuffer dCo = upload(transposed(*Caocc_));
    DeviceBuffer dCv = upload(transposed(*Cavir_));
    DeviceBuffer deo = upload(*eps_aocc_);
    DeviceBuffer dev = upload(*eps_avir_);
    DeviceBuffer denergy(2), dPij(o * o);
    zero(denergy, 2);
    zero(dPij, o * o);

    const size_t budget = device_budget();
    const size_t sub_budget = std::min(budget / 5, size_t(4) << 30);
    auto bytes = [&](size_t n) -> size_t {
        return 8 * Q * n * o * (n == v ? 1 : 2) + sub_budget + plan.mo_ints_scratch(n, o);
    };
    const size_t nA = fit_rows(block_cap(options_, v), budget, bytes);
    const size_t bsub = sub_edge(nA, o, 3, sub_budget);
    outfile->Printf("\t cuEST DF-MP2 virtual pass: %zu virtuals per block, %zu x %zu pair tiles\n\n", nA, bsub, bsub);
    DeviceBuffer BA(Q * nA * o), BB, Ibuf(bsub * o * bsub * o), Tbuf(bsub * o * bsub * o), tbuf(bsub * o * bsub * o);
    if (nA != v) BB.reserve(Q * nA * o);

    auto vir = blocks(v, nA);
    phase_s_["pij"] += timed([&] {
        for (size_t ba = 0; ba < vir.size(); ba++) {
            const auto [a0, na] = vir[ba];
            plan.mo_ints(na, dCv.get() + a0 * nso, o, dCo.get(), BA.get());
            for (size_t bb = 0; bb < vir.size(); bb++) {
                const auto [b0, nb] = vir[bb];
                const double* B = BA.get();
                if (bb != ba) {
                    plan.mo_ints(nb, dCv.get() + b0 * nso, o, dCo.get(), BB.get());
                    B = BB.get();
                }
                GemmEmulation emulation(options_.get_int("CUEST_DFMP2_GEMM_EMULATION_BITS"));
                for (const auto& [as, ns] : blocks(na, bsub)) {
                    for (const auto& [bs, ms] : blocks(nb, bsub)) {
                        dgemm('T', 'N', ns * o, ms * o, Q, 1.0, BA.get() + as * o, na * o, B + bs * o, nb * o, 0.0,
                              Ibuf.get(), ms * o);
                        check_cuda(dfmp2_amplitudes(ns, ms, o, a0 + as, b0 + bs, dev.get(), deo.get(), -1.0, false,
                                                    Ibuf.get(), Tbuf.get(), tbuf.get(), denergy.get(), stream_handle),
                                   "amplitude kernel");
                        // P_ij -= 2 sum_akb T_ak,bi t_ak,bj
                        dgemm('T', 'N', o, o, ns * o * ms, -2.0, Tbuf.get(), o, tbuf.get(), o, 1.0, dPij.get(), o);
                    }
                }
                sync();
            }
        }
    });
    auto Pij = std::make_shared<Matrix>("P_ij", o, o);
    dPij.download(Pij->get_pointer(), o * o);
    return Pij;
}

void RDFMP2cuEST::probe_memory() {
    const size_t nso = basisset_->nbf();
    const size_t o = Caocc_->colspi()[0], v = Cavir_->colspi()[0];
    const size_t nmo = nmopi_.sum(), nocc = nalpha_;
    auto jkfit = get_basisset("DF_BASIS_SCF");
    const double tol = options_.get_double("DF_FITTING_CONDITION");
    auto mib = [](size_t b) { return b >> 20; };
    size_t free_bytes = 0, total_bytes = 0;
    cudaMemGetInfo(&free_bytes, &total_bytes);
    outfile->Printf("PROBE dims nbf=%zu nmo=%zu nocc=%zu o=%zu v=%zu naux_ri=%zu naux_jk=%zu\n", nso, nmo, nocc, o, v,
                    ribasis_->nbf(), jkfit->nbf());
    outfile->Printf("PROBE device free_mib=%zu total_mib=%zu\n", mib(free_bytes), mib(total_bytes));
    {
        CuestDFPlan ri(basisset_, ribasis_, 1.0, "TRUE", pair_threshold(options_), tol);
        outfile->Printf("PROBE ri stored_mib=%zu mo_ints_vir_mib=%zu mo_ints_all_mib=%zu deriv_mib=%zu\n",
                        mib(ri.stored_bytes()), mib(ri.mo_ints_scratch(1, v)), mib(ri.mo_ints_scratch(1, nmo)),
                        mib(ri.mo_deriv_scratch(1, v)));
        for (size_t nl : {o, std::max<size_t>(1, o / 2), std::max<size_t>(1, o / 4), std::max<size_t>(1, o / 8),
                          size_t(1)})
            for (size_t nr : {v, std::max<size_t>(1, v / 8), size_t(16)})
                outfile->Printf("PROBE ri_batch nleft=%zu nright=%zu mo_ints_mib=%zu deriv_mib=%zu\n", nl, nr,
                                mib(ri.mo_ints_scratch(nl, nr)), mib(ri.mo_deriv_scratch(nl, nr)));
    }
    {
        CuestDFPlan jk(basisset_, jkfit, 1.0, "TRUE", pair_threshold(options_), tol);
        outfile->Printf("PROBE jk stored_mib=%zu mo_ints_ao_mib=%zu deriv_mib=%zu\n", mib(jk.stored_bytes()),
                        mib(jk.mo_ints_scratch(1, nso)), mib(jk.mo_deriv_scratch(1, nmo)));
    }
}

double RDFMP2cuEST::compute_energy() {
    print_header();
    if (options_.get_bool("CUEST_DFMP2_PROBE_MEMORY")) {
        probe_memory();
        return 0.0;
    }
    if (Caocc_->colspi()[0] == 0 || Cavir_->colspi()[0] == 0) return DFMP2::compute_energy();
    timer_on("DFMP2 Singles");
    form_singles();
    timer_off("DFMP2 Singles");
    build_ri_plan();
    timer_on("DFMP2 cuEST Energy");
    occupied_pass(false);
    timer_off("DFMP2 cuEST Energy");
    ri_plan_.reset();
    print_energies();
    print_phases();
    energy_ = variables_["MP2 TOTAL ENERGY"];
    return variables_["MP2 TOTAL ENERGY"];
}

SharedMatrix RDFMP2cuEST::compute_gradient() {
    print_header();
    if (Caocc_->colspi()[0] == 0) throw PSIEXCEPTION("There are no occupied orbitals with alpha spin.");
    if (Cavir_->colspi()[0] == 0) throw PSIEXCEPTION("There are no virtual orbitals with alpha spin.");

    timer_on("DFMP2 Singles");
    form_singles();
    timer_off("DFMP2 Singles");

    build_ri_plan();
    timer_on("DFMP2 cuEST occupied pass");
    occupied_pass(true);
    timer_off("DFMP2 cuEST occupied pass");
    timer_on("DFMP2 cuEST virtual pass");
    auto Pij = virtual_pass();
    timer_off("DFMP2 cuEST virtual pass");
    ri_plan_.reset();
    const size_t o = Caocc_->colspi()[0];
    psio_->open(PSIF_DFMP2_AIA, PSIO_OPEN_OLD);
    psio_->write_entry(PSIF_DFMP2_AIA, "P_ij", (char*)Pij->get_pointer(), sizeof(double) * o * o);
    psio_->close(PSIF_DFMP2_AIA, 1);

    phase_s_["p_w_z"] += timed([&] {
        timer_on("DFMP2 P");
        form_P();
        timer_off("DFMP2 P");
        timer_on("DFMP2 W");
        form_W();
        timer_off("DFMP2 W");
        timer_on("DFMP2 Z");
        form_Z();
        timer_off("DFMP2 Z");
    });

    if (options_.get_bool("ONEPDM")) {
        print_energies();
        energy_ = variables_["MP2 TOTAL ENERGY"];
        return std::make_shared<Matrix>("nullptr", 0, 0);
    }

    timer_on("DFMP2 grad");
    form_gradient();
    timer_off("DFMP2 grad");

    print_energies();
    energy_ = variables_["MP2 TOTAL ENERGY"];
    gradients_["Total"]->symmetrize_gradient(molecule_);
    print_gradients();
    print_phases();
    return gradients_["Total"];
}

void RDFMP2cuEST::form_gradient() {
    const int nso = basisset_->nbf();
    const int nfocc = Cfocc_->colspi()[0];
    const int naocc = Caocc_->colspi()[0];
    const int navir = Cavir_->colspi()[0];
    const int nfvir = Cfvir_->colspi()[0];
    const int nmo = nfocc + naocc + navir + nfvir;
    const int nocc = nfocc + naocc;

    auto W = std::make_shared<Matrix>("W", nmo, nmo);
    auto P2 = std::make_shared<Matrix>("P_pq", nmo, nmo);
    psio_->open(PSIF_DFMP2_AIA, 1);
    psio_->read_entry(PSIF_DFMP2_AIA, "P_pq", (char*)P2->get_pointer(), sizeof(double) * nmo * nmo);
    psio_->read_entry(PSIF_DFMP2_AIA, "W", (char*)W->get_pointer(), sizeof(double) * nmo * nmo);
    psio_->close(PSIF_DFMP2_AIA, 1);

    auto Cocc = reference_wavefunction_->Ca_subset("AO", "OCC");
    auto C = reference_wavefunction_->Ca_subset("AO", "ALL");
    auto eps = reference_wavefunction_->epsilon_a_subset("AO", "ALL");

    // Dress for SCF: P += reference, W += the HF energy-weighted density; PF = 2 P^(2) + reference.
    auto P2F = P2->clone();
    P2F->scale(2.0);
    W->scale(-1.0);
    for (int i = 0; i < nocc; i++) {
        W->add(i, i, 2.0 * eps->get(i));
        P2->add(i, i, 2.0);
        P2F->add(i, i, 2.0);
    }
    auto PAO = linalg::triplet(C, P2, C, false, false, true);
    auto PFAO = linalg::triplet(C, P2F, C, false, false, true);
    auto WAO = linalg::triplet(C, W, C, false, false, true);
    auto D = linalg::doublet(Cocc, Cocc, false, true);
    D->scale(2.0);

    const int natom = molecule_->natom();
    auto mints = std::make_shared<MintsHelper>(basisset_, options_);

    gradients_["Nuclear"] = SharedMatrix(molecule_->nuclear_repulsion_energy_deriv1(dipole_field_strength_).clone());
    gradients_["Nuclear"]->set_name("Nuclear Gradient");
    phase_s_["grad_1e"] += timed([&] {
        timer_on("Grad: V T Perturb");
        gradients_["Core"] = mints->core_hamiltonian_grad(PAO);
        timer_off("Grad: V T Perturb");
        if (external_pot_) gradients_["External Potential"] = external_pot_->computePotentialGradients(basisset_, PAO);
        timer_on("Grad: S");
        gradients_["Overlap"] = mints->overlap_grad(WAO);
        gradients_["Overlap"]->scale(-1.0);
        timer_off("Grad: S");
    });

    // Separable two-electron terms in the SCF fitting basis:
    //   E_J = 1/2 sum D_mn PF_ls (mn|ls),  E_K = -1/4 sum D_ml PF_ns (mn|ls) = -1/2 sum_i,pq (ip|iq) PF_pq.
    timer_on("Grad: JK");
    auto jkfit = get_basisset("DF_BASIS_SCF");
    gradients_["Exchange"] = std::make_shared<Matrix>("Exchange Gradient", natom, 3);
    gradients_["Coulomb"] = std::make_shared<Matrix>("Coulomb Gradient", natom, 3);
    const bool grid_k = options_.get_str("SCF_TYPE") == "DFDIRJ+COSX";
    if (grid_k) phase_s_["grad_sep_K"] += timed([&] {
        // Grid-K reference: the exchange form is symmetric bilinear, so B(D, PF) = 1/4 [E(D+PF) - E(D-PF)].
        auto jk = JK::build_JK(basisset_, jkfit, options_, false, memory_ / 8);
        auto gk = std::dynamic_pointer_cast<cuESTGridKJK>(jk);
        if (!gk) throw PSIEXCEPTION("cuEST DF-MP2: SCF_TYPE DFDIRJ+COSX needs the cuEST Grid-K JK object.");
        gk->set_do_K(true);
        gk->initialize();
        gk->set_COSX_grid("Final");
        auto Dp = D->clone();
        Dp->add(PFAO);
        auto Dm = D->clone();
        Dm->subtract(PFAO);
        gradients_["Exchange"]->add(gk->exchange_gradient({Dp, Dm}, {-1.0 / 16.0, 1.0 / 16.0}));
    });
    if (!grid_k) phase_s_["grad_sep_K"] += timed([&] {
        set_math_mode(options_);  // the CPHF JK object may have changed the handle's mode
        CuestDFPlan plan(basisset_, jkfit, 1.0, options_.get_str("CUEST_DF_INTEGRAL_DIRECT"), pair_threshold(options_),
                         options_.get_double("DF_FITTING_CONDITION"),
                         options_.get_int("CUEST_DFMP2_EMULATION_BITS"));
        const size_t Q = plan.naux;
        DeviceBuffer dCo = upload(transposed(*Cocc));
        DeviceBuffer dC = upload(transposed(*C));
        // Folding -1/2 PF into the right coefficients makes the MO transform return gamma directly.
        auto CP = linalg::doublet(C, P2F);
        CP->scale(-0.5);
        DeviceBuffer dCP = upload(transposed(*CP));
        const size_t budget = device_budget();
        auto bytes = [&](size_t n) -> size_t {
            return 8 * Q * n * nmo + std::max(plan.mo_ints_scratch(n, nmo), plan.mo_deriv_scratch(n, nmo));
        };
        const size_t nI = fit_rows(block_cap(options_, nocc), budget, bytes);
        DeviceBuffer G(Q * nI * nmo);
        for (const auto& [i0, ni] : blocks(nocc, nI)) {
            plan.mo_ints(ni, dCo.get() + i0 * nso, nmo, dCP.get(), G.get());
            plan.mo_deriv(ni, dCo.get() + i0 * nso, nmo, dC.get(), G.get(), *gradients_["Exchange"]);
        }
    });
    phase_s_["grad_sep_J"] += timed([&] {
        CuestDFPlan plan(basisset_, jkfit, 0.0, "TRUE", pair_threshold(options_),
                         options_.get_double("DF_FITTING_CONDITION"),
                         options_.get_int("CUEST_DFMP2_EMULATION_BITS"));
        auto Dp = D->clone();
        Dp->add(PFAO);
        auto Dm = D->clone();
        Dm->subtract(PFAO);
        DeviceBuffer dD(size_t(nso) * nso);
        dD.upload(*Dp);
        plan.coulomb_deriv(0.125, dD.get(), *gradients_["Coulomb"]);
        dD.upload(*Dm);
        plan.coulomb_deriv(-0.125, dD.get(), *gradients_["Coulomb"]);
    });
    timer_off("Grad: JK");

    std::vector<std::string> terms = {"Nuclear", "Core",     "External Potential", "Overlap",
                                      "Coulomb", "Exchange", "Correlation"};
    auto total = std::make_shared<Matrix>("Total Gradient", natom, 3);
    for (const auto& t : terms)
        if (gradients_.count(t)) total->add(gradients_[t]);
    gradients_["Total"] = total;
}

void RDFMP2cuEST::print_phases() const {
    outfile->Printf("\n  ==> cuEST DF-MP2 phase timings (s) <==\n\n");
    for (const auto& [k, s] : phase_s_) outfile->Printf("    %-16s %12.3f\n", k.c_str(), s);
    outfile->Printf("\n");
}

}  // namespace dfmp2
}  // namespace psi

#endif  // USING_cuEST
