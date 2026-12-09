"""Regression tests for independent DFHelper, JK, DiskDFJK, and SAPT(DFT) bugfixes."""

import numpy as np
import pytest
import psi4
from utils import *

pytestmark = [pytest.mark.psi, pytest.mark.api]


def _make_water(symmetry="c1"):
    return psi4.geometry(f"O\nH 1 1.00\nH 1 1.00 2 103.1\nsymmetry {symmetry}")


def test_dfhelper_hold_met_preserves_metric():
    """DFHelper::metric_prep_core clones metrics_[1.0] so hold_met(True) matches hold_met(False)."""
    mol = _make_water("c1")
    basis = psi4.core.BasisSet.build(mol, "ORBITAL", "cc-pvdz")
    aux = psi4.core.BasisSet.build(mol, "DF_BASIS_SCF", "cc-pvdz-jkfit")
    c_mat = psi4.core.Matrix.from_array(np.random.default_rng(2279).normal(size=(basis.nbf(), 5)) / 5.0)

    res = {}
    for hold_met in (False, True):
        jk = psi4.core.JK.build(basis, aux=aux, jk_type="MEM_DF")
        jk.set_do_wK(True)
        jk.set_wcombine(False)
        jk.set_omega(0.3)
        jk.dfh().hold_met(hold_met)
        jk.initialize()
        jk.C_left_add(c_mat)
        jk.compute()
        res[hold_met] = (jk.J()[0].np.copy(), jk.K()[0].np.copy(), jk.wK()[0].np.copy())
        jk.finalize()

    for idx, label in enumerate(("J", "K", "wK")):
        assert compare_arrays(res[False][idx], res[True][idx], 13, f"hold_met {label}")


def test_dfhelper_jk_blocking_overflow_raises():
    """Single Q-shell exceeding memory raises PSIEXCEPTION instead of infinite-looping."""
    mol = _make_water("c1")
    basis = psi4.core.BasisSet.build(mol, "ORBITAL", "cc-pvdz")
    aux = psi4.core.BasisSet.build(mol, "DF_BASIS_SCF", "cc-pvdz-jkfit")
    jk = psi4.core.JK.build(basis, aux=aux, jk_type="MEM_DF")
    jk.set_do_wK(True)
    jk.set_omega(0.3)
    jk.set_memory(jk.memory_estimate() + 100_000)
    jk.initialize()
    jk.C_left_add(psi4.core.Matrix(basis.nbf(), 50000))
    with pytest.raises(RuntimeError, match="not enough memory for JK blocking"):
        jk.compute()
    jk.finalize()


@pytest.mark.parametrize("symmetry", ["c1", "c2v"])
def test_jk_dynamic_do_wK_toggle(symmetry):
    """Toggling do_wK after initialize() reallocates wK cleanly and skips wK when False."""
    mol = _make_water(symmetry)
    basis = psi4.core.BasisSet.build(mol, "ORBITAL", "cc-pvdz")
    aux = psi4.core.BasisSet.build(mol, "DF_BASIS_SCF", "cc-pvdz-jkfit")
    psi4.core.clean_options()
    psi4.set_options({"basis": "cc-pvdz", "scf_type": "mem_df", "e_convergence": 1e-10, "d_convergence": 1e-10})
    _, wfn = psi4.energy("hf", molecule=mol, return_wfn=True)
    c_occ = wfn.Ca_subset("SO", "OCC")

    jk = psi4.core.JK.build(basis, aux=aux, jk_type="MEM_DF")
    jk.set_do_wK(True)
    jk.set_wcombine(False)
    jk.set_omega(0.3)
    jk.initialize()
    assert jk.get_do_wK() is True

    # Start with do_wK disabled (so wK_ is initially empty), then re-enable it.
    jk.set_do_wK(False)
    assert jk.get_do_wK() is False
    jk.C_left_add(c_occ)
    jk.compute()
    assert len(jk.wK()) == 0
    j_ref = [b.copy() for b in jk.J()[0].nph]
    k_ref = [b.copy() for b in jk.K()[0].nph]

    jk.set_do_wK(True)
    assert jk.get_do_wK() is True
    jk.compute()
    assert len(jk.wK()) == 1
    for h in range(len(j_ref)):
        assert compare_arrays(j_ref[h], jk.J()[0].nph[h], 13, f"toggle J ({symmetry})[{h}]")
        assert compare_arrays(k_ref[h], jk.K()[0].nph[h], 13, f"toggle K ({symmetry})[{h}]")
    jk.finalize()

    # Requesting wK on a JK initialized without wK tensors throws cleanly.
    jk_no_wk = psi4.core.JK.build(basis, aux=aux, jk_type="MEM_DF")
    jk_no_wk.set_do_wK(False)
    jk_no_wk.initialize()
    jk_no_wk.set_do_wK(True)
    jk_no_wk.C_left_add(c_occ)
    with pytest.raises(RuntimeError, match="initialized without wK tensors"):
        jk_no_wk.compute()
    jk_no_wk.finalize()


def test_diskdf_out_of_core_load():
    """DiskDFJK OUT_OF_CORE DF_INTS_IO=LOAD reuses saved wK integrals cleanly."""
    mol = _make_water("c1")
    basis = psi4.core.BasisSet.build(mol, "ORBITAL", "cc-pvdz")
    aux = psi4.core.BasisSet.build(mol, "DF_BASIS_SCF", "cc-pvdz-jkfit")
    c_mat = psi4.core.Matrix.from_array(np.random.default_rng(7).normal(size=(basis.nbf(), 5)) / 5.0)

    def _run(io_mode, omega):
        psi4.core.clean_options()
        psi4.set_options({"SCF_SUBTYPE": "OUT_OF_CORE", "DF_INTS_IO": io_mode})
        jk = psi4.core.JK.build(basis, aux=aux, jk_type="DISK_DF")
        jk.set_do_wK(True)
        jk.set_omega(omega)
        jk.initialize()
        jk.C_left_add(c_mat)
        jk.compute()
        out = (jk.J()[0].np.copy(), jk.wK()[0].np.copy())
        jk.finalize()
        return out

    j0, wk0 = _run("SAVE", 0.3)
    j1, wk1 = _run("LOAD", 0.3)
    assert compare_arrays(j0, j1, 13, "DiskDFJK OUT_OF_CORE LOAD J")
    assert compare_arrays(wk0, wk1, 13, "DiskDFJK OUT_OF_CORE LOAD wK")


def test_sapt_dft_lrc_skips_unused_wk():
    """SAPT(DFT) with an LRC functional runs cleanly while disabling unused wK in pure-J/K terms."""
    dimer = psi4.geometry("0 1\nHe 0 0 0\n--\n0 1\nHe 0 0 3.0\nunits angstrom\nsymmetry c1")
    psi4.core.clean_options()
    psi4.set_options({
        "basis": "aug-cc-pvdz", "scf_type": "mem_df", "sapt_dft_functional": "wb97x",
        "sapt_dft_grac_shift_a": 0.0, "sapt_dft_grac_shift_b": 0.0,
        "e_convergence": 1e-10, "d_convergence": 1e-10,
    })
    e_sapt = psi4.energy("sapt(dft)", molecule=dimer)
    assert np.isfinite(e_sapt) and abs(psi4.variable("SAPT EXCH ENERGY")) > 1e-6
