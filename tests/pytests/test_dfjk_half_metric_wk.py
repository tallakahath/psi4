"""Regression tests for two-tensor half-metric (J^{-1/2}) wK in MemDFJK and DiskDFJK."""

import numpy as np
import pytest
import psi4
from utils import *

pytestmark = [pytest.mark.psi, pytest.mark.api]


@pytest.fixture(scope="module")
def _ill_conditioned_ref():
    mol = psi4.geometry("0 1\nH 0 0 0\nH 0 0 0.74\n@H 0 0 0.37\n@H 0 0.37 0.37\nsymmetry c1\nunits angstrom")
    basis = psi4.core.BasisSet.build(mol, "ORBITAL", "d-aug-cc-pvdz")
    aux = psi4.core.BasisSet.build(mol, "DF_BASIS_SCF", "aug-cc-pvdz-jkfit")
    zero = psi4.core.BasisSet.zero_ao_basis_set()
    mints = psi4.core.MintsHelper(basis)

    evS, vecS = np.linalg.eigh(mints.ao_overlap().np)
    keepS = evS > 1e-7
    X_S = vecS[:, keepS] / np.sqrt(evS[keepS])
    _, U = np.linalg.eigh(X_S.T @ (mints.ao_kinetic().np + mints.ao_potential().np) @ X_S)
    C = X_S @ U[:, :1]

    evV, vecV = np.linalg.eigh(mints.ao_eri(aux, zero, aux, zero).np.squeeze())
    keepV = evV > 1e-10 * evV[-1]
    assert evV[-1] / evV[keepV][0] > 1e8 and evS[keepS][0] < 1e-6

    naux, nbf = aux.nbf(), basis.nbf()
    omega = 0.3
    I = mints.ao_eri(aux, zero, basis, basis).np.reshape(naux, nbf, nbf)
    W = mints.ao_erf_eri(omega, psi4.core.IntegralFactory(aux, zero, basis, basis)).np.reshape(naux, nbf, nbf)

    q_ref = vecV[:, keepV] @ ((vecV[:, keepV].T @ (I.reshape(naux, -1) @ (C @ C.T).ravel())) / evV[keepV])
    J_ref = (I.reshape(naux, -1).T @ q_ref).reshape(nbf, nbf)
    I_eig = np.einsum("qk,qmi->kmi", vecV[:, keepV], np.einsum("qmn,ni->qmi", I, C))
    W_eig = np.einsum("qk,qmi->kmi", vecV[:, keepV], np.einsum("qmn,ni->qmi", W, C))
    wK_ref = np.einsum("k,kmi,kni->mn", 1.0 / evV[keepV], I_eig, W_eig)
    wK_ref = 0.5 * (wK_ref + wK_ref.T)
    return basis, aux, psi4.core.Matrix.from_array(C), X_S, J_ref, wK_ref, omega


@pytest.mark.parametrize("jk_type,subtype", [
    ("MEM_DF", "AUTO"),
    ("DISK_DF", "INCORE"),
    ("DISK_DF", "OUT_OF_CORE"),
])
def test_dfjk_half_metric_ill_conditioned(_ill_conditioned_ref, jk_type, subtype):
    """Half-metric (J^{-1/2}) wK avoids V^+ ill-conditioning loss on diffuse bases."""
    basis, aux, C_mat, X_S, J_ref, wK_ref, omega = _ill_conditioned_ref
    psi4.core.clean_options()
    psi4.set_options({"SCF_SUBTYPE": subtype})
    jk = psi4.core.JK.build(basis, aux=aux, jk_type=jk_type)
    jk.set_do_wK(True)
    if jk_type == "MEM_DF":
        jk.set_wcombine(False)
    jk.set_omega(omega)
    jk.initialize()
    jk.C_left_add(C_mat)
    jk.compute()
    j_got = jk.J()[0].np.copy()
    wk_got = jk.wK()[0].np.copy()
    jk.finalize()

    assert np.abs(j_got - J_ref).max() < 1e-10
    assert np.abs(np.linalg.eigvalsh(X_S.T @ (2.0 * (j_got - J_ref)) @ X_S)).max() < 1e-5
    assert np.abs(wk_got - wK_ref).max() < 1e-10


@pytest.mark.parametrize("subtype", ["INCORE", "OUT_OF_CORE"])
def test_diskdf_half_metric_wk_save_load_and_omega_rebuild(subtype):
    """DiskDFJK SAVE/LOAD reuses half-metric wK on matching omega and rebuilds on changed omega."""
    mol = psi4.geometry("O\nH 1 1.00\nH 1 1.00 2 103.1\nsymmetry c1")
    basis = psi4.core.BasisSet.build(mol, "ORBITAL", "cc-pvdz")
    aux = psi4.core.BasisSet.build(mol, "DF_BASIS_SCF", "cc-pvdz-jkfit")
    c_mat = psi4.core.Matrix.from_array(np.random.default_rng(7).normal(size=(basis.nbf(), 5)) / 5.0)

    def _run(st, io_mode, om):
        psi4.core.clean_options()
        psi4.set_options({"SCF_SUBTYPE": st, "DF_INTS_IO": io_mode})
        jk = psi4.core.JK.build(basis, aux=aux, jk_type="DISK_DF")
        jk.set_do_wK(True)
        jk.set_omega(om)
        jk.initialize()
        jk.C_left_add(c_mat)
        jk.compute()
        out = (jk.J()[0].np.copy(), jk.wK()[0].np.copy())
        jk.finalize()
        return out

    j0, wk0 = _run(subtype, "SAVE", 0.3)
    j1, wk1 = _run(subtype, "LOAD", 0.3)
    assert compare_arrays(j0, j1, 13, f"DiskDFJK LOAD J ({subtype})")
    assert compare_arrays(wk0, wk1, 13, f"DiskDFJK LOAD wK ({subtype})")
    j2, wk2 = _run(subtype, "LOAD", 0.5)
    jref, wkref = _run("INCORE", "NONE", 0.5)
    assert compare_arrays(j2, jref, 12, f"DiskDFJK rebuild J ({subtype})")
    assert compare_arrays(wk2, wkref, 12, f"DiskDFJK rebuild wK ({subtype})")
