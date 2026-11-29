import numpy as np
import psi4
import pytest

from addons import uusing
from test_cuest_onee_deriv import _core_guess_densities, _geoms

pytestmark = [pytest.mark.psi, pytest.mark.api]

_origin = [0.3, -0.2, 0.5]


def _both(name, basis_name, fn):
    """fn(mints, D, W) evaluated with libint, then with cuEST, on the same basis and densities."""
    psi4.core.clean()
    psi4.core.clean_options()
    mol = psi4.geometry(_geoms[name])
    # Matched screening: cuEST prunes its pair list at INTS_TOLERANCE, libint does not.
    psi4.set_options({"basis": basis_name, "use_cuest": False, "ints_tolerance": 1.0e-16})
    basis = psi4.core.BasisSet.build(mol, "ORBITAL", basis_name)
    mints = psi4.core.MintsHelper(basis)
    nelec = round(sum(mol.Z(i) for i in range(mol.natom())))
    D, W = _core_guess_densities(mints, nelec // 2)
    ref = fn(mints, D, W)
    psi4.set_options({"use_cuest": True})
    got = fn(psi4.core.MintsHelper(basis), D, W)
    return ref, got


def _check(ref, got, label, atol=1.0e-10):
    ref = [np.asarray(r) for r in ref]
    got = [np.asarray(g) for g in got]
    assert len(ref) == len(got)
    for k, (r, g) in enumerate(zip(ref, got)):
        err = np.abs(g - r).max()
        print(f"{label}[{k}]: max|cuEST - libint| = {err:.3e}, max|libint| = {np.abs(r).max():.3e}")
        np.testing.assert_allclose(g, r, atol=atol, rtol=0.0, err_msg=f"{label}[{k}]")


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.parametrize("name", ["water", "benzene"])
@pytest.mark.parametrize("family", ["dipole", "quadrupole", "multipoles", "nabla", "angular_momentum",
                                    "multipole_grad"])
def test_cuest_one_electron_property_integrals_match_libint(name, family):
    calls = {
        "dipole": lambda m, D, W: [x.np for x in m.ao_dipole()],
        "quadrupole": lambda m, D, W: [x.np for x in m.ao_quadrupole()],
        "multipoles": lambda m, D, W: [x.np for x in m.ao_multipoles(3, _origin)],
        "nabla": lambda m, D, W: [x.np for x in m.ao_nabla()],
        "angular_momentum": lambda m, D, W: [x.np for x in m.ao_angular_momentum()],
        "multipole_grad": lambda m, D, W: [m.multipole_grad(D, 2, _origin).np],
    }
    ref, got = _both(name, "def2-tzvppd", calls[family])
    _check(ref, got, f"{name} {family}")


def _deriv2_contraction(mints, natom, kind, M):
    H = np.zeros((3 * natom, 3 * natom))
    for a in range(natom):
        for b in range(natom):
            mats = mints.ao_oei_deriv2(kind, a, b)
            H[3 * a:3 * a + 3, 3 * b:3 * b + 3] = np.array([np.vdot(M, x.np) for x in mats]).reshape(3, 3)
    return H


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.parametrize("name,basis_name", [("water", "def2-tzvppd"), ("benzene", "cc-pvdz")])
def test_cuest_hessian_skeletons_match_libint(name, basis_name):
    natom = psi4.geometry(_geoms[name]).natom()

    def calls(m, D, W):
        if psi4.core.get_global_option("USE_CUEST"):
            return [m.overlap_hessian_skeleton_cuest(W).np, m.kinetic_hessian_skeleton_cuest(D).np]
        return [_deriv2_contraction(m, natom, "OVERLAP", W.np), _deriv2_contraction(m, natom, "KINETIC", D.np)]

    ref, got = _both(name, basis_name, calls)
    _check(ref, got, f"{name} S,T skeleton")


@uusing("cuest")
@uusing("cuda_cc8")
def test_cuest_scf_multipole_properties_match_cpu():
    def props(use_cuest):
        psi4.core.clean()
        psi4.core.clean_options()
        mol = psi4.geometry(_geoms["water"])
        psi4.set_options({"basis": "def2-tzvppd", "scf_type": "df", "use_cuest": use_cuest,
                          "e_convergence": 10, "d_convergence": 10, "scf_properties": ["multipole(3)"]})
        psi4.energy("hf", molecule=mol)
        return [np.asarray(psi4.variable(k)) for k in
                ("SCF DIPOLE", "SCF QUADRUPOLE", "SCF OCTUPOLE")]

    _check(props(False), props(True), "SCF multipoles", atol=1.0e-6)


@uusing("cuest")
@uusing("cuda_cc8")
def test_cuest_hf_hessian_matches_cpu():
    """Only the one-electron S and T skeleton terms differ between the two runs."""
    def hess(use_cuest):
        psi4.core.clean()
        psi4.core.clean_options()
        mol = psi4.geometry(_geoms["water"])
        psi4.set_options({"basis": "cc-pvdz", "scf_type": "pk", "use_cuest": use_cuest,
                          "e_convergence": 10, "d_convergence": 10})
        return psi4.hessian("hf", molecule=mol).np

    _check([hess(False)], [hess(True)], "HF Hessian", atol=1.0e-7)


_iodomethane = """
    0 1
    C   0.000000   0.000000  -1.810000
    I   0.000000   0.000000   0.330000
    H   1.030000   0.000000  -2.170000
    H  -0.515000   0.892000  -2.170000
    H  -0.515000  -0.892000  -2.170000
    symmetry c1
    no_com
    no_reorient
"""


@uusing("cuest")
@uusing("cuda_cc8")
@uusing("ecpint")
def test_cuest_ecp_integrals_match_libecpint():
    _geoms["iodomethane"] = _iodomethane
    ref, got = _both("iodomethane", "def2-tzvpp",
                     lambda m, D, W: [m.ao_ecp().np, m.effective_core_potential_grad(D).np])
    _check(ref, got, "CH3I ECP")
