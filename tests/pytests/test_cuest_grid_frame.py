import numpy as np
import psi4
import pytest

from addons import uusing

pytestmark = [pytest.mark.psi, pytest.mark.api]

# cuEST grids are built in psi4's grid standard orientation, so cuEST energies are invariant
# under rigid rotation and gradients rotate with the molecule, as on the CPU.

_dimer = np.array([
    [-1.551007, -0.114520, 0.000000],
    [-1.934259, 0.762503, 0.000000],
    [-0.599677, 0.040712, 0.000000],
    [1.350625, 0.111469, 0.000000],
    [1.680398, -0.373741, -0.758561],
    [1.680398, -0.373741, 0.758561],
])
_symbols = ["O", "H", "H", "O", "H", "H"]

_options = {
    "basis": "def2-svp",
    "df_basis_scf": "def2-universal-jkfit",
    "dft_nuclear_scheme": "stratmann",
    "dft_radial_points": 75,
    "dft_spherical_points": 302,
    "e_convergence": 1e-10,
    "d_convergence": 1e-10,
    "cuest_mixed_precision": "disabled",
}


def _rotation(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    return q * np.linalg.det(q)


def _gradient(xyz, **extra):
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.set_options({**_options, **extra})
    lines = [f"{s} {x:.10f} {y:.10f} {z:.10f}" for s, (x, y, z) in zip(_symbols, xyz)]
    mol = psi4.geometry("\n".join(["0 1", *lines, "symmetry c1", "no_reorient", "no_com"]))
    g, wfn = psi4.gradient("b3lyp", molecule=mol, return_wfn=True)
    return wfn.energy(), np.asarray(g)


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.parametrize("scf_type", ["df", "dfdirj+cosx"])
def test_cuest_rigid_rotation_invariance(scf_type):
    e0, g0 = _gradient(_dimer, use_cuest=True, scf_type=scf_type)
    for seed in (1, 2):
        R = _rotation(seed)
        e, g = _gradient(_dimer @ R.T, use_cuest=True, scf_type=scf_type)
        assert abs(e - e0) < 1e-9
        np.testing.assert_allclose(g, g0 @ R.T, atol=1e-8)


@uusing("cuest")
@uusing("cuda_cc8")
def test_cuest_rotated_matches_cpu():
    xyz = _dimer @ _rotation(3).T
    e_gpu, g_gpu = _gradient(xyz, use_cuest=True, scf_type="df")
    e_cpu, g_cpu = _gradient(xyz, use_cuest=False, scf_type="df")
    assert abs(e_gpu - e_cpu) < 1e-7
    # the CPU XC gradient omits the grid-weight derivative that cuEST includes
    np.testing.assert_allclose(g_gpu, g_cpu, atol=1e-4)
