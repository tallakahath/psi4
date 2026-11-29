import numpy as np
import psi4
import pytest

from addons import uusing

pytestmark = [pytest.mark.psi, pytest.mark.api]

# methylamine, bohr
_symbols = ["N", "C", "H", "H", "H", "H", "H"]
_xyz = np.array([
    [-1.2443656662, 1.5116296128, 1.1401094834],
    [1.2072325506, 0.2976885350, 0.9288948097],
    [2.1975245576, 0.3690634856, 2.7411987245],
    [2.3661826021, 1.2428916800, -0.4976593391],
    [0.9782544525, -1.6841238010, 0.3901528276],
    [-2.1240520112, 1.4799955998, -0.5728893307],
    [-1.0022350753, 3.3701184308, 1.5836092757],
])

_options = {
    "scf_type": "df",
    "basis": "def2-svp",
    "df_basis_scf": "def2-universal-jkfit",
    "dft_nuclear_scheme": "stratmann",
    "dft_radial_points": 75,
    "dft_spherical_points": 302,
    "e_convergence": 10,
    "d_convergence": 10,
    "cuest_mixed_precision": False,
}

_cases = [
    pytest.param("0 1", "b3lyp", {}, id="rks_b3lyp"),
    pytest.param("0 1", "b97m-v", {}, id="rks_b97m-v"),
    # cuESTJK needs a spherical auxiliary basis, which psi4 does not pair with a Cartesian one
    pytest.param("0 1",
                 "b3lyp", {
                     "basis": "6-31g*",
                     "scf_type": "direct",
                     "df_scf_guess": False
                 },
                 id="rks_b3lyp_cartesian"),
    pytest.param("1 2", "b3lyp", {"reference": "uks"}, id="uks_b3lyp"),
]


def _rotation(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    return q * np.linalg.det(q)


def _run(driver, charge_mult, method, xyz, use_cuest, extra):
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.set_options({**_options, **extra, "use_cuest": use_cuest})
    lines = [f"{s} {x:.10f} {y:.10f} {z:.10f}" for s, (x, y, z) in zip(_symbols, xyz)]
    mol = psi4.geometry("\n".join([charge_mult, *lines, "units bohr", "symmetry c1", "no_reorient", "no_com"]))
    ret, wfn = driver(method, molecule=mol, return_wfn=True)
    return wfn.energy(), np.asarray(ret)


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.parametrize("charge_mult,method,extra", _cases)
def test_cuest_grid_rigid_rotation(charge_mult, method, extra):
    """cuEST energies are invariant and gradients covariant under rigid rotation."""
    e0, g0 = _run(psi4.gradient, charge_mult, method, _xyz, True, extra)
    for seed in (1, 2):
        R = _rotation(seed)
        e, g = _run(psi4.gradient, charge_mult, method, _xyz @ R.T, True, extra)
        assert abs(e - e0) < 1.0e-8
        assert np.abs(g - g0 @ R.T).max() < 1.0e-8


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.parametrize("charge_mult,method,extra", _cases)
def test_cuest_grid_rotated_matches_cpu(charge_mult, method, extra):
    """At an arbitrary orientation, the cuEST energy matches CPU psi4 on the same grid."""
    xyz = _xyz @ _rotation(3).T
    e_gpu, _ = _run(psi4.energy, charge_mult, method, xyz, True, extra)
    e_cpu, _ = _run(psi4.energy, charge_mult, method, xyz, False, extra)
    assert abs(e_gpu - e_cpu) < 1.0e-8
