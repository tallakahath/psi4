import numpy as np
import psi4
import pytest

from addons import uusing
from psi4.driver.procrouting.response.scf_response import tdscf_excitations

pytestmark = [pytest.mark.psi, pytest.mark.api]

_water = """
0 1
O   0.000000000   0.000000000   0.117300000
H   0.000000000   0.757200000  -0.469200000
H   0.000000000  -0.757200000  -0.469200000
symmetry c1
no_reorient
no_com
"""

_options = {
    "basis": "def2-svp",
    "scf_type": "df",
    "dft_nuclear_scheme": "stratmann",
    "dft_radial_points": 75,
    "dft_spherical_points": 302,
    "e_convergence": 1e-10,
    "d_convergence": 1e-10,
    "cuest_mixed_precision": "disabled",
}


def _setup(**extra):
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.set_options({**_options, **extra})
    return psi4.geometry(_water)


@uusing("cuest")
@uusing("cuda_cc8")
def test_cuest_xc_device_matches_host_gradient():
    """CUDA LibXC and host LibXC give the same cuEST gradient; without CUDA LibXC both are host."""
    grads = {}
    for device in (True, False):
        mol = _setup(use_cuest=True, cuest_xc_device=device)
        grads[device] = np.asarray(psi4.gradient("wb97m-d3bj", molecule=mol))
    np.testing.assert_allclose(grads[True], grads[False], atol=1e-9)


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.parametrize("functional", ["svwn", "pbe0"])
def test_cuest_vx_matches_cpu(functional):
    rng = np.random.default_rng(3)
    vx = {}
    for use_cuest in (True, False):
        _, wfn = psi4.energy(functional, molecule=_setup(use_cuest=use_cuest), return_wfn=True)
        nbf = wfn.basisset().nbf()
        a = rng.standard_normal((nbf, nbf)) * 0.01 if use_cuest else a
        ret = psi4.core.Matrix(nbf, nbf)
        try:
            wfn.V_potential().compute_Vx([psi4.core.Matrix.from_array(a)], [ret])
        except RuntimeError as e:
            if "has no cuEST implementation" in str(e):
                pytest.skip("cuEST Vx needs a CUDA-enabled LibXC")
            raise
        vx[use_cuest] = ret.np.copy()
    np.testing.assert_allclose(vx[True], vx[False], atol=1e-10)


@uusing("cuest")
@uusing("cuda_cc8")
def test_cuest_xc_reference_agrees():
    mol = _setup(use_cuest=True, cuest_xc_reference=True)
    _, wfn = psi4.gradient("pbe0", molecule=mol, return_wfn=True)
    q = wfn.V_potential().quadrature_values()
    assert abs(q["CUEST REFERENCE FUNCTIONAL"] - q["FUNCTIONAL"]) < 1e-10
    assert q["CUEST REFERENCE MAX DV"] < 1e-10
    assert q["CUEST REFERENCE MAX DG"] < 1e-10


@uusing("cuest")
@uusing("cuda_cc8")
def test_cuest_tdscf_pure_functional_matches_cpu():
    """A pure functional needs no exchange, so cuEST TDDFT runs through compute_Vx."""
    excitations = {}
    for use_cuest in (True, False):
        _, wfn = psi4.energy("pbe", molecule=_setup(use_cuest=use_cuest, save_jk=True), return_wfn=True)
        try:
            res = tdscf_excitations(wfn, states=3, triplets="none")
        except RuntimeError as e:
            if "has no cuEST implementation" in str(e):
                pytest.skip("cuEST Vx needs a CUDA-enabled LibXC")
            raise
        excitations[use_cuest] = np.array([r["EXCITATION ENERGY"] for r in res])
    np.testing.assert_allclose(excitations[True], excitations[False], atol=1e-6)


def _skip_without_cuda_libxc(e):
    if "has no cuEST implementation" in str(e):
        pytest.skip("cuEST Vx needs a CUDA-enabled LibXC")
    raise e


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.parametrize("functional,atol", [
    ("b3lyp", 1e-6),
    # cuEST and psi4 fit the long-range exchange operator differently (see test_cuest_range_separated)
    ("wb97x", 1e-4),
])
def test_cuest_tdscf_hybrid_matches_cpu(functional, atol):
    """Hybrid TDDFT needs DF exchange of nonsymmetric densities."""
    excitations = {}
    for use_cuest in (True, False):
        _, wfn = psi4.energy(functional, molecule=_setup(use_cuest=use_cuest, save_jk=True), return_wfn=True)
        try:
            res = tdscf_excitations(wfn, states=4, triplets="none")
        except RuntimeError as e:
            _skip_without_cuda_libxc(e)
        excitations[use_cuest] = np.array([r["EXCITATION ENERGY"] for r in res])
    np.testing.assert_allclose(excitations[True], excitations[False], atol=atol)


@uusing("cuest")
@uusing("cuda_cc8")
def test_cuest_polarizability_hybrid_matches_cpu():
    alpha = {}
    for use_cuest in (True, False):
        mol = _setup(use_cuest=use_cuest, save_jk=True)
        try:
            psi4.properties("b3lyp", properties=["DIPOLE_POLARIZABILITIES"], molecule=mol)
        except RuntimeError as e:
            _skip_without_cuda_libxc(e)
        alpha[use_cuest] = np.array([psi4.variable(f"DIPOLE POLARIZABILITY {c}") for c in ("XX", "YY", "ZZ")])
    np.testing.assert_allclose(alpha[True], alpha[False], atol=1e-6)
