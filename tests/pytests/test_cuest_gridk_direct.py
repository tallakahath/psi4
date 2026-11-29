import numpy as np
import psi4
import pytest

from addons import uusing

pytestmark = [pytest.mark.psi, pytest.mark.api]

_WATER = """
0 1
O
H 1 0.9584
H 1 0.9584 2 104.5
symmetry c1
no_reorient
no_com
"""

_OH = """
0 2
O
H 1 0.97
symmetry c1
no_reorient
no_com
"""

_BASE = {
    "basis": "def2-svp",
    "df_basis_scf": "def2-universal-jkfit",
    "dft_nuclear_scheme": "stratmann",
    "e_convergence": 10,
    "d_convergence": 9,
    "maxiter": 100,
}


def _gradient(method, geom, options):
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.set_options({**_BASE, **options})
    mol = psi4.geometry(geom)
    grad, wfn = psi4.gradient(method, molecule=mol, return_wfn=True)
    return wfn.energy(), np.asarray(grad), wfn


@pytest.mark.quick
@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.parametrize("reference,method,geom,atol_e,atol_g", [
    pytest.param("rhf", "hf", _WATER, 1.0e-8, 1.0e-7, id="rhf_hf"),
    pytest.param("uhf", "hf", _OH, 1.0e-8, 1.0e-7, id="uhf_hf"),
    # DFT tolerances cover the XC quadrature; the CPU XC gradient omits grid-weight derivatives.
    pytest.param("rks", "wb97x", _WATER, 1.0e-5, 5.0e-5, id="rks_wb97x"),
    pytest.param("uks", "b3lyp", _OH, 1.0e-5, 5.0e-5, id="uks_b3lyp"),
])
def test_cuest_direct_matches_cpu_direct(reference, method, geom, atol_e, atol_g):
    """USE_CUEST with SCF_TYPE DIRECT builds exact four-center J/K and gradients on the GPU."""
    opts = {"scf_type": "direct", "reference": reference}
    e_cpu, g_cpu, _ = _gradient(method, geom, {**opts, "use_cuest": False})
    e_gpu, g_gpu, wfn = _gradient(method, geom, {**opts, "use_cuest": True, "cuest_mixed_precision": "disabled"})
    assert wfn.jk().name() == "cuESTDirectJK"
    assert psi4.compare_values(e_cpu, e_gpu, atol=atol_e, label=f"{method} direct energy")
    assert psi4.compare_values(g_cpu, g_gpu, atol=atol_g, label=f"{method} direct gradient")


@pytest.mark.quick
@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.parametrize("reference,method,geom", [
    pytest.param("rhf", "hf", _WATER, id="rhf_hf"),
    pytest.param("uhf", "hf", _OH, id="uhf_hf"),
    pytest.param("rks", "wb97x", _WATER, id="rks_wb97x"),
])
@pytest.mark.parametrize("fitting", [True, False], ids=["fit", "nofit"])
def test_cuest_gridk_close_to_dfk(reference, method, geom, fitting):
    """SCF_TYPE DFDIRJ+COSX under USE_CUEST runs Grid-K exchange with analytic gradients."""
    common = {"reference": reference, "use_cuest": True, "cuest_mixed_precision": "disabled"}
    e_df, g_df, _ = _gradient(method, geom, {**common, "scf_type": "df"})
    e_gk, g_gk, wfn = _gradient(method, geom, {
        **common,
        "scf_type": "dfdirj+cosx",
        "cosx_radial_points_final": 75,
        "cosx_spherical_points_final": 302,
        "cosx_maxiter_final": -1,
        "cosx_overlap_fitting": fitting,
    })
    assert wfn.jk().name() == "cuESTGridKJK"
    # Grid-K quadrature error against DF-K; a lost alpha/beta or sign is O(0.1) or more.
    assert psi4.compare_values(e_df, e_gk, atol=1.0e-4, label=f"{method} Grid-K vs DF-K energy")
    assert psi4.compare_values(g_df, g_gk, atol=1.0e-3, label=f"{method} Grid-K vs DF-K gradient")
