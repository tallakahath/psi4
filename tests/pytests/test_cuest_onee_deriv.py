import numpy as np
import psi4
import pytest

from addons import uusing

pytestmark = [pytest.mark.psi, pytest.mark.api]

_geoms = {
    "water": """
        0 1
        O   0.000000   0.000000   0.117790
        H   0.000000   0.755453  -0.471161
        H   0.000000  -0.755453  -0.471161
        symmetry c1
        no_com
        no_reorient
    """,
    "benzene": """
        0 1
        C   0.000000   1.396792   0.000000
        C   1.209657   0.698396   0.000000
        C   1.209657  -0.698396   0.000000
        C   0.000000  -1.396792   0.000000
        C  -1.209657  -0.698396   0.000000
        C  -1.209657   0.698396   0.000000
        H   0.000000   2.484212   0.000000
        H   2.151390   1.242106   0.000000
        H   2.151390  -1.242106   0.000000
        H   0.000000  -2.484212   0.000000
        H  -2.151390  -1.242106   0.000000
        H  -2.151390   1.242106   0.000000
        symmetry c1
        no_com
        no_reorient
    """,
}


def _core_guess_densities(mints, nocc):
    """Idempotent density and energy-weighted density from the core Hamiltonian."""
    S = mints.ao_overlap().np
    H = mints.ao_kinetic().np + mints.ao_potential().np
    s, U = np.linalg.eigh(S)
    X = U @ np.diag(s**-0.5) @ U.T
    eps, Cp = np.linalg.eigh(X @ H @ X)
    Cocc = (X @ Cp)[:, :nocc]
    D = Cocc @ Cocc.T
    W = (Cocc * eps[:nocc]) @ Cocc.T
    return psi4.core.Matrix.from_array(D), psi4.core.Matrix.from_array(W)


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.parametrize("name", ["water", "benzene"])
def test_cuest_one_electron_derivatives_match_libint(name):
    psi4.core.clean()
    psi4.core.clean_options()
    mol = psi4.geometry(_geoms[name])
    # cuEST screens its pair list at INTS_TOLERANCE and libint's derivative path does not;
    # tighten it so the comparison is kernel against kernel.
    psi4.set_options({"basis": "def2-tzvppd", "use_cuest": False, "ints_tolerance": 1.0e-14})
    basis = psi4.core.BasisSet.build(mol, "ORBITAL", "def2-tzvppd")
    mints = psi4.core.MintsHelper(basis)
    nelec = round(sum(mol.Z(i) for i in range(mol.natom()))) - mol.molecular_charge()
    D, W = _core_guess_densities(mints, nelec // 2)
    ref = {
        "overlap": mints.overlap_grad(W).np,
        "kinetic": mints.kinetic_grad(D).np,
        "potential": mints.potential_grad(D).np,
    }

    psi4.set_options({"use_cuest": True})
    gpu_mints = psi4.core.MintsHelper(basis)
    got = {
        "overlap": gpu_mints.overlap_grad(W).np,
        "kinetic": gpu_mints.kinetic_grad(D).np,
        "potential": gpu_mints.potential_grad(D).np,
    }
    for term in ref:
        err = np.abs(got[term] - ref[term]).max()
        print(f"{name} {term}: max|cuEST - libint| = {err:.3e}, max|libint| = {np.abs(ref[term]).max():.3e}")
        np.testing.assert_allclose(got[term], ref[term], atol=1.0e-10, rtol=0.0, err_msg=f"{name} {term}")
