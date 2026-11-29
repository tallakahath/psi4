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
    """,
    "methylamine": """
        0 1
        C   0.051700   0.704400   0.000000
        N   0.051700  -0.759600   0.000000
        H  -0.941700   1.164700   0.000000
        H   0.578700   1.059600   0.888100
        H   0.578700   1.059600  -0.888100
        H  -0.441300  -1.099300   0.812800
        H  -0.441300  -1.099300  -0.812800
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
    """,
}


def _run(name, basis, use_cuest, freeze_core, block_limit=0):
    psi4.core.clean()
    psi4.core.clean_options()
    mol = psi4.geometry(_geoms[name] + "symmetry c1\nno_com\nno_reorient\n")
    psi4.set_options({
        "basis": basis,
        "scf_type": "df",
        "mp2_type": "df",
        "freeze_core": freeze_core,
        "e_convergence": 1.0e-10,
        "d_convergence": 1.0e-10,
        "use_cuest": use_cuest,
        "cuest_mixed_precision": "disabled",
        "cuest_dfmp2_block_limit": block_limit,
    })
    energy = psi4.energy("mp2", molecule=mol)
    grad = psi4.gradient("mp2", molecule=mol)
    return energy, psi4.variable("MP2 TOTAL ENERGY"), grad.np


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.parametrize("name,basis,freeze_core,block_limit", [
    ("water", "aug-cc-pvdz", False, 0),
    ("water", "aug-cc-pvdz", True, 0),
    ("methylamine", "def2-svp", False, 0),
    ("benzene", "def2-tzvppd", False, 0),
    # small blocks reach the multi-block passes and the host-staged Gamma
    ("benzene", "def2-tzvppd", False, 10),
])
def test_cuest_dfmp2_matches_cpu(name, basis, freeze_core, block_limit):
    e_cpu, eg_cpu, g_cpu = _run(name, basis, False, freeze_core)
    e_gpu, eg_gpu, g_gpu = _run(name, basis, True, freeze_core, block_limit)
    assert abs(e_gpu - e_cpu) < 1.0e-8
    assert abs(eg_gpu - eg_cpu) < 1.0e-8
    assert np.max(np.abs(g_gpu - g_cpu)) < 1.0e-7


@uusing("cuest")
def test_cuest_dfmp2_rejects_uhf():
    psi4.core.clean()
    psi4.core.clean_options()
    mol = psi4.geometry("0 2\nO 0 0 0\nH 0 0 0.97\nsymmetry c1\n")
    psi4.set_options({"basis": "cc-pvdz", "reference": "uhf", "scf_type": "df", "mp2_type": "df",
                      "use_cuest": True})
    with pytest.raises(Exception, match="CUEST_DFMP2"):
        psi4.energy("mp2", molecule=mol)
