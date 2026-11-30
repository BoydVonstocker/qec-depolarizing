import numpy as np
import pytest

from qec_sim import (
    exact_failure_enumerator,
    exact_logical_error_rate,
    make_decoder,
    repetition_bitflip_analytic,
    repetition_code,
    rotated_surface_code,
    sample_depolarizing,
    simulate_code_capacity,
    steane_code,
)
from qec_sim.density_matrix import logical_channel
from qec_sim.noise import apply_depolarizing_dm, depolarizing_kraus
from qec_sim.simulate import repetition_phaseflip_analytic


def test_depolarizing_sampling_marginals():
    rng = np.random.default_rng(0)
    p, n, shots = 0.3, 4, 400_000
    ex, ez = sample_depolarizing(p, n, shots, rng)
    px = (ex & ~ez & 1).mean(); py = (ex & ez).mean(); pz = (~ex & ez & 1).mean()
    for v in (px, py, pz):
        assert abs(v - p / 3) < 5 * np.sqrt(p / 3 / (shots * n))


def test_kraus_trace_preserving():
    K = depolarizing_kraus(0.37)
    assert np.allclose(sum(k.conj().T @ k for k in K), np.eye(2))


def test_fully_depolarizing_gives_maximally_mixed():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    assert np.allclose(apply_depolarizing_dm(rho, 0.75, 1), np.eye(2) / 2)


@pytest.mark.parametrize("d", [3, 5, 7])
@pytest.mark.parametrize("p", [0.03, 0.1, 0.3])
def test_repetition_mc_matches_analytic(d, p):
    code = repetition_code(d)
    r = simulate_code_capacity(code, make_decoder(code), p, 200_000, np.random.default_rng(d * 100 + int(p * 100)))
    for k, exact in ((r.fail_x, repetition_bitflip_analytic(d, p)), (r.fail_z, repetition_phaseflip_analytic(d, p))):
        sigma = np.sqrt(exact * (1 - exact) / r.shots)
        assert abs(k / r.shots - exact) < 5 * sigma + 1e-12


def test_enumerator_matches_analytic_for_repetition():
    for d in (3, 5, 7):
        code = repetition_code(d)
        en = exact_failure_enumerator(code, make_decoder(code))
        ps = np.linspace(0.01, 0.6, 9)
        assert np.allclose(exact_logical_error_rate(en, ps, "x"), repetition_bitflip_analytic(d, ps))
        assert np.allclose(exact_logical_error_rate(en, ps, "z"), repetition_phaseflip_analytic(d, ps))


@pytest.mark.parametrize("code", [steane_code(), rotated_surface_code(3)], ids=lambda c: c.name)
def test_mc_matches_exact_enumeration(code):
    dec = make_decoder(code)
    en = exact_failure_enumerator(code, dec)
    for p in (0.05, 0.15):
        r = simulate_code_capacity(code, dec, p, 200_000, np.random.default_rng(int(p * 1000)))
        exact = float(exact_logical_error_rate(en, p))
        assert abs(r.p_logical - exact) < 5 * np.sqrt(exact * (1 - exact) / r.shots)


def test_steane_leading_order():
    code = steane_code()
    en = exact_failure_enumerator(code, make_decoder(code))
    assert en["any"][0] == en["any"][1] == 0
    assert en["any"][2] == 147  # 21 pairs x 7 failing Pauli combinations


@pytest.mark.parametrize("code", [repetition_code(3), steane_code()], ids=lambda c: c.name)
@pytest.mark.parametrize("p", [0.02, 0.1, 0.25])
def test_density_matrix_matches_pauli_frame(code, p):
    dec = make_decoder(code)
    lc = logical_channel(code, dec, p)
    en = exact_failure_enumerator(code, dec)
    assert np.isclose(lc["p_fail"], exact_logical_error_rate(en, p), atol=1e-12)
    assert np.isclose(lc["p_bitflip"], exact_logical_error_rate(en, p, "x"), atol=1e-12)
    assert min(lc["pI"], lc["pX"], lc["pY"], lc["pZ"]) > -1e-12


def test_density_matrix_three_qubit_kraus_formula():
    code = repetition_code(3)
    for p in (0.05, 0.2):
        lc = logical_channel(code, make_decoder(code), p)
        q = 2 * p / 3
        assert np.isclose(lc["p_bitflip"], 3 * q**2 - 2 * q**3)


def test_surface_code_suppression_below_threshold():
    rng = np.random.default_rng(3)
    rates = []
    for d in (3, 5, 7):
        c = rotated_surface_code(d)
        rates.append(simulate_code_capacity(c, make_decoder(c), 0.06, 100_000, rng).p_logical)
    assert rates[0] > rates[1] > rates[2]


def test_bit_and_phase_failures_are_correlated_by_y():
    """Total failure of the repetition code differs from the independence
    product because Y errors flip both sectors at once."""
    code = repetition_code(3)
    en = exact_failure_enumerator(code, make_decoder(code))
    p = 0.1
    indep = 1 - (1 - repetition_bitflip_analytic(3, p)) * (1 - repetition_phaseflip_analytic(3, p))
    exact = float(exact_logical_error_rate(en, p))
    assert abs(exact - indep) > 1e-3
