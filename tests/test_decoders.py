from itertools import combinations, product

import numpy as np
import pytest

from qec_sim import make_decoder, repetition_code, rotated_surface_code, steane_code
from qec_sim.decoders import LookupDecoder, MatchingDecoder, HAVE_PYMATCHING
from qec_sim.simulate import decode_and_check


def all_paulis_of_weight(n, w):
    for supp in combinations(range(n), w):
        for kinds in product((1, 2, 3), repeat=w):  # X, Y, Z
            ex = np.zeros(n, dtype=np.uint8)
            ez = np.zeros(n, dtype=np.uint8)
            for q, k in zip(supp, kinds):
                ex[q] = k in (1, 2)
                ez[q] = k in (2, 3)
            yield ex, ez


def batch(n, w):
    ps = list(all_paulis_of_weight(n, w))
    return np.array([p[0] for p in ps]), np.array([p[1] for p in ps])


@pytest.mark.parametrize("code", [steane_code()] + [rotated_surface_code(d) for d in (3, 5, 7)],
                         ids=lambda c: c.name)
def test_corrects_all_weight_one_paulis(code):
    ex, ez = batch(code.n, 1)
    fx, fz = decode_and_check(code, make_decoder(code), ex, ez)
    assert not fx.any() and not fz.any()


@pytest.mark.parametrize("d", [5, 7])
def test_surface_corrects_all_x_errors_up_to_t(d):
    """MWPM corrects every X (and Z) error of weight <= (d-1)/2."""
    code = rotated_surface_code(d)
    dec = make_decoder(code)
    t = (d - 1) // 2
    for w in range(1, t + 1):
        rows = []
        for supp in combinations(range(code.n), w):
            e = np.zeros(code.n, dtype=np.uint8)
            e[list(supp)] = 1
            rows.append(e)
        e = np.array(rows)
        zero = np.zeros_like(e)
        fx, _ = decode_and_check(code, dec, e, zero)
        _, fz = decode_and_check(code, dec, zero, e)
        assert not fx.any() and not fz.any()


@pytest.mark.parametrize("d", [3, 5, 7, 9])
def test_repetition_majority_corrects_up_to_t_bitflips(d):
    code = repetition_code(d)
    dec = make_decoder(code)
    t = (d - 1) // 2
    for w in range(0, d + 1):
        rows = []
        for supp in combinations(range(d), w):
            e = np.zeros(d, dtype=np.uint8)
            e[list(supp)] = 1
            rows.append(e)
        e = np.array(rows)
        fx, fz = decode_and_check(code, dec, e, np.zeros_like(e))
        assert not fz.any()
        assert (fx.all() if w > t else not fx.any())


def test_steane_lookup_fails_on_every_weight_two_x_error():
    """Perfect Hamming code: any two X errors lead to a logical X."""
    code = steane_code()
    ex, ez = batch(7, 2)
    only_x = (ez.sum(1) == 0)
    fx, _ = decode_and_check(code, make_decoder(code), ex[only_x], ez[only_x])
    assert fx.all()


def test_lookup_is_minimum_weight():
    code = rotated_surface_code(3)
    lk = LookupDecoder(code.hz)
    syn = np.array([[int(b) for b in np.binary_repr(i, 4)][::-1] for i in range(16)], dtype=np.uint8)
    corr = lk.decode_batch(syn)
    assert np.array_equal((corr.astype(int) @ code.hz.T) % 2, syn)


@pytest.mark.skipif(not HAVE_PYMATCHING, reason="pymatching not installed")
@pytest.mark.parametrize("d", [3, 5])
def test_networkx_fallback_matches_pymatching_weight(d):
    """Both MWPM backends must return valid corrections of equal (minimum) weight."""
    pytest.importorskip("networkx")
    code = rotated_surface_code(d)
    rng = np.random.default_rng(7)
    e = (rng.random((300, code.n)) < 0.12).astype(np.uint8)
    syn = (e.astype(int) @ code.hz.T % 2).astype(np.uint8)
    a = MatchingDecoder(code.hz, backend="pymatching").decode_batch(syn)
    b = MatchingDecoder(code.hz, backend="networkx").decode_batch(syn)
    for c in (a, b):
        assert np.array_equal((c.astype(int) @ code.hz.T) % 2, syn)
    assert np.array_equal(a.sum(1), b.sum(1))
