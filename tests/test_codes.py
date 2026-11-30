import numpy as np
import pytest

from qec_sim.codes import gf2_rank, repetition_code, rotated_surface_code, steane_code

ALL = [repetition_code(3), repetition_code(5), repetition_code(9), steane_code()] + [
    rotated_surface_code(d) for d in (3, 5, 7, 9)
]


@pytest.mark.parametrize("code", ALL, ids=lambda c: c.name)
def test_stabilizers_commute_and_logicals_valid(code):
    code.check()  # hx hz^T = 0, logicals commute with stabilizers, lx lz^T = I
    assert code.k == 1


@pytest.mark.parametrize("d", [3, 5, 7, 9])
def test_surface_parameters(d):
    c = rotated_surface_code(d)
    assert c.n == d * d
    assert c.hx.shape[0] == c.hz.shape[0] == (d * d - 1) // 2
    assert gf2_rank(c.hx) == c.hx.shape[0] and gf2_rank(c.hz) == c.hz.shape[0]
    # every qubit is in at most 2 checks of each type (matching graph)
    assert c.hx.sum(0).max() <= 2 and c.hz.sum(0).max() <= 2
    assert set(np.unique(c.hx.sum(1))) <= {2, 4}


def _min_logical_weight(h_other, l, n):
    """Brute-force min weight of an operator commuting with h_other that
    anticommutes with l (i.e. a nontrivial logical)."""
    from itertools import combinations
    for w in range(1, n + 1):
        for supp in combinations(range(n), w):
            e = np.zeros(n, dtype=int)
            e[list(supp)] = 1
            if not ((h_other.astype(int) @ e) % 2).any() and ((l.astype(int) @ e) % 2).any():
                return w
    return None


def test_distances_small_codes():
    s = steane_code()
    assert _min_logical_weight(s.hz, s.lz, 7) == 3
    c = rotated_surface_code(3)
    assert _min_logical_weight(c.hz, c.lz, 9) == 3  # X-logical
    assert _min_logical_weight(c.hx, c.lx, 9) == 3  # Z-logical


def test_gf2_rank():
    assert gf2_rank(np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]])) == 2
    assert gf2_rank(np.eye(4, dtype=np.uint8)) == 4
