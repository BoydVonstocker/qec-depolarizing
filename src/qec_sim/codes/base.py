"""Generic CSS code container.

A CSS code is specified by binary matrices

* ``hx`` : X-type stabilizer generators (rows).  They detect Z errors.
* ``hz`` : Z-type stabilizer generators (rows).  They detect X errors.
* ``lx`` : logical X operators (rows, X-type).
* ``lz`` : logical Z operators (rows, Z-type).

Validity conditions (all mod 2):

    hx @ hz.T = 0      (stabilizers commute)
    lx @ hz.T = 0,  lz @ hx.T = 0   (logicals commute with stabilizers)
    lx @ lz.T = I_k    (logical pairs anticommute)

An X error ``ex`` gives syndrome ``hz @ ex``; after a correction ``cx`` the
residual ``ex ^ cx`` has trivial syndrome and causes a logical failure iff
``lz @ (ex ^ cx) != 0``.  Symmetrically for Z errors with hx / lx.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def gf2_rank(m: np.ndarray) -> int:
    """Rank of a binary matrix over GF(2)."""
    a = (np.array(m, dtype=np.uint8) & 1).copy()
    if a.size == 0:
        return 0
    rows, cols = a.shape
    r = 0
    for c in range(cols):
        piv = np.nonzero(a[r:, c])[0]
        if piv.size == 0:
            continue
        p = r + piv[0]
        if p != r:
            a[[r, p]] = a[[p, r]]
        mask = a[:, c].astype(bool)
        mask[r] = False
        a[mask] ^= a[r]
        r += 1
        if r == rows:
            break
    return r


@dataclass
class CSSCode:
    name: str
    hx: np.ndarray
    hz: np.ndarray
    lx: np.ndarray
    lz: np.ndarray
    distance: int
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = self.n
        for nm in ("hx", "hz", "lx", "lz"):
            m = np.atleast_2d(np.asarray(getattr(self, nm), dtype=np.uint8))
            if m.size == 0:
                m = np.zeros((0, n), dtype=np.uint8)
            setattr(self, nm, m)

    @property
    def n(self) -> int:
        for m in (self.lx, self.lz, self.hz, self.hx):
            m = np.atleast_2d(np.asarray(m))
            if m.size:
                return m.shape[1]
        raise ValueError("cannot infer n")

    @property
    def k(self) -> int:
        return self.n - gf2_rank(self.hx) - gf2_rank(self.hz)

    def check(self) -> None:
        """Raise AssertionError if the code is not a valid CSS code."""
        mod = lambda a: np.asarray(a, dtype=np.int64) % 2  # noqa: E731
        assert not mod(self.hx.astype(int) @ self.hz.T.astype(int)).any(), "hx, hz anticommute"
        assert not mod(self.lx.astype(int) @ self.hz.T.astype(int)).any(), "lx anticommutes w/ hz"
        assert not mod(self.lz.astype(int) @ self.hx.T.astype(int)).any(), "lz anticommutes w/ hx"
        k = self.lx.shape[0]
        assert np.array_equal(mod(self.lx.astype(int) @ self.lz.T.astype(int)), np.eye(k, dtype=int)), "lx.lz != I"
        assert self.k == k, f"k mismatch: {self.k} vs {k}"

    def __repr__(self) -> str:  # pragma: no cover
        return f"CSSCode({self.name!r}, [[{self.n},{self.lx.shape[0]},{self.distance}]])"
