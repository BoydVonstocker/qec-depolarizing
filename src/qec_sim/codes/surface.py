"""Rotated planar surface code [[d^2, 1, d]].

Data qubits sit on a d x d grid at (r, c), index q = r*d + c.  Stabilizers
live on the (d+1) x (d+1) grid of plaquette corners (r, c), r, c in 0..d,
acting on the (up to four) data qubits (r-1, c-1), (r-1, c), (r, c-1), (r, c).

* Bulk plaquettes (1 <= r, c <= d-1): X-type if (r + c) even, Z-type if odd.
* Weight-2 boundary plaquettes: X-type on the top/bottom edges (r in {0, d})
  with (r + c) even, Z-type on the left/right edges (c in {0, d}) with
  (r + c) odd.  Corners are never used.

This gives (d^2 - 1)/2 stabilizers of each type.  With X-type stabilizers on
the top/bottom boundaries, a logical Z string runs vertically... the
orientation is determined (and verified) in code below.
"""

from __future__ import annotations

import numpy as np

from .base import CSSCode


def _plaquette_qubits(r: int, c: int, d: int) -> list[int]:
    qs = []
    for rr, cc in ((r - 1, c - 1), (r - 1, c), (r, c - 1), (r, c)):
        if 0 <= rr < d and 0 <= cc < d:
            qs.append(rr * d + cc)
    return qs


def rotated_surface_code(d: int) -> CSSCode:
    if d < 3 or d % 2 == 0:
        raise ValueError("use odd distance d >= 3")
    n = d * d
    xs, zs = [], []
    for r in range(d + 1):
        for c in range(d + 1):
            bulk = 1 <= r <= d - 1 and 1 <= c <= d - 1
            even = (r + c) % 2 == 0
            if bulk:
                (xs if even else zs).append(_plaquette_qubits(r, c, d))
            elif r in (0, d) and 1 <= c <= d - 1 and even:
                xs.append(_plaquette_qubits(r, c, d))
            elif c in (0, d) and 1 <= r <= d - 1 and not even:
                zs.append(_plaquette_qubits(r, c, d))

    def to_mat(lst):
        m = np.zeros((len(lst), n), dtype=np.uint8)
        for i, qs in enumerate(lst):
            m[i, qs] = 1
        return m

    hx, hz = to_mat(xs), to_mat(zs)

    row0 = np.zeros((1, n), dtype=np.uint8)
    row0[0, [c for c in range(d)]] = 1           # qubits (0, c)
    col0 = np.zeros((1, n), dtype=np.uint8)
    col0[0, [r * d for r in range(d)]] = 1       # qubits (r, 0)

    # Logical X must commute with the Z-type stabilizers, logical Z with X-type.
    def commutes(op, h):
        return not ((op.astype(int) @ h.T.astype(int)) % 2).any()

    if commutes(row0, hz) and commutes(col0, hx):
        lx, lz = row0, col0
    elif commutes(col0, hz) and commutes(row0, hx):
        lx, lz = col0, row0
    else:  # pragma: no cover - would indicate a construction bug
        raise RuntimeError("could not find logical operators")

    return CSSCode(f"surface_d{d}", hx, hz, lx, lz, distance=d,
                   meta={"family": "rotated_surface"})
