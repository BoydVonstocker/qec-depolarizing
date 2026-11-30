"""Distance-d bit-flip repetition code.

Stabilizers Z_i Z_{i+1} (i = 0..d-2) detect X (bit-flip) errors.  There are no
X-type stabilizers, so Z (phase) errors are *not* detected.  Logical
operators: Z_L = Z_0 (any single Z is equivalent), X_L = X^{(x)d}.

Under depolarizing noise, each qubit suffers an X-component (X or Y) with
probability q = 2p/3 and majority voting fails iff more than (d-1)/2 qubits
are flipped.  A logical phase flip occurs iff an odd number of qubits carry
a Z-component (Z or Y), because X_L = X^{(x)d} anticommutes with each Z_i.
"""

from __future__ import annotations

import numpy as np

from .base import CSSCode


def repetition_code(d: int) -> CSSCode:
    if d < 1 or d % 2 == 0:
        raise ValueError("use odd distance d >= 1")
    hz = np.zeros((d - 1, d), dtype=np.uint8)
    for i in range(d - 1):
        hz[i, i] = hz[i, i + 1] = 1
    hx = np.zeros((0, d), dtype=np.uint8)
    lx = np.ones((1, d), dtype=np.uint8)
    lz = np.zeros((1, d), dtype=np.uint8)
    lz[0, 0] = 1
    # "distance" here is the bit-flip distance; phase-flip distance is 1.
    return CSSCode(f"repetition_d{d}", hx, hz, lx, lz, distance=d,
                   meta={"family": "repetition", "phase_distance": 1})
