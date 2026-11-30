"""Steane [[7,1,3]] code.

Both X- and Z-type stabilizers are given by the parity-check matrix of the
classical [7,4,3] Hamming code, whose j-th column is the binary
representation of j (j = 1..7).  The logical operators are transversal:
X_L = X^{(x)7}, Z_L = Z^{(x)7}.
"""

from __future__ import annotations

import numpy as np

from .base import CSSCode

HAMMING_H = np.array(
    [
        [0, 0, 0, 1, 1, 1, 1],
        [0, 1, 1, 0, 0, 1, 1],
        [1, 0, 1, 0, 1, 0, 1],
    ],
    dtype=np.uint8,
)


def steane_code() -> CSSCode:
    ones = np.ones((1, 7), dtype=np.uint8)
    return CSSCode("steane", HAMMING_H.copy(), HAMMING_H.copy(), ones.copy(), ones.copy(),
                   distance=3, meta={"family": "steane"})
