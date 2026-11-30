"""Shor [[9,1,3]] code as a CSS code (numpy description).

Z-type stabilizers: Z_i Z_{i+1} inside each block of three (6 generators).
X-type stabilizers: X^{(x)6} on blocks (0,1) and (1,2) (2 generators).

With the encoding |0_L> = ((|000>+|111>)/sqrt2)^{(x)3} used in the Qiskit
circuits, the *circuit's* logical Z is the X-type operator X0X1X2 and the
circuit's logical X is the Z-type operator Z0Z3Z6.  In the CSSCode fields
(lx = X-type logical, lz = Z-type logical) we therefore store
lx = X0X1X2, lz = Z0Z3Z6.  Consequently a *physical phase flip* pattern that
defeats the decoder flips |0_L> <-> |1_L> (a logical bit flip in the
circuit's basis), and vice versa.
"""

from __future__ import annotations

import numpy as np

from .base import CSSCode


def shor_code() -> CSSCode:
    n = 9
    hz = np.zeros((6, n), dtype=np.uint8)
    r = 0
    for b in range(3):
        for i in range(2):
            hz[r, 3 * b + i] = hz[r, 3 * b + i + 1] = 1
            r += 1
    hx = np.zeros((2, n), dtype=np.uint8)
    hx[0, 0:6] = 1
    hx[1, 3:9] = 1
    lx = np.zeros((1, n), dtype=np.uint8); lx[0, 0:3] = 1
    lz = np.zeros((1, n), dtype=np.uint8); lz[0, [0, 3, 6]] = 1
    return CSSCode("shor", hx, hz, lx, lz, distance=3,
                   meta={"family": "shor", "circuit_logical_z_is_x_type": True})
