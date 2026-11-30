"""Exact density-matrix simulation of small codes (independent check of the
Pauli-frame Monte Carlo).

Pipeline for a code with k = 1:
  1. prepare logical |0_L>, |+_L>, |+i_L> as normalized stabilizer projectors;
  2. apply the n-qubit depolarizing channel (Kraus form);
  3. apply the recovery channel R(rho) = sum_s C_s P_s rho P_s C_s^dagger,
     with P_s the syndrome projectors and C_s the decoder's correction;
  4. read off the effective *logical* Pauli channel (p_I, p_X, p_Y, p_Z) from
     the three fidelities  F_0 = p_I + p_Z,  F_+ = p_I + p_X,  F_+i = p_I + p_Y.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from .noise import apply_depolarizing_dm, pauli_matrix


def _proj(op: np.ndarray, sign: int = +1) -> np.ndarray:
    return 0.5 * (np.eye(op.shape[0]) + sign * op)


def logical_channel(code, decoder, p: float) -> dict[str, float]:
    n = code.n
    if n > 8:
        raise ValueError("density-matrix simulation limited to n <= 8")
    if code.lx.shape[0] != 1:
        raise ValueError("only k = 1 codes supported")
    zeros = np.zeros(n, dtype=np.uint8)
    sx_ops = [pauli_matrix(r, zeros) for r in code.hx]   # X-type stabilizers
    sz_ops = [pauli_matrix(zeros, r) for r in code.hz]   # Z-type stabilizers
    XL = pauli_matrix(code.lx[0], zeros)
    ZL = pauli_matrix(zeros, code.lz[0])
    YL = 1j * XL @ ZL

    code_proj = np.eye(2 ** n, dtype=complex)
    for S in sx_ops + sz_ops:
        code_proj = code_proj @ _proj(S)

    def state(L):
        P = code_proj @ _proj(L)
        return P / np.trace(P).real

    states = {"0": state(ZL), "+": state(XL), "+i": state(YL)}

    # recovery channel: precompute (projector, correction) per syndrome
    recov = []
    mx, mz = len(sx_ops), len(sz_ops)
    for bits in product((0, 1), repeat=mx + mz):
        bx = np.array(bits[:mx], dtype=np.uint8)   # outcomes of X-type checks
        bz = np.array(bits[mx:], dtype=np.uint8)   # outcomes of Z-type checks
        P = np.eye(2 ** n, dtype=complex)
        for S, b in zip(sx_ops, bx):
            P = P @ _proj(S, -1 if b else +1)
        for S, b in zip(sz_ops, bz):
            P = P @ _proj(S, -1 if b else +1)
        cz = decoder.dec_z.decode_batch(bx[None, :])[0] if mx else zeros
        cx = decoder.dec_x.decode_batch(bz[None, :])[0] if mz else zeros
        C = pauli_matrix(cx, cz)
        recov.append(C @ P)

    fid = {}
    for key, rho in states.items():
        noisy = apply_depolarizing_dm(rho, p, n)
        out = sum(K @ noisy @ K.conj().T for K in recov)
        fid[key] = float(np.real(np.trace(rho @ out)))
    pI = 0.5 * (fid["0"] + fid["+"] + fid["+i"] - 1)
    pZ = fid["0"] - pI
    pX = fid["+"] - pI
    pY = fid["+i"] - pI
    return {"pI": pI, "pX": pX, "pY": pY, "pZ": pZ, "p_fail": 1 - pI,
            "p_bitflip": pX + pY, "p_phaseflip": pZ + pY}
