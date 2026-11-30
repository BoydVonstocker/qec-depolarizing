"""Closed-form and exact logical error rates for the Qiskit experiments.

For a code whose effective logical channel is the Pauli channel
(P_X, P_Y, P_Z) (logical Paulis in the *circuit's* computational basis),
the infidelity of a stored state |psi> is

    Z-basis states |0>,|1>  : 1 - F = P_X + P_Y          ("A")
    X-basis states |+>,|->  : 1 - F = P_Z + P_Y          ("B")
    Y-basis states |+-i>    : 1 - F = P_X + P_Z
    Haar average            : 1 - F_avg = (2/3)(P_X + P_Y + P_Z) = (2/3) P_fail.

Notation: q = 2p/3 is the marginal probability that a depolarized qubit has
an X component (and, separately, a Z component).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..codes import repetition_code, shor_code
from ..decoders import make_decoder
from ..simulate import exact_failure_counts_xyz, exact_rate_pauli


def maj3(x):
    """Probability that a majority of 3 i.i.d. bits (prob x) are 1."""
    return 3 * x ** 2 - 2 * x ** 3


def odd3(x):
    """Probability that an odd number of 3 i.i.d. bits (prob x) are 1."""
    return (1 - (1 - 2 * x) ** 3) / 2


def closed_form(code: str, kind: str, p):
    """Closed-form (A, B) = (Z-basis infidelity, X-basis infidelity)."""
    p = np.asarray(p, dtype=float)
    q = 2 * p / 3
    if code == "unencoded":
        return (q, q) if kind == "depolarizing" else (0 * p, p)
    if code == "bitflip":
        if kind == "depolarizing":
            return maj3(q), odd3(q)
        return 0 * p, odd3(p)
    if code == "shor":
        if kind == "depolarizing":
            # phase part: block sign = parity of Z components; majority of 3 blocks
            # bit part: block fails w.p. maj3(q); odd # of failed blocks flips Z_L
            return maj3(odd3(q)), odd3(maj3(q))
        return maj3(odd3(p)), 0 * p
    raise ValueError(code)


@lru_cache(maxsize=None)
def _counts(code: str):
    c = repetition_code(3) if code == "bitflip" else shor_code()
    return exact_failure_counts_xyz(c, make_decoder(c, "lookup"))


def _channel_probs(kind: str, p: float):
    return (p / 3, p / 3, p / 3) if kind == "depolarizing" else (0.0, 0.0, p)


def exact_infidelities(code: str, kind: str, p: float) -> dict:
    """Exact infidelities for each input basis and the Haar average,
    obtained by enumerating all 4^n Pauli errors through the same decoder
    as the circuits (numpy Pauli-frame model)."""
    if code == "unencoded":
        A, B = closed_form(code, kind, p)
        A, B = float(A), float(B)
        Y = (2 * p / 3) if kind == "depolarizing" else p
        return {"Z": A, "X": B, "Y": Y, "avg": (2 / 3) * (p if kind == "depolarizing" else p),
                "P_fail": p}
    px, py, pz = _channel_probs(kind, p)
    C = _counts(code)
    Px, Pz, Pb, Pa = (exact_rate_pauli(C, px, py, pz, k) for k in ("x", "z", "both", "any"))
    if code == "shor":          # circuit logical Z is X-type -> swap roles
        Px, Pz = Pz, Px
    # Px = P(circuit logical X or Y) etc.
    return {"Z": Px, "X": Pz, "Y": Px + Pz - 2 * Pb, "avg": (2 / 3) * Pa, "P_fail": Pa}


def state_basis(state) -> str:
    if isinstance(state, tuple):
        return "other"
    return {"0": "Z", "1": "Z", "+": "X", "-": "X", "+i": "Y", "-i": "Y"}[state]
