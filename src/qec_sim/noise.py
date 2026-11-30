"""Single-qubit depolarizing noise.

The depolarizing channel with error probability ``p`` acts on one qubit as

    E(rho) = (1 - p) rho + (p/3) (X rho X + Y rho Y + Z rho Z),

i.e. each non-identity Pauli occurs with probability p/3.  In the
Pauli-frame (binary symplectic) picture a Pauli on n qubits is a pair of
bit vectors (x, z) with P = i^{x.z} X^x Z^z, so

    X -> (1, 0),   Y -> (1, 1),   Z -> (0, 1).

Hence the X-component of the error has marginal probability 2p/3 per
qubit, as does the Z-component, but they are *correlated* through Y.
"""

from __future__ import annotations

import numpy as np

# Single-qubit Pauli matrices
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def sample_depolarizing(
    p: float, n: int, shots: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Sample i.i.d. depolarizing errors on ``n`` qubits for ``shots`` shots.

    Uses one uniform draw per qubit:  r < p/3 -> X,  p/3 <= r < 2p/3 -> Y,
    2p/3 <= r < p -> Z, otherwise identity.

    Returns
    -------
    (ex, ez) : uint8 arrays of shape (shots, n), the X and Z components.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    r = rng.random((shots, n))
    ex = r < (2.0 * p / 3.0)
    ez = (r >= (p / 3.0)) & (r < p)
    return ex.astype(np.uint8), ez.astype(np.uint8)


def depolarizing_kraus(p: float) -> list[np.ndarray]:
    """Kraus operators of the single-qubit depolarizing channel."""
    return [
        np.sqrt(1 - p) * I2,
        np.sqrt(p / 3) * X,
        np.sqrt(p / 3) * Y,
        np.sqrt(p / 3) * Z,
    ]


def single_qubit_op(op: np.ndarray, k: int, n: int) -> np.ndarray:
    """Embed a single-qubit operator on qubit ``k`` (qubit 0 = leftmost)."""
    out = np.array([[1.0 + 0j]])
    for j in range(n):
        out = np.kron(out, op if j == k else I2)
    return out


def pauli_matrix(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Dense matrix of the Hermitian Pauli with symplectic vector (x, z).

    Y is used wherever x = z = 1, so the operator is Hermitian.
    """
    lut = {(0, 0): I2, (1, 0): X, (1, 1): Y, (0, 1): Z}
    out = np.array([[1.0 + 0j]])
    for xi, zi in zip(np.asarray(x).astype(int), np.asarray(z).astype(int)):
        out = np.kron(out, lut[(xi, zi)])
    return out


def apply_depolarizing_dm(rho: np.ndarray, p: float, n: int) -> np.ndarray:
    """Apply independent depolarizing noise to every qubit of a density matrix."""
    paulis = [X, Y, Z]
    for k in range(n):
        new = (1 - p) * rho
        for P in paulis:
            Pk = single_qubit_op(P, k, n)
            new = new + (p / 3) * (Pk @ rho @ Pk.conj().T)
        rho = new
    return rho
