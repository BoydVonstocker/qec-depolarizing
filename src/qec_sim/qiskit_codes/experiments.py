"""Run the Qiskit/Aer experiments: shot-based logical error rates and
density-matrix fidelities."""

from __future__ import annotations

import numpy as np
from qiskit.quantum_info import DensityMatrix, Statevector, state_fidelity
from qiskit_aer import AerSimulator

from .circuits import N_DATA, build
from .noise_models import make_noise_model


def logical_error_shots(code: str, kind: str, p: float, state="0", shots: int = 20_000,
                        seed: int | None = None, gate_p: float = 0.0,
                        method: str = "stabilizer") -> tuple[int, int]:
    """Shots-based estimate using the ancilla + mid-circuit-measurement circuit.

    Returns (failures, shots).  The output bit is the last-added classical
    register, i.e. the leftmost field of each counts key.
    """
    qc = build(code, state, mode="measure")
    nm = make_noise_model(kind, p, list(range(N_DATA[code])), gate_p=gate_p)
    if isinstance(state, tuple):
        method = "statevector"
    sim = AerSimulator(method=method, noise_model=nm)
    counts = sim.run(qc, shots=shots, seed_simulator=seed).result().get_counts()
    fails = sum(v for k, v in counts.items() if k.split(" ")[0] == "1")
    return int(fails), int(shots)


def output_density_matrix(code: str, kind: str, p: float, state="0", mode: str = "coherent",
                          gate_p: float = 0.0) -> DensityMatrix:
    """Exact logical output state (reduced density matrix of data qubit 0)
    after encode -> noise -> coherent correction -> decode."""
    qc = build(code, state, mode=mode, measure=False)
    qc.save_density_matrix(qubits=[0], label="rho")
    nm = make_noise_model(kind, p, list(range(N_DATA[code])), gate_p=gate_p)
    sim = AerSimulator(method="density_matrix", noise_model=nm)
    res = sim.run(qc, shots=1).result()
    return DensityMatrix(res.data(0)["rho"])


def target_state(state) -> Statevector:
    from .circuits import _prep
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(1)
    _prep(qc, 0, state)
    return Statevector.from_instruction(qc)


def fidelity(code: str, kind: str, p: float, state="0", gate_p: float = 0.0) -> float:
    rho = output_density_matrix(code, kind, p, state, gate_p=gate_p)
    return float(state_fidelity(target_state(state), rho))


def random_states(k: int, rng: np.random.Generator):
    """Haar-random single-qubit states as (theta, phi) for U(theta, phi, 0)|0>."""
    u = rng.random(k)
    theta = np.arccos(1 - 2 * u)
    phi = 2 * np.pi * rng.random(k)
    return [(float(t), float(f)) for t, f in zip(theta, phi)]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)
