"""Aer noise models.

* ``depolarizing``: qiskit_aer.noise.depolarizing_error(lambda, 1) with
  lambda = 4p/3, which equals  (1-p) rho + p/3 (X rho X + Y rho Y + Z rho Z).
  (Qiskit parametrizes depolarizing_error by lambda in
  E(rho) = (1-lambda) rho + lambda I/2, so lambda = 4p/3.)
* ``phaseflip``: pauli_error([("Z", p), ("I", 1 - p)]).

The error is attached to ``id`` gates on the data qubits only (the noise
window), i.e. the code-capacity model.  Optionally ``gate_p`` adds
depolarizing gate noise (1q on h/x/z/s/sdg, 2q on cx) as an extra, more
realistic (circuit-level-like) scenario.
"""

from __future__ import annotations

from qiskit_aer.noise import NoiseModel, depolarizing_error, pauli_error


def data_error(kind: str, p: float):
    if kind == "depolarizing":
        return depolarizing_error(4.0 * p / 3.0, 1)
    if kind == "phaseflip":
        return pauli_error([("Z", p), ("I", 1.0 - p)])
    if kind == "bitflip":
        return pauli_error([("X", p), ("I", 1.0 - p)])
    raise ValueError(kind)


def make_noise_model(kind: str, p: float, data_qubits, gate_p: float = 0.0) -> NoiseModel:
    nm = NoiseModel(basis_gates=["id", "x", "z", "h", "s", "sdg", "cx", "ccx", "u", "measure"])
    if p > 0:
        err = data_error(kind, p)
        for q in data_qubits:
            nm.add_quantum_error(err, "id", [q])
    if gate_p > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(4.0 * gate_p / 3.0, 1), ["h", "x", "z", "s", "sdg"])
        nm.add_all_qubit_quantum_error(depolarizing_error(16.0 * gate_p / 15.0, 2), ["cx"])
    return nm
