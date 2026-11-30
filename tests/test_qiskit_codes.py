"""Tests for the Qiskit circuits (skipped if qiskit / qiskit-aer are missing)."""

import numpy as np
import pytest

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_aer")

from qiskit.quantum_info import DensityMatrix, state_fidelity  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402

from qec_sim.qiskit_codes import build, exact_infidelities, fidelity, logical_error_shots  # noqa: E402
from qec_sim.qiskit_codes.analytic import closed_form  # noqa: E402
from qec_sim.qiskit_codes.circuits import CARDINAL_STATES  # noqa: E402
from qec_sim.qiskit_codes.experiments import target_state  # noqa: E402

STATES = CARDINAL_STATES + [(1.1, 0.4), (2.3, -1.2)]


def _inject(code, state, mode, pauli_by_qubit):
    """Circuit with a deterministic Pauli error in the noise window (the id gates
    are replaced by the requested Paulis)."""
    qc = build(code, state, mode=mode, noise=True)
    new = qc.copy_empty_like()
    for inst in qc.data:
        if inst.operation.name == "id":
            q = qc.find_bit(inst.qubits[0]).index
            g = pauli_by_qubit.get(q)
            if g:
                getattr(new, g)(inst.qubits[0])
            continue
        new.append(inst)
    return new


def _fail_prob_measure(qc, shots=200):
    sim = AerSimulator(method="statevector")
    counts = sim.run(qc, shots=shots, seed_simulator=1).result().get_counts()
    return sum(v for k, v in counts.items() if k.split(" ")[0] == "1") / shots


def _inject_nomeasure(qc, paulis):
    new = qc.copy_empty_like()
    for inst in qc.data:
        if inst.operation.name == "id":
            g = paulis.get(qc.find_bit(inst.qubits[0]).index)
            if g:
                getattr(new, g)(inst.qubits[0])
            continue
        new.append(inst)
    return new


@pytest.mark.parametrize("code", ["bitflip", "shor"])
@pytest.mark.parametrize("mode", ["measure", "coherent"])
@pytest.mark.parametrize("state", STATES[:6] + STATES[6:7])
def test_noiseless_is_identity(code, mode, state):
    qc = build(code, state, mode=mode, noise=True)
    assert _fail_prob_measure(qc, shots=100) == 0.0


def test_coherent_circuits_are_identity_on_logical_qubit():
    for code in ("bitflip", "shor"):
        for st in STATES:
            qc = build(code, st, mode="coherent", noise=False, measure=False)
            qc.save_density_matrix(qubits=[0], label="rho")
            rho = AerSimulator(method="density_matrix").run(qc).result().data(0)["rho"]
            assert np.isclose(state_fidelity(target_state(st), DensityMatrix(rho)), 1.0)


@pytest.mark.parametrize("mode", ["measure", "coherent"])
@pytest.mark.parametrize("q", range(3))
@pytest.mark.parametrize("state", ["0", "1", "+i", (1.1, 0.4)])
def test_bitflip_corrects_every_single_x(mode, q, state):
    qc = _inject("bitflip", state, mode, {q: "x"})
    assert _fail_prob_measure(qc) == 0.0


def test_bitflip_does_not_correct_phase_flips():
    for q in range(3):
        qc = _inject("bitflip", "+", "measure", {q: "z"})
        assert _fail_prob_measure(qc) == 1.0


@pytest.mark.parametrize("mode", ["measure", "coherent"])
@pytest.mark.parametrize("q", range(9))
@pytest.mark.parametrize("pauli", ["x", "y", "z"])
def test_shor_corrects_every_single_qubit_pauli(mode, q, pauli):
    for state in ("0", "+", "+i", (2.3, -1.2)):
        qc = _inject("shor", state, mode, {q: pauli})
        assert _fail_prob_measure(qc, shots=50) == 0.0


def test_shor_two_phase_flips_in_different_blocks_fail():
    qc = _inject("shor", "0", "measure", {0: "z", 3: "z"})
    assert _fail_prob_measure(qc) == 1.0


@pytest.mark.parametrize("code", ["unencoded", "bitflip", "shor"])
@pytest.mark.parametrize("kind", ["depolarizing", "phaseflip"])
def test_density_matrix_matches_exact_and_closed_form(code, kind):
    p = 0.13
    ex = exact_infidelities(code, kind, p)
    A, B = closed_form(code, kind, p)
    assert np.isclose(ex["Z"], A) and np.isclose(ex["X"], B)
    for st, b in (("0", "Z"), ("-", "X"), ("+i", "Y")):
        assert np.isclose(1 - fidelity(code, kind, p, st), ex[b], atol=1e-10)


@pytest.mark.parametrize("code", ["bitflip", "shor"])
@pytest.mark.parametrize("kind", ["depolarizing", "phaseflip"])
def test_shots_agree_with_exact(code, kind):
    p = 0.15
    ex = exact_infidelities(code, kind, p)
    for st, b in (("1", "Z"), ("+", "X")):
        k, n = logical_error_shots(code, kind, p, st, shots=20_000, seed=11)
        sigma = np.sqrt(max(ex[b] * (1 - ex[b]), 1e-12) / n)
        assert abs(k / n - ex[b]) < 5 * sigma + 1e-12


def test_measure_and_coherent_decoders_agree_for_shor_under_depolarizing():
    """The measurement-based (ancilla) circuit and the coherent decoder implement
    the same decoder: shot estimate vs exact density-matrix value."""
    p = 0.2
    F = fidelity("shor", "depolarizing", p, "+i")
    k, n = logical_error_shots("shor", "depolarizing", p, "+i", shots=30_000, seed=5)
    assert abs(k / n - (1 - F)) < 5 * np.sqrt((1 - F) * F / n)
