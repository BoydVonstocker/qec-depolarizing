"""Qiskit circuits for the 3-qubit bit-flip code and the 9-qubit Shor code.

Two variants of every code are provided:

* ``*_circuit(..., mode="measure")`` -- the textbook *fault-tolerance style*
  layout: data qubits + syndrome ancillas, mid-circuit measurement of the
  stabilizers into a classical register, and classically controlled Pauli
  corrections (``QuantumCircuit.if_test``).  All gates are Clifford, so the
  circuit runs on Aer's stabilizer method (fast, many shots).
* ``*_circuit(..., mode="coherent")`` -- an ancilla-free coherent decoder
  (CNOTs + Toffoli majority votes, Nielsen & Chuang Sec. 10.2).  It has no
  mid-circuit measurements, so the logical output state can be read off
  exactly with the density-matrix simulator.

Both variants implement the same decoder (per-block majority vote for bit
flips, majority vote over block signs for the Shor phase flips), which the
tests verify.

Noise window
------------
The noise acts in a dedicated layer: one ``id`` gate (labelled
``"noise"``) on every data qubit between encoding and syndrome extraction.
A ``qiskit_aer.noise.NoiseModel`` attaches the channel to those ``id``
gates only (see ``noise_models.py``), giving the *code-capacity* model.

Logical-error convention
------------------------
The input state is |psi> = U|0> on data qubit 0.  After encode -> noise ->
correct -> decode we apply U^dagger to qubit 0 and measure it: outcome 1 is
a logical error, and P(1) = 1 - <psi| rho_out |psi> is the infidelity of
the encoded memory for that input.
"""

from __future__ import annotations

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

# Single-qubit state preparations U with |psi> = U|0>  (Clifford except "T")
INPUT_STATES = {
    "0": [],
    "1": ["x"],
    "+": ["h"],
    "-": ["x", "h"],
    "+i": ["h", "s"],
    "-i": ["x", "h", "s"],
}
CARDINAL_STATES = list(INPUT_STATES)  # octahedron states: a 3-design


def _prep(qc: QuantumCircuit, q, state) -> None:
    """Prepare |psi> on qubit q. ``state`` is a key of INPUT_STATES or a
    (theta, phi) tuple for U(theta, phi, 0)|0>."""
    if isinstance(state, tuple):
        qc.u(state[0], state[1], 0.0, q)
        return
    for g in INPUT_STATES[state]:
        getattr(qc, g)(q)


def _unprep(qc: QuantumCircuit, q, state) -> None:
    if isinstance(state, tuple):
        qc.u(state[0], state[1], 0.0, q).inverse()
        # U(theta,phi,0)^dagger = U(-theta, 0, -phi)
        qc.data.pop()
        qc.u(-state[0], 0.0, -state[1], q)
        return
    inv = {"x": "x", "h": "h", "s": "sdg"}
    for g in reversed(INPUT_STATES[state]):
        getattr(qc, inv[g])(q)


def _noise_layer(qc: QuantumCircuit, qubits, end_label: str | None = None) -> None:
    qc.barrier(label="noise")
    for q in qubits:
        qc.id(q)
    qc.barrier(label=end_label)


# ---------------------------------------------------------------------------
# Unencoded reference qubit
# ---------------------------------------------------------------------------

def unencoded_circuit(state="0", measure: bool = True) -> QuantumCircuit:
    q = QuantumRegister(1, "q")
    qc = QuantumCircuit(q, name="unencoded")
    _prep(qc, q[0], state)
    _noise_layer(qc, [q[0]])
    if measure:
        out = ClassicalRegister(1, "out")
        qc.add_register(out)
        _unprep(qc, q[0], state)
        qc.measure(q[0], out[0])
    return qc


# ---------------------------------------------------------------------------
# 3-qubit bit-flip code
# ---------------------------------------------------------------------------

def bitflip_encode(qc: QuantumCircuit, d) -> None:
    qc.cx(d[0], d[1])
    qc.cx(d[0], d[2])


def bitflip_circuit(state="0", mode: str = "measure", noise: bool = True,
                    measure: bool = True) -> QuantumCircuit:
    """3-qubit bit-flip code memory experiment.

    Stabilizers Z0Z1, Z1Z2.  Syndrome (s0, s1) -> correction:
    (1,0): X0, (1,1): X1, (0,1): X2.
    """
    d = QuantumRegister(3, "d")
    qc = QuantumCircuit(d, name=f"bitflip_{mode}")
    _prep(qc, d[0], state)
    bitflip_encode(qc, d)
    if noise:
        _noise_layer(qc, d, "syndrome" if mode == "measure" else "decode")

    if mode == "measure":
        a = QuantumRegister(2, "a")
        syn = ClassicalRegister(2, "syn")
        qc.add_register(a, syn)
        qc.cx(d[0], a[0]); qc.cx(d[1], a[0])   # Z0 Z1
        qc.cx(d[1], a[1]); qc.cx(d[2], a[1])   # Z1 Z2
        qc.measure(a, syn)
        qc.barrier(label="correct")
        # syn value is little-endian: value = s0 + 2*s1
        for value, target in ((1, 0), (3, 1), (2, 2)):
            with qc.if_test((syn, value)):
                qc.x(d[target])
        qc.barrier(label="decode")
        qc.cx(d[0], d[2]); qc.cx(d[0], d[1])
    elif mode == "coherent":
        qc.cx(d[0], d[1]); qc.cx(d[0], d[2])
        qc.ccx(d[1], d[2], d[0])
    else:
        raise ValueError(mode)

    if measure:
        out = ClassicalRegister(1, "out")
        qc.add_register(out)
        _unprep(qc, d[0], state)
        qc.measure(d[0], out[0])
    return qc


# ---------------------------------------------------------------------------
# 9-qubit Shor code
# ---------------------------------------------------------------------------

BLOCKS = ((0, 1, 2), (3, 4, 5), (6, 7, 8))


def shor_encode(qc: QuantumCircuit, d) -> None:
    qc.cx(d[0], d[3]); qc.cx(d[0], d[6])
    for b in BLOCKS:
        qc.h(d[b[0]])
    for b in BLOCKS:
        qc.cx(d[b[0]], d[b[1]]); qc.cx(d[b[0]], d[b[2]])


def shor_decode_unitary(qc: QuantumCircuit, d) -> None:
    """Inverse of :func:`shor_encode`."""
    for b in BLOCKS:
        qc.cx(d[b[0]], d[b[2]]); qc.cx(d[b[0]], d[b[1]])
    for b in BLOCKS:
        qc.h(d[b[0]])
    qc.cx(d[0], d[6]); qc.cx(d[0], d[3])


def shor_circuit(state="0", mode: str = "measure", noise: bool = True,
                 measure: bool = True) -> QuantumCircuit:
    """9-qubit Shor code memory experiment.

    Stabilizers: Z-type  Z_i Z_{i+1} inside each block (6 generators);
                 X-type  X^{(x)6} on blocks (0,1) and (1,2) (2 generators).
    """
    d = QuantumRegister(9, "d")
    qc = QuantumCircuit(d, name=f"shor_{mode}")
    _prep(qc, d[0], state)
    shor_encode(qc, d)
    if noise:
        _noise_layer(qc, d, "Z syndrome" if mode == "measure" else "decode")

    if mode == "measure":
        az = QuantumRegister(6, "az")
        ax = QuantumRegister(2, "ax")
        sz = [ClassicalRegister(2, f"sz{k}") for k in range(3)]
        sx = ClassicalRegister(2, "sx")
        qc.add_register(az, ax, *sz, sx)
        # bit-flip syndromes, block by block
        for k, (i, j, l) in enumerate(BLOCKS):
            a0, a1 = az[2 * k], az[2 * k + 1]
            qc.cx(d[i], a0); qc.cx(d[j], a0)
            qc.cx(d[j], a1); qc.cx(d[l], a1)
            qc.measure([a0, a1], sz[k])
        qc.barrier(label="X syndrome")
        # phase-flip syndromes X0..X5 and X3..X8 (ancilla in |+>, CX ancilla->data)
        for m, qubits in enumerate((range(0, 6), range(3, 9))):
            qc.h(ax[m])
            for q in qubits:
                qc.cx(ax[m], d[q])
            qc.h(ax[m])
        qc.measure(ax, sx)
        qc.barrier(label="correct")
        for k, (i, j, l) in enumerate(BLOCKS):
            for value, target in ((1, i), (3, j), (2, l)):
                with qc.if_test((sz[k], value)):
                    qc.x(d[target])
        for value, block in ((1, 0), (3, 1), (2, 2)):
            with qc.if_test((sx, value)):
                qc.z(d[BLOCKS[block][0]])
        qc.barrier(label="decode")
        shor_decode_unitary(qc, d)
    elif mode == "coherent":
        for b in BLOCKS:
            qc.cx(d[b[0]], d[b[1]]); qc.cx(d[b[0]], d[b[2]])
            qc.ccx(d[b[1]], d[b[2]], d[b[0]])
        for b in BLOCKS:
            qc.h(d[b[0]])
        qc.cx(d[0], d[3]); qc.cx(d[0], d[6])
        qc.ccx(d[3], d[6], d[0])
    else:
        raise ValueError(mode)

    if measure:
        out = ClassicalRegister(1, "out")
        qc.add_register(out)
        _unprep(qc, d[0], state)
        qc.measure(d[0], out[0])
    return qc


def build(code: str, state="0", mode: str = "measure", noise: bool = True,
          measure: bool = True) -> QuantumCircuit:
    if code == "unencoded":
        return unencoded_circuit(state, measure=measure)
    if code == "bitflip":
        return bitflip_circuit(state, mode, noise, measure)
    if code == "shor":
        return shor_circuit(state, mode, noise, measure)
    raise ValueError(code)


N_DATA = {"unencoded": 1, "bitflip": 3, "shor": 9}
