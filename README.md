# Quantum Error Correction Under Depolarizing and Phase-Flip Noise

**Headline project:** the 3-qubit bit-flip code and Shor's 9-qubit code, implemented in
**Qiskit**, used to study logical error rates under depolarizing and phase-flip noise. It includes an
analysis of fidelity and error suppression as a function of noise strength, and a technical LaTeX report.

**[Technical report (PDF)](report/report.pdf)** · LaTeX source: [`report/report.tex`](report/report.tex)

Part II below extends the study with a numpy Pauli-frame simulator for the Steane [[7,1,3]] code and
rotated surface codes (threshold ≈ 14.7 %).

---

## Part I: Bit-flip and Shor codes in Qiskit

### What is implemented (`src/qec_sim/qiskit_codes/`)

| file | content |
|---|---|
| `circuits.py` | encoding, noise window (`id` gates), syndrome extraction with ancillas + mid-circuit measurement, classically controlled correction (`if_test`), decoding; plus an equivalent ancilla-free coherent (Toffoli) decoder for density-matrix runs |
| `noise_models.py` | `qiskit_aer.noise` models: `depolarizing_error(4p/3, 1)` = (1−p)ρ + p/3(XρX+YρY+ZρZ), and phase flip `pauli_error([("Z", p), ("I", 1−p)])` on the data qubits only (code capacity); optional depolarizing gate noise |
| `experiments.py` | shot-based logical error rates (Aer stabilizer method, Wilson intervals); exact output fidelities (Aer `density_matrix` + `state_fidelity`) |
| `analytic.py` | closed-form logical error rates and exact 4ⁿ Pauli enumeration (includes Y correlations) |

Circuit (bit-flip code, input |+⟩):

![bit-flip circuit](figures/qiskit/circuit_bitflip_measure.png)

Circuit (Shor code, 17 qubits: 9 data and 8 ancillas, laid out by stage; same gates as the simulated
Qiskit circuit, drawn with quantikz from `report/make_shor_quantikz.py`):

![Shor circuit](figures/qiskit/shor_circuit_quantikz.png)

Qiskit's own drawings of the same circuit, one stage per panel, are
`figures/qiskit/shor_stage_*.png`, and the full unfolded drawing is
[`circuit_shor_measure.png`](figures/qiskit/circuit_shor_measure.png).

### Key results (code capacity; exact values, all confirmed by Aer)

Small-p behaviour and break-even (average fidelity of the encoded qubit = bare qubit):

| code | noise | logical failure P_fail (small p) | avg-fidelity break-even p* |
|---|---|---|---|
| 3-qubit bit-flip | phase flip | 3p (no correction of Z at all) | none, always **worse** (3× at small p) |
| 3-qubit bit-flip | depolarizing | ≈ 2p (Z part uncorrected) | none, always **worse** (2× at small p) |
| 9-qubit Shor | phase flip | 27 p² | **0.0499** |
| 9-qubit Shor | depolarizing | 16 p² | **0.0848** |

Average infidelity 1 − F̄ (bare qubit: 2p/3):

| p | bare | bit-flip (depol.) | Shor (depol.) | bit-flip (phase) | Shor (phase) |
|---|---|---|---|---|---|
| 0.01 | 0.00667 | 0.0132 | **0.00103** | 0.0196 | **0.00170** |
| 0.05 | 0.0333 | 0.0634 | **0.0223** | 0.0903 | 0.0334 |
| 0.10 | **0.0667** | 0.121 | 0.0744 | 0.163 | 0.0997 |

Closed forms, with q = 2p/3, maj₃(x) = 3x² − 2x³ and odd₃(x) = [1 − (1 − 2x)³]/2:

* bit-flip code, phase noise: 1 − F(|±⟩) = odd₃(p) = 3p − 6p² + 4p³, while 1 − F(|0⟩, |1⟩) = 0
* bit-flip code, depolarizing: 1 − F(|0⟩) = maj₃(q), 1 − F(|+⟩) = odd₃(q)
* Shor, phase noise: 1 − F(|0⟩) = maj₃(odd₃(p)) ≈ 27p², while 1 − F(|+⟩) = 0 (physical Z errors act as *logical bit flips* in Shor's basis)
* Shor, depolarizing: 1 − F(|0⟩) = maj₃(odd₃(q)) ≈ 12p², 1 − F(|+⟩) = odd₃(maj₃(q)) ≈ 4p²

![average fidelity](figures/qiskit/average_fidelity.png)
![logical error, depolarizing](figures/qiskit/logical_error_depolarizing.png)
![logical error, phase flip](figures/qiskit/logical_error_phaseflip.png)
![error suppression](figures/qiskit/error_suppression.png)

More figures: [`fidelity_per_state.png`](figures/qiskit/fidelity_per_state.png) and
[`gate_noise_extra.png`](figures/qiskit/gate_noise_extra.png).

**Validation.** Aer density-matrix fidelities match the closed forms and the exact enumeration to
8 × 10⁻¹⁵. Of the 504 shot-based points (50 000 shots each), 4.0 % lie outside 2σ and 0.2 % outside 3σ,
which is what binomial noise predicts. Haar-random inputs agree with the 6-state average within 1.6σ.

**Extra, honest caveat.** When the encoding, syndrome and decoding gates are noisy as well
(depolarizing gate error p or p/10), neither code reaches break-even for 10⁻³ ≤ p ≤ 0.1. These
textbook circuits are not fault tolerant: one CNOT fault can cause a logical error.

### Run it

```bash
pip install -r requirements.txt
python scripts/run_qiskit.py          # ~5.5 min on 8 cores; writes results/qiskit/*.csv and figures/qiskit/*.png
python scripts/run_qiskit.py --quick  # smoke test (~20 s)
pytest tests/test_qiskit_codes.py     # circuit tests
cd report && latexmk -pdf report.tex  # rebuild the report
```

Outputs: `results/qiskit/logical_error_shots.csv`, `fidelity_density_matrix.csv`,
`average_fidelity.csv`, `random_states.csv`, `gate_noise_extra.csv`, `summary.json` and `summary.md`.

---

# Part II: Extended study with Steane and surface codes (numpy Pauli-frame simulation)

Monte Carlo (Pauli-frame) and exact simulations of three families of
stabilizer codes under i.i.d. single-qubit **depolarizing noise** in the
**code-capacity** model:

| code | parameters | decoder |
|---|---|---|
| bit-flip repetition code | [[d, 1]] (bit-flip distance d, phase-flip distance 1) | majority vote |
| Steane code | [[7, 1, 3]] | minimum-weight syndrome lookup, X and Z decoded separately |
| rotated planar surface code | [[d², 1, d]], d = 3 … 13 | minimum-weight perfect matching ([PyMatching](https://github.com/oscarhiggott/PyMatching)), X and Z decoded separately |

Everything in Part II (tables, CSV, figures) is reproduced by one command,
`python scripts/run_all.py`, in about 3 minutes on 6 CPU cores.

![Surface-code threshold](figures/surface_code_threshold.png)

---

## 1. Physics background

### 1.1 The depolarizing channel

The single-qubit depolarizing channel with error probability `p` is

$$
\mathcal{E}_p(\rho) = (1-p)\,\rho + \frac{p}{3}\left(X\rho X + Y\rho Y + Z\rho Z\right),
$$

with Kraus operators $\{\sqrt{1-p}\,I,\ \sqrt{p/3}\,X,\ \sqrt{p/3}\,Y,\ \sqrt{p/3}\,Z\}$.
Equivalently $\mathcal{E}_p(\rho) = (1-\tfrac{4p}{3})\rho + \tfrac{4p}{3}\,\tfrac{I}{2}$, so at
$p = 3/4$ the output is maximally mixed. On the Bloch sphere it shrinks every
vector by $1 - 4p/3$. Because it is a *Pauli channel*, it can be simulated
exactly by sampling a random Pauli per qubit. (Twirling any channel over the
Pauli group produces a Pauli channel, which is why Pauli noise is the
standard benchmark model.)

**Binary symplectic form.** A Pauli operator on n qubits is (up to phase)
$X^{\mathbf x} Z^{\mathbf z}$ with $\mathbf x, \mathbf z \in \mathbb{F}_2^n$:

| Pauli | (x, z) | probability |
|---|---|---|
| I | (0,0) | 1 − p |
| X | (1,0) | p/3 |
| Y | (1,1) | p/3 |
| Z | (0,1) | p/3 |

So each qubit has an **X component with marginal probability q = 2p/3** and
a Z component with the same marginal, but the two are **correlated**:
$P(x{=}1, z{=}1) = p/3 \neq q^2$. Two Paulis commute iff the symplectic
product $\mathbf x_1\cdot\mathbf z_2 + \mathbf z_1\cdot\mathbf x_2$ is 0 (mod 2).

### 1.2 Stabilizer and CSS codes

An $[[n,k,d]]$ stabilizer code is the joint +1 eigenspace of an abelian
subgroup $\mathcal S$ of the Pauli group with $-I \notin \mathcal S$. Measuring
the generators gives the **syndrome**: the error $E$ flips the outcome of each
generator it anticommutes with. **Logical operators** commute with all of
$\mathcal S$ but are not in $\mathcal S$; the distance $d$ is the minimum weight
of a nontrivial logical operator.

A **CSS code** has generators that are purely X-type (rows of $H_X$) or purely
Z-type (rows of $H_Z$), with $H_X H_Z^{\mathsf T} = 0$ (mod 2). Then

* an X error $\mathbf e_x$ has syndrome $H_Z \mathbf e_x$,
* a Z error $\mathbf e_z$ has syndrome $H_X \mathbf e_z$,

and the two halves can be decoded separately. After a correction
$\mathbf c_x$ (with $H_Z\mathbf c_x = H_Z \mathbf e_x$), the residual
$\mathbf r_x = \mathbf e_x + \mathbf c_x$ is either a stabilizer (success,
this is *degeneracy*) or a logical operator. Failure is detected by the
symplectic product with the conjugate logicals:

$$
\text{fail}_X = [\,L_Z\,\mathbf r_x \neq 0\,],\qquad
\text{fail}_Z = [\,L_X\,\mathbf r_z \neq 0\,],\qquad
\text{fail} = \text{fail}_X \lor \text{fail}_Z .
$$

This is exactly what the Pauli-frame simulator computes, fully vectorized
with numpy (no state vectors needed), see `src/qec_sim/simulate.py`.

### 1.3 Noise models: code capacity vs phenomenological vs circuit level

* **Code capacity** (this project): perfect encoding and perfect syndrome
  measurement; one round of depolarizing noise on the data qubits only.
  Thresholds measured here are properties of the *code + decoder* alone.
* **Phenomenological**: syndrome measurement outcomes are also flipped with
  some probability, so syndromes must be repeated ~d times and decoded in
  space-time (3D matching graph). Surface-code MWPM threshold drops to ≈3 %.
* **Circuit level**: every gate, preparation and measurement in the syndrome
  extraction circuit is noisy; thresholds drop to ≈0.5–1 %.

The package structure (noise sampler → syndrome → decoder → logical check) is
designed so a phenomenological model can be added by stacking syndrome
rounds; this is left as future work.

### 1.4 Thresholds and pseudo-thresholds

* **Pseudo-threshold** of a single code: the $p^*$ where the encoded qubit is
  as good as a bare one, $P_L(p^*) = p^*$ (for depolarizing noise a bare
  qubit fails with probability $p$).
* **Threshold** $p_{th}$ of a code family: below $p_{th}$, $P_L \to 0$ as
  $d\to\infty$; above, $P_L$ grows with $d$. It shows up as the crossing point
  of the $P_L(p)$ curves for different $d$. Near $p_{th}$ we use the
  finite-size-scaling (FSS) ansatz
  $P_L \approx A + Bx + Cx^2$, $x = (p-p_{th})\,d^{1/\nu}$.

Reference values: with independent X/Z MWPM, the bit-flip threshold of the
toric/surface code is $q_{th} \approx 10.3\%$ [Wang, Harrington & Preskill 2003],
so the code-capacity *depolarizing* threshold is commonly quoted as
$p_{th} = \tfrac32 q_{th} \approx 15.5\%$. A decoder that exploits the X/Z
correlation optimally reaches ≈18.9 % [Bombin et al. 2012].

---

## 2. Results

All numbers below come from `results/summary.md` / `results/summary.json`
(seed 20261130; 300 000 shots per point for the wide scans, 1 000 000 shots
per point for the threshold scan). Error bars in the plots are 95 % Wilson
score intervals.

### 2.1 Repetition code (majority vote)

Majority voting fails iff more than $(d-1)/2$ qubits carry an X component:

$$
P_{L}^{\text{bit}}(p) = \sum_{k=(d+1)/2}^{d}\binom{d}{k} q^k (1-q)^{d-k},\qquad q=\tfrac{2p}{3}
$$

(for d = 3: $3q^2 - 2q^3$). A logical **phase** flip happens iff an odd number
of qubits carry a Z component: $P_L^{\text{phase}} = \tfrac12[1-(1-2q)^d]$,
which *grows* with d. Note that the total failure is **not**
$1-(1-P^{\text{bit}})(1-P^{\text{phase}})$, because Y errors correlate the two;
the exact total is computed by enumerating all $4^n$ Paulis. (With our
statistics, the independence formula would disagree with the Monte Carlo by up
to 12 σ at d = 3, a direct illustration of the X/Z correlation.)

![Repetition code](figures/repetition_code.png)

* Monte Carlo agrees with the exact formulas everywhere (max |z| ≤ 2.4 over
  18 points per distance).
* The bit-flip sector has a threshold only at the trivial point $q = 1/2$
  ($p = 3/4$); below that, larger d is always better against bit flips.
* Against full depolarizing noise the repetition code is **worse than an
  unencoded qubit for every p** (no pseudo-threshold), because it cannot
  detect Z errors.

### 2.2 Steane [[7,1,3]] code

Lookup decoding corrects every weight-1 Pauli (a Y is corrected by the X
*and* the Z decoder). Any two X components (or two Z components) cause a
logical failure, because the Hamming code is perfect. Exact enumeration over
all $4^7 = 16384$ Paulis gives 147 failing weight-2 errors, so

$$
P_L(p) = 147\,(p/3)^2 + O(p^3) \approx 16.3\,p^2 .
$$

| quantity | value |
|---|---|
| pseudo-threshold (exact enumeration) | **p\* = 0.0811** |
| pseudo-threshold (MC, log-interp.) | 0.0822 |
| max abs z, MC vs exact (18 points) | 1.62 |

![Steane code](figures/steane_code.png)

### 2.3 Rotated surface code, MWPM

![Surface code log-log](figures/surface_code_loglog.png)

**Pseudo-thresholds** ($P_L = p$, MC interpolated in log-log):

| d | 3 | 5 | 7 | 9 | 11 | 13 |
|---|---|---|---|---|---|---|
| p\* | 0.0832 (exact: 0.0828) | 0.1041 | 0.1133 | 0.1197 | 0.1235 | 0.1267 |

For d = 3, exact enumeration over all $4^9$ Paulis gives 144 failing weight-2
errors, i.e. $P_L \approx 16\,p^2$, essentially the same leading behaviour as
the Steane code.

**Threshold.** Crossing points of consecutive distances (any logical error;
bootstrap 1σ statistical errors):

| pair | crossing p | X-logical only: p (q = 2p/3) |
|---|---|---|
| 3 / 5 | 0.1348 ± 0.0007 | 0.1392 (0.0928) |
| 5 / 7 | 0.1410 ± 0.0007 | 0.1428 (0.0952) |
| 7 / 9 | 0.1444 ± 0.0008 | 0.1447 (0.0965) |
| 9 / 11 | 0.1476 ± 0.0013 | 0.1495 (0.0997) |
| 11 / 13 | 0.1471 ± 0.0005 | 0.1470 (0.0980) |

FSS fits (quadratic ansatz):

| data used | p_th | ν | χ²/dof |
|---|---|---|---|
| all d, 0.12 ≤ p ≤ 0.19 | 0.1417 | 1.73 | 43 |
| d ≥ 7, 0.12 ≤ p ≤ 0.19 | 0.1452 | 1.72 | 21 |
| d ≥ 9, 0.12 ≤ p ≤ 0.19 | 0.1461 | 1.73 | 25 |
| d ≥ 7, 0.135 ≤ p ≤ 0.165 | **0.1462** | 1.67 | 3.7 |

![FSS collapse](figures/surface_code_fss_collapse.png)

**Honest reading of these numbers.** The crossings drift upward with d
(0.135 → 0.147) and only level off for the largest pairs. The formal
statistical errors of the FSS fits (~±0.0001) are far smaller than this
systematic drift, and χ²/dof > 1 shows that the simple ansatz does not fully
describe small-d data. Our best estimate is

$$
p_{th} \approx 0.147 \pm 0.002 \quad (\text{equivalently } q_{th} \approx 0.098 \pm 0.002 \text{ per X/Z sector}),
$$

where the error is a systematic estimate from the spread of the large-d
crossings and FSS fits. This is a little below the commonly quoted asymptotic
value of ≈15.5 % (q ≈ 10.3 %). The remaining gap is consistent with the
finite-size drift still visible in our data (open boundaries of the planar
code cause stronger finite-size effects than the toric code); we did not
push to larger d to close it.

### 2.4 All codes together

![Comparison](figures/all_codes_comparison.png)

### 2.5 Validation

* **Density-matrix check.** `src/qec_sim/density_matrix.py` encodes logical
  $|0_L\rangle, |+_L\rangle, |{+i}_L\rangle$, applies the depolarizing
  Kraus channel to every qubit, applies the full recovery channel
  $R(\rho) = \sum_s C_s P_s \rho P_s C_s^\dagger$ and extracts the effective
  logical Pauli channel $(p_I, p_X, p_Y, p_Z)$. For the 3-qubit code and the
  Steane code it agrees with the Pauli-frame enumeration to 2 × 10⁻¹⁵
  (`results/density_matrix_validation.csv`), and for the 3-qubit code it
  reproduces $3q^2-2q^3$.
* **Exact enumeration vs MC** for the repetition codes (d ≤ 9), Steane and
  d = 3 surface code: all MC points within 2.5 σ.
* **MWPM fallback.** If PyMatching is not installed, an exact (slow) MWPM
  decoder built on networkx' blossom algorithm is used; a test checks that
  it returns corrections of the same minimum weight as PyMatching.

---

## 3. Repository layout

```
qec-depolarizing/
├── src/qec_sim/
│   ├── noise.py            # depolarizing sampler (Pauli frame) + Kraus / density-matrix helpers
│   ├── codes/
│   │   ├── base.py         # CSSCode container, validity checks, GF(2) rank
│   │   ├── repetition.py   # distance-d bit-flip repetition code
│   │   ├── steane.py       # [[7,1,3]] Steane code
│   │   ├── shor.py         # [[9,1,3]] Shor code (exact reference for Part I)
│   │   └── surface.py      # rotated planar surface code [[d^2,1,d]]
│   ├── decoders.py         # lookup, majority, MWPM (PyMatching / networkx fallback)
│   ├── simulate.py         # Monte Carlo, exact 4^n enumeration, analytic formulas
│   ├── density_matrix.py   # exact density-matrix validation for small codes
│   ├── analysis.py         # crossings, pseudo-thresholds, FSS fits
│   └── plotting.py         # figures
├── src/qec_sim/qiskit_codes/  # Part I: Qiskit circuits, noise models, experiments, analytic rates
├── scripts/run_all.py      # CLI: numpy study (Part II), writes results/ and figures/
├── scripts/run_qiskit.py   # CLI: Qiskit study (Part I), writes results/qiskit/ and figures/qiskit/
├── report/                 # LaTeX report (report.tex, references.bib, report.pdf)
├── tests/                  # pytest suite (numpy + Qiskit tests)
├── results/                # results.csv, summary.json, summary.md, density_matrix_validation.csv
├── figures/                # PNG figures
├── requirements.txt, pyproject.toml, LICENSE, .gitignore
```

`results/results.csv` columns: experiment, code, family, distance, n,
decoder, p, shots, fail_x, fail_z, fail_any, p_logical_x, p_logical_z,
p_logical, stderr, wilson_lo, wilson_hi, analytic_bitflip, exact_p_logical,
z_score_vs_exact.

## 4. How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # or: pip install -e ".[dev]"

pytest                                   # full test suite (~1-2 min with the Qiskit tests)
python scripts/run_all.py                # full run, ~3 min on 6 cores
python scripts/run_all.py --quick        # smoke test, a few seconds
python scripts/run_all.py --help         # seeds, shots, distances, workers
```

Useful options: `--seed`, `--shots`, `--threshold-shots`,
`--surface-distances 3 5 7 9`, `--threshold-distances 3 5 7 9 11 13`,
`--rep-distances`, `--workers`.

Minimal API example:

```python
import numpy as np
from qec_sim import rotated_surface_code, make_decoder, simulate_code_capacity

code = rotated_surface_code(5)
dec = make_decoder(code)                 # MWPM for surface codes
r = simulate_code_capacity(code, dec, p=0.08, shots=100_000, rng=np.random.default_rng(1))
print(r.p_logical, r.wilson())
```

## 5. Limitations and possible extensions

* Code capacity only: no measurement errors (phenomenological) and no
  circuit-level noise.
* X and Z are decoded independently, which ignores the Y correlation; a
  correlated decoder (e.g. iterative reweighting, belief-matching, or tensor
  network ML decoding) would raise the depolarizing threshold toward ~18.9 %.
* Unit edge weights (fine for i.i.d. noise).
* Very low logical error rates for large d at small p have few or zero
  failures; such points are noisy or omitted from log plots.

## References

1. M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information*, ch. 8 and 10.
2. D. Gottesman, *Stabilizer Codes and Quantum Error Correction*, PhD thesis (1997), arXiv:quant-ph/9705052.
3. A. M. Steane, "Error correcting codes in quantum theory", PRL 77, 793 (1996).
4. E. Dennis, A. Kitaev, A. Landahl, J. Preskill, "Topological quantum memory", J. Math. Phys. 43, 4452 (2002).
5. C. Wang, J. Harrington, J. Preskill, "Confinement-Higgs transition in a disordered gauge theory and the accuracy threshold for quantum memory", Ann. Phys. 303, 31 (2003).
6. H. Bombin, R. S. Andrist, M. Ohzeki, H. G. Katzgraber, M. A. Martin-Delgado, "Strong resilience of topological codes to depolarization", PRX 2, 021004 (2012).
7. A. G. Fowler, M. Mariantoni, J. M. Martinis, A. N. Cleland, "Surface codes: Towards practical large-scale quantum computation", PRA 86, 032324 (2012).
8. O. Higgott and C. Gidney, "Sparse Blossom: correcting a million errors per core second with minimum-weight matching", arXiv:2303.15933 (2023).

## License

MIT, see [LICENSE](LICENSE).
