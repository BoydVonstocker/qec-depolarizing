# Qiskit results summary

seed 20261130, 50,000 shots per (code, noise, state, p); runtime 319 s

## Average infidelity 1 - F_avg (exact; Aer density matrix agrees to 8.4e-15)

| p | unenc. depol | bit-flip depol | Shor depol | unenc. phase | bit-flip phase | Shor phase |
|---|---|---|---|---|---|---|
| 0.01 | 0.006667 | 0.0132 | 0.001029 | 0.006667 | 0.0196 | 0.001695 |
| 0.05 | 0.03333 | 0.06341 | 0.02227 | 0.03333 | 0.09033 | 0.0334 |
| 0.1 | 0.06667 | 0.1206 | 0.07443 | 0.06667 | 0.1627 | 0.0997 |
| 0.2 | 0.1333 | 0.2181 | 0.2086 | 0.1333 | 0.2613 | 0.227 |

## Break-even (average fidelity of code = unencoded qubit)

* bitflip/depolarizing: none in (0, 0.5); code helps at small p: False; per basis {'Z': None, 'X': None, 'Y': None}
* bitflip/phaseflip: none in (0, 0.5); code helps at small p: False; per basis {'Z': None, 'X': None, 'Y': None}
* shor/depolarizing: p = 0.0848; code helps at small p: True; per basis {'Z': 0.07477682279899521, 'X': 0.20270750015745226, 'Y': 0.05162124837633192}
* shor/phaseflip: p = 0.0499; code helps at small p: True; per basis {'Z': None, 'X': None, 'Y': 0.049851215218621014}

## Small-p behaviour of P_fail

* bitflip/depolarizing: P_fail/p = 2.000, P_fail/p^2 = 19998.0
* bitflip/phaseflip: P_fail/p = 2.999, P_fail/p^2 = 29994.0
* shor/depolarizing: P_fail/p = 0.002, P_fail/p^2 = 16.0
* shor/phaseflip: P_fail/p = 0.003, P_fail/p^2 = 27.0

## Validation

* Aer shots vs exact: 504 points, max |z| = 3.09, fraction |z|>2 = 0.040, |z|>3 = 0.002; points with exact=0 but nonzero counts: 0
* Haar-random states vs 6-state average: max deviation 1.63 sigma

## Extra: gate noise (data p + gate p, Aer shots)

* bitflip/gate_p=1p: no break-even on grid 0.001-0.1
* shor/gate_p=1p: no break-even on grid 0.001-0.1
* bitflip/gate_p=0.1p: no break-even on grid 0.001-0.1
* shor/gate_p=0.1p: no break-even on grid 0.001-0.1