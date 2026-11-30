# Results summary

Seed 20261130; 300,000 shots/point (wide scans), 1,000,000 shots/point (threshold scan); runtime 192 s.

## Repetition code (majority vote)

| d | bit-flip pseudo-threshold (P_L,bit = 2p/3, p < 0.7) | total pseudo-threshold (P_L = p, p < 0.7) | max abs z, MC vs exact |
|---|---|---|---|
| 3 | none: P_L,bit < 2p/3 for all p < 3/4 | none (P_L > p for all p) | 2.41 |
| 5 | none: P_L,bit < 2p/3 for all p < 3/4 | none (P_L > p for all p) | 1.67 |
| 7 | none: P_L,bit < 2p/3 for all p < 3/4 | none (P_L > p for all p) | 2.27 |
| 9 | none: P_L,bit < 2p/3 for all p < 3/4 | none (P_L > p for all p) | 2.32 |

## Steane [[7,1,3]] (lookup, X/Z separately)

* exact pseudo-threshold (P_L = p): **0.0811**
* MC pseudo-threshold: 0.0822
* leading order: P_L ~= 16.33 p^2 (147 failing weight-2 Paulis)
* max |z| MC vs exact: 1.62

## Rotated surface code (MWPM via PyMatching, X/Z independent)

| d | pseudo-threshold (P_L = p, MC interp.) |
|---|---|
| 3 | 0.0832 |
| 5 | 0.1041 |
| 7 | 0.1133 |
| 9 | 0.1197 |
| 11 | 0.1235 |
| 13 | 0.1267 |

d=3 exact-enumeration pseudo-threshold: 0.0828

Pairwise crossings P_L(d1) = P_L(d2) (bootstrap 1-sigma):

* d=3 vs d=5: 0.1348 +/- 0.0007
* d=5 vs d=7: 0.1410 +/- 0.0007
* d=7 vs d=9: 0.1444 +/- 0.0008
* d=9 vs d=11: 0.1476 +/- 0.0013
* d=11 vs d=13: 0.1471 +/- 0.0005

Same, X-logical failures only (bit-flip sector, q = 2p/3):

* d=3 vs d=5: 0.1392 +/- 0.0014  (q = 0.0928)
* d=5 vs d=7: 0.1428 +/- 0.0008  (q = 0.0952)
* d=7 vs d=9: 0.1447 +/- 0.0013  (q = 0.0965)
* d=9 vs d=11: 0.1495 +/- 0.0013  (q = 0.0997)
* d=11 vs d=13: 0.1470 +/- 0.0007  (q = 0.0980)

Finite-size-scaling fits P_L = A + Bx + Cx^2, x = (p - p_th) d^(1/nu):

* all_d: p_th = 0.1417 +/- 0.0001, nu = 1.73 +/- 0.00, chi2_red = 43.10 (dof 85)
* d>=5: p_th = 0.1439 +/- 0.0001, nu = 1.72 +/- 0.01, chi2_red = 22.24 (dof 70)
* d>=7: p_th = 0.1452 +/- 0.0001, nu = 1.72 +/- 0.01, chi2_red = 21.27 (dof 55)
* d>=9: p_th = 0.1461 +/- 0.0002, nu = 1.73 +/- 0.01, chi2_red = 25.43 (dof 40)
* d>=7_window_0.135-0.165: p_th = 0.1462 +/- 0.0001, nu = 1.67 +/- 0.02, chi2_red = 3.66 (dof 23)

Density-matrix vs enumeration max |diff|: 2.01e-15
