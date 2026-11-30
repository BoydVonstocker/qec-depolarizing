#!/usr/bin/env python
"""Qiskit experiments: 3-qubit bit-flip code and 9-qubit Shor code under
depolarizing and phase-flip noise.

Writes results/qiskit/*.csv, results/qiskit/summary.{json,md} and
figures/qiskit/*.png.

    python scripts/run_qiskit.py            # full run (a few minutes)
    python scripts/run_qiskit.py --quick    # smoke test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from qec_sim.qiskit_codes.analytic import closed_form, exact_infidelities, state_basis  # noqa: E402
from qec_sim.qiskit_codes.circuits import CARDINAL_STATES, build  # noqa: E402
from qec_sim.qiskit_codes.experiments import (  # noqa: E402
    fidelity, logical_error_shots, random_states, wilson)
from qec_sim.simulate import find_crossing  # noqa: E402

CODES = ["unencoded", "bitflip", "shor"]
LABEL = {"unencoded": "unencoded qubit", "bitflip": "3-qubit bit-flip code", "shor": "9-qubit Shor code"}
COLOR = {"unencoded": "k", "bitflip": "tab:orange", "shor": "tab:blue"}
NOISES = ["depolarizing", "phaseflip"]
NLABEL = {"depolarizing": "depolarizing noise", "phaseflip": "phase-flip noise"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--shots", type=int, default=50_000, help="shots per (code, noise, state, p)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-draw", action="store_true", help="skip circuit diagrams")
    a = ap.parse_args(argv)
    if a.quick:
        a.shots = 2_000

    res = ROOT / "results" / "qiskit"
    fig = ROOT / "figures" / "qiskit"
    res.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    seeds = iter(np.random.SeedSequence(a.seed).generate_state(100_000))

    p_shots = np.round(np.logspace(np.log10(0.005), np.log10(0.5), 6 if a.quick else 14), 6)
    p_dm = np.unique(np.round(np.concatenate([np.logspace(-3, np.log10(0.5), 8 if a.quick else 30),
                                              np.linspace(0.0, 0.5, 6 if a.quick else 26)]), 6))

    # ---------------- circuit diagrams ----------------
    if not a.no_draw:
        for code, mode, fold in (("bitflip", "measure", -1), ("shor", "measure", 40),
                                 ("bitflip", "coherent", -1), ("shor", "coherent", -1)):
            qc = build(code, "+", mode=mode)
            f = qc.draw("mpl", fold=fold, scale=0.7)
            f.savefig(fig / f"circuit_{code}_{mode}.png", dpi=150, bbox_inches="tight")
            plt.close(f)

    # ---------------- shot-based logical error rates ----------------
    rows = []
    for code in CODES:
        for kind in NOISES:
            for p in p_shots:
                ex = exact_infidelities(code, kind, float(p))
                for st in CARDINAL_STATES:
                    k, n = logical_error_shots(code, kind, float(p), st, a.shots, seed=int(next(seeds)))
                    lo, hi = wilson(k, n)
                    b = state_basis(st)
                    rows.append(dict(code=code, noise=kind, state=st, basis=b, p=float(p), shots=n,
                                     failures=k, rate=k / n, wilson_lo=lo, wilson_hi=hi,
                                     exact=ex[b], z=(k / n - ex[b]) / np.sqrt(max(ex[b] * (1 - ex[b]), 1e-300) / n)
                                     if ex[b] > 0 else (0.0 if k == 0 else np.inf)))
        print(f"shots: {code} done ({time.time() - t0:.0f}s)", flush=True)
    shots = pd.DataFrame(rows)
    shots.to_csv(res / "logical_error_shots.csv", index=False)

    # ---------------- density-matrix fidelities ----------------
    rows = []
    for code in CODES:
        for kind in NOISES:
            for p in p_dm:
                ex = exact_infidelities(code, kind, float(p))
                for st in CARDINAL_STATES:
                    F = fidelity(code, kind, float(p), st)
                    rows.append(dict(code=code, noise=kind, state=st, basis=state_basis(st), p=float(p),
                                     fidelity=F, exact_fidelity=1 - ex[state_basis(st)]))
        print(f"density matrix: {code} done ({time.time() - t0:.0f}s)", flush=True)
    dm = pd.DataFrame(rows)
    dm.to_csv(res / "fidelity_density_matrix.csv", index=False)
    avg = dm.groupby(["code", "noise", "p"], as_index=False).fidelity.mean().rename(columns={"fidelity": "avg_fidelity"})
    avg["exact_avg_fidelity"] = [1 - exact_infidelities(c, k, p)["avg"] for c, k, p in zip(avg.code, avg.noise, avg.p)]
    avg.to_csv(res / "average_fidelity.csv", index=False)

    # Haar-random input states (check that the 6 cardinal states give the Haar average)
    rows = []
    rs = random_states(4 if a.quick else 20, rng)
    for code in ("bitflip", "shor"):
        for kind in NOISES:
            for p in (0.05, 0.1, 0.2):
                Fs = [fidelity(code, kind, p, s) for s in rs]
                rows.append(dict(code=code, noise=kind, p=p, n_states=len(rs), mean_fidelity=float(np.mean(Fs)),
                                 sem=float(np.std(Fs, ddof=1) / np.sqrt(len(Fs))),
                                 exact_avg_fidelity=1 - exact_infidelities(code, kind, p)["avg"]))
    rnd = pd.DataFrame(rows)
    rnd.to_csv(res / "random_states.csv", index=False)

    # ---------------- gate-noise extra (circuit-level-like) ----------------
    rows = []
    p_gate = np.round(np.logspace(np.log10(0.001), np.log10(0.1), 4 if a.quick else 9), 6)
    for ratio in (1.0, 0.1):
      for code in CODES:
        for p in p_gate:
            k_tot = n_tot = 0
            for st in CARDINAL_STATES:
                k, n = logical_error_shots(code, "depolarizing", float(p), st, a.shots // 2,
                                           seed=int(next(seeds)), gate_p=float(p) * ratio)
                k_tot += k; n_tot += n
            lo, hi = wilson(k_tot, n_tot)
            rows.append(dict(code=code, gate_ratio=ratio, p=float(p), gate_p=float(p) * ratio, shots=n_tot, failures=k_tot,
                             avg_infidelity=k_tot / n_tot, wilson_lo=lo, wilson_hi=hi,
                             code_capacity_exact=exact_infidelities(code, "depolarizing", float(p))["avg"]))
    gate = pd.DataFrame(rows)
    gate.to_csv(res / "gate_noise_extra.csv", index=False)
    print(f"gate noise done ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- break-even / pseudo-thresholds ----------------
    summary = {"seed": a.seed, "shots_per_point": a.shots}
    be = {}
    for code in ("bitflip", "shor"):
        for kind in NOISES:
            f_avg = lambda p: exact_infidelities(code, kind, p)["avg"] - exact_infidelities("unencoded", kind, p)["avg"]  # noqa: E731
            x = find_crossing(f_avg, 1e-6, 0.49)  # exclude trivial p = 1/2 point
            per = {}
            for b in ("Z", "X", "Y"):
                fb = lambda p: exact_infidelities(code, kind, p)[b] - exact_infidelities("unencoded", kind, p)[b]  # noqa: E731
                per[b] = find_crossing(fb, 1e-6, 0.49)
            # sign at small p tells whether the code helps there
            helps = f_avg(1e-3) < 0
            be[f"{code}/{kind}"] = {"avg_fidelity_break_even_p": x, "helps_at_small_p": bool(helps),
                                    "per_basis_break_even_p": per}
    summary["break_even"] = be
    lead = {}
    for code in ("bitflip", "shor"):
        for kind in NOISES:
            p = 1e-4
            lead[f"{code}/{kind}"] = {"P_fail/p^2": exact_infidelities(code, kind, p)["P_fail"] / p ** 2,
                                      "P_fail/p": exact_infidelities(code, kind, p)["P_fail"] / p}
    summary["small_p_coefficients"] = lead
    summary["max_abs_dm_minus_exact"] = float(np.max(np.abs(dm.fidelity - dm.exact_fidelity)))
    finite = shots.z.replace([np.inf, -np.inf], np.nan).dropna()
    summary["shots_vs_exact"] = {"max_abs_z": float(finite.abs().max()), "n_points": int(len(finite)),
                                 "frac_abs_z_gt_2": float((finite.abs() > 2).mean()),
                                 "frac_abs_z_gt_3": float((finite.abs() > 3).mean()),
                                 "zero_exact_with_nonzero_counts": int(np.isinf(shots.z).sum())}
    summary["random_states_max_abs_dev_sigma"] = float(np.max(np.abs(rnd.mean_fidelity - rnd.exact_avg_fidelity) / rnd["sem"]))
    tab = {}
    for p in (0.01, 0.05, 0.1, 0.2):
        tab[str(p)] = {f"{c}/{k}": exact_infidelities(c, k, p)["avg"] for c in CODES for k in NOISES}
    summary["avg_infidelity_table"] = tab
    # gate-noise break-even (shots, interpolated)
    gb = {}
    from qec_sim.analysis import interp_crossing
    for ratio in (1.0, 0.1):
        for code in ("bitflip", "shor"):
            gg = gate[gate.gate_ratio == ratio]
            g = gg[gg.code == code].sort_values("p"); u = gg[gg.code == "unencoded"].sort_values("p")
            x = interp_crossing(np.log(g.p.to_numpy()), np.log(g.avg_infidelity.clip(lower=1e-9).to_numpy()),
                                np.log(u.avg_infidelity.clip(lower=1e-9).to_numpy()))
            gb[f"{code}/gate_p={ratio:g}p"] = None if x is None else float(np.exp(x))
    summary["gate_noise_break_even_p"] = gb
    summary["runtime_seconds"] = time.time() - t0
    (res / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---------------- figures ----------------
    pg = np.logspace(np.log10(p_shots.min()), np.log10(0.5), 300)
    for kind in NOISES:
        f, axes = plt.subplots(1, 3, figsize=(15, 4.6))
        for ax, (b, title) in zip(axes, (("Z", r"inputs $|0\rangle,|1\rangle$"),
                                         ("X", r"inputs $|+\rangle,|-\rangle$"),
                                         ("avg", "average over 6 cardinal states (= Haar avg)"))):
            for code in CODES:
                sub = shots[(shots.code == code) & (shots.noise == kind)]
                if b != "avg":
                    sub = sub[sub.basis == b]
                g = sub.groupby("p", as_index=False).agg(failures=("failures", "sum"), shots=("shots", "sum"))
                y = g.failures / g.shots
                lo, hi = zip(*[wilson(k, n) for k, n in zip(g.failures, g.shots)])
                m = y > 0
                ax.errorbar(g.p[m], y[m], yerr=[(y - np.array(lo))[m], (np.array(hi) - y)[m]], fmt="o", ms=4,
                            capsize=2, color=COLOR[code], label=f"{LABEL[code]} (Aer shots)")
                ex = [exact_infidelities(code, kind, p)[b] for p in pg]
                ax.plot(pg, ex, "-", color=COLOR[code], lw=1.2, alpha=0.8)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_ylim(1e-6, 1)
            ax.set_xlabel("physical error probability $p$"); ax.set_ylabel(r"logical error rate $1-F$")
            ax.set_title(f"{NLABEL[kind]}: {title}", fontsize=10)
            ax.grid(True, which="both", alpha=0.3)
        axes[0].legend(fontsize=8, loc="lower right")
        f.suptitle("Markers: Aer shots (95% Wilson); lines: exact analytic. Zero-count points omitted.", fontsize=9)
        f.tight_layout()
        f.savefig(fig / f"logical_error_{kind}.png", dpi=150)
        plt.close(f)

    # average fidelity (density matrix), linear
    f, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    pl = np.linspace(0, 0.5, 300)
    for ax, kind in zip(axes, NOISES):
        for code in CODES:
            g = avg[(avg.code == code) & (avg.noise == kind)]
            ax.plot(g.p, g.avg_fidelity, "o", ms=3, color=COLOR[code], label=f"{LABEL[code]} (Aer density matrix)")
            ax.plot(pl, [1 - exact_infidelities(code, kind, p)["avg"] for p in pl], "-", lw=1, color=COLOR[code])
        for code in ("bitflip", "shor"):
            x = be[f"{code}/{kind}"]["avg_fidelity_break_even_p"]
            if x and x < 0.5:
                ax.axvline(x, color=COLOR[code], ls=":", lw=1)
                ax.annotate(f"break-even\np={x:.3f}", (x, 0.72), color=COLOR[code], fontsize=8, ha="left")
        ax.set_xlim(0, 0.5); ax.set_ylim(0.6, 1.0)
        ax.set_xlabel("physical error probability $p$"); ax.set_ylabel(r"average fidelity $\bar F$")
        ax.set_title(f"{NLABEL[kind]}"); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower left")
    f.tight_layout(); f.savefig(fig / "average_fidelity.png", dpi=150); plt.close(f)

    # per-state fidelity grid
    f, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True, sharey=True)
    for i, kind in enumerate(NOISES):
        for j, code in enumerate(CODES):
            ax = axes[i, j]
            for st in CARDINAL_STATES:
                g = dm[(dm.code == code) & (dm.noise == kind) & (dm.state == st)].sort_values("p")
                ax.plot(g.p, g.fidelity, lw=1.5 if st in ("0", "+") else 1,
                        ls="-" if st in ("0", "1", "+", "-") else "--", label=fr"$|{st}\rangle$")
            ax.set_title(f"{LABEL[code]}, {NLABEL[kind]}", fontsize=9)
            ax.grid(alpha=0.3); ax.set_xlim(0, 0.5); ax.set_ylim(0.4, 1.01)
            if i == 1: ax.set_xlabel("$p$")
            if j == 0: ax.set_ylabel("fidelity $F$")
    axes[0, 0].legend(fontsize=8)
    f.tight_layout(); f.savefig(fig / "fidelity_per_state.png", dpi=150); plt.close(f)

    # error suppression: ratio of average infidelities, log-log
    f, ax = plt.subplots(figsize=(6.5, 5))
    pg2 = np.logspace(-3, np.log10(0.5), 300)
    for code, ls in (("bitflip", "-"), ("shor", "-")):
        for kind, mk in zip(NOISES, ("-", "--")):
            r = [exact_infidelities(code, kind, p)["avg"] / exact_infidelities("unencoded", kind, p)["avg"] for p in pg2]
            ax.plot(pg2, r, mk, color=COLOR[code], label=f"{LABEL[code]}, {NLABEL[kind]}")
            g = avg[(avg.code == code) & (avg.noise == kind) & (avg.p > 0)]
            u = avg[(avg.code == "unencoded") & (avg.noise == kind) & (avg.p > 0)]
            ax.plot(g.p, (1 - g.avg_fidelity.to_numpy()) / (1 - u.avg_fidelity.to_numpy()), "o", ms=2.5,
                    color=COLOR[code], alpha=0.6)
    ax.axhline(1, color="k", lw=1, ls=":")
    ax.text(1.1e-3, 1.15, "break-even (no gain)", fontsize=8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("physical error probability $p$")
    ax.set_ylabel(r"suppression ratio $(1-\bar F_{code})/(1-\bar F_{unenc})$")
    ax.set_title("Error suppression (<1 = encoding helps)\nlines: exact; dots: Aer density matrix")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8)
    f.tight_layout(); f.savefig(fig / "error_suppression.png", dpi=150); plt.close(f)

    # gate-noise extra
    f, ax = plt.subplots(figsize=(6.5, 5))
    for code in CODES:
        for ratio, fmt in ((1.0, "o-"), (0.1, "s--")):
            g = gate[(gate.code == code) & (gate.gate_ratio == ratio)].sort_values("p")
            y = g.avg_infidelity.to_numpy(); m = y > 0
            ax.errorbar(g.p[m], y[m], yerr=[(y - g.wilson_lo)[m], (g.wilson_hi - y)[m]], fmt=fmt, ms=3.5, capsize=2,
                        lw=1, color=COLOR[code], label=f"{LABEL[code]}: gate p = {ratio:g} p")
        ax.plot(g.p, g.code_capacity_exact, ":", color=COLOR[code], lw=1.2, label=f"{LABEL[code]}: code capacity (exact)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("data depolarizing probability $p$"); ax.set_ylabel(r"average infidelity $1-\bar F$")
    ax.set_title("Extra: noisy encoding/syndrome/decoding gates\n(1q depol. on h/x/z/s, 2q depol. on cx; Aer shots)", fontsize=10)
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7)
    f.tight_layout(); f.savefig(fig / "gate_noise_extra.png", dpi=150); plt.close(f)

    # ---------------- markdown summary ----------------
    L = ["# Qiskit results summary", "", f"seed {a.seed}, {a.shots:,} shots per (code, noise, state, p); "
         f"runtime {summary['runtime_seconds']:.0f} s", "",
         "## Average infidelity 1 - F_avg (exact; Aer density matrix agrees to "
         f"{summary['max_abs_dm_minus_exact']:.1e})", "",
         "| p | unenc. depol | bit-flip depol | Shor depol | unenc. phase | bit-flip phase | Shor phase |",
         "|---|---|---|---|---|---|---|"]
    for p, v in tab.items():
        L.append(f"| {p} | {v['unencoded/depolarizing']:.4g} | {v['bitflip/depolarizing']:.4g} | {v['shor/depolarizing']:.4g} | "
                 f"{v['unencoded/phaseflip']:.4g} | {v['bitflip/phaseflip']:.4g} | {v['shor/phaseflip']:.4g} |")
    L += ["", "## Break-even (average fidelity of code = unencoded qubit)", ""]
    for k, v in be.items():
        x = v["avg_fidelity_break_even_p"]
        s = f"p = {x:.4f}" if x else "none in (0, 0.5)"
        L.append(f"* {k}: {s}; code helps at small p: {v['helps_at_small_p']}; per basis {v['per_basis_break_even_p']}")
    L += ["", "## Small-p behaviour of P_fail", ""]
    for k, v in lead.items():
        L.append(f"* {k}: P_fail/p = {v['P_fail/p']:.3f}, P_fail/p^2 = {v['P_fail/p^2']:.1f}")
    s = summary["shots_vs_exact"]
    L += ["", "## Validation", "",
          f"* Aer shots vs exact: {s['n_points']} points, max |z| = {s['max_abs_z']:.2f}, "
          f"fraction |z|>2 = {s['frac_abs_z_gt_2']:.3f}, |z|>3 = {s['frac_abs_z_gt_3']:.3f}; "
          f"points with exact=0 but nonzero counts: {s['zero_exact_with_nonzero_counts']}",
          f"* Haar-random states vs 6-state average: max deviation {summary['random_states_max_abs_dev_sigma']:.2f} sigma",
          "", "## Extra: gate noise (data p + gate p, Aer shots)", ""]
    for code, x in gb.items():
        L.append(f"* {code}: break-even p ~ {x:.4f}" if x else f"* {code}: no break-even on grid 0.001-0.1")
    (res / "summary.md").write_text("\n".join(L))
    print("\n".join(L))
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
