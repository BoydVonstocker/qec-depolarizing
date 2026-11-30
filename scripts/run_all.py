#!/usr/bin/env python
"""Run every simulation, write results/*.csv + results/summary.{json,md}
and figures/*.png.

Example
-------
    python scripts/run_all.py                   # full run (~ a few minutes)
    python scripts/run_all.py --quick           # smoke test (seconds)
    python scripts/run_all.py --shots 400000 --threshold-shots 1000000 --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qec_sim import (  # noqa: E402
    exact_failure_enumerator,
    exact_logical_error_rate,
    make_decoder,
    repetition_bitflip_analytic,
    repetition_code,
    rotated_surface_code,
    simulate_code_capacity,
    steane_code,
)
from qec_sim.analysis import fss_fit, pairwise_crossings, pseudo_threshold_mc  # noqa: E402
from qec_sim.density_matrix import logical_channel  # noqa: E402
from qec_sim.simulate import find_crossing, repetition_phaseflip_analytic  # noqa: E402
from qec_sim import plotting  # noqa: E402


@lru_cache(maxsize=None)
def get_code_and_decoder(family: str, d: int):
    code = {"repetition": lambda: repetition_code(d),
            "steane": steane_code,
            "surface": lambda: rotated_surface_code(d)}[family]()
    return code, make_decoder(code)


def run_job(args):
    family, d, p, shots, seed, experiment = args
    code, dec = get_code_and_decoder(family, d)
    rng = np.random.default_rng(seed)
    r = simulate_code_capacity(code, dec, p, shots, rng)
    row = r.as_dict()
    row["experiment"] = experiment
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--shots", type=int, default=300_000, help="shots per point (wide scans)")
    ap.add_argument("--threshold-shots", type=int, default=1_000_000,
                    help="shots per point for the surface-code threshold scan")
    ap.add_argument("--surface-distances", type=int, nargs="+", default=[3, 5, 7, 9])
    ap.add_argument("--threshold-distances", type=int, nargs="+", default=[3, 5, 7, 9, 11, 13])
    ap.add_argument("--rep-distances", type=int, nargs="+", default=[3, 5, 7, 9])
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--quick", action="store_true", help="tiny run for smoke testing")
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--figures-dir", default=str(ROOT / "figures"))
    a = ap.parse_args(argv)

    if a.quick:
        a.shots, a.threshold_shots = 5_000, 10_000
        a.surface_distances, a.threshold_distances, a.rep_distances = [3, 5], [3, 5, 7], [3, 5]

    res_dir, fig_dir = Path(a.results_dir), Path(a.figures_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---------------- parameter grids ----------------
    p_rep = np.unique(np.round(np.logspace(-2, np.log10(0.7), 18), 6))
    p_steane = np.unique(np.round(np.logspace(np.log10(0.005), np.log10(0.5), 18), 6))
    p_surf = np.unique(np.round(np.concatenate([np.logspace(-2, np.log10(0.3), 14),
                                                np.linspace(0.06, 0.20, 8)]), 6))
    p_thr = np.round(np.linspace(0.12, 0.19, 15), 6)

    jobs = []
    for d in a.rep_distances:
        jobs += [("repetition", d, p, a.shots, "repetition") for p in p_rep]
    jobs += [("steane", 3, p, a.shots, "steane") for p in p_steane]
    for d in a.surface_distances:
        jobs += [("surface", d, p, a.shots, "surface_wide") for p in p_surf]
    for d in a.threshold_distances:
        jobs += [("surface", d, p, a.threshold_shots, "surface_threshold") for p in p_thr]

    seeds = np.random.SeedSequence(a.seed).spawn(len(jobs))
    payload = [(f, d, float(p), int(s), sd, e) for (f, d, p, s, e), sd in zip(jobs, seeds)]
    # biggest jobs first for load balance
    order = sorted(range(len(payload)), key=lambda i: -payload[i][3] * (payload[i][1] ** 2))
    print(f"Running {len(payload)} Monte Carlo jobs on {a.workers} worker(s)...", flush=True)
    rows = [None] * len(payload)
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = {i: ex.submit(run_job, payload[i]) for i in order}
            for k, i in enumerate(order):
                rows[i] = futs[i].result()
                if (k + 1) % 20 == 0:
                    print(f"  {k + 1}/{len(payload)} done ({time.time() - t0:.0f}s)", flush=True)
    else:
        for k, i in enumerate(order):
            rows[i] = run_job(payload[i])
    df = pd.DataFrame(rows)

    # analytic / exact columns
    exact = {}
    code_r3, dec_r3 = get_code_and_decoder("repetition", 3)
    st_code, st_dec = get_code_and_decoder("steane", 3)
    s3_code, s3_dec = get_code_and_decoder("surface", 3)
    exact["steane"] = exact_failure_enumerator(st_code, st_dec)
    exact["surface3"] = exact_failure_enumerator(s3_code, s3_dec)
    df["exact_p_logical"] = np.nan
    df["analytic_bitflip"] = np.nan
    m = df.family == "repetition"
    df.loc[m, "analytic_bitflip"] = [repetition_bitflip_analytic(d, p) for d, p in zip(df[m].distance, df[m].p)]
    # NB: the total failure is NOT 1-(1-P_bit)(1-P_phase): Y errors correlate
    # bit and phase flips, so we use exact 4^n enumeration (n <= 9).
    for d in a.rep_distances:
        if d <= 9:
            c, dcd = get_code_and_decoder("repetition", d)
            exact[f"rep{d}"] = exact_failure_enumerator(c, dcd)
    df.loc[m, "exact_p_logical"] = [
        float(exact_logical_error_rate(exact[f"rep{d}"], p)) if f"rep{d}" in exact else np.nan
        for d, p in zip(df[m].distance, df[m].p)]
    m = df.family == "steane"
    df.loc[m, "exact_p_logical"] = exact_logical_error_rate(exact["steane"], df[m].p.to_numpy())
    m = (df.family == "rotated_surface") & (df.distance == 3)
    df.loc[m, "exact_p_logical"] = exact_logical_error_rate(exact["surface3"], df[m].p.to_numpy())
    df["z_score_vs_exact"] = (df.p_logical - df.exact_p_logical) / np.sqrt(
        df.exact_p_logical * (1 - df.exact_p_logical) / df.shots)

    cols = ["experiment", "code", "family", "distance", "n", "decoder", "p", "shots", "fail_x", "fail_z",
            "fail_any", "p_logical_x", "p_logical_z", "p_logical", "stderr", "wilson_lo", "wilson_hi",
            "analytic_bitflip", "exact_p_logical", "z_score_vs_exact"]
    df = df[cols].sort_values(["experiment", "distance", "p"]).reset_index(drop=True)
    df.to_csv(res_dir / "results.csv", index=False)

    # ---------------- analysis ----------------
    summary: dict = {"seed": a.seed, "shots_wide": a.shots, "shots_threshold": a.threshold_shots}

    # repetition: pseudo-threshold of the *bit-flip* channel (P_L,bit = q = 2p/3)
    rep = {}
    for d in a.rep_distances:
        if d == 1:
            continue
        # exclude the trivial fixed points at the fully depolarized end (q = 1/2, p = 3/4)
        pt_bit = find_crossing(lambda p: repetition_bitflip_analytic(d, p) - 2 * p / 3, 1e-6, 0.70)
        pt_tot = (find_crossing(lambda p: exact_logical_error_rate(exact[f"rep{d}"], p) - p, 1e-6, 0.70)
                  if f"rep{d}" in exact else None)
        g = df[(df.family == "repetition") & (df.distance == d)]
        rep[d] = {"bitflip_pseudo_threshold_p": pt_bit,
                  "total_pseudo_threshold_p": pt_tot,
                  "max_abs_z_vs_exact": float(np.nanmax(np.abs(g.z_score_vs_exact)))}
    summary["repetition"] = rep

    # Steane
    st_pt = find_crossing(lambda p: exact_logical_error_rate(exact["steane"], p) - p, 1e-4, 0.5)
    g = df[df.family == "steane"]
    summary["steane"] = {
        "pseudo_threshold_exact": st_pt,
        "pseudo_threshold_mc": pseudo_threshold_mc(g.p, g.p_logical),
        "failing_paulis_by_weight": exact["steane"]["any"].tolist(),
        "leading_coefficient_p2": float(exact["steane"]["any"][2] / 9),
        "max_abs_z_vs_exact": float(np.nanmax(np.abs(g.z_score_vs_exact))),
    }

    # density-matrix validation
    dm_rows = []
    for name, (c, dcd) in {"repetition_d3": (code_r3, dec_r3), "steane": (st_code, st_dec)}.items():
        en = exact_failure_enumerator(c, dcd)
        for p in (0.01, 0.05, 0.1, 0.2):
            lc = logical_channel(c, dcd, p)
            dm_rows.append({"code": name, "p": p, "dm_p_fail": lc["p_fail"],
                            "dm_p_bitflip": lc["p_bitflip"],
                            "enum_p_fail": float(exact_logical_error_rate(en, p)),
                            "enum_p_bitflip": float(exact_logical_error_rate(en, p, "x")),
                            **({"analytic_bitflip": float(repetition_bitflip_analytic(3, p))}
                               if name.startswith("rep") else {})})
    dm = pd.DataFrame(dm_rows)
    dm.to_csv(res_dir / "density_matrix_validation.csv", index=False)
    summary["density_matrix_max_abs_diff"] = float(np.max(np.abs(dm.dm_p_fail - dm.enum_p_fail)))

    # Surface code: pseudo-thresholds (wide + threshold scans merged)
    surf = df[df.family == "rotated_surface"]
    sp = {}
    for d, g in surf.groupby("distance"):
        g = g.groupby("p", as_index=False).apply(
            lambda x: pd.Series({"fail_any": x.fail_any.sum(), "shots": x.shots.sum()}),
            include_groups=False)
        g = g.sort_values("p")
        sp[int(d)] = pseudo_threshold_mc(g.p, g.fail_any / g.shots)
    sp_exact3 = find_crossing(lambda p: exact_logical_error_rate(exact["surface3"], p) - p, 1e-3, 0.3)
    summary["surface_pseudo_thresholds_mc"] = sp
    summary["surface_d3_pseudo_threshold_exact"] = sp_exact3
    summary["surface_d3_failing_paulis_by_weight"] = exact["surface3"]["any"].tolist()

    thr = df[df.experiment == "surface_threshold"]
    pgrid = np.sort(thr.p.unique())
    curves = {int(d): g.sort_values("p").p_logical.to_numpy() for d, g in thr.groupby("distance")}
    shots_d = {int(d): int(g.shots.iloc[0]) for d, g in thr.groupby("distance")}
    cross = pairwise_crossings(pgrid, curves, shots_d, seed=a.seed)
    summary["surface_pairwise_crossings"] = cross
    curves_x = {int(d): g.sort_values("p").p_logical_x.to_numpy() for d, g in thr.groupby("distance")}
    cross_x = pairwise_crossings(pgrid, curves_x, shots_d, seed=a.seed + 1)
    summary["surface_pairwise_crossings_x_only"] = cross_x
    fss = {}
    for label, dmin in (("all_d", 0), ("d>=5", 5), ("d>=7", 7), ("d>=9", 9)):
        sub = thr[thr.distance >= dmin]
        try:
            fss[label] = fss_fit(sub.p, sub.distance, sub.p_logical, sub.stderr)
        except Exception as e:  # pragma: no cover
            fss[label] = {"error": str(e)}
    # narrower window around the crossing for the quadratic ansatz
    try:
        sub = thr[(thr.distance >= 7) & (thr.p >= 0.135) & (thr.p <= 0.165)]
        fss["d>=7_window_0.135-0.165"] = fss_fit(sub.p, sub.distance, sub.p_logical, sub.stderr)
    except Exception as e:  # pragma: no cover
        fss["d>=7_window_0.135-0.165"] = {"error": str(e)}
    summary["surface_fss"] = fss
    summary["runtime_seconds"] = time.time() - t0

    with open(res_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    # ---------------- figures ----------------
    plotting.plot_repetition(df[df.family == "repetition"], repetition_bitflip_analytic,
                             lambda d, p: (exact_logical_error_rate(exact[f"rep{d}"], p)
                                           if f"rep{d}" in exact else np.full_like(p, np.nan)),
                             fig_dir / "repetition_code.png")
    plotting.plot_steane(df[df.family == "steane"],
                         lambda p, k: exact_logical_error_rate(exact["steane"], p, k),
                         st_pt, fig_dir / "steane_code.png")
    plotting.plot_surface_loglog(df[df.experiment == "surface_wide"],
                                 lambda p: exact_logical_error_rate(exact["surface3"], p),
                                 fig_dir / "surface_code_loglog.png")
    best_fss = fss.get("d>=7_window_0.135-0.165")
    best_fss = best_fss if best_fss and "p_th" in best_fss else None
    plotting.plot_surface_threshold(thr, cross, best_fss, fig_dir / "surface_code_threshold.png")
    if best_fss:
        sub = thr[(thr.distance >= 7) & (thr.p >= 0.135) & (thr.p <= 0.165)]
        plotting.plot_fss_collapse(sub, best_fss, fig_dir / "surface_code_fss_collapse.png")
    comp = {f"repetition d={max(a.rep_distances)}": df[(df.family == "repetition") & (df.distance == max(a.rep_distances))],
            "Steane [[7,1,3]]": df[df.family == "steane"]}
    for d in a.surface_distances:
        comp[f"surface d={d}"] = df[(df.experiment == "surface_wide") & (df.distance == d)]
    plotting.plot_comparison(comp, fig_dir / "all_codes_comparison.png")

    # ---------------- markdown summary ----------------
    lines = ["# Results summary", "",
             f"Seed {a.seed}; {a.shots:,} shots/point (wide scans), "
             f"{a.threshold_shots:,} shots/point (threshold scan); runtime {summary['runtime_seconds']:.0f} s.", ""]
    lines += ["## Repetition code (majority vote)", "",
              "| d | bit-flip pseudo-threshold (P_L,bit = 2p/3, p < 0.7) | total pseudo-threshold (P_L = p, p < 0.7) | max abs z, MC vs exact |",
              "|---|---|---|---|"]
    for d, v in rep.items():
        bt = f"{v['bitflip_pseudo_threshold_p']:.4f}" if v["bitflip_pseudo_threshold_p"] else "none: P_L,bit < 2p/3 for all p < 3/4"
        tt = f"{v['total_pseudo_threshold_p']:.4f}" if v["total_pseudo_threshold_p"] else "none (P_L > p for all p)"
        lines.append(f"| {d} | {bt} | {tt} | {v['max_abs_z_vs_exact']:.2f} |")
    s = summary["steane"]
    lines += ["", "## Steane [[7,1,3]] (lookup, X/Z separately)", "",
              f"* exact pseudo-threshold (P_L = p): **{s['pseudo_threshold_exact']:.4f}**",
              f"* MC pseudo-threshold: {s['pseudo_threshold_mc']:.4f}" if s["pseudo_threshold_mc"] else "* MC pseudo-threshold: n/a",
              f"* leading order: P_L ~= {s['leading_coefficient_p2']:.2f} p^2 (147 failing weight-2 Paulis)",
              f"* max |z| MC vs exact: {s['max_abs_z_vs_exact']:.2f}", "",
              "## Rotated surface code (MWPM via PyMatching, X/Z independent)", "",
              "| d | pseudo-threshold (P_L = p, MC interp.) |", "|---|---|"]
    for d, v in sp.items():
        lines.append(f"| {d} | {v:.4f} |" if v else f"| {d} | n/a |")
    lines += ["", f"d=3 exact-enumeration pseudo-threshold: {sp_exact3:.4f}", "",
              "Pairwise crossings P_L(d1) = P_L(d2) (bootstrap 1-sigma):", ""]
    for c in cross:
        cc = f"{c['crossing']:.4f}" if c["crossing"] else "none"
        bs = f"{c['boot_std']:.4f}" if c["boot_std"] else "n/a"
        lines.append(f"* d={c['d1']} vs d={c['d2']}: {cc} +/- {bs}")
    lines += ["", "Same, X-logical failures only (bit-flip sector, q = 2p/3):", ""]
    for c in cross_x:
        cc = f"{c['crossing']:.4f}" if c["crossing"] else "none"
        bs = f"{c['boot_std']:.4f}" if c["boot_std"] else "n/a"
        lines.append(f"* d={c['d1']} vs d={c['d2']}: {cc} +/- {bs}  (q = {2 * c['crossing'] / 3:.4f})" if c["crossing"] else f"* d={c['d1']} vs d={c['d2']}: none")
    lines += ["", "Finite-size-scaling fits P_L = A + Bx + Cx^2, x = (p - p_th) d^(1/nu):", ""]
    for k, v in fss.items():
        if "p_th" in v:
            lines.append(f"* {k}: p_th = {v['p_th']:.4f} +/- {v['p_th_err']:.4f}, nu = {v['nu']:.2f} +/- "
                         f"{v['nu_err']:.2f}, chi2_red = {v['chi2_red']:.2f} (dof {v['dof']})")
        else:
            lines.append(f"* {k}: fit failed ({v.get('error')})")
    lines += ["", f"Density-matrix vs enumeration max |diff|: {summary['density_matrix_max_abs_diff']:.2e}", ""]
    (res_dir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nDone in {time.time() - t0:.0f}s. Results in {res_dir}, figures in {fig_dir}.")


if __name__ == "__main__":
    main()
