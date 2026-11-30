"""Matplotlib figures for the results (headless backend)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .analysis import fss_model  # noqa: E402

COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]


def _errbar(ax, df, label, color, marker="o", col="p_logical"):
    df = df.sort_values("p")
    y = df[col].to_numpy()
    lo = df["wilson_lo"].to_numpy() if col == "p_logical" else y
    hi = df["wilson_hi"].to_numpy() if col == "p_logical" else y
    mask = y > 0
    ax.errorbar(df["p"].to_numpy()[mask], y[mask],
                yerr=[(y - lo)[mask], (hi - y)[mask]],
                fmt=marker, ms=4, capsize=2, color=color, label=label, lw=1)


def _finish(ax, title, xlabel="physical depolarizing probability $p$",
            ylabel="logical error rate $P_L$"):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)


def plot_repetition(df, analytic_fn_bit, exact_total_fn, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    pgrid = np.logspace(np.log10(df.p.min()), np.log10(df.p.max()), 200)
    for i, (d, g) in enumerate(sorted(df.groupby("distance"))):
        c = COLORS[i % len(COLORS)]
        g = g.sort_values("p")
        ax.errorbar(g.p, g.p_logical_x, yerr=np.sqrt(g.p_logical_x * (1 - g.p_logical_x) / g.shots),
                    fmt="o", ms=4, capsize=2, color=c, label=f"MC d={d}")
        ax.plot(pgrid, analytic_fn_bit(d, pgrid), "-", color=c, lw=1, alpha=0.8)
    ax.plot(pgrid, 2 * pgrid / 3, "k--", lw=1, label="unencoded bit flip $2p/3$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(bottom=1e-6)
    _finish(ax, "Repetition code: logical bit-flip rate\n(lines: exact binomial formula, q=2p/3)",
            ylabel="logical bit-flip rate")
    ax = axes[1]
    for i, (d, g) in enumerate(sorted(df.groupby("distance"))):
        c = COLORS[i % len(COLORS)]
        _errbar(ax, g, f"MC d={d} (any logical error)", c)
        ax.plot(pgrid, exact_total_fn(d, pgrid), "-", color=c, lw=1, alpha=0.8)
    ax.plot(pgrid, pgrid, "k--", lw=1, label="unencoded qubit $P_L=p$")
    ax.set_xscale("log"); ax.set_yscale("log")
    _finish(ax, "Repetition code: total logical error\n(lines: exact $4^n$ enumeration; phase flips uncorrected)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_steane(df, exact_fn, pseudo, path):
    fig, ax = plt.subplots(figsize=(6, 4.8))
    df = df.sort_values("p")
    pgrid = np.logspace(np.log10(df.p.min()), np.log10(df.p.max()), 200)
    _errbar(ax, df, "MC: any logical error", COLORS[0])
    ax.plot(df.p, df.p_logical_x, "s", ms=3, color=COLORS[1], label="MC: logical X only")
    ax.plot(pgrid, exact_fn(pgrid, "any"), "-", color=COLORS[0], lw=1, label="exact enumeration (any)")
    ax.plot(pgrid, exact_fn(pgrid, "x"), "-", color=COLORS[1], lw=1, label="exact enumeration (X)")
    ax.plot(pgrid, pgrid, "k--", lw=1, label="unencoded $P_L=p$")
    if pseudo:
        ax.axvline(pseudo, color="gray", ls=":", label=f"pseudo-threshold p={pseudo:.4f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    _finish(ax, "Steane [[7,1,3]], lookup decoding of X and Z separately")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_surface_loglog(df, exact_d3_fn, path):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    pgrid = np.logspace(np.log10(df.p.min()), np.log10(df.p.max()), 200)
    for i, (d, g) in enumerate(sorted(df.groupby("distance"))):
        _errbar(ax, g, f"d={d}", COLORS[i % len(COLORS)])
        ax.plot(g.sort_values("p").p, g.sort_values("p").p_logical, "-", color=COLORS[i % len(COLORS)], lw=0.8, alpha=0.6)
    if exact_d3_fn is not None:
        ax.plot(pgrid, exact_d3_fn(pgrid), "k-", lw=0.8, alpha=0.5, label="d=3 exact enumeration")
    ax.plot(pgrid, pgrid, "k--", lw=1, label="unencoded $P_L=p$")
    ax.set_xscale("log"); ax.set_yscale("log")
    _finish(ax, "Rotated surface code, code capacity, MWPM (X/Z independent)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_surface_threshold(df, crossings, fss, path):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for i, (d, g) in enumerate(sorted(df.groupby("distance"))):
        g = g.sort_values("p")
        c = COLORS[i % len(COLORS)]
        ax.errorbar(g.p, g.p_logical, yerr=[g.p_logical - g.wilson_lo, g.wilson_hi - g.p_logical],
                    fmt="o-", ms=3, capsize=2, lw=1, color=c, label=f"d={d}")
    if fss is not None:
        ax.axvline(fss["p_th"], color="k", ls="--", lw=1,
                   label=f"FSS fit (d≥7) $p_{{th}}$={fss['p_th']:.4f} (stat. ±{fss['p_th_err']:.4f})")
        ax.axvspan(fss["p_th"] - fss["p_th_err"], fss["p_th"] + fss["p_th_err"], color="k", alpha=0.08)
    _finish(ax, "Surface-code threshold (code capacity, depolarizing, MWPM)\nerror bars: 95% Wilson intervals")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fss_collapse(df, fss, path):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    pth, nu = fss["p_th"], fss["nu"]
    xs_all = []
    for i, (d, g) in enumerate(sorted(df.groupby("distance"))):
        x = (g.p - pth) * d ** (1 / nu)
        xs_all.append(x)
        ax.errorbar(x, g.p_logical, yerr=g.stderr, fmt="o", ms=3, capsize=2,
                    color=COLORS[i % len(COLORS)], label=f"d={d}")
    xs = np.linspace(min(map(np.min, xs_all)), max(map(np.max, xs_all)), 200)
    A, B, C = fss["params"][2:]
    ax.plot(xs, A + B * xs + C * xs ** 2, "k-", lw=1, label="quadratic fit")
    _finish(ax, f"Finite-size scaling collapse: $p_{{th}}$={pth:.4f}, $\\nu$={nu:.2f}, "
                f"$\\chi^2_r$={fss['chi2_red']:.2f}",
            xlabel=r"$x=(p-p_{th})\,d^{1/\nu}$")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(dfs: dict, path):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    pmin = min(d.p.min() for d in dfs.values()); pmax = max(d.p.max() for d in dfs.values())
    for i, (label, g) in enumerate(dfs.items()):
        _errbar(ax, g, label, COLORS[i % len(COLORS)])
        g = g.sort_values("p")
        ax.plot(g.p, g.p_logical, "-", lw=0.8, color=COLORS[i % len(COLORS)], alpha=0.6)
    pg = np.logspace(np.log10(pmin), np.log10(pmax), 100)
    ax.plot(pg, pg, "k--", lw=1, label="unencoded $P_L=p$")
    ax.set_xscale("log"); ax.set_yscale("log")
    _finish(ax, "All codes: total logical error rate (X or Z logical)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
