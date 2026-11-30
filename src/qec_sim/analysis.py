"""Threshold and pseudo-threshold estimation."""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit


def interp_crossing(p, y1, y2):
    """First p where the piecewise-linear curves y1(p) and y2(p) cross.

    Returns None if they do not cross on the grid.
    """
    p, y1, y2 = map(np.asarray, (p, y1, y2))
    diff = y1 - y2
    for i in range(len(p) - 1):
        if diff[i] == 0:
            return float(p[i])
        if np.sign(diff[i]) != np.sign(diff[i + 1]):
            t = diff[i] / (diff[i] - diff[i + 1])
            return float(p[i] + t * (p[i + 1] - p[i]))
    return None


def pseudo_threshold_mc(p, pl):
    """p where the MC logical error rate equals the physical rate p
    (interpolated in log-log space).  None if no crossing on the grid."""
    p, pl = np.asarray(p, float), np.asarray(pl, float)
    ok = pl > 0
    if ok.sum() < 2:
        return None
    lp, lpl = np.log(p[ok]), np.log(pl[ok])
    x = interp_crossing(lp, lpl, lp)
    return None if x is None else float(np.exp(x))


def pairwise_crossings(p, curves: dict, shots: dict, n_boot: int = 500, seed: int = 0):
    """Crossing points between curves of consecutive distances.

    ``curves[d]`` : logical error rates on the common grid ``p``;
    ``shots[d]``  : number of shots per point (for a parametric bootstrap of
    the crossing location).  Returns list of dicts.
    """
    rng = np.random.default_rng(seed)
    ds = sorted(curves)
    out = []
    for d1, d2 in zip(ds[:-1], ds[1:]):
        x0 = interp_crossing(p, curves[d1], curves[d2])
        boots = []
        for _ in range(n_boot):
            a = rng.binomial(shots[d1], curves[d1]) / shots[d1]
            b = rng.binomial(shots[d2], curves[d2]) / shots[d2]
            x = interp_crossing(p, a, b)
            if x is not None:
                boots.append(x)
        out.append({"d1": d1, "d2": d2, "crossing": x0,
                    "boot_std": float(np.std(boots)) if boots else None,
                    "boot_ok_frac": len(boots) / n_boot})
    return out


def _fss_model(X, pth, nu, A, B, C):
    p, d = X
    x = (p - pth) * d ** (1.0 / nu)
    return A + B * x + C * x ** 2


def fss_fit(p, d, pl, err, p0=(0.15, 1.5, 0.2, 1.0, 1.0)):
    """Finite-size-scaling fit  P_L = A + B x + C x^2,  x = (p - p_th) d^{1/nu}.

    Returns dict with best-fit p_th, nu and 1-sigma errors, plus reduced chi^2.
    """
    p, d, pl, err = map(lambda a: np.asarray(a, float), (p, d, pl, err))
    err = np.where(err > 0, err, err[err > 0].min() if (err > 0).any() else 1e-6)
    popt, pcov = curve_fit(_fss_model, (p, d), pl, p0=p0, sigma=err,
                           absolute_sigma=True, maxfev=20000)
    resid = (pl - _fss_model((p, d), *popt)) / err
    dof = max(len(pl) - len(popt), 1)
    perr = np.sqrt(np.diag(pcov))
    return {"p_th": float(popt[0]), "p_th_err": float(perr[0]),
            "nu": float(popt[1]), "nu_err": float(perr[1]),
            "params": [float(v) for v in popt],
            "chi2_red": float(np.sum(resid ** 2) / dof), "dof": int(dof)}


def fss_model(p, d, params):
    return _fss_model((np.asarray(p, float), np.asarray(d, float)), *params)
