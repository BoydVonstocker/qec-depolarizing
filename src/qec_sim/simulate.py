"""Monte Carlo and exact (enumerative) estimation of logical error rates
in the code-capacity depolarizing model.

Code-capacity model: perfect encoding, one round of i.i.d. single-qubit
depolarizing noise on the data qubits, perfect syndrome extraction, decoding.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from math import comb

import numpy as np

from .noise import sample_depolarizing


def _parity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a @ b.T) mod 2 for uint8 arrays; overflow-safe because 256 is even."""
    if b.shape[0] == 0:
        return np.zeros((a.shape[0], 0), dtype=np.uint8)
    return (a.astype(np.uint8) @ b.T.astype(np.uint8)) & 1


def decode_and_check(code, decoder, ex: np.ndarray, ez: np.ndarray):
    """Decode a batch of Pauli errors; return boolean arrays (fail_x, fail_z).

    fail_x: residual X error implements a non-trivial logical (anticommutes
            with some logical Z).
    fail_z: residual Z error anticommutes with some logical X.
    """
    sz = _parity(ex, code.hz)      # Z-checks see X errors
    sx = _parity(ez, code.hx)      # X-checks see Z errors
    cx = decoder.dec_x.decode_batch(sz)
    cz = decoder.dec_z.decode_batch(sx)
    rx = ex ^ cx
    rz = ez ^ cz
    fail_x = _parity(rx, code.lz).any(axis=1)
    fail_z = _parity(rz, code.lx).any(axis=1)
    return fail_x, fail_z


@dataclass
class SimResult:
    code: str
    family: str
    distance: int
    n: int
    decoder: str
    p: float
    shots: int
    fail_x: int
    fail_z: int
    fail_any: int

    @property
    def p_logical(self) -> float:
        return self.fail_any / self.shots

    @property
    def stderr(self) -> float:
        q = self.p_logical
        return float(np.sqrt(max(q * (1 - q), 0.0) / self.shots))

    def wilson(self, z: float = 1.96) -> tuple[float, float]:
        return wilson_interval(self.fail_any, self.shots, z)

    def as_dict(self) -> dict:
        d = asdict(self)
        lo, hi = self.wilson()
        d.update(p_logical=self.p_logical, p_logical_x=self.fail_x / self.shots,
                 p_logical_z=self.fail_z / self.shots, stderr=self.stderr,
                 wilson_lo=lo, wilson_hi=hi)
        return d


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    den = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / den
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def simulate_code_capacity(code, decoder, p: float, shots: int,
                           rng: np.random.Generator, chunk: int = 50_000) -> SimResult:
    """Monte Carlo estimate of the logical failure rate at depolarizing rate p."""
    fx = fz = fa = 0
    done = 0
    while done < shots:
        b = min(chunk, shots - done)
        ex, ez = sample_depolarizing(p, code.n, b, rng)
        a, c = decode_and_check(code, decoder, ex, ez)
        fx += int(a.sum())
        fz += int(c.sum())
        fa += int((a | c).sum())
        done += b
    return SimResult(code.name, code.meta.get("family", ""), code.distance, code.n,
                     decoder.name, float(p), int(shots), fx, fz, fa)


# ---------------------------------------------------------------------------
# Exact results
# ---------------------------------------------------------------------------

def exact_failure_enumerator(code, decoder, max_n: int = 10) -> dict[str, np.ndarray]:
    """Enumerate all 4^n Pauli errors and count decoder failures by weight.

    Returns arrays A[w] (w = 0..n) of the number of weight-w Paulis that lead
    to failure (keys "any", "x", "z").  Since every weight-w Pauli has
    probability (p/3)^w (1-p)^(n-w), the exact logical error rate of *this
    decoder* is  P_L(p) = sum_w A[w] (p/3)^w (1-p)^(n-w).
    """
    n = code.n
    if n > max_n:
        raise ValueError(f"4^{n} enumeration too large")
    idx = np.arange(4 ** n, dtype=np.int64)
    digits = (idx[:, None] // (4 ** np.arange(n, dtype=np.int64))[None, :]) % 4
    ex = ((digits == 1) | (digits == 2)).astype(np.uint8)   # X or Y
    ez = ((digits == 2) | (digits == 3)).astype(np.uint8)   # Y or Z
    w = (digits != 0).sum(axis=1)
    fx, fz = decode_and_check(code, decoder, ex, ez)
    out = {}
    for key, f in (("x", fx), ("z", fz), ("any", fx | fz)):
        out[key] = np.bincount(w[f], minlength=n + 1).astype(np.int64)
    out["total"] = np.bincount(w, minlength=n + 1).astype(np.int64)
    return out


def exact_logical_error_rate(enum: dict, p, key: str = "any"):
    """Evaluate the weight enumerator at depolarizing probability p."""
    A = enum[key]
    n = len(A) - 1
    p = np.asarray(p, dtype=float)
    ws = np.arange(n + 1)
    return np.sum(A * (p[..., None] / 3) ** ws * (1 - p[..., None]) ** (n - ws), axis=-1)


def repetition_bitflip_analytic(d: int, p):
    """Exact logical bit-flip rate of the distance-d repetition code with
    majority voting under depolarizing noise:  q = 2p/3,
    P_L = sum_{k > (d-1)/2} C(d,k) q^k (1-q)^(d-k)."""
    q = 2 * np.asarray(p, dtype=float) / 3
    return sum(comb(d, k) * q ** k * (1 - q) ** (d - k) for k in range((d + 1) // 2, d + 1))


def repetition_phaseflip_analytic(d: int, p):
    """Probability of a logical phase flip for the bit-flip repetition code:
    an odd number of qubits carry a Z component (prob 2p/3 each)."""
    q = 2 * np.asarray(p, dtype=float) / 3
    return (1 - (1 - 2 * q) ** d) / 2


def find_crossing(f, lo: float, hi: float, tol: float = 1e-10):
    """Root of a scalar function by bisection (returns None if no sign change)."""
    flo, fhi = f(lo), f(hi)
    if np.sign(flo) == np.sign(fhi):
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if np.sign(fm) == np.sign(flo):
            lo, flo = mid, fm
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)
