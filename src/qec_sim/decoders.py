"""Decoders.

All "classical" decoders below take a binary parity-check matrix ``h``
(m x n) and map a batch of syndromes (shots x m, uint8) to a batch of
corrections (shots x n, uint8) with ``h @ correction = syndrome (mod 2)``.

For a CSS code we decode X and Z errors *independently* (this ignores the
X/Z correlation created by Y errors, which is what standard MWPM does):

* X errors are decoded from the Z-type checks ``hz``;
* Z errors are decoded from the X-type checks ``hx``.

Decoders
--------
LookupDecoder    minimum-weight syndrome table (exact ML for i.i.d. flips on
                 small codes, ties broken deterministically).
MajorityDecoder  majority vote for the repetition code (vectorized).
MatchingDecoder  minimum-weight perfect matching.  Uses PyMatching when
                 installed; otherwise a slow but exact fallback built on
                 networkx' blossom implementation.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

try:  # optional fast backend
    import pymatching  # type: ignore

    HAVE_PYMATCHING = True
except Exception:  # pragma: no cover
    pymatching = None
    HAVE_PYMATCHING = False


def _pack(syn: np.ndarray) -> np.ndarray:
    """Pack syndrome rows (shots x m) into integers (little-endian bits)."""
    m = syn.shape[1]
    if m == 0:
        return np.zeros(syn.shape[0], dtype=np.int64)
    weights = (1 << np.arange(m, dtype=np.int64))
    return syn.astype(np.int64) @ weights


class LookupDecoder:
    """Minimum-weight lookup-table decoder for a binary check matrix."""

    def __init__(self, h: np.ndarray, max_checks: int = 22):
        self.h = np.atleast_2d(np.asarray(h, dtype=np.uint8))
        m, n = self.h.shape
        if m > max_checks:
            raise ValueError(f"lookup table with 2^{m} entries is too large")
        self.n, self.m = n, m
        size = 1 << m
        table = np.zeros((size, n), dtype=np.uint8)
        filled = np.zeros(size, dtype=bool)
        filled[0] = True
        # reachable syndromes = 2^rank(h)
        from .codes.base import gf2_rank

        target = 1 << gf2_rank(self.h) if m else 1
        count = 1
        w = 1
        while count < target and w <= n:
            for supp in combinations(range(n), w):
                e = np.zeros(n, dtype=np.uint8)
                e[list(supp)] = 1
                s = int(_pack(((self.h.astype(np.int64) @ e) % 2)[None, :].astype(np.uint8))[0])
                if not filled[s]:
                    filled[s] = True
                    table[s] = e
                    count += 1
                    if count == target:
                        break
            w += 1
        self.table = table

    def decode_batch(self, syndromes: np.ndarray) -> np.ndarray:
        syndromes = np.atleast_2d(syndromes)
        if self.m == 0:
            return np.zeros((syndromes.shape[0], self.n), dtype=np.uint8)
        return self.table[_pack(syndromes)]


class MajorityDecoder:
    """Majority-vote decoder for the distance-d repetition code.

    Given checks Z_i Z_{i+1}, the syndrome fixes the error up to global
    complement: e_0 = 0, e_{i+1} = e_i XOR s_i.  Choose the lighter of e and
    its complement (= majority vote on the data bits).
    """

    def __init__(self, d: int):
        self.d = d

    def decode_batch(self, syndromes: np.ndarray) -> np.ndarray:
        syndromes = np.atleast_2d(syndromes).astype(np.uint8)
        shots = syndromes.shape[0]
        e = np.zeros((shots, self.d), dtype=np.uint8)
        if self.d > 1:
            e[:, 1:] = np.bitwise_xor.accumulate(syndromes, axis=1)
        flip = e.sum(axis=1) > self.d // 2
        e[flip] ^= 1
        return e


class _NetworkxMWPM:
    """Exact MWPM fallback (unit edge weights) using networkx blossom.

    Each column of ``h`` must have weight 1 (boundary edge) or 2 (bulk edge).
    """

    def __init__(self, h: np.ndarray):
        import networkx as nx  # noqa: F401  (import check)
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import shortest_path

        self.h = np.asarray(h, dtype=np.uint8)
        m, n = self.h.shape
        self.m, self.n = m, n
        b = m  # boundary node
        self.edge_qubit: dict[tuple[int, int], int] = {}
        rows, cols = [], []
        for q in range(n):
            supp = np.nonzero(self.h[:, q])[0]
            if len(supp) == 2:
                u, v = int(supp[0]), int(supp[1])
            elif len(supp) == 1:
                u, v = int(supp[0]), b
            elif len(supp) == 0:
                continue
            else:
                raise ValueError("column weight > 2: not a matching graph")
            key = (min(u, v), max(u, v))
            if key not in self.edge_qubit:
                self.edge_qubit[key] = q
                rows += [u, v]
                cols += [v, u]
        adj = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m + 1, m + 1))
        self.dist, self.pred = shortest_path(adj, unweighted=True, return_predecessors=True)
        self._cache: dict[bytes, np.ndarray] = {}

    def _path_correction(self, u: int, v: int, corr: np.ndarray) -> None:
        # walk predecessors from v back to u
        cur = v
        while cur != u:
            prv = int(self.pred[u, cur])
            if prv < 0:
                raise RuntimeError("disconnected matching graph")
            corr[self.edge_qubit[(min(prv, cur), max(prv, cur))]] ^= 1
            cur = prv

    def decode(self, syndrome: np.ndarray) -> np.ndarray:
        import networkx as nx

        key = syndrome.tobytes()
        if key in self._cache:
            return self._cache[key]
        defects = [int(i) for i in np.nonzero(syndrome)[0]]
        corr = np.zeros(self.n, dtype=np.uint8)
        if defects:
            g = nx.Graph()
            b = self.m
            for i, j in combinations(defects, 2):
                g.add_edge(("d", i), ("d", j), weight=float(self.dist[i, j]))
            for i in defects:
                if np.isfinite(self.dist[i, b]):
                    g.add_edge(("d", i), ("b", i), weight=float(self.dist[i, b]))
            for i, j in combinations(defects, 2):
                g.add_edge(("b", i), ("b", j), weight=0.0)
            matching = nx.min_weight_matching(g)
            for a, c in matching:
                if a[0] == "b" and c[0] == "b":
                    continue
                if a[0] == "d" and c[0] == "d":
                    self._path_correction(a[1], c[1], corr)
                else:
                    dnode = a if a[0] == "d" else c
                    self._path_correction(dnode[1], b, corr)
        self._cache[key] = corr
        return corr

    def decode_batch(self, syndromes: np.ndarray) -> np.ndarray:
        syndromes = np.atleast_2d(syndromes).astype(np.uint8)
        return np.array([self.decode(s) for s in syndromes], dtype=np.uint8).reshape(
            syndromes.shape[0], self.n
        )


class MatchingDecoder:
    """MWPM decoder with unit weights (i.i.d. flips).

    backend: "auto" (PyMatching if available), "pymatching" or "networkx".
    """

    def __init__(self, h: np.ndarray, backend: str = "auto"):
        self.h = np.atleast_2d(np.asarray(h, dtype=np.uint8))
        self.n = self.h.shape[1]
        if backend == "auto":
            backend = "pymatching" if HAVE_PYMATCHING else "networkx"
        self.backend = backend
        if backend == "pymatching":
            if not HAVE_PYMATCHING:
                raise ImportError("pymatching is not installed")
            self._m = pymatching.Matching.from_check_matrix(self.h)
        elif backend == "networkx":
            self._m = _NetworkxMWPM(self.h)
        else:
            raise ValueError(backend)

    def decode_batch(self, syndromes: np.ndarray) -> np.ndarray:
        syndromes = np.atleast_2d(syndromes).astype(np.uint8)
        if self.backend == "pymatching":
            return np.asarray(self._m.decode_batch(syndromes), dtype=np.uint8).reshape(
                syndromes.shape[0], self.n
            )
        return self._m.decode_batch(syndromes)


class CSSDecoder:
    """Independent X / Z decoding for a CSS code.

    ``dec_x`` corrects X errors from the hz-syndrome;
    ``dec_z`` corrects Z errors from the hx-syndrome.
    """

    def __init__(self, dec_x, dec_z, name: str = ""):
        self.dec_x, self.dec_z, self.name = dec_x, dec_z, name


def make_decoder(code, kind: str = "auto", backend: str = "auto") -> CSSDecoder:
    """Build the default decoder for ``code``.

    kind: "auto" | "lookup" | "majority" | "matching".
    auto -> majority for repetition, lookup for Steane, matching for surface.
    """
    fam = code.meta.get("family", "")
    if kind == "auto":
        kind = {"repetition": "majority", "steane": "lookup", "rotated_surface": "matching"}.get(
            fam, "lookup"
        )
    if kind == "majority":
        if fam != "repetition":
            raise ValueError("majority decoder only for repetition code")
        dx = MajorityDecoder(code.n)
        dz = LookupDecoder(code.hx)  # no X-type checks -> no Z correction
    elif kind == "lookup":
        dx, dz = LookupDecoder(code.hz), LookupDecoder(code.hx)
    elif kind == "matching":
        dx = MatchingDecoder(code.hz, backend=backend)
        dz = MatchingDecoder(code.hx, backend=backend)
    else:
        raise ValueError(kind)
    return CSSDecoder(dx, dz, name=kind)
