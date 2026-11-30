"""Readable circuit diagrams (Qiskit ``mpl`` drawer).

The full Shor circuit (17 qubits, ~90 operations) is unreadable as a single
folded drawing, so :func:`draw_stages` cuts a circuit at its labelled
barriers and draws every stage unfolded, showing only the wires that stage
touches.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from qiskit import QuantumCircuit  # noqa: E402

from .circuits import build  # noqa: E402

STYLE = {"name": "iqp", "fontsize": 13, "subfontsize": 9}


def split_at_barriers(qc: QuantumCircuit) -> list[tuple[str, QuantumCircuit]]:
    """Split ``qc`` at barriers.  Each segment is named by the label of the
    barrier that opens it (the first segment is called "prepare + encode")."""
    segments: list[tuple[str, QuantumCircuit]] = []
    name = "prepare + encode"
    cur = qc.copy_empty_like()
    for inst in qc.data:
        if inst.operation.name == "barrier":
            if len(cur.data):
                segments.append((name, cur))
            name = inst.operation.label or name
            cur = qc.copy_empty_like()
            continue
        cur.append(inst)
    if len(cur.data):
        segments.append((name, cur))
    return segments


def _save(qc: QuantumCircuit, path: Path, scale: float = 0.8, idle_wires: bool = False) -> None:
    fig = qc.draw("mpl", fold=-1, scale=scale, idle_wires=idle_wires, style=STYLE, cregbundle=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_stages(code: str, state: str, outdir: Path, prefix: str) -> list[tuple[str, Path]]:
    """Draw each stage of the measurement-based circuit to ``outdir/prefix_k_<stage>.png``."""
    outdir.mkdir(parents=True, exist_ok=True)
    out = []
    for k, (name, seg) in enumerate(split_at_barriers(build(code, state, mode="measure"))):
        path = outdir / f"{prefix}_{k}_{name.replace(' ', '_').replace('+', 'and')}.png"
        _save(seg, path)
        out.append((name, path))
    return out


def draw_all(outdir: Path) -> None:
    """All circuit figures used by the README and the report."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for code, mode in (("bitflip", "measure"), ("bitflip", "coherent"), ("shor", "coherent")):
        _save(build(code, "+", mode=mode), outdir / f"circuit_{code}_{mode}.png", idle_wires=True)
    # full Shor circuit unfolded (very wide; for reference / zooming)
    _save(build("shor", "+", mode="measure"), outdir / "circuit_shor_measure.png", scale=0.6, idle_wires=True)
    draw_stages("shor", "+", outdir, "shor_stage")
