#!/usr/bin/env python
"""Generate shor_circuit_quantikz.tex: a hand-laid-out quantikz drawing of the
measurement-based Shor-code circuit simulated in qec_sim.qiskit_codes.circuits
(same gates, same order; ancillas placed next to the block they check)."""

from pathlib import Path

rows = ["d1", "d2", "d3", "a1", "a2", "d4", "d5", "d6", "a3", "a4",
        "d7", "d8", "d9", "a5", "a6", "b1", "b2"]
R = {r: i for i, r in enumerate(rows)}
data = [f"d{i}" for i in range(1, 10)]
blocks = [("d1", "d2", "d3", "a1", "a2"), ("d4", "d5", "d6", "a3", "a4"), ("d7", "d8", "d9", "a5", "a6")]
cols: list[dict] = []
groups = []  # (start_col, ncols, label, first_row, n_rows)


def col(cells: dict) -> int:
    cols.append(cells)
    return len(cols) - 1


def off(a, b):
    return R[b] - R[a]


def fanout(ctrl, targets):
    c = {ctrl: r"\ctrl{%d}" % off(ctrl, max(targets, key=lambda t: abs(off(ctrl, t))))}
    c.update({t: r"\targ{}" for t in targets})
    return c


def block_fanouts():
    c = {}
    for b in blocks:
        c.update(fanout(b[0], [b[1], b[2]]))
    return c


# encode
c0 = col(fanout("d1", ["d4", "d7"]))
col({"d1": r"\gate{H}", "d4": r"\gate{H}", "d7": r"\gate{H}"})
col(block_fanouts())
groups.append((c0, 3, r"\shortstack{encode\\\strut}", "d1", 17))
# noise window
cn = col({d: r"\gate[style={fill=red!15}]{\mathcal{E}_p}" for d in data})
groups.append((cn, 1, r"\shortstack{noise\\\strut}", "d1", 17))
# bit-flip syndrome: a_{2k-1} measures Z Z on qubits 1,2 of block k; a_{2k} on qubits 2,3
cz0 = None
for i, j in ((0, 3), (1, 3), (1, 4), (2, 4)):
    cells = {}
    for b in blocks:
        cells.update(fanout(b[i], [b[j]]))
    c = col(cells)
    cz0 = c if cz0 is None else cz0
col({b[k]: r"\meter{}" for b in blocks for k in (3, 4)})
groups.append((cz0, 5, r"\shortstack{bit-flip syndrome\\($Z$ checks)}", "d1", 17))
# phase-flip syndrome: b1 measures X^6 on blocks 1,2; b2 on blocks 2,3
cx0 = col({"b1": r"\gate{H}", "b2": r"\gate{H}"})
col(fanout("b1", ["d1", "d2", "d3", "d4", "d5", "d6"]))
col(fanout("b2", ["d4", "d5", "d6", "d7", "d8", "d9"]))
col({"b1": r"\gate{H}", "b2": r"\gate{H}"})
col({"b1": r"\meter{}", "b2": r"\meter{}"})
groups.append((cx0, 5, r"\shortstack{phase-flip syndrome\\($X$ checks)}", "d1", 17))
# feed-forward correction
cells = {}
for k, b in enumerate(blocks):
    cells[b[0]] = r"\gate[3,style={fill=green!12}]{X^{(%d)}_{\mathrm{fix}}(s_{%d}s_{%d})}" % (k + 1, 2 * k + 1, 2 * k + 2)
    cells[b[3]] = r"\wire[u][1]{c}"
    cells[b[4]] = r"\wire[u][2]{c}"
cc0 = col(cells)
col({"d1": r"\gate[13,style={fill=green!12}]{Z_{\mathrm{fix}}(t_1t_2)}",
     "b1": r"\wire[u][%d]{c}" % -off("b1", "d9"), "b2": r"\wire[u][%d]{c}" % -off("b2", "d9")})
groups.append((cc0, 2, r"\shortstack{feed-forward\\correction}", "d1", 17))
# decode (inverse encoding)
cd0 = col(block_fanouts())
col({"d1": r"\gate{H}", "d4": r"\gate{H}", "d7": r"\gate{H}"})
col(fanout("d1", ["d4", "d7"]))
groups.append((cd0, 3, r"\shortstack{decode\\\strut}", "d1", 17))
cm = col({"d1": r"\gate{U_\psi^\dagger}"})
col({"d1": r"\meter{}"})
groups.append((cm, 2, r"\shortstack{readout\\\strut}", "d1", 17))

# wire types: ancillas become classical after their measurement, end at correction
meas_col = {}
for r in rows:
    for j, c in enumerate(cols):
        if r in c and c[r].startswith(r"\meter") and r != "d1":
            meas_col[r] = j
end_after = {}
for r in rows:
    if r.startswith("a"):
        end_after[r] = cc0
    elif r.startswith("b"):
        end_after[r] = cc0 + 1
    elif r == "d1":
        end_after[r] = len(cols) - 1
    else:
        end_after[r] = cd0 + 2

lab = {"d1": r"\lstick{$d_1\;\ket{\psi}$}"}
for i, d in enumerate(data[1:], 2):
    lab[d] = r"\lstick{$d_{%d}\;\ket{0}$}" % i
for i in range(1, 7):
    lab[f"a{i}"] = r"\lstick{$a_{%d}\;\ket{0}$}" % i
lab["b1"], lab["b2"] = r"\lstick{$b_1\;\ket{0}$}", r"\lstick{$b_2\;\ket{0}$}"

fills = ["blue!5", "red!5", "orange!7", "violet!6", "green!6", "blue!5", "gray!7"]
gcell = {}
for k, (c, n, label, first, nrw) in enumerate(groups):
    gcell[(first, c)] = (r"\gategroup[%d,steps=%d,style={dashed,rounded corners,fill=%s,inner xsep=1pt},"
                         r"background,label style={label position=above,anchor=north,yshift=0.62cm}]"
                         r"{{\scriptsize %s}}") % (nrw, n, fills[k], label)

# a wire-less first row hosts the stage boxes (gategroup in an otherwise empty cell)
top = [""] + [""] * len(cols) + [""]
for k, (c, n, label, first, nrw) in enumerate(groups):
    top[c + 1] = gcell.pop((first, c)).replace("[%d," % nrw, "[%d," % (nrw + 1), 1)
lines = [" & ".join(top)]
for r in rows:
    cells = [lab[r]]
    for j, cdict in enumerate(cols):
        cell = cdict.get(r, "")
        if r in meas_col and j == meas_col[r]:
            cell += r"\setwiretype{c}"
        if j > end_after[r]:
            cell = ""
        if j == end_after[r] + 1:
            cell = r"\setwiretype{n}"
        if (r, j) in gcell:
            cell = gcell[(r, j)] + " " + cell
        cells.append(cell)
    if end_after[r] == len(cols) - 1:
        cells.append(r"\setwiretype{c}" if r == "d1" else "")
    lines.append(" & ".join(cells))

tex = ("% Auto-generated by report/make_shor_quantikz.py -- do not edit by hand.\n"
       "\\begin{quantikz}[row sep={0.6cm,between origins}, column sep=0.26cm, wire types={n}]\n"
       + " \\\\\n".join(lines) + "\n\\end{quantikz}\n")
Path(__file__).with_name("shor_circuit_quantikz.tex").write_text(tex)
print("wrote shor_circuit_quantikz.tex:", len(cols), "columns")
