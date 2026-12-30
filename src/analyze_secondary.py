#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Secondary analysis (PROTOCOL.md sec. 3, secondary): subgroup paired surface bootstrap
for KUGN vs the strongest baselines, plus interface F1 / edge false positives.
No decision is taken on these; they are reported in full."""
import csv, json, numpy as np
from collections import defaultdict

ROOT = "G:/imu_Camera_Psyhical_Re3D/V14_CMAME/new_model"
import os; EV = ROOT + "/" + os.environ.get("EVAL_DIR", "eval")
OURS = "kugn"; NB = 20000
rng = np.random.default_rng(54321)
rows = list(csv.DictReader(open(EV + "/cases.csv")))
surfaces = sorted({int(r["surface"]) for r in rows}); S = len(surfaces)
sidx = {s: i for i, s in enumerate(surfaces)}
boot = rng.integers(0, S, size=(NB, S))

def val(r, c):
    try: return float(r[c])
    except ValueError: return np.nan

# method -> col -> surface-index -> list (filtered)
def surf_means(method, col, filt):
    acc = defaultdict(list)
    for r in rows:
        if r["method"] == method and filt(r):
            v = val(r, col)
            if np.isfinite(v): acc[sidx[int(r["surface"])]].append(v)
    a = np.full(S, np.nan)
    for i, l in acc.items(): a[i] = np.mean(l)
    return a

groups = {
    "all": lambda r: True,
    "seen": lambda r: r["family"] not in ("nested", "weak"),
    "unseen": lambda r: r["family"] in ("nested", "weak"),
    "nested": lambda r: r["family"] == "nested",
    "weak": lambda r: r["family"] == "weak",
    "base": lambda r: r["support"] == "base",
    "band2": lambda r: r["support"] == "band2",
    "thin(cell0,2)": lambda r: r["cell"] in ("0", "2"),
    "thick(cell1,3)": lambda r: r["cell"] in ("1", "3"),
}
for fam in ("inclusion", "islands", "voronoi", "uniform"):
    groups[fam] = (lambda f: (lambda r: r["family"] == f))(fam)

import os
BASE = ["tfno_official", "fno_official", "graph", "graph_fem", "fno_fem", "disp_dnn"]
if os.environ.get("EVAL_DIR") == "eval3":        # Amendment 4: wide graph + re-selected h128 FNO/TFNO secondary rows
    BASE = ["graph_wide", "tfno_official", "fno_official", "graph", "graph_fem", "fno_fem", "disp_dnn", "fno_official_h128", "tfno_official_h128"]

def ci(d):
    ok = np.isfinite(d); d = d[ok]
    b = d[boot[:, :len(d)] % len(d)].mean(axis=1) if len(d) < S else d[boot].mean(axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5]); return float(d.mean()), float(lo), float(hi)

out = {}
for g, f in groups.items():
    out[g] = {}
    oE, oT = surf_means(OURS, "E", f), surf_means(OURS, "eta", f)
    for m in BASE:
        bE, bT = surf_means(m, "E", f), surf_means(m, "eta", f)
        dE = ci(bE - oE); dT = ci(bT - oT)
        v = "beats" if dE[1] > 0 and dT[1] > 0 else ("loses" if dE[2] < 0 and dT[2] < 0 else "tie")
        out[g][m] = {"dE": dE, "dEta": dT, "verdict": v}

# interface metrics (all conditions)
iface = {}
for m in sorted({r["method"] for r in rows}):
    f1 = [val(r, "f1") for r in rows if r["method"] == m]
    fp = [val(r, "edge_fp") for r in rows if r["method"] == m]
    iface[m] = {"f1": float(np.nanmean(f1)), "edge_fp": float(np.nanmean(fp))}
oF = surf_means(OURS, "f1", groups["all"])
for m in BASE:
    iface[m]["dF1(ours-B)"] = ci(oF - surf_means(m, "f1", groups["all"]))

json.dump({"subgroups": out, "interface": iface}, open(EV + "/analysis_secondary.json", "w"), indent=2)

print("== subgroup paired bootstrap: (A_B - A_kugn), mean [95% CI] ==")
for g in groups:
    print(f"\n[{g}]")
    for m in BASE:
        r = out[g][m]; e, t = r["dE"], r["dEta"]
        print(f"  {m:14s} dE {e[0]:+6.2f} [{e[1]:+.2f},{e[2]:+.2f}]  dEta {t[0]:+6.2f} [{t[1]:+.2f},{t[2]:+.2f}]  {r['verdict']}")
print("\n== interface F1 / edge FP (mean over 960) ==")
for m, r in sorted(iface.items(), key=lambda x: -x[1]["f1"]):
    extra = ""
    if "dF1(ours-B)" in r:
        d = r["dF1(ours-B)"]; extra = f"  dF1(ours-B) {d[0]:+.2f} [{d[1]:+.2f},{d[2]:+.2f}]"
    print(f"  {m:14s} F1 {r['f1']:6.2f}  edgeFP {r['edge_fp']:6.2f}{extra}")
