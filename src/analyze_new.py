#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Analyze the sealed blind-test scoring per PROTOCOL.md.
Primary: A_E (col E), A_eta (col eta). Paired whole-surface bootstrap (resample
the 40 test surfaces), 20000 resamples, 95% interval of (A_baseline - A_ours).
Ours = kugn. 'Beats' iff both intervals exclude 0 (and sign favors ours)."""
import csv, json, numpy as np
from collections import defaultdict

ROOT = "G:/imu_Camera_Psyhical_Re3D/V14_CMAME/new_model"
import os; EV = ROOT + "/" + os.environ.get("EVAL_DIR", "eval")
OURS = "kugn"
NB = 20000
rng = np.random.default_rng(12345)

rows = list(csv.DictReader(open(EV + "/cases.csv")))
# index: method -> surface -> list over conditions of (E, eta)
methods = sorted({r["method"] for r in rows})
surfaces = sorted({int(r["surface"]) for r in rows})
sidx = {s: i for i, s in enumerate(surfaces)}
S = len(surfaces)

# per (method): arrays [S][ncond] for E and eta, plus flat per-condition keyed by (surface,family,cell,support)
def condkey(r):
    return (int(r["surface"]), r["family"], int(r["cell"]), r["support"])

# gather: method -> condkey -> (E, eta, family, support, cell)
data = defaultdict(dict)
for r in rows:
    try:
        E = float(r["E"]); eta = float(r["eta"])
    except ValueError:
        continue
    data[r["method"]][condkey(r)] = (E, eta)

# common condition keys present for ours
ours_keys = set(data[OURS].keys())
# group condition keys by surface
by_surface = defaultdict(list)
for k in ours_keys:
    by_surface[k[0]].append(k)

def method_surface_means(m, keys_by_surf):
    """return arrays shape [S] of per-surface mean E and eta for method m over given keys."""
    E = np.full(S, np.nan); ET = np.full(S, np.nan)
    for s, keys in keys_by_surf.items():
        es = []; ts = []
        for k in keys:
            if k in data[m]:
                es.append(data[m][k][0]); ts.append(data[m][k][1])
        if es:
            E[sidx[s]] = np.mean(es); ET[sidx[s]] = np.mean(ts)
    return E, ET

# overall means (over all 960 conditions, equivalently mean of per-surface means since 24 each)
def overall(m, keys_by_surf):
    es = []; ts = []
    for s, keys in keys_by_surf.items():
        for k in keys:
            if k in data[m]:
                es.append(data[m][k][0]); ts.append(data[m][k][1])
    return float(np.mean(es)), float(np.mean(ts)), len(es)

# Bootstrap matrices: for each method precompute per-surface mean arrays
surf_E = {}; surf_ET = {}
for m in methods:
    surf_E[m], surf_ET[m] = method_surface_means(m, by_surface)

oursE, oursET = surf_E[OURS], surf_ET[OURS]

# bootstrap resample indices over surfaces
boot_idx = rng.integers(0, S, size=(NB, S))

def boot_ci_diff(baseE, baseET):
    # diff per surface = base - ours ; resample surfaces, take mean
    dE = baseE - oursE
    dET = baseET - oursET
    bE = dE[boot_idx].mean(axis=1)
    bET = dET[boot_idx].mean(axis=1)
    return (np.percentile(bE, [2.5, 97.5]), np.percentile(bET, [2.5, 97.5]),
            float(dE.mean()), float(dET.mean()))

results = {}
oe, ot, n = overall(OURS, by_surface)
results[OURS] = {"A_E": oe, "A_eta": ot, "n": n}
for m in methods:
    if m == OURS or m == "truth_mesh":
        if m == "truth_mesh":
            e, t, nn = overall(m, by_surface)
            results[m] = {"A_E": e, "A_eta": t, "n": nn}
        continue
    e, t, nn = overall(m, by_surface)
    ciE, ciET, mdE, mdET = boot_ci_diff(surf_E[m], surf_ET[m])
    beats = bool(ciE[0] > 0 and ciET[0] > 0)
    loses = bool(ciE[1] < 0 and ciET[1] < 0)
    verdict = "beats" if beats else ("loses" if loses else "tie")
    results[m] = {"A_E": e, "A_eta": t, "n": nn,
                  "dE_mean": mdE, "dEta_mean": mdET,
                  "ciE": [float(ciE[0]), float(ciE[1])],
                  "ciEta": [float(ciET[0]), float(ciET[1])],
                  "verdict": verdict}

json.dump(results, open(EV + "/analysis_primary.json", "w"), indent=2)

# ---- subgroup breakdown by support, thickness(cell pair), unseen patterns ----
def subgroup_overall(m, keyfilter):
    es = []; ts = []
    for k, v in data[m].items():
        if k in ours_keys and keyfilter(k):
            es.append(v[0]); ts.append(v[1])
    if not es:
        return None
    return float(np.mean(es)), float(np.mean(ts)), len(es)

groups = {
    "support=base": lambda k: k[3] == "base",
    "support=band2": lambda k: k[3] == "band2",
    "pattern_seen": lambda k: k[1] not in ("nested", "weak"),
    "pattern_unseen": lambda k: k[1] in ("nested", "weak"),
    "nested": lambda k: k[1] == "nested",
    "weak": lambda k: k[1] == "weak",
}
sub = {}
for gname, f in groups.items():
    sub[gname] = {}
    for m in methods:
        r = subgroup_overall(m, f)
        if r:
            sub[gname][m] = {"A_E": r[0], "A_eta": r[1], "n": r[2]}
json.dump(sub, open(EV + "/analysis_subgroups.json", "w"), indent=2)

# ---- print ----
order = ["kugn", "graph", "graph_fem", "graph_linear", "point", "point_fem",
         "fno", "fno_fem", "fno_official", "tfno_official", "disp_dnn",
         "diff_inr", "iter_rom", "basis", "ridge", "quadratic", "tv", "truth_mesh"]
order = [m for m in order if m in results] + [m for m in results if m not in order]
print(f"Blind test: {S} surfaces, {n} conditions. Ours = {OURS}")
print(f"{'method':14s} {'A_E%':>7s} {'A_eta%':>7s}  {'dE(B-ours)':>11s} {'ci_E':>16s} {'dEta':>8s} {'ci_Eta':>16s}  verdict")
for m in order:
    r = results[m]
    if "verdict" not in r:
        tag = "(OURS)" if m == OURS else "(oracle)" if m == "truth_mesh" else ""
        print(f"{m:14s} {r['A_E']:7.2f} {r['A_eta']:7.2f}  {tag}")
        continue
    ce = f"[{r['ciE'][0]:.2f},{r['ciE'][1]:.2f}]"
    ct = f"[{r['ciEta'][0]:.2f},{r['ciEta'][1]:.2f}]"
    print(f"{m:14s} {r['A_E']:7.2f} {r['A_eta']:7.2f}  {r['dE_mean']:11.2f} {ce:>16s} {r['dEta_mean']:8.2f} {ct:>16s}  {r['verdict']}")

print("\n== subgroups (A_E / A_eta) ==")
for gname in groups:
    print(f"\n[{gname}]")
    for m in order:
        if m in sub[gname]:
            print(f"  {m:14s} {sub[gname][m]['A_E']:7.2f} {sub[gname][m]['A_eta']:7.2f}  (n={sub[gname][m]['n']})")
