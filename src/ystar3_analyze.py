"""Amendment 4 S4: response-space error of every method against the converged reference Y* (P2-12 truth_cont).
  D    = 100 ||y - Y*|| / ||Y*||       D_sf = 100 ||c y - Y*|| / ||Y*||,  c = <y,Y*>/<y,y>
Paired whole-surface bootstrap (20,000) of (D_base - D_ours) and (D_sf_base - D_sf_ours); 'beats' iff the CI
excludes 0 in our favour. Reads eval3/trajectories.npz (method F6) and ystar3/<key>.npz (Y*). Writes
eval3/analysis_ystar.json + a console table. No test material label is read here.
"""
import sys, json
from pathlib import Path
import numpy as np
from collections import defaultdict
HERE = Path(__file__).resolve().parent
EV = HERE / (sys.argv[1] if len(sys.argv) > 1 else 'eval3')
OURS = 'kugn'; NB = 20000
rng = np.random.default_rng(777)
T = np.load(EV / 'trajectories.npz', allow_pickle=False)
keys = [str(k) for k in T['keys']]; names = list(T['names']); Y = T['y'].astype(np.float64)
skip = {'Y0', 'Y1', 'truth_mesh'}
meth = [m for m in names if m not in skip]
D = defaultdict(dict); Dsf = defaultdict(dict); miss = 0
for ci, k in enumerate(keys):
    p = HERE / 'ystar3' / (k + '.npz')
    if not p.exists():
        miss += 1; continue
    ys = np.load(p)['F6'].astype(np.float64); nrm = np.linalg.norm(ys)
    s = int(k.split('_')[0])
    for m in meth:
        y = Y[ci, names.index(m)]
        c = float(np.sum(y * ys) / np.sum(y * y))
        D[m][k] = 100 * np.linalg.norm(y - ys) / nrm
        Dsf[m][k] = 100 * np.linalg.norm(c * y - ys) / nrm
surfaces = sorted({int(k.split('_')[0]) for k in D[OURS]}); S = len(surfaces); sidx = {s: i for i, s in enumerate(surfaces)}
boot = rng.integers(0, S, size=(NB, S))
fam = lambda k: ('inclusion', 'islands', 'voronoi', 'nested', 'weak', 'uniform')[int(k.split('_')[1])]

def surf_mean(d, filt):
    acc = defaultdict(list)
    for k, v in d.items():
        if filt(k): acc[sidx[int(k.split('_')[0])]].append(v)
    a = np.full(S, np.nan)
    for i, l in acc.items(): a[i] = np.mean(l)
    return a

def ci(dd):
    ok = np.isfinite(dd); d = dd[ok]
    b = d[boot].mean(1) if len(d) == S else d[boot[:, :len(d)] % len(d)].mean(1)
    return float(np.nanmean(dd)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

groups = {'all': lambda k: True, 'seen': lambda k: fam(k) not in ('nested', 'weak'),
          'unseen': lambda k: fam(k) in ('nested', 'weak'), 'nested': lambda k: fam(k) == 'nested', 'weak': lambda k: fam(k) == 'weak'}
out = {'missing_Ystar': miss, 'methods': {}, 'subgroups': {}}
for m in meth:
    out['methods'][m] = dict(D=float(np.mean(list(D[m].values()))), D_sf=float(np.mean(list(Dsf[m].values()))))
for g, f in groups.items():
    out['subgroups'][g] = {}
    oD, oS = surf_mean(D[OURS], f), surf_mean(Dsf[OURS], f)
    for m in meth:
        if m == OURS: continue
        dD = ci(surf_mean(D[m], f) - oD); dS = ci(surf_mean(Dsf[m], f) - oS)
        out['subgroups'][g][m] = dict(dD=dD, dDsf=dS,
            verdict='beats' if dD[1] > 0 else ('loses' if dD[2] < 0 else 'tie'),
            verdict_sf='beats' if dS[1] > 0 else ('loses' if dS[2] < 0 else 'tie'))
json.dump(out, open(EV / 'analysis_ystar.json', 'w'), indent=2)
print('missing Y*', miss)
print('== D / D_sf vs Y* (mean over all) ==')
for m in sorted(meth, key=lambda m: out['methods'][m]['D']):
    print(f"  {m:14s} D {out['methods'][m]['D']:6.2f}  D_sf {out['methods'][m]['D_sf']:6.2f}")
print('== paired (D_base - D_kugn) by group ==')
for g in groups:
    print(f'[{g}]')
    for m in meth:
        if m == OURS: continue
        r = out['subgroups'][g][m]
        print(f"  {m:14s} dD {r['dD'][0]:+6.2f}[{r['dD'][1]:+.2f},{r['dD'][2]:+.2f}] {r['verdict']:5s}  dDsf {r['dDsf'][0]:+6.2f}[{r['dDsf'][1]:+.2f},{r['dDsf'][2]:+.2f}] {r['verdict_sf']}")
