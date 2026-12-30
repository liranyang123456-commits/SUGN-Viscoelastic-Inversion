"""Amendment 4: freeze the round-3 selections into models3/frozen.json BEFORE any T3 prediction.
Records the chosen runs (seeds 11/23/37) and SHA-256 of every checkpoint for: frozen SUGN (unchanged from
round 2), graph_wide winner, re-selected fno/tfno (h192 wd0.2), and the round-2 fno/tfno h128 kept as secondary.
Selections were made on seed-11 validation only (see r3_*/sel_seed11.json)."""
import json, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
SEEDS = (11, 23, 37)
# runs decided on seed-11 validation (phase 1); phase 2 added seeds 23/37 into the same run dirs.
PRIMARY = {
 'kugn':          ('runs2/c_d3w2',          dict(h=128, K=8, drop=.3)),
 'graph_wide':    ('runs2/gw_L8_d3',        dict(h=244, layers=8, drop=.3)),
 'fno_official':  ('runs2/r2_fno_h192wd2',  dict(hidden=192, modes=(6, 4), layers=4, tensorized=False)),
 'tfno_official': ('runs2/r2_tfno_h192wd2', dict(hidden=192, modes=(6, 4), layers=4, tensorized=True)),
}
SECONDARY = {   # round-2 settings, reported alongside but not the primary row
 'fno_official_h128':  ('runs2/r2_fno_h128wd',  dict(hidden=128, modes=(6, 4), layers=4, tensorized=False)),
 'tfno_official_h128': ('runs2/r2_tfno_h128wd', dict(hidden=128, modes=(6, 4), layers=4, tensorized=True)),
}
SECONDARY['sugn_lite'] = ('runs2/abl_nodir', {})
for arm in ('kugn', 'sugn_lite', 'graph_wide', 'fno_official', 'tfno_official'):
    SECONDARY[arm + '_r3'] = ('runs3/' + arm, {})
files = {}
for grp in (PRIMARY, SECONDARY):
    for name, (d, _) in grp.items():
        for s in SEEDS:
            p = HERE / d / f'seed{s}.pt'
            assert p.exists(), p
            files[f'{d}/seed{s}.pt'] = sha(p)
old = json.loads((HERE / 'models2/frozen.json').read_text())['files']
old = {k.replace(chr(92), '/'): v for k, v in old.items()}
for name in ('kugn', 'fno_official_h128', 'tfno_official_h128'):
    d = (PRIMARY | SECONDARY)[name][0]
    for seed in SEEDS:
        k = f'{d}/seed{seed}.pt'
        assert files[k] == old[k], k
for seed in (51, 67):
    k = f'runs2/c_d3w2_x{seed}/seed{seed}.pt'
    files[k] = sha(HERE / k)
sel = {}
for name, (d, _) in {**PRIMARY, **SECONDARY}.items():
    sel[name] = json.loads((HERE / d / 'sel_seed11.json').read_text())['selected']['val_obj']
out = dict(frozen='2026-12-29', protocol='Amendment 4', pool='r2', seeds=list(SEEDS),
           primary={k: v[0] for k, v in PRIMARY.items()}, secondary={k: v[0] for k, v in SECONDARY.items()},
           val_obj_seed11=sel, files=files)
(HERE / 'models3').mkdir(exist_ok=True)
json.dump(out, open(HERE / 'models3' / 'frozen.json', 'x'), indent=1)
print('froze', list(files), '\nval_obj', {k: round(v, 5) for k, v in sel.items()})
