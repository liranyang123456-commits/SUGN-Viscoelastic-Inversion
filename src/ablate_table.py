"""Amendment 3: tabulate validation-only ablations (seed 11). Reads runs2/*/sel_seed11.json. Never reads test data."""
import json
from pathlib import Path
R = Path(__file__).resolve().parent / 'runs2'
ROWS = [('c_d3w2', 'KUGN (full, frozen recipe)'),
        ('abl_nodir', 'A1  no damped GN directions'),
        ('abl_nograd', 'A2  no gradient channel'),
        ('abl_nophys', 'A3  no misfit information (A1+A2)'),
        ('abl_onelam', 'A4  one damping level'),
        ('abl_noglobal', 'A5  no global token'),
        ('abl_finalonly', 'A6  no deep supervision'),
        ('abl_origonly', 'A7  original pool only (4096)'),
        ('abl_K4', 'K = 4 steps'),
        ('c_base', 'no dropout, wd 0.03'),
        ('c_d1', 'dropout 0.1'),
        ('c_d2w1', 'dropout 0.2, wd 0.1')]
base = json.load(open(R / 'c_d3w2' / 'sel_seed11.json'))['selected']['val_obj']
out = {}
print(f"{'variant':38s} {'obj':>7s} {'d_obj':>7s} {'old':>7s} {'ext':>7s} {'A_E':>6s} {'A_eta':>6s} ep")
for tag, lab in ROWS:
    p = R / tag / 'sel_seed11.json'
    if not p.exists():
        print(f'{lab:38s}  (missing)'); continue
    s = json.load(open(p))['selected']
    out[tag] = dict(label=lab, **s, d_obj=s['val_obj'] - base)
    print(f"{lab:38s} {s['val_obj']:.4f} {s['val_obj']-base:+.4f} {s.get('obj_old', float('nan')):.4f} {s.get('obj_ext', float('nan')):.4f} {s['E']:6.2f} {s['eta']:6.2f} {s['epoch']}")
json.dump(out, open(R.parent / 'ablations_val.json', 'w'), indent=1)
print('seed spread of full recipe (11/23/37): 0.20598 / 0.20595 / 0.20508')
