"""ROUND 3 (Amendment 4): score the sealed predictions on T3 (23000-23039) with the unchanged scorer of the earlier study.
Verifies both seals, merges them into eval/predictions.npz, then calls review_audit/band_rerun/score_band.score.
  BAND_WORK=<new_model/work> python -B score_new.py --jobs 8
"""
import sys, os, json, hashlib, argparse
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'review_audit' / 'band_rerun'))
os.environ.setdefault('BAND_WORK', str(HERE / 'work'))
import band_env as B
assert B.WORK == (HERE / 'work').resolve()
import numpy as np
import common
from common import specs, key
import score_band as SB

SB.TEST = [t for i in range(23000, 23040) for t in specs(i)]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--jobs', type=int, default=8); a = ap.parse_args()
    ev = HERE / 'eval3'; merged = {}
    for f in ('pred_networks', 'pred_comparators'):
        s = json.loads((ev / f'{f}_seal.json').read_text(encoding='utf8'))
        assert sha(ev / f'{f}.npz') == s['predictions'], f'{f} seal mismatch'
        assert s['cases'] == [key(t) for t in SB.TEST]
        merged.update(common.read(ev / f'{f}.npz'))
    p = ev / 'predictions.npz'; common.save(p, **merged)
    common.dump(ev / 'predictions_seal.json', dict(merged_from=['pred_networks', 'pred_comparators'], predictions=sha(p), methods=list(merged),
                cases=[key(t) for t in SB.TEST]))
    SB.score(ev, a.jobs, 'band', None, None)
