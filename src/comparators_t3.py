"""ROUND 3 (Amendment 4): the 6 comparators on the round-3 blind test set T3 (23000-23039), unchanged code.

Wraps review_audit/band_rerun/comparators_band.py (which imports the archived estimator code read-only) and only
replaces its case lists and output folder; disp_dnn trains on the same enlarged pool (0-1023) as every learned method.
  BAND_WORK=<new_model/work> python -B comparators_new.py variational | iter --jobs 6 | neural | seal
Test references are never opened: the SOTA loader refuses any surface >= 20000, and the variational/iter paths read obs
and geometry only.
"""
import sys, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
BR = HERE.parent / 'review_audit' / 'band_rerun'
sys.path.insert(0, str(BR))
os.environ.setdefault('BAND_WORK', str(HERE / 'work'))
import band_env as B
assert B.WORK == (HERE / 'work').resolve(), B.WORK
import argparse, json
import numpy as np
import common
from common import specs, key, now
import comparators_band as CB

import shapes_ext as X
NEWTEST = [t for i in range(23000, 23040) for t in specs(i)]
TRAIN1024 = [t for i in range(1024) for t in specs(i)] + X.tasks(range(1024, 2048))     # round-2 pool (name kept)
VALID2 = [t for i in range(10000, 10032) for t in specs(i)] + X.tasks(range(10032, 10064))
CB.TEST = NEWTEST
CB.OUT = HERE / 'comparators3'
_load = CB.load


def load(tag):
    m = _load(tag)
    if tag == 'sota':
        m.TEST, m.TRAIN, m.VALID = NEWTEST, TRAIN1024, VALID2

        def load_blind_test_inputs():                  # same as the archived loader; only the surface range check differs
            ds, hashes = [], {}
            for t in m.TEST:
                assert 23000 <= t[0] < 23040
                op, gp = m.obs_path(t), m.geom_path(t)
                hashes[key(t)] = [m.sha256_file(op), m.sha256_file(gp)]
                b = m.net.inputs(t)
                with np.load(op, allow_pickle=False) as o, np.load(gp, allow_pickle=False) as g:
                    b['X_disp'] = m.disp_dnn_features(o, g)
                ds.append({'X': b['X'], 'r': b['r'], 'X_disp': b['X_disp']})
            return m.net.stack(ds, 'cpu'), hashes
        m.load_blind_test_inputs = load_blind_test_inputs
    return m


CB.load = load


def neural_frozen():
    import torch
    source = HERE / 'comparators2'
    meta = json.loads((source / 'neural.json').read_text(encoding='utf8'))
    model = CB.load('sota')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    for seed in model.SEEDS:
        name = f'disp_dnn_{seed}.npz'
        assert CB.sha(source / 'weights' / name) == meta['weights'][name], name
    test, _ = model.load_blind_test_inputs()
    model.HERE = source
    with torch.no_grad():
        dd = model.predict_learned_arm('disp_dnn', test)
    inr = model.run_diff_inr_batch(NEWTEST, dev, batch_size=192)
    common.save(CB.OUT / 'neural.npz', disp_dnn=dd, diff_inr=inr)
    common.dump(CB.OUT / 'neural.json', dict(weights=meta['weights'], source='comparators2', device=dev))


def seal():
    p = {}
    for f in ('variational', 'iter_rom', 'neural'):
        p.update(common.read(CB.OUT / (f + '.npz')))
    assert all(v.shape == (960, 2, 72) and np.isfinite(v).all() and v.min() > 0 for v in p.values())
    ev = HERE / 'eval3'; ev.mkdir(exist_ok=True)
    common.save(ev / 'pred_comparators.npz', **p)
    common.dump(ev / 'pred_comparators_seal.json', dict(sealed=now(), predictions=CB.sha(ev / 'pred_comparators.npz'), methods=list(p),
                sources={k: CB.sha(v) for k, v in CB.SRC.items()}, driver=CB.sha(Path(__file__)), cases=[key(t) for t in NEWTEST]))
    print(now(), 'sealed', list(p))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--jobs', type=int, default=6)
    a = ap.parse_args(); CB.OUT.mkdir(exist_ok=True)
    {'variational': CB.variational, 'iter': lambda: CB.iterative(a.jobs), 'neural': neural_frozen, 'seal': seal}[a.cmd]()
