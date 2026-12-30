"""Round-2 data generation (Amendment 2). Same simulator as gen_band.py; shapes_ext patches shapes in memory.
  BAND_WORK=<new_model/work> python -B gen_ext.py test|train|val --jobs 12
test : 22000-22039, common.specs (original 6 patterns only).  train: 1024-2047, shapes_ext.tasks.  val: 10032-10063.
"""
import sys, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'review_audit' / 'band_rerun'))
os.environ.setdefault('BAND_WORK', str(HERE / 'work'))
import gen_band as G                       # imports band_env first, loads media_v14/simulate unchanged
import shapes_ext as X                     # in-memory pattern extension (also re-applied in each worker on import)
import common, time
assert G.B.WORK == (HERE / 'work').resolve()

SETS = dict(test=lambda: [t for i in range(22000, 22040) for t in common.specs(i)],
            test3=lambda: [t for i in range(23000, 23040) for t in common.specs(i)],                 # Amendment 4
            train=lambda: X.tasks(range(1024, 2048)), val=lambda: X.tasks(range(10032, 10064)),
            train3=lambda: X.tasks_r3(range(2048, 3072)), val3=lambda: X.tasks_r3(range(10064, 10096)))   # Amendment 4 S2

if __name__ == '__main__':
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    a = argparse.ArgumentParser(); a.add_argument('set'); a.add_argument('--jobs', type=int, default=12)
    a = a.parse_args()
    ts = SETS[a.set](); stop = time.time() + 6e5
    by = {}
    for t in ts: by.setdefault(t[0], []).append(t)
    groups = [(v, stop) for v in by.values()]
    print(common.now(), a.set, 'surfaces', len(groups), 'cases', len(ts), flush=True)
    n = err = 0
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for res, ok in pool.map(G.work, groups):
            for t, dt in res:
                n += 1; err += isinstance(dt, str)
                print(common.now(), n, common.key(t), dt, flush=True)
    print(common.now(), 'done', n, 'errors', err, flush=True)
