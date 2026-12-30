"""Amendment 4 S4: converged response reference Y* for the 960 T3 conditions (23000-23039).

Y* = P2 n=12 forward solve (review_audit/band_rerun/hstudy.forward, level P2-12t, unchanged code) of the TRUE
continuous material field shapes.shifted(xy, 443000+i, family); no estimate or cached material labels are read; T3 resting heights come from the sealed geometry cache.
hstudy_ref.verify() showed that this level reproduces the archived R1t F6 of the earlier study to < 1e-9.
  python -B ystar3.py run --jobs 10        python -B ystar3.py verify
Writes new_model/ystar3/<key>.npz (never overwrites).
"""
import sys, os, json, time, uuid
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'review_audit' / 'band_rerun'))
os.environ.setdefault('BAND_WORK', str(HERE / 'work'))
import hstudy_ref as HR                    # adds level P2-12t to hstudy tables in memory
H = HR.H
import numpy as np
import common

OUT = HERE / 'ystar3'
H.MAPS['P2-12t'] = ('truth_cont',)
_archived_heights = H.sp.surface_heights


def surface_heights(i):
    if 23000 <= i < 23040:
        with np.load(HERE / 'work' / 'cache' / 'geom' / f'{i:06d}_0.npz', allow_pickle=False) as archive:
            return archive['z'].copy()
    return _archived_heights(i)  # archived verification cases only


H.sp.surface_heights = surface_heights


def job(t):
    p = OUT / (common.key(t) + '.npz')
    if p.exists():
        return common.key(t), 'exists', 0.
    t0 = time.perf_counter()
    out, info = H.forward(t, ['P2-12t'], {})
    info['peak_GiB'] = HR.peak()
    tmp = p.with_name(p.stem + '.' + uuid.uuid4().hex + '.part')
    with tmp.open('xb') as fh:
        np.savez_compressed(fh, F6=out['P2-12t|truth_cont'], info=json.dumps(info))
    tmp.replace(p)
    return common.key(t), info, round(time.perf_counter() - t0, 1)


if __name__ == '__main__':
    if sys.argv[1] == 'verify':                    # truth_cont only; compare with the archived R1t F6 of the earlier study
        for t in ((20000, 0, 2), (20000, 3, 3), (20001, 1, 0)):
            out, info = H.forward(t, ['P2-12t'], {})
            with np.load(H.B.HERE / 'ext8' / 'data' / 'R1t' / 'truth' / (common.key(t) + '.npz')) as a:
                ref = a['F6']
            d = np.linalg.norm(out['P2-12t|truth_cont'] - ref) / np.linalg.norm(ref)
            print(common.key(t), 'rel diff %.2e' % d, info, flush=True); assert d < 1e-9
        sys.exit()
    jobs = int(sys.argv[sys.argv.index('--jobs') + 1]) if '--jobs' in sys.argv else 10
    OUT.mkdir(exist_ok=True)
    tasks = [t for i in range(23000, 23040) for t in common.specs(i)]
    tasks = [t for t in tasks if not (OUT / (common.key(t) + '.npz')).exists()]
    print(common.now(), 'todo', len(tasks), flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        fs = [pool.submit(job, t) for t in tasks]
        for n, f in enumerate(as_completed(fs), 1):
            k, info, dt = f.result()
            print(common.now(), n, k, dt, info if isinstance(info, str) else info.get('peak_GiB'), flush=True)
    print(common.now(), 'done', flush=True)
