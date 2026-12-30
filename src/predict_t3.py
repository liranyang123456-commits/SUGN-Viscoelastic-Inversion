"""ROUND 3 (Amendment 4). Blind predictions on T3 (23000-23039) for every learned estimator, then SHA-256 seal.
Reads observations and geometry only (kugn.example(labels=False)); seeds combined by geometric mean. Frozen
selections come from models3/frozen.json (made on seed-11 validation, before this prediction). Run with
venv_base python (needs neuralop for the official FNO/TFNO).
  BAND_WORK=<new_model/work> python -B predict_t3.py
"""
import kugn as M
import json, hashlib
import numpy as np, torch
import common
from common import specs, key, now, read, path
import train_band as TB
import baselines as BL
import graphwide as GW

TEST = [t for i in range(23000, 23040) for t in specs(i)]
ROOT = M.HERE
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
SEEDS = (11, 23, 37)
FZ = json.loads((ROOT / 'models3' / 'frozen.json').read_text(encoding='utf8'))
FROZEN = {k.replace('\\', '/'): v for k, v in FZ['files'].items()}

# (output method name) -> (run dir, builder). Primary rows + the round-2 h128 FNO/TFNO as secondary rows.
CFG = {
    'kugn':               (FZ['primary']['kugn'],          lambda nx: M.KUGN(nx, h=128, K=8, drop=.3)),
    'graph_wide':         (FZ['primary']['graph_wide'],    lambda nx: GW.GraphWide(nx, h=244, layers=8, drop=.3)),
    'fno_official':       (FZ['primary']['fno_official'],  lambda nx: BL.OfficialFNO(nx, hidden=192, modes=(6, 4), layers=4, tensorized=False)),
    'tfno_official':      (FZ['primary']['tfno_official'], lambda nx: BL.OfficialFNO(nx, hidden=192, modes=(6, 4), layers=4, tensorized=True)),
    'fno_official_h128':  (FZ['secondary']['fno_official_h128'],  lambda nx: BL.OfficialFNO(nx, hidden=128, modes=(6, 4), layers=4, tensorized=False)),
    'tfno_official_h128': (FZ['secondary']['tfno_official_h128'], lambda nx: BL.OfficialFNO(nx, hidden=128, modes=(6, 4), layers=4, tensorized=True)),
}

CFG['sugn_lite'] = (FZ['secondary']['sugn_lite'], lambda nx: M.KUGN(nx, h=128, K=8, drop=.3, abl=('nodir',)))
for name in ('kugn', 'sugn_lite', 'graph_wide', 'fno_official', 'tfno_official'):
    CFG[name + '_r3'] = (FZ['secondary'][name + '_r3'], CFG[name][1])

torch.set_num_threads(4)
torch.set_float32_matmul_precision('highest')
ex = [M.example(t, labels=False) for t in TEST]
data = {k: torch.tensor(np.stack([e[k] for e in ex]), dtype=torch.float32) for k in ex[0]}
nx = data['X'].shape[-1]
preds = {'basis': np.stack([read(path(t))['theta'] for t in TEST])}
files = {}

# the 7 network arms of the earlier study on the r2 pool (unchanged from round 2)
old = ROOT / 'models_old_r2'
fr = json.loads((old / 'frozen.json').read_text(encoding='utf8'))
for fn, h in fr['files'].items():
    assert sha(old / fn) == h, fn
    files[f'models_old_r2/{fn}'] = h
with torch.no_grad():
    for arm in fr['arms']:
        f = [TB.restore(old / f'{arm}_{s}.npz', arm)(data).log() for s in fr['seeds']]
        preds[arm] = torch.stack(f).mean(0).exp().numpy().astype(np.float64)
    for name, (d, build) in CFG.items():
        fs = []
        for s in SEEDS:
            p = ROOT / d / f'seed{s}.pt'
            files[f'{d}/seed{s}.pt'] = sha(p)
            assert FROZEN[f'{d}/seed{s}.pt'] == files[f'{d}/seed{s}.pt'], p   # hash-pinned before unpickling
            m = build(nx)
            m.load_state_dict({k: w for k, w in torch.load(p, weights_only=False).items() if torch.is_tensor(w)})
            m.eval()
            fs.append(torch.cat([m({k: v[j:j + 96] for k, v in data.items()}) for j in range(0, len(TEST), 96)]).log())
        preds[name] = torch.stack(fs).mean(0).exp().numpy().astype(np.float64)
        if name == 'kugn':
            full_logs = fs.copy()
    for s in (51, 67):
        k = f'runs2/c_d3w2_x{s}/seed{s}.pt'
        files[k] = sha(ROOT / k)
        assert files[k] == FROZEN[k], k
        m = CFG['kugn'][1](nx)
        m.load_state_dict(torch.load(ROOT / k, weights_only=True)); m.eval()
        full_logs.append(torch.cat([m({k: v[j:j + 96] for k, v in data.items()}) for j in range(0, len(TEST), 96)]).log())
    seed_logs = torch.stack(full_logs).numpy().astype(np.float64)
    preds['sugn_5seed'] = np.exp(seed_logs.mean(0))
assert all(v.shape == (960, 2, 72) and np.isfinite(v).all() and v.min() > 0 for v in preds.values())
ev = ROOT / 'eval3'
ev.mkdir(exist_ok=True)
p = ev / 'pred_networks.npz'
common.save(p, **preds)
common.save(ev / 'sugn_seed_logs.npz', log_theta=seed_logs)
common.dump(ev / 'pred_networks_seal.json', dict(sealed=now(), predictions=sha(p), methods=list(preds), model_files=files,
            seed_logs=sha(ev / 'sugn_seed_logs.npz'), frozen=sha(ROOT / 'models3' / 'frozen.json'),
            code={f: sha(ROOT / f) for f in ('kugn.py', 'baselines.py', 'graphwide.py', 'train.py', 'train_old.py', 'predict_t3.py', 'shapes_ext.py', 'PROTOCOL.md')},
            cases=[key(t) for t in TEST]))
print(now(), 'sealed', list(preds))
