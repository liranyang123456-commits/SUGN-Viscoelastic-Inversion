"""S3: quantify uncertainty from the sealed five-seed predictions, after scoring."""
import json, hashlib
import numpy as np
from scipy.stats import spearmanr
import kugn as M
from common import specs, key, read, path, now
HERE = M.HERE
EV = HERE / 'eval3'
TEST = [t for i in range(23000, 23040) for t in specs(i)]
sealed = json.loads((EV / 'pred_networks_seal.json').read_text(encoding='utf8'))
assert sealed['cases'] == [key(t) for t in TEST]
p = EV / 'sugn_seed_logs.npz'
assert hashlib.sha256(p.read_bytes()).hexdigest() == sealed['seed_logs']
with np.load(p, allow_pickle=False) as a:
    L = a['log_theta']
assert L.shape == (5, 960, 2, 72) and np.isfinite(L).all()
truth = np.stack([read(path(t, 'reference'))['truth'] for t in TEST])
log_eta = L.sum(axis=2)
sigma = {'E': L[:, :, 0].std(0, ddof=1).mean(1), 'eta': log_eta.std(0, ddof=1).mean(1)}
gm = np.exp(L.mean(0))                                                      # geometric-mean prediction
err = 100 * np.abs(gm.prod(1) / truth.prod(1) - 1).mean(1)                  # eta error per condition
errE = 100 * np.abs(gm[:, 0] / truth[:, 0] - 1).mean(1)

def metrics(spread, error):
    order = np.argsort(spread, kind='stable')
    return dict(spearman=float(spearmanr(spread, error).statistic),
                selective_error={str(c): float(error[order[:int(c * len(error) / 100)]].mean())
                                 for c in (50, 80, 90, 100)})

mu = L[:, :, 0].mean(0)
sd = L[:, :, 0].std(0, ddof=1)
out = dict(seeds=[11, 23, 37, 51, 67], E=metrics(sigma['E'], errE), eta=metrics(sigma['eta'], err),
           coverage_logE_95=float(np.mean(np.abs(np.log(truth[:, 0]) - mu) <= 1.96 * sd)),
           A_E_5seed=float(errE.mean()), A_eta_5seed=float(err.mean()), analysed=now())
(EV / 'ensemble.json').write_text(json.dumps(out, indent=2), encoding='utf8')
print(out)
