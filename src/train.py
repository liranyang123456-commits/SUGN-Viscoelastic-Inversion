"""Train KUGN (validation-only selection). Never reads a test surface.
  python -B train.py --tag proto --ntrain 256 --epochs 60 --seed 11 [--h 64 --K 6 --lr 2e-3 --share]
"""
import kugn as M
import sys, json, csv, time, argparse
import numpy as np, torch
from common import specs, now

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True); ap.add_argument('--ntrain', type=int, default=256)
ap.add_argument('--epochs', type=int, default=60); ap.add_argument('--seed', type=int, default=11)
ap.add_argument('--h', type=int, default=64); ap.add_argument('--K', type=int, default=6)
ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--wd', type=float, default=6e-3)
ap.add_argument('--bs', type=int, default=64); ap.add_argument('--share', action='store_true')
ap.add_argument('--final-only', action='store_true')
ap.add_argument('--model', default='kugn', choices=('kugn', 'fno_official', 'tfno_official', 'graph_wide'))
ap.add_argument('--pool', default='r1', choices=('r1', 'r2', 'r3')); ap.add_argument('--drop', type=float, default=0.); ap.add_argument('--dc', action='store_true')
ap.add_argument('--modes', nargs=2, type=int, default=[6, 4]); ap.add_argument('--layers', type=int, default=4)
ap.add_argument('--abl', nargs='*', default=[], choices=('nodir', 'nograd', 'noglobal'))
ap.add_argument('--lams', nargs='+', type=float, default=[.03, .3, 3.])
ap.add_argument('--orig-only', action='store_true', help='ablation: train on the 4096 original-pool conditions only')
a = ap.parse_args()
dev = 'cuda'
torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32 = False
out = M.HERE / {'r1': 'runs', 'r2': 'runs2', 'r3': 'runs3'}[a.pool] / a.tag; out.mkdir(parents=True, exist_ok=True)
train_ids, val_ids = range(a.ntrain), range(10000, 10032)
assert max(train_ids) < 10000
cache = M.HERE / 'runs' / (f'data_{a.ntrain}.pt' if a.pool == 'r1' else f'data_{a.pool}.pt')
if cache.exists():
    data = torch.load(cache)
else:
    if a.pool == 'r1':
        tasks = [t for i in [*train_ids, *val_ids] for t in specs(i)]
    else:                                          # Amendment 2: + rf2-rf4 surfaces 1024-2047, validation + 10032-10063
        import shapes_ext as X
        tasks = [t for i in range(1024) for t in specs(i)] + X.tasks(range(1024, 2048)) + [t for i in range(10000, 10032) for t in specs(i)] + X.tasks(range(10032, 10064))
        if a.pool == 'r3':                         # Amendment 4 S2: + rfn3/rfn4 surfaces 2048-3071, validation 10064-10095
            tasks = tasks[:8192] + X.tasks_r3(range(2048, 3072)) + tasks[8192:] + X.tasks_r3(range(10064, 10096))
        assert all(t[0] < 3072 or 10000 <= t[0] < 10096 for t in tasks)
    t0 = time.time(); ex = [M.example(t) for t in tasks]
    data = {k: torch.tensor(np.stack([e[k] for e in ex]), dtype=torch.float32) for k in ex[0]}
    torch.save(data, cache); print('loaded', len(tasks), f'{time.time()-t0:.0f}s', flush=True)
data = {k: v.to(dev) for k, v in data.items()}
n = 4 * len(train_ids) if a.pool == 'r1' else (8192 if a.pool == 'r2' else 12288)
ntr = 4096 if a.orig_only else n                 # r2 pool: first 4096 = original surfaces 0-1023
assert not a.orig_only or a.pool == 'r2'
take = lambda ix: {k: v[ix] for k, v in data.items()}
v = take(slice(n, None))
torch.manual_seed(a.seed)
if a.model == 'kugn':
    net = M.KUGN(data['X'].shape[-1], h=a.h, K=a.K, lams=tuple(a.lams), share=a.share, drop=a.drop, dc=a.dc, abl=a.abl)
elif a.model == 'graph_wide':                       # Amendment 4
    import graphwide as GW
    net = GW.GraphWide(data['X'].shape[-1], h=a.h, layers=a.layers, drop=a.drop)
else:
    import baselines as BL
    net = BL.OfficialFNO(data['X'].shape[-1], hidden=a.h, modes=tuple(a.modes), layers=a.layers, tensorized=a.model == 'tfno_official')
net = net.to(dev); net.stats(data['X'][:ntr])
print('model', a.model, 'params', sum(p.numel() for p in net.parameters()), flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * ((ntr + a.bs - 1) // a.bs), pct_start=.1)
best, rows = 1e9, []
for ep in range(1, a.epochs + 1):
    net.train(); tot = 0; t0 = time.time()
    for ix in torch.randperm(ntr, device=dev).split(a.bs):
        b = take(ix); opt.zero_grad(set_to_none=True)
        outs = net(b, all_steps=True)
        loss = M.criterion(outs[-1], b) if a.final_only else M.deep_loss(outs, b)
        loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.); opt.step(); sch.step()
        tot += loss.detach() * len(ix)
    net.eval()
    with torch.no_grad():
        f = torch.cat([net(take(slice(n + j, n + j + 64))) for j in range(0, len(v['X']), 64)]); r = f / v['truth']; e = r[:, 0]; et = r.prod(1)
        obj = float(e.log().abs().mean() + et.log().abs().mean()); E = float(100 * (e - 1).abs().mean()); H = float(100 * (et - 1).abs().mean())
    split = {}
    if a.pool in ('r2', 'r3'):                           # first 128 validation conditions: 10000-10031; next 128: rf2-rf4 set; r3: last 128 rfn set
        for nm, sl in (('old', slice(0, 128)), ('ext', slice(128, 256)), *((('rfn', slice(256, None)),) if a.pool == 'r3' else ())):
            split['obj_' + nm] = float(e[sl].log().abs().mean() + et[sl].log().abs().mean())
    rows.append(dict(epoch=ep, train=float(tot / ntr), val_obj=obj, E=E, eta=H, **split, sec=round(time.time() - t0, 1)))
    if obj < best:
        best = obj; sel = rows[-1]; torch.save({k: (w.detach().cpu() if torch.is_tensor(w) else w) for k, w in net.state_dict().items()}, out / f'seed{a.seed}.pt')
    if ep % 5 == 0 or ep == 1:
        print(now(), rows[-1], flush=True)
with (out / f'log_seed{a.seed}.csv').open('w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
json.dump(dict(args=vars(a), selected=sel, params=sum(p.numel() for p in net.parameters()), **(dict(lam=net.loglam.exp().tolist(), step=net.step.tolist()) if a.model == 'kugn' else dict(neuralop=getattr(net, 'version', None)))), open(out / f'sel_seed{a.seed}.json', 'w'), indent=1)
print('SELECTED', sel, flush=True)
