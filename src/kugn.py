"""KUGN: Kronecker/Gauss-Newton-preconditioned unrolled graph network for heterogeneous viscoelastic maps.

Each condition carries the local Gauss-Newton model of the data misfit in log-parameter coordinates
x = log(theta / MU) (144 = 72 E + 72 tau):  J(x) = 1/2 (x-x0)^T Q (x-x0) - q^T (x-x0),  grad g = Q(x-x0) - q.
The network unrolls K steps. At step k it computes g(x_k) and three damped Gauss-Newton directions
s_j = -(Q + lam_j D)^{-1} g with learned damping lam_j (D = diag(Q) + eps), and a graph block on the 72-patch
mesh turns [x_k, scaled g, s_1..s_3, hidden state] into the update dx_k and the next hidden state.
A global token (mean pooling, then broadcast) carries the specimen-wide modulus scale.
Loads, labels and responses are never inputs; only the blind observation model (theta, Q, q, rms) and the known
geometry are. Same inputs as the 14 estimators of the earlier study.
"""
import sys, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
BR = HERE.parent / 'review_audit' / 'band_rerun'
sys.path.insert(0, str(BR))
os.environ.setdefault('BAND_WORK', str(HERE / 'work'))
import band_env as B                                  # must be first: band2 support + cache redirect
import numpy as np
import torch
from torch import nn
import common
import network14 as N

OLD, NEW = BR / 'work', HERE / 'work'


def root(i):
    return NEW                                         # new_model/work holds train 0-1023, validation and the new test set


def example(t, labels=True):
    common.D = root(t[0])
    s = N.inputs(t)                                    # X (72x20), r (2x72), rom tensors
    o = common.read(common.path(t))
    Q = np.zeros((144, 144)); a, b = np.triu_indices(144); Q[a, b] = Q[b, a] = o['Q']
    s.update(Q=Q.astype('f'), q=o['q'].astype('f'), x0=np.log(o['theta'] / N.MU).ravel().astype('f'))
    if labels:
        with np.load(common.path(t, 'reference')) as y:
            s.update(truth=y['truth'], cal=y['cal'])
    return s


class Block(nn.Module):
    def __init__(self, h, nin, drop=0., noglobal=False):
        super().__init__()
        self.noglobal = noglobal
        self.drop = nn.Dropout(drop)
        self.inp = nn.Linear(nin, h)
        self.msg = nn.Sequential(nn.Linear(4 * h, 2 * h), nn.SiLU(), nn.Linear(2 * h, h))
        self.n1 = nn.LayerNorm(h)
        self.ff = nn.Sequential(nn.Linear(h, 2 * h), nn.SiLU(), nn.Linear(2 * h, h))
        self.n2 = nn.LayerNorm(h)

    def forward(self, h, u, A):
        z = h + self.inp(u)
        g = z.mean(1, keepdim=True).expand_as(z)
        if self.noglobal:                              # ablation: no global token
            g = torch.zeros_like(g)
        z = self.n1(z + self.drop(self.msg(torch.cat((z, A @ z, (A @ (A @ z)), g), 2))))
        return self.n2(z + self.drop(self.ff(z)))


class KUGN(nn.Module):
    def __init__(self, nx, h=64, K=6, lams=(.03, .3, 3.), share=False, drop=0., dc=False, abl=()):
        super().__init__()
        self.abl = set(abl)                            # ablations (validation only): nodir, nograd, noglobal
        a = N.ADJ / N.ADJ.sum(1, keepdims=True)
        self.register_buffer('A', torch.tensor(a, dtype=torch.float32))
        self.register_buffer('mu', torch.tensor(N.MU, dtype=torch.float32))
        self.register_buffer('center', torch.zeros(nx))
        self.register_buffer('scale', torch.ones(nx))
        self.K = K
        self.loglam = nn.Parameter(torch.log(torch.tensor(lams)))
        self.embed = nn.Sequential(nn.Linear(nx, h), nn.SiLU(), nn.Linear(h, h))
        nin = 2 + 2 + 2 * len(lams) + 2
        ng = 'noglobal' in self.abl
        blocks = [Block(h, nin, drop, ng)] * K if share else [Block(h, nin, drop, ng) for _ in range(K)]
        self.blocks = nn.ModuleList(blocks)
        self.heads = nn.ModuleList([nn.Linear(h, 2) for _ in range(K)])
        for hd in self.heads:
            nn.init.zeros_(hd.weight); nn.init.zeros_(hd.bias)
        self.step = nn.Parameter(torch.full((K,), .4))
        self.dc = dc
        if dc:                                         # round 2 option: data-consistency step with per-patch trust weights
            self.dc_head = nn.Linear(h, 2); nn.init.zeros_(self.dc_head.weight); nn.init.constant_(self.dc_head.bias, -2.)
            self.dc_loglam = nn.Parameter(torch.tensor(0.))

    def stats(self, x):
        self.center.copy_(x.mean((0, 1)))
        self.scale.copy_(x.std((0, 1)).clamp_min(.001))

    def forward(self, b, all_steps=False):
        Q, q, x0 = b['Q'], b['q'], b['x0']
        Bn = len(Q)
        d = torch.diagonal(Q, dim1=1, dim2=2) + 1e-3
        h = self.embed(((b['X'] - self.center) / self.scale).clamp(-8, 8))
        x = b['r'].reshape(Bn, 144)
        x_init = x0.reshape(Bn, 2, 72).transpose(1, 2)
        I = torch.diag_embed(d)
        outs = []
        for k in range(self.K):
            g = (Q @ (x - x0).unsqueeze(-1)).squeeze(-1) - q
            if 'nodir' in self.abl:                    # ablation: no damped Gauss-Newton directions
                dirs = [torch.zeros_like(g) for _ in self.loglam]
            else:
                dirs = [torch.linalg.solve(Q + torch.exp(l) * I, -g.unsqueeze(-1)).squeeze(-1) for l in self.loglam]
            gin = torch.zeros_like(g) if 'nograd' in self.abl else g
            pp = lambda v: v.reshape(Bn, 2, 72).transpose(1, 2)
            u = torch.cat([pp(x), pp(gin / torch.sqrt(d)).clamp(-20, 20), *[pp(s).clamp(-3, 3) for s in dirs], x_init], 2)
            h = self.blocks[k](h, u, self.A)
            x = (x + self.step[k] * torch.tanh(self.heads[k](h)).transpose(1, 2).reshape(Bn, 144)).clamp(-1.6, 1.6)
            outs.append(self.mu * torch.exp(x.reshape(Bn, 2, 72)))
        if self.dc:
            # x <- x + w * s,  s = -(Q + lam D)^{-1} g(x): one damped Gauss-Newton step on the data misfit, applied with a
            # learned per-patch weight w in (0, 1) (zero-initialised logits -> w ~ 0.12)
            g = (Q @ (x - x0).unsqueeze(-1)).squeeze(-1) - q
            st = torch.linalg.solve(Q + torch.exp(self.dc_loglam) * I, -g.unsqueeze(-1)).squeeze(-1).clamp(-.5, .5)
            w = torch.sigmoid(self.dc_head(h)).transpose(1, 2).reshape(Bn, 144)
            x = (x + w * st).clamp(-1.6, 1.6)
            outs.append(self.mu * torch.exp(x.reshape(Bn, 2, 72)))
        return outs if all_steps else outs[-1]


def criterion(y, b):
    return N.criterion(y, b, 'graph')


def deep_loss(outs, b):
    w = torch.arange(1, len(outs) + 1, dtype=torch.float32, device=outs[0].device)
    w = w / w.sum()
    return sum(wk * criterion(o, b) for wk, o in zip(w, outs))
