"""graph_wide (Amendment 4): the earlier study's graph arm (media_v14/network14.Net) scaled to SUGN's weight count.

Unchanged from network14: inputs X (72 x 20), regularized start r, layer z <- LN(z + fc([z, A z, mean z])),
head h -> 24 -> 2 (zero-initialised), output mu * exp(clamp(r + 0.84 tanh(head), +-1.35)), 'graph' loss.
Changed: width h and depth L are free; dropout on the fc branch of every layer. 4 x 344 or 8 x 244 ~ 1.9M weights.
"""
import kugn as M
import torch
from torch import nn

N = M.N


class Layer(nn.Module):
    def __init__(self, h, drop):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(3 * h, h), nn.SiLU(), nn.Linear(h, h))
        self.n = nn.LayerNorm(h); self.drop = nn.Dropout(drop)

    def forward(self, x, A):
        return self.n(x + self.drop(self.fc(torch.cat((x, A @ x, x.mean(1, keepdim=True).expand_as(x)), 2))))


class GraphWide(nn.Module):
    def __init__(self, nx, h=344, layers=4, drop=0.):
        super().__init__()
        a = N.ADJ / N.ADJ.sum(1, keepdims=True)
        self.register_buffer('a', torch.tensor(a, dtype=torch.float32))
        self.register_buffer('mu', torch.tensor(N.MU, dtype=torch.float32))
        self.register_buffer('center', torch.zeros(nx)); self.register_buffer('scale', torch.ones(nx))
        self.embed = nn.Sequential(nn.Linear(nx, h), nn.SiLU())
        self.layers = nn.ModuleList([Layer(h, drop) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(h, 24), nn.SiLU(), nn.Linear(24, 2))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def stats(self, x):
        self.center.copy_(x.mean((0, 1))); self.scale.copy_(x.std((0, 1)).clamp_min(.001))

    def forward(self, b, all_steps=False):
        x = ((b['X'] - self.center) / self.scale).clamp(-8, 8)
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h, self.a)
        y = b['r'] + .84 * torch.tanh(self.head(h).transpose(1, 2))
        out = self.mu * torch.exp(y.clamp(-1.35, 1.35))
        return [out] if all_steps else out
