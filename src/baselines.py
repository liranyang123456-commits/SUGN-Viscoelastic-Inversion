"""Published-method baselines built on official public code, adapted only at the input/output layer.

fno_official / tfno_official: neuraloperator (official library of Li et al. / Kossaifi et al.), version recorded at
run time. Adapter: the 72 patches are the two triangles of each cell of the 6x6 grid; their 20 features are stacked
as 40 input channels per cell; the 4 output channels are the two log-updates (E, tau) of the two triangles, added to the
same regularized start r used by every estimator and bounded by the same 0.84*tanh as the earlier networks.
"""
import kugn as M
import torch
from torch import nn
import neuralop
from neuralop.models import FNO, TFNO


class OfficialFNO(nn.Module):
    def __init__(self, nx, hidden=32, modes=(6, 4), layers=4, tensorized=False):
        super().__init__()
        self.register_buffer('mu', torch.tensor(M.N.MU, dtype=torch.float32))
        self.register_buffer('center', torch.zeros(nx)); self.register_buffer('scale', torch.ones(nx))
        cls = TFNO if tensorized else FNO
        kw = dict(factorization='tucker', rank=.5) if tensorized else {}
        self.fno = cls(n_modes=modes, in_channels=2 * nx, out_channels=4, hidden_channels=hidden, n_layers=layers, **kw)
        self.version = neuralop.__version__

    def stats(self, x):
        self.center.copy_(x.mean((0, 1))); self.scale.copy_(x.std((0, 1)).clamp_min(.001))

    def forward(self, b, all_steps=False):
        x = ((b['X'] - self.center) / self.scale).clamp(-8, 8)
        n = len(x)
        g = x.reshape(n, 6, 6, -1).permute(0, 3, 1, 2)
        u = self.fno(g).permute(0, 2, 3, 1).reshape(n, 72, 2).transpose(1, 2)
        y = b['r'] + .84 * torch.tanh(u)
        out = self.mu * torch.exp(y.clamp(-1.35, 1.35))
        return [out] if all_steps else out
