"""Build publication-grade experimental figures (Fig 3 to Fig 6) directly from sealed JSON/NPZ/CSV artifacts."""
from __future__ import annotations
import csv, hashlib, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
NM = ROOT.parent / 'new_model'
EV1, EV2, EV3 = NM / 'eval', NM / 'eval2', NM / 'eval3'
CACHE = NM / 'work' / 'cache'
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)

for _p in (REPO / 'media_v3' / 'core' / 'image', REPO / 'media_v6',
           REPO / 'media_v7', REPO / 'media_v8' / 'field', REPO / 'media_v13' / 'mixture'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import create as sim_create
import imaging as sim_img

NAVY = '#0F2C45'
NAVY_MID = '#1E4E75'
TEAL = '#007268'
TEAL_LT = '#E5F4F2'
BLUE = '#2563EB'
BLUE_LT = '#EAF1FE'
TERRA = '#C2410C'
TERRA_LT = '#FDF0E8'
AMBER = '#B45309'
PURPLE = '#6D28D9'
SLATE = '#475569'
INK = '#111827'
INK2 = '#4B5563'
BORDER = '#CBD5E1'
GRID = '#E2E8F0'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 7.5,
    'axes.edgecolor': SLATE,
    'axes.labelcolor': INK,
    'xtick.color': INK2,
    'ytick.color': INK2,
    'axes.linewidth': 0.65,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.unicode_minus': False,
})

P1 = json.loads((EV1 / 'analysis_primary.json').read_text(encoding='utf-8'))
P2 = json.loads((EV2 / 'analysis_primary.json').read_text(encoding='utf-8'))
P3 = json.loads((EV3 / 'analysis_primary.json').read_text(encoding='utf-8'))
S3 = json.loads((EV3 / 'analysis_secondary.json').read_text(encoding='utf-8'))
SUB3 = json.loads((EV3 / 'analysis_subgroups.json').read_text(encoding='utf-8'))
YS3 = json.loads((EV3 / 'analysis_ystar.json').read_text(encoding='utf-8'))
ENS3 = json.loads((EV3 / 'ensemble.json').read_text(encoding='utf-8'))
BENCH = json.loads((EV3 / 'inference_benchmark.json').read_text(encoding='utf-8'))
ABL = json.loads((NM / 'ablations_val.json').read_text(encoding='utf-8'))

SEAL = json.loads((EV3 / 'predictions_seal.json').read_text(encoding='utf-8'))
PRED_PATH = EV3 / 'predictions.npz'
assert hashlib.sha256(PRED_PATH.read_bytes()).hexdigest() == SEAL['predictions']
SEALS_R3 = {
    name.removeprefix('*').replace('\\', '/'): digest
    for digest, name in (line.split(maxsplit=1) for line in (EV3 / 'TESTSET_r3.sha256').read_text().splitlines())
}


def save_fig(fig: plt.Figure, stem: str):
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{stem}.{ext}', dpi=300, bbox_inches='tight', pad_inches=0.06, facecolor='white')
    plt.close(fig)
    print(f'Saved {stem}.pdf and {stem}.png')


def build_72_triangles() -> np.ndarray:
    v = np.arange(49).reshape(7, 7)[:-1, :-1].ravel()
    return (v[:, None, None] + np.array([[0, 1, 8], [0, 8, 7]])).reshape(72, 3)


def interior_edges(tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.triu_indices(len(tri), 1)
    sh = (tri[a, :, None] == tri[b, None, :]).sum((1, 2))
    return a[sh == 2], b[sh == 2]


TRI = build_72_triangles()
EDGE_L, EDGE_R = interior_edges(TRI)


def load_truth(key: str) -> tuple[np.ndarray, np.ndarray]:
    f = CACHE / 'reference' / f'{key}.npz'
    assert hashlib.sha256(f.read_bytes()).hexdigest() == SEALS_R3[f'reference/{key}.npz']
    with np.load(f, allow_pickle=False) as d:
        return d['truth'].copy(), d['lab'].copy()


def load_geom(surf: int, cell: int) -> tuple[np.ndarray, float]:
    with np.load(CACHE / 'geom' / f'{surf:06d}_{cell}.npz', allow_pickle=False) as d:
        return d['z'].copy().astype(float), float(d['h'])


def tint_endoscope(gray: np.ndarray, glare: bool = False) -> np.ndarray:
    v = gray.astype(np.float32) / 255.0
    mask = gray > 0
    r = np.clip(0.30 + 0.68 * (v ** 0.80), 0.0, 1.0)
    g = np.clip(0.09 + 0.56 * (v ** 1.08), 0.0, 1.0)
    b = np.clip(0.10 + 0.52 * (v ** 1.15), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.sqrt(((xx - w * 0.5) / (w * 0.56)) ** 2 + ((yy - h * 0.5) / (h * 0.58)) ** 2)
    vig = np.clip(1.0 - 0.30 * np.maximum(0.0, rr - 0.55) ** 1.8, 0.42, 1.0)
    rgb *= vig[..., None]
    rgb[~mask] = np.array([0.09, 0.04, 0.05])
    if glare:
        g1 = np.exp(-(((xx - w * 0.69) / 48.0) ** 2 + ((yy - h * 0.34) / 36.0) ** 2))
        g2 = np.exp(-(((xx - w * 0.72) / 14.0) ** 2 + ((yy - h * 0.32) / 11.0) ** 2))
        rgb = np.clip(rgb + ((0.28 * g1 + 0.48 * g2) * mask)[..., None], 0.0, 1.0)
    return rgb


def render_t3_stereo(surf: int, key: str, k_obs: int, glare_right: bool = True):
    _, tex = sim_create.specimen(140000 + surf)
    obs = np.load(CACHE / 'obs' / f'{key}.npz', allow_pickle=False)
    ref = np.load(CACHE / 'reference' / f'{key}.npz', allow_pickle=False)
    z, _ = load_geom(surf, int(key.split('_')[-1]))
    gx, gy = np.meshgrid(np.linspace(-12, 12, 7), np.linspace(-12, 12, 7))
    x49 = np.stack([gx.ravel(), gy.ravel(), z[::2, ::2].ravel()], axis=-1)
    Rhat, Chat = obs['Rhat'][k_obs], obs['Chat'][k_obs]
    A = Rhat.T
    t = -A @ Chat
    rng = np.random.default_rng(70591207 + surf + k_obs)
    disp = ref['cal'][k_obs]
    imL = sim_create.render(tex, x49 + disp, A, t, 0, rng)
    imR = sim_create.render(tex, x49 + disp, A, t, 1, rng)
    uvL0 = sim_img.proj(x49 @ A.T + t, 0)
    uvL = obs['uv'][k_obs, :, :2] * 540.0 + sim_img.CP
    uvR = obs['uv'][k_obs, :, 2:] * 540.0 + sim_img.CP
    return tint_endoscope(imL, False), tint_endoscope(imR, glare_right), uvL0, uvL, uvR, disp


def compute_coarse_tik(surf_key: str) -> np.ndarray:
    obs = np.load(CACHE / 'obs' / f'{surf_key}.npz', allow_pickle=False)
    S_inv2 = np.diag(1.0 / np.r_[np.full(72, 0.48), np.full(72, 0.65)] ** 2)
    ai, bi = np.triu_indices(144)
    Q = np.zeros((144, 144)); Q[ai, bi] = Q[bi, ai] = obs['Q']
    xb = np.r_[np.log(obs['theta'][0] / 45.0), np.log(obs['theta'][1] / 0.15)]
    x0 = np.linalg.solve(Q + 0.6 * S_inv2, Q @ xb + obs['q'])
    return np.stack([45.0 * np.exp(x0[:72]), 0.15 * np.exp(x0[72:])])


def draw_3d_surface(ax, z13, vals72, cmap, vmin, vmax, azim=-36, elev=36, thickness=2.6,
                    edge_alpha=0.18, contour_mask=None, contour_color='white',
                    contour_lw=1.15, disp49=None, disp_scale=1.0, skirt_fixed=None):
    z7 = z13[::2, ::2]
    g = np.linspace(-12, 12, 7)
    X, Y = np.meshgrid(g, g)
    Z = -z7 * 1.38
    if disp49 is not None:
        X = X + disp49[:, 0].reshape(7, 7) * disp_scale
        Y = Y + disp49[:, 1].reshape(7, 7) * disp_scale
        Z = Z - disp49[:, 2].reshape(7, 7) * disp_scale
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    az, el = np.deg2rad(azim), np.deg2rad(elev)
    rv = np.array([-np.sin(az), np.cos(az), 0.0])
    dv = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    uv = np.cross(dv, rv)
    proj = lambda P: np.stack([np.asarray(P) @ rv, np.asarray(P) @ uv], axis=-1)
    light = np.array([0.28, -0.35, 0.90])
    light /= np.linalg.norm(light)
    norm = mcolors.Normalize(vmin, vmax)
    polys, cols, depth = [], [], []
    for k, tri_idx in enumerate(TRI):
        P = pts[tri_idx]
        n = np.cross(P[1] - P[0], P[2] - P[0])
        nn = np.linalg.norm(n)
        if nn > 0:
            n /= nn
        sh = 0.80 + 0.20 * np.clip(n @ light, 0.0, 1.0)
        c = np.array(cmap(norm(vals72[k]))[:3]) * sh + (1 - sh) * np.array([0.16, 0.18, 0.22])
        polys.append(proj(P))
        cols.append(c)
        depth.append(float((P @ dv).mean()))
    for side, idxs, sh_s in [
        ('front', [(0, c) for c in range(6)], 0.66),
        ('right', [(r, 6) for r in range(6)], 0.52),
    ]:
        for r, c in idxs:
            if side == 'front':
                a, b = r * 7 + c, r * 7 + c + 1
                patch_id = 2 * (6 * 0 + c)
            else:
                a, b = r * 7 + c, (r + 1) * 7 + c
                patch_id = 2 * (6 * r + 5) + 1
            A, B = pts[a], pts[b]
            off = np.array([0.0, 0.0, thickness])
            P = np.array([A, B, B - off, A - off])
            base_c = np.array(mcolors.to_rgb(skirt_fixed)) if skirt_fixed else np.array(cmap(norm(vals72[patch_id]))[:3])
            col = base_c * sh_s + (1 - sh_s) * np.array([0.14, 0.16, 0.20])
            polys.append(proj(P))
            cols.append(col)
            depth.append(float((P @ dv).mean()))
    order = np.argsort(depth)
    ax.add_collection(PolyCollection(
        [polys[i] for i in order],
        facecolors=[cols[i] for i in order],
        edgecolors=(1, 1, 1, edge_alpha),
        linewidths=0.22,
        zorder=3,
    ))
    if contour_mask is not None and np.any(contour_mask):
        segs = []
        for a, b in zip(EDGE_L[contour_mask], EDGE_R[contour_mask]):
            shared = np.intersect1d(TRI[a], TRI[b])
            if len(shared) == 2:
                segs.append(proj(pts[shared]))
        if segs:
            ax.add_collection(LineCollection(segs, colors=contour_color, linewidths=contour_lw,
                                             capstyle='round', zorder=6))
    xy = np.concatenate(polys, axis=0)
    return float(xy[:, 0].min()), float(xy[:, 0].max()), float(xy[:, 1].min()), float(xy[:, 1].max()), pts, proj


# =============================================================================
# FIGURE 3: Primary Two-Scale Forest Plot + R1-R3 Progression + Speed Pareto
# =============================================================================
def build_fig3():
    learned = [
        ('graph_wide', 'Wide patch graph (1.92M)', BLUE),
        ('fno_official', 'Official FNO-192 (3.12M)', TERRA),
        ('tfno_official', 'Official TFNO-192 (1.65M)', TEAL),
        ('graph', 'Original patch graph (40k)', BLUE),
        ('graph_fem', 'Graph + disp. loss (40k)', NAVY_MID),
        ('graph_linear', 'Graph + lin. loss (40k)', NAVY_MID),
        ('point', 'Pointwise MLP (40k)', SLATE),
        ('point_fem', 'Pointwise + disp. loss (40k)', SLATE),
        ('fno', 'In-house FNO (40k)', AMBER),
        ('fno_fem', 'In-house FNO + disp. (40k)', AMBER),
        ('disp_dnn', 'Displacement DNN (43k)', PURPLE),
    ]
    classical = [
        ('tv', 'Total variation (TV)', '#64748B'),
        ('diff_inr', 'Coord. neural field', '#64748B'),
        ('iter_rom', 'Iterative ROM (24-mode)', '#64748B'),
        ('quadratic', 'Quadratic smoothing', '#64748B'),
        ('basis', 'Nine-basis GN fit', '#64748B'),
        ('ridge', 'Ridge regression', '#64748B'),
    ]

    fig = plt.figure(figsize=(9.4, 7.25), facecolor='white')
    # Top row: Learned comparators on expanded scale (a, b)
    # Mid row: Classical comparators on full scale (c, d)
    # Bottom row: Cross-round progression (e) + RTX 5090 accuracy vs latency Pareto (f)
    axL_E = fig.add_axes([0.235, 0.605, 0.340, 0.345])
    axL_H = fig.add_axes([0.625, 0.605, 0.350, 0.345])
    axC_E = fig.add_axes([0.235, 0.350, 0.340, 0.165])
    axC_H = fig.add_axes([0.625, 0.350, 0.350, 0.165])
    axRnd = fig.add_axes([0.075, 0.068, 0.400, 0.195])
    axPar = fig.add_axes([0.565, 0.068, 0.415, 0.195])

    def plot_forest(ax, rows, dkey, cikey, xlim, show_y, title, xlabel):
        ys = np.arange(len(rows))[::-1]
        ax.axvline(0.0, color=SLATE, lw=0.85, ls='--', zorder=1)
        for idx, (y, (m, lbl, col)) in enumerate(zip(ys, rows)):
            if idx % 2 == 0:
                ax.axhspan(y - 0.48, y + 0.48, color='#F8FAFC', lw=0, zorder=0)
            v = P3[m][dkey]
            lo, hi = P3[m][cikey]
            ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt='o', ms=4.0, color=col,
                        mec=INK, mew=0.45, elinewidth=1.25, capsize=2.0, capthick=0.8, zorder=3)
            txt_x = hi + (xlim[1] - xlim[0]) * 0.018
            ax.text(txt_x, y, f'+{v:.2f}', fontsize=5.8, color=INK, va='center', ha='left')
        ax.set_yticks(ys)
        ax.set_yticklabels([r[1] for r in rows] if show_y else [], fontsize=6.6)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.grid(axis='x', color=GRID, lw=0.55)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
        if title:
            ax.set_title(title, loc='left', fontsize=8.0, fontweight='bold', color=NAVY, pad=5)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=7.0, labelpad=2)

    plot_forest(axL_E, learned, 'dE_mean', 'ciE', (-0.10, 2.15), True,
                r'(a) Learned comparators: Modulus gain $\Delta A_E$ (pp)',
                r'$\Delta A_E = A_{E,\mathrm{base}} - A_{E,\mathrm{SUGN}}$ (pp; >0 favors SUGN)')
    plot_forest(axL_H, learned, 'dEta_mean', 'ciEta', (-0.15, 3.05), False,
                r'(b) Learned comparators: Viscosity gain $\Delta A_\eta$ (pp)',
                r'$\Delta A_\eta = A_{\eta,\mathrm{base}} - A_{\eta,\mathrm{SUGN}}$ (pp; >0 favors SUGN)')
    plot_forest(axC_E, classical, 'dE_mean', 'ciE', (4.8, 12.6), True,
                '(c) Classical inversions: Modulus gain (full scale)',
                r'$\Delta A_E$ (pp)')
    plot_forest(axC_H, classical, 'dEta_mean', 'ciEta', (8.5, 23.2), False,
                '(d) Classical inversions: Viscosity gain (full scale)',
                r'$\Delta A_\eta$ (pp)')

    # Reference badge in (a)
    axL_E.text(0.98, 0.96, 'Frozen SUGN ref.\n' + r'$A_E = 5.99\%$' + '\n' + r'$A_\eta = 11.26\%$',
               transform=axL_E.transAxes, ha='right', va='top', fontsize=6.0,
               bbox=dict(boxstyle='round,pad=0.3', fc=TEAL_LT, ec=TEAL, lw=0.7), color=NAVY)

    # (e) Cross-round progression R1 -> R2 -> R3
    rounds = ['R1 (T1)\n1,024 surf.', 'R2 (T2)\n8,192 rand.', 'R3 (T3)\nMatched cap.']
    x = np.arange(3)
    series = [
        ('SUGN (ours)', [P1['kugn']['A_E'], P2['kugn']['A_E'], P3['kugn']['A_E']], NAVY, 'o', '-', 2.0),
        ('Official TFNO', [P1['tfno_official']['A_E'], P2['tfno_official']['A_E'], P3['tfno_official']['A_E']], TEAL, 'D', '-', 1.4),
        ('Official FNO', [P1['fno_official']['A_E'], P2['fno_official']['A_E'], P3['fno_official']['A_E']], TERRA, 's', '--', 1.4),
        ('Patch graph', [P1['graph']['A_E'], P2['graph']['A_E'], P3['graph']['A_E']], BLUE, '^', ':', 1.4),
    ]
    for lbl, vals, col, mk, ls, lw in series:
        axRnd.plot(x, vals, color=col, marker=mk, ls=ls, lw=lw, ms=5.0, mec='white', mew=0.5, label=lbl)
    axRnd.scatter([2], [P3['graph_wide']['A_E']], marker='v', s=36, color=BLUE, edgecolor=INK, lw=0.6, zorder=5, label='Wide graph (R3)')
    for xi, v in zip(x, [P1['kugn']['A_E'], P2['kugn']['A_E'], P3['kugn']['A_E']]):
        axRnd.text(xi, v - 0.14, f'{v:.2f}%', ha='center', va='top', fontsize=6.2, fontweight='bold', color=NAVY)
    axRnd.set_xticks(x)
    axRnd.set_xticklabels(rounds, fontsize=6.6)
    axRnd.set_ylim(5.55, 7.15)
    axRnd.set_ylabel(r'Overall modulus $A_E$ (%)', fontsize=7.0)
    axRnd.set_title('(e) Sealed progression across R1 → R2 → R3', loc='left', fontsize=8.0, fontweight='bold', color=NAVY, pad=5)
    axRnd.legend(loc='upper right', ncol=2, frameon=True, facecolor='white', edgecolor=BORDER, fontsize=5.6, handlelength=1.5)
    axRnd.grid(axis='y', color=GRID, lw=0.55)
    axRnd.spines[['top', 'right']].set_visible(False)

    # (f) RTX 5090 Synchronized Batch-64 Inference Latency vs Modulus Accuracy
    bm = BENCH['models']
    pareto_pts = [
        ('SUGN (full)', 'kugn', NAVY, 'o', (-46, 10)),
        ('SUGN-lite', 'sugn_lite', TEAL, '*', (-68, -2)),
        ('Wide patch graph', 'graph_wide', BLUE, 'v', (-64, -14)),
        ('Official FNO (192)', 'fno_official', TERRA, 's', (-8, -24)),
        ('Official TFNO (192)', 'tfno_official', '#0891B2', 'D', (10, -2)),
        ('Official FNO (128)', 'fno_official_h128', '#F97316', 's', (6, 14)),
        ('Official TFNO (128)', 'tfno_official_h128', '#14B8A6', 'D', (10, 6)),
        ('Original patch graph', 'graph', SLATE, '^', (-2, 10)),
    ]
    for bname, pkey, col, mk, (dx, dy) in pareto_pts:
        lat = bm[bname]['bs64_per_case_ms']
        err = P3[pkey]['A_E']
        par = bm[bname]['params']
        sz = 26 + 95 * np.sqrt(par / 3.2e6)
        axPar.scatter(lat, err, s=sz, marker=mk, color=col, edgecolor=INK, lw=0.65, zorder=4)
        short = bname.replace('Official ', '').replace('patch ', '')
        axPar.annotate(f'{short} ({lat:.2f} ms)', (lat, err), xytext=(dx, dy), textcoords='offset points',
                       fontsize=5.3, fontweight='bold' if 'SUGN' in bname else 'normal',
                       color=TEAL if bname == 'SUGN-lite' else (NAVY if bname == 'SUGN (full)' else INK2),
                       arrowprops=dict(arrowstyle='-', color=SLATE, lw=0.45, alpha=0.65) if abs(dx) > 15 or abs(dy) > 10 else None)
    axPar.annotate('', xy=(bm['SUGN-lite']['bs64_per_case_ms']*1.12, P3['sugn_lite']['A_E']),
                   xytext=(bm['SUGN (full)']['bs64_per_case_ms']*0.88, P3['kugn']['A_E']),
                   arrowprops=dict(arrowstyle='->', color=TEAL, lw=1.25, ls='--'))
    axPar.text(0.39, 5.935, '9.9× faster (tied accuracy)', fontsize=5.6, fontweight='bold', color=TEAL, ha='center')
    axPar.set_xscale('log')
    axPar.set_xlim(0.0085, 2.5)
    axPar.set_ylim(5.86, 6.60)
    axPar.set_xlabel('GPU inference latency per case, batch=64 (ms, log scale)', fontsize=6.8)
    axPar.set_ylabel(r'T3 modulus $A_E$ (%)', fontsize=7.0)
    axPar.set_title('(f) Accuracy–speed Pareto on RTX 5090 (size ∝ params)', loc='left', fontsize=8.0, fontweight='bold', color=NAVY, pad=5)
    axPar.grid(True, which='major', color=GRID, lw=0.55)
    axPar.spines[['top', 'right']].set_visible(False)

    save_fig(fig, 'fig3_benchmark')


# =============================================================================
# FIGURE 4: 6-Panel Subgroup, Family Heatmap, Augmentation, Interface & P2
# =============================================================================
def build_fig4():
    fig = plt.figure(figsize=(9.2, 6.4), facecolor='white')
    gs = fig.add_gridspec(2, 3, left=0.075, right=0.985, top=0.920, bottom=0.085, wspace=0.33, hspace=0.40)
    axs = [[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)]

    top3 = [
        ('graph_wide', 'Wide graph', BLUE, 'o'),
        ('fno_official', 'FNO (192)', TERRA, 's'),
        ('tfno_official', 'TFNO (192)', TEAL, 'D'),
    ]
    sub_rows = [
        ('all', 'Overall (960)'),
        ('seen', 'Seen fam. (640)'),
        ('unseen', 'Held-out (320)'),
        ('base', 'Base clamp (480)'),
        ('band2', '2 mm band (480)'),
        ('thin(cell0,2)', 'Thin 4 mm (480)'),
        ('thick(cell1,3)', 'Thick 8 mm (480)'),
    ]

    # (a) & (b): Paired gains across subgroups
    for j, (metric, ttl, xl, xlim) in enumerate([
        ('dE', '(a) Stratified modulus gain', r'$\Delta A_E$ (pp)', (-0.52, 0.85)),
        ('dEta', '(b) Stratified viscosity gain', r'$\Delta A_\eta$ (pp)', (-1.65, 1.45)),
    ]):
        ax = axs[0][j]
        ax.axvline(0.0, color=SLATE, lw=0.8, ls='--')
        ys = np.arange(len(sub_rows))[::-1]
        for idx, (y, (gkey, _)) in enumerate(zip(ys, sub_rows)):
            if idx % 2 == 0:
                ax.axhspan(y - 0.45, y + 0.45, color='#F8FAFC', lw=0)
            for slot, (m, _, col, mk) in enumerate(top3):
                v, lo, hi = S3['subgroups'][gkey][m][metric]
                ax.errorbar(v, y + 0.22 * (1 - slot), xerr=[[v - lo], [hi - v]], fmt=mk, ms=3.8,
                            color=col, mec=INK, mew=0.4, elinewidth=1.1, capsize=1.8, capthick=0.75, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels([r[1] for r in sub_rows] if j == 0 else [], fontsize=6.5)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.55, len(sub_rows) - 0.45)
        ax.set_xlabel(xl, fontsize=6.8)
        ax.set_title(ttl, loc='left', fontsize=7.9, fontweight='bold', color=NAVY, pad=5)
        ax.grid(axis='x', color=GRID, lw=0.5)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)

    fig.legend(
        handles=[Line2D([], [], marker=mk, ls='none', mfc=c, mec=INK, ms=5.0, label=l) for _, l, c, mk in top3],
        loc='upper center', bbox_to_anchor=(0.38, 0.992), ncol=3, frameon=False, fontsize=7.2,
    )

    # (c) Fair 6-family modulus heatmap
    axH = axs[0][2]
    C = list(csv.DictReader((EV3 / 'cases.csv').open(encoding='utf-8')))
    fam_d = defaultdict(list)
    for r in C:
        fam_d[(r['method'], r['family'])].append(float(r['E']))
    fams = ['inclusion', 'islands', 'voronoi', 'uniform', 'nested', 'weak']
    fam_lbls = ['Incl.', 'Isl.', 'Voro.', 'Unif.', 'Nest*', 'Weak*']
    hm_models = [
        ('kugn', 'SUGN'),
        ('sugn_lite', 'SUGN-lite'),
        ('graph_wide', 'Wide graph'),
        ('fno_official', 'FNO (192)'),
        ('tfno_official', 'TFNO (192)'),
        ('fno_fem', 'FNO+disp'),
        ('disp_dnn', 'Disp. DNN'),
    ]
    mat = np.array([[np.mean(fam_d[(m, f)]) for f in fams] for m, _ in hm_models])
    # Normalize each column separately so color shows fair relative rank within every family
    col_norm = (mat - mat.min(axis=0, keepdims=True)) / (mat.max(axis=0, keepdims=True) - mat.min(axis=0, keepdims=True) + 1e-9)
    axH.imshow(col_norm, cmap='YlGnBu', aspect='auto', vmin=0, vmax=1.05)
    axH.axvline(3.5, color=TERRA, lw=1.4, ls='--')
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            is_min = mat[i, j] <= mat[:, j].min() + 1e-6
            txt_col = 'white' if col_norm[i, j] > 0.62 else INK
            axH.text(j, i, f'{mat[i, j]:.2f}', ha='center', va='center', fontsize=5.8,
                     fontweight='bold' if is_min else 'normal', color=txt_col)
    axH.set_xticks(range(6))
    axH.set_xticklabels(fam_lbls, fontsize=6.4)
    axH.set_yticks(range(len(hm_models)))
    axH.set_yticklabels([l for _, l in hm_models], fontsize=6.4)
    axH.set_title('(c) Per-family $A_E$ (%) (bold = col. best)', loc='left', fontsize=7.9, fontweight='bold', color=NAVY, pad=14)
    axH.text(1.5, -0.62, 'Seen families', ha='center', va='bottom', fontsize=5.8, fontweight='bold', color=TEAL)
    axH.text(4.5, -0.62, 'Held-out*', ha='center', va='bottom', fontsize=5.8, fontweight='bold', color=TERRA)

    # (d) R3 Nested-like augmentation dumbbell plot
    axD = axs[1][0]
    aug_rows = [
        ('kugn', 'SUGN'),
        ('sugn_lite', 'SUGN-lite'),
        ('graph_wide', 'Wide graph'),
        ('fno_official', 'FNO (192)'),
        ('tfno_official', 'TFNO (192)'),
    ]
    ys = np.arange(len(aug_rows))[::-1]
    nested = SUB3['nested']
    for y, (m, _) in zip(ys, aug_rows):
        b, a = nested[m]['A_E'], nested[m + '_r3']['A_E']
        axD.plot([a, b], [y, y], color='#94A3B8', lw=1.6, zorder=2)
        axD.scatter(b, y, s=34, fc='white', ec=INK, lw=1.0, zorder=3)
        axD.scatter(a, y, s=36, marker='s', fc=TEAL if 'sugn' in m or 'kugn' in m else BLUE, ec=INK, lw=0.6, zorder=4)
        axD.text(a - 0.14, y, f'{a:.2f}', ha='right', va='center', fontsize=6.0, fontweight='bold', color=NAVY)
        axD.text(b + 0.12, y, f'{b:.2f}', ha='left', va='center', fontsize=5.8, color=INK2)
    axD.set_yticks(ys)
    axD.set_yticklabels([l for _, l in aug_rows], fontsize=6.6)
    axD.set_xlim(11.6, 16.7)
    axD.set_ylim(-0.65, 5.15)
    axD.set_xlabel(r'Nested-family modulus $A_E$ (%)', fontsize=6.8)
    axD.set_title('(d) R3 geometric augmentation effect', loc='left', fontsize=7.9, fontweight='bold', color=NAVY, pad=5)
    axD.legend(
        handles=[Line2D([], [], marker='o', ls='none', mfc='white', mec=INK, ms=5, label='R2 pool (8k)'),
                 Line2D([], [], marker='s', ls='none', mfc=TEAL, mec=INK, ms=5, label='R3 aug. (12k)')],
        loc='upper center', ncol=2, frameon=True, facecolor='white', edgecolor=BORDER, fontsize=5.6,
    )
    axD.grid(axis='x', color=GRID, lw=0.5)
    axD.spines[['top', 'right', 'left']].set_visible(False)
    axD.tick_params(axis='y', length=0)

    # (e) Interface F1 vs Edge False-Positive Rate
    axI = axs[1][1]
    iface = S3['interface']
    if_pts = [
        ('kugn', 'SUGN', NAVY, 'o', (-26, 8)),
        ('sugn_lite', 'SUGN-lite', TEAL, '*', (-34, -18)),
        ('kugn_r3', 'SUGN (aug)', '#059669', 'P', (7, 4)),
        ('graph_wide', 'Wide graph', BLUE, 'v', (-36, -24)),
        ('fno_official', 'FNO (192)', TERRA, 's', (8, 5)),
        ('tfno_official', 'TFNO (192)', '#0891B2', 'D', (10, -4)),
        ('graph', 'Orig. graph', NAVY_MID, '^', (14, -10)),
        ('disp_dnn', 'Disp. DNN', PURPLE, 'X', (10, -14)),
        ('fno', 'In-house FNO', AMBER, 's', (-42, -14)),
        ('tv', 'TV', SLATE, 'o', (8, -2)),
    ]
    for m, lbl, col, mk, (dx, dy) in if_pts:
        fp, f1 = iface[m]['edge_fp'], iface[m]['f1']
        axI.scatter(fp, f1, s=44 if 'kugn' in m or 'sugn' in m else 32, marker=mk, color=col, ec=INK, lw=0.55, zorder=4)
        axI.annotate(lbl, (fp, f1), xytext=(dx, dy), textcoords='offset points', fontsize=5.5,
                     fontweight='bold' if 'SUGN' in lbl else 'normal', color=col,
                     arrowprops=dict(arrowstyle='-', color=col, lw=0.45, alpha=0.6) if abs(dx) > 12 or abs(dy) > 9 else None)
    axI.set_xlim(3.9, 15.2)
    axI.set_ylim(28, 56.5)
    axI.set_xlabel('Edge false-positive rate (%, lower better)', fontsize=6.6)
    axI.set_ylabel('Interface edge F1 (%, higher better)', fontsize=6.8)
    axI.set_title('(e) Sharp interface recovery vs. false edges', loc='left', fontsize=7.9, fontweight='bold', color=NAVY, pad=5)
    axI.text(5.9, 55.3, 'Ideal: high F1, low FP', fontsize=5.5, color=TEAL, fontweight='bold', va='top')
    axI.grid(True, color=GRID, lw=0.5)
    axI.spines[['top', 'right']].set_visible(False)

    # (f) Map Error vs Withheld-load P2 Response Error (Decoupling) with Zoom Inset
    axR = axs[1][2]
    ym = YS3['methods']
    resp_pts = [
        ('kugn', 'SUGN', NAVY, 'o'),
        ('sugn_lite', 'SUGN-lite', TEAL, '*'),
        ('graph_wide', 'Wide graph', BLUE, 'v'),
        ('fno_official', 'FNO (192)', TERRA, 's'),
        ('tfno_official', 'TFNO (192)', '#0891B2', 'D'),
        ('fno', 'In-house FNO', AMBER, 's'),
        ('disp_dnn', 'Disp. DNN', PURPLE, 'X'),
        ('tv', 'TV', SLATE, 'o'),
        ('iter_rom', 'Iter. ROM', '#64748B', '^'),
        ('basis', '9-basis', '#94A3B8', 'd'),
    ]
    for m, lbl, col, mk in resp_pts:
        ae, dval = P3[m]['A_E'], ym[m]['D']
        axR.scatter(ae, dval, s=42 if 'kugn' in m or 'sugn' in m else 28, marker=mk, color=col, ec=INK, lw=0.5, zorder=4)
        if m in ('tv', 'iter_rom', 'basis'):
            off = {'tv': (6, 4), 'iter_rom': (6, -8), 'basis': (-34, -8)}[m]
            axR.annotate(lbl, (ae, dval), xytext=off, textcoords='offset points', fontsize=5.5, color=col)
    axR.axhspan(17.15, 17.43, color=TEAL_LT, alpha=0.55, zorder=0)
    axR.text(5.8, 17.60, 'Learned cluster (inset):\nD = 17.17–17.41%', fontsize=5.4, fontweight='bold', color=TEAL)
    axR.set_xlim(5.5, 16.5)
    axR.set_ylim(16.95, 20.30)
    axR.set_xlabel(r'Constitutive map error $A_E$ (%)', fontsize=6.8)
    axR.set_ylabel(r'Withheld-load P2 response $D$ (%)', fontsize=6.8)
    axR.set_title('(f) Map error vs. response error decoupling', loc='left', fontsize=7.9, fontweight='bold', color=NAVY, pad=5)
    axR.grid(True, color=GRID, lw=0.5)
    axR.spines[['top', 'right']].set_visible(False)

    # Clean zoom inset inside (f) for learned models (in empty upper-left region)
    axIns = axR.inset_axes([0.16, 0.44, 0.44, 0.48])
    axIns.set_facecolor('white')
    ins_offs = {
        'kugn': (2, 8), 'sugn_lite': (-3, -12), 'graph_wide': (-20, 8),
        'fno_official': (6, -1), 'tfno_official': (6, -3), 'fno': (-12, -12), 'disp_dnn': (-32, -10),
    }
    for m, lbl, col, mk in resp_pts[:7]:
        ae, dval = P3[m]['A_E'], ym[m]['D']
        axIns.scatter(ae, dval, s=26 if 'kugn' in m or 'sugn' in m else 20, marker=mk, color=col, ec=INK, lw=0.45, zorder=4)
        dx, dy = ins_offs[m]
        axIns.annotate(lbl.replace('In-house ', ''), (ae, dval), xytext=(dx, dy), textcoords='offset points',
                       fontsize=4.6, fontweight='bold' if 'SUGN' in lbl else 'normal', color=col)
    axIns.set_xlim(5.80, 7.75)
    axIns.set_ylim(17.07, 17.52)
    axIns.tick_params(labelsize=4.8, length=2, pad=1)
    axIns.grid(True, color=GRID, lw=0.35)
    for sp in axIns.spines.values():
        sp.set_edgecolor(TEAL)
        sp.set_linewidth(0.7)

    save_fig(fig, 'fig4_subgroups_diagnostics')


# =============================================================================
# FIGURE 5: Validation Ablations + 5-Seed Selective Risk-Coverage Curve
# =============================================================================
def build_fig5():
    fig = plt.figure(figsize=(9.2, 3.65), facecolor='white')
    axA = fig.add_axes([0.270, 0.16, 0.355, 0.72])
    axB = fig.add_axes([0.705, 0.16, 0.275, 0.72])

    items = [
        ('abl_origonly', 'Original pool only (4k)', '#D94826'),
        ('abl_noglobal', 'No global scale token', '#D94826'),
        ('c_base', 'No dropout, wd 0.03', '#2B5B84'),
        ('c_d1', 'Dropout 0.1 (vs 0.3)', '#2B5B84'),
        ('abl_nophys', 'No dynamic misfit (A1+A2)', '#2B5B84'),
        ('abl_K4', 'K = 4 stages (vs 8)', '#2B5B84'),
        ('abl_onelam', 'One GN damping level', '#2B5B84'),
        ('abl_nograd', 'No gradient channel', '#64748B'),
        ('c_d2w1', 'Dropout 0.2, wd 0.1', '#64748B'),
        ('abl_finalonly', 'No deep supervision', '#64748B'),
        ('abl_nodir', 'No damped GN dirs (SUGN-lite)', TEAL),
    ]
    ys = np.arange(len(items))[::-1]
    deltas = [ABL[k]['d_obj'] * 1000.0 for k, _, _ in items]  # in 1e-3 log-error units
    cols = [c for _, _, c in items]
    axA.axvline(0.0, color=NAVY, lw=0.9)
    bars = axA.barh(ys, deltas, color=cols, height=0.62, edgecolor=INK, lw=0.45, alpha=0.88)
    for y, d, (k, _, _) in zip(ys, deltas, items):
        axA.text(d + 0.45, y, f'+{d:.2f}' if d >= 0 else f'{d:.2f}', va='center', ha='left', fontsize=6.1, fontweight='bold', color=INK)
    axA.set_yticks(ys)
    axA.set_yticklabels([l for _, l, _ in items], fontsize=6.6)
    axA.set_xlim(-0.8, 28.5)
    axA.set_xlabel(r'Validation objective penalty $\Delta\mathrm{Obj}$ ($\times 10^{-3}$ log-error; >0 hurts)', fontsize=6.9)
    axA.set_title('(a) Validation ablations (n = 256, full = 0.2060)', loc='left', fontsize=7.8, fontweight='bold', color=NAVY, pad=6)
    axA.grid(axis='x', color=GRID, lw=0.5)
    axA.spines[['top', 'right']].set_visible(False)
    axA.tick_params(axis='y', length=0)
    axA.text(14.5, 2.2, '3-seed check:\nNo GN dirs: -0.3e-3\nNo misfit: +1.4e-3\n(negligible vs scale token)',
             fontsize=5.9, bbox=dict(boxstyle='round,pad=0.35', fc=TEAL_LT, ec=TEAL, lw=0.7), color=NAVY)

    # (b) 5-seed selective risk-coverage curve on T3
    covs = np.array([50, 80, 90, 100])
    e_sel = np.array([ENS3['E']['selective_error'][str(c)] for c in covs])
    h_sel = np.array([ENS3['eta']['selective_error'][str(c)] for c in covs])
    axB.plot(covs, e_sel, marker='o', ms=5.5, color=NAVY, lw=1.8, label=rf'Modulus $A_E$ ($\rho={ENS3["E"]["spearman"]:.2f}$)')
    axB.plot(covs, h_sel, marker='s', ms=5.5, color=TERRA, lw=1.8, label=rf'Viscosity $A_\eta$ ($\rho={ENS3["eta"]["spearman"]:.2f}$)')
    for cx, ev, hv in zip(covs, e_sel, h_sel):
        axB.text(cx, ev - 0.55, f'{ev:.2f}%', ha='center', va='top', fontsize=5.9, fontweight='bold', color=NAVY)
        axB.text(cx, hv + 0.35, f'{hv:.2f}%', ha='center', va='bottom', fontsize=5.9, fontweight='bold', color=TERRA)
    axB.set_xlim(45, 106)
    axB.set_ylim(2.2, 12.8)
    axB.set_xticks(covs)
    axB.set_xticklabels(['50%', '80%', '90%', '100%'])
    axB.set_xlabel('Retained T3 cases ranked by 5-seed spread', fontsize=6.9)
    axB.set_ylabel('Mean percentage error (%)', fontsize=7.0)
    axB.set_title('(b) Selective risk–coverage (5-seed SUGN)', loc='left', fontsize=8.0, fontweight='bold', color=NAVY, pad=6)
    axB.legend(loc='upper left', frameon=True, facecolor='white', edgecolor=BORDER, fontsize=6.0)
    axB.text(0.97, 0.06, r'Patch $\pm 1.96\sigma$ coverage: 39.6%' + '\n(effective ranker, not calibrated CI)',
             transform=axB.transAxes, ha='right', va='bottom', fontsize=5.5,
             bbox=dict(boxstyle='round,pad=0.28', fc=TERRA_LT, ec=TERRA, lw=0.65), color=TERRA)
    axB.grid(True, color=GRID, lw=0.5)
    axB.spines[['top', 'right']].set_visible(False)

    save_fig(fig, 'fig5_ablation_uncertainty')


# =============================================================================
# FIGURE 6: 3D Curved-Surface Qualitative Maps on Fixed Surface 23000
# =============================================================================
def section_hdr(bg, x, y, badge, title, right_txt='', color=NAVY):
    bw = 0.019
    bg.add_patch(FancyBboxPatch((x, y - 0.007), bw, 0.017, boxstyle='round,pad=0.001,rounding_size=0.003',
                                fc=color, ec='none', zorder=5))
    bg.text(x + bw * 0.5, y + 0.0015, badge, color='white', fontsize=7.5, fontweight='bold', ha='center', va='center', zorder=6)
    bg.text(x + bw + 0.007, y + 0.0015, title, color=INK, fontsize=7.9, fontweight='bold', ha='left', va='center', zorder=6)
    if right_txt:
        bg.text(0.986, y + 0.0015, right_txt, color=INK2, fontsize=6.2, ha='right', va='center', zorder=6)


def _pred_edges(theta: np.ndarray) -> np.ndarray:
    dif = np.log(theta[:, EDGE_L]) - np.log(theta[:, EDGE_R])
    return np.linalg.norm(dif, axis=0) > 0.16


def build_fig6():
    z23, _ = load_geom(23000, 2)
    C = list(csv.DictReader((EV3 / 'cases.csv').open(encoding='utf-8')))
    pred_npz = np.load(PRED_PATH, allow_pickle=False)
    key_inc = '023000_0_2'
    imL, imR, uvL0, uvL, uvR, disp_k13 = render_t3_stereo(23000, key_inc, 13, glare_right=True)
    coarse_inc = compute_coarse_tik(key_inc)
    truth_inc, lab_inc = load_truth(key_inc)
    mask_inc = lab_inc[EDGE_L] != lab_inc[EDGE_R]
    sugn_inc = pred_npz['kugn'][SEAL['cases'].index(key_inc)]

    fig = plt.figure(figsize=(9.8, 9.05), facecolor='white')
    bg = fig.add_axes([0, 0, 1, 1], frameon=False)
    bg.set(xlim=(0, 1), ylim=(0, 1)); bg.axis('off')
    bg.plot([0.012, 0.988], [0.782, 0.782], color=BORDER, lw=0.8)
    bg.plot([0.012, 0.988], [0.352, 0.352], color=BORDER, lw=0.8)

    # --- PANEL A: Stereo endoscopic frames -> 3D creep -> Coarse Init -> SUGN ---
    section_hdr(bg, 0.012, 0.979, 'A', 'Stereo endoscopy, 3D creep, and lesion recovery (Surface 23000, Inclusion, f4 at 150 ms)',
                'Exact T3 renders · peak |u| = 0.155 mm', NAVY)
    for i_e, (im_e, uv_e, ttl, flow) in enumerate([(imL, uvL, 'Left eye + flow (×18)', True), (imR, uvR, 'Right eye (+glare)', False)]):
        axE = fig.add_axes([0.018 + i_e * 0.214, 0.799, 0.198, 0.156], frameon=False)
        axE.imshow(im_e)
        axE.scatter(uv_e[:, 0], uv_e[:, 1], s=8.0, fc='none', ec='white', lw=0.7, alpha=0.92, zorder=4)
        if flow:
            dpx = (uvL - uvL0) * 18.0
            axE.quiver(uvL0[:, 0], uvL0[:, 1], dpx[:, 0], dpx[:, 1], angles='xy', scale_units='xy',
                       scale=1.0, color='#FDE047', width=0.008, headwidth=3.6, headlength=4.0, zorder=5)
        axE.set(xlim=(25, 487), ylim=(422, 26)); axE.axis('off')
        axE.set_title(ttl, fontsize=6.6, fontweight='bold', color=INK, pad=2)

    axC3 = fig.add_axes([0.456, 0.813, 0.165, 0.138], frameon=False)
    mag_k13 = np.linalg.norm(disp_k13, axis=-1)
    x0, x1, y0, y1, pts_d, proj_d = draw_3d_surface(
        axC3, z23, mag_k13[TRI].mean(1), plt.cm.YlOrRd, 0.0, 0.150, azim=-36, elev=34,
        thickness=2.3, edge_alpha=0.25, disp49=disp_k13, disp_scale=18.0, skirt_fixed='#94A3B8')
    pk = int(np.argmax(mag_k13)); tip = proj_d(pts_d[pk])
    axC3.annotate('', xy=tip, xytext=(tip[0] + 2.8, tip[1] + 6.4),
                  arrowprops=dict(arrowstyle='-|>', color=NAVY, lw=1.4, mutation_scale=9), zorder=8)
    axC3.text(tip[0] + 3.0, tip[1] + 6.1, '$f_4$', fontsize=6.8, fontweight='bold', color=NAVY)
    axC3.set(xlim=(x0 - 1.0, x1 + 1.0), ylim=(y0 - 0.8, y1 + 4.8), aspect='equal'); axC3.axis('off')
    axC3.set_title('3D creep |u| (×18)', fontsize=6.6, fontweight='bold', color=INK, pad=2)
    caxD = fig.add_axes([0.480, 0.799, 0.118, 0.009])
    cbD = fig.colorbar(plt.cm.ScalarMappable(mcolors.Normalize(0, 0.155), plt.cm.YlOrRd), cax=caxD, orientation='horizontal')
    cbD.set_ticks([0, 0.08, 0.15]); cbD.ax.tick_params(labelsize=5.2, length=1.5, pad=1.5); cbD.set_label('mm', fontsize=5.3, labelpad=2.5)

    for j, (vals, ttl, col_t, err_lbl) in enumerate([
        (coarse_inc[0], 'Coarse init $E$', INK2, f'MAPE {100*np.mean(np.abs(coarse_inc[0]/truth_inc[0]-1)):.1f}%'),
        (sugn_inc[0], 'SUGN $\\hat{E}$', TEAL, f'MAPE {100*np.mean(np.abs(sugn_inc[0]/truth_inc[0]-1)):.1f}%'),
    ]):
        axM = fig.add_axes([0.642 + j * 0.172, 0.813, 0.156, 0.138], frameon=False)
        x0, x1, y0, y1, _, _ = draw_3d_surface(
            axM, z23, vals, plt.cm.viridis, 30, 64, azim=-36, elev=36,
            thickness=2.3, edge_alpha=0.18, contour_mask=mask_inc, contour_color='white', contour_lw=1.1)
        axM.set(xlim=(x0 - 0.8, x1 + 0.8), ylim=(y0 - 0.8, y1 + 0.8), aspect='equal'); axM.axis('off')
        axM.set_title(ttl, fontsize=6.6, fontweight='bold', color=col_t, pad=2)
        axM.text(0.50, -0.02, err_lbl, transform=axM.transAxes, ha='center', va='top',
                 fontsize=5.8, fontweight='bold' if j == 1 else 'normal', color=TEAL if j == 1 else INK2)
    for axx in (0.436, 0.622, 0.798):
        bg.annotate('', xy=(axx + 0.017, 0.880), xytext=(axx - 0.002, 0.880), arrowprops=dict(arrowstyle='-|>', color=NAVY, lw=1.15))

    # --- PANEL B: 6 constitutive families (Target vs SUGN for E and eta) ---
    _fig6_panel_bc(fig, bg, z23, C, pred_npz)
    save_fig(fig, 'fig6_maps_3d')


def _fig6_panel_bc(fig, bg, z23, C, pred_npz):
    section_hdr(bg, 0.012, 0.761, 'B', '3D constitutive recovery across all six pattern families (Surface 23000, 4 mm, 2 mm band)',
                'White contour = true lesion boundary', TEAL)
    fams = [('023000_0_2', 'inclusion', 'Inclusion'), ('023000_1_2', 'islands', 'Two islands'),
            ('023000_2_2', 'voronoi', 'Voronoi'), ('023000_3_2', 'nested', 'Nested*'),
            ('023000_4_2', 'weak', 'Weak*'), ('023000_5_2', 'uniform', 'Uniform')]
    row_meta = [('Target\n$E$', 0, False, plt.cm.viridis, 30, 64), ('SUGN\n$\\hat{E}$', 0, True, plt.cm.viridis, 30, 64),
                ('Target\n$\\eta$', 1, False, plt.cm.magma, 3.5, 13.0), ('SUGN\n$\\hat{\\eta}$', 1, True, plt.cm.magma, 3.5, 13.0)]
    leftB, rightB, topB, hB = 0.078, 0.922, 0.732, 0.090
    cwB = (rightB - leftB) / 6.0
    for r, (rlbl, fidx, is_pred, cmap, vmin, vmax) in enumerate(row_meta):
        yb = topB - (r + 1) * hB
        bg.text(0.044, yb + hB * 0.50, rlbl, ha='center', va='center', fontsize=6.5,
                fontweight='bold', color=TEAL if is_pred else NAVY)
        for c, (key, ftag, flbl) in enumerate(fams):
            truth, lab = load_truth(key)
            cmask = lab[EDGE_L] != lab[EDGE_R]
            arr = pred_npz['kugn'][SEAL['cases'].index(key)] if is_pred else truth
            vals = arr[0] if fidx == 0 else arr[0] * arr[1]
            tvals = truth[0] if fidx == 0 else truth[0] * truth[1]
            ax = fig.add_axes([leftB + c * cwB + 0.002, yb + 0.012, cwB - 0.004, hB - 0.018], frameon=False)
            x0, x1, y0, y1, _, _ = draw_3d_surface(
                ax, z23, vals, cmap, vmin, vmax, azim=-36, elev=36, thickness=2.2,
                edge_alpha=0.14, contour_mask=cmask, contour_color='white', contour_lw=0.95)
            ax.set(xlim=(x0 - 0.6, x1 + 0.6), ylim=(y0 - 0.6, y1 + 0.6), aspect='equal'); ax.axis('off')
            if r == 0:
                ax.set_title(flbl, fontsize=6.7, fontweight='bold', color='#D94826' if '*' in flbl else NAVY, pad=1)
            if is_pred:
                err = float(100.0 * np.mean(np.abs(vals / tvals - 1.0)))
                rc = next(x for x in C if (x['surface'], x['family'], x['cell'], x['method']) == ('23000', ftag, '2', 'kugn'))
                assert np.isclose(err, float(rc['E' if fidx == 0 else 'eta']), atol=1e-4)
                ax.text(0.50, -0.02, f'{err:.1f}%', transform=ax.transAxes, ha='center', va='top',
                        fontsize=5.6, fontweight='bold', color=TEAL)
    for ycb, cmap, lo, hi, ticks, ttl in [(0.588, plt.cm.viridis, 30, 64, [30, 47, 64], '$E$ (kPa)'),
                                          (0.376, plt.cm.magma, 3.5, 13.0, [4, 8, 12], r'$\eta$ (kPa·s)')]:
        cax = fig.add_axes([0.935, ycb, 0.012, 0.125])
        cb = fig.colorbar(plt.cm.ScalarMappable(mcolors.Normalize(lo, hi), cmap), cax=cax)
        cb.set_ticks(ticks); cb.ax.tick_params(labelsize=5.7, length=1.6, pad=1.5); cax.set_title(ttl, fontsize=5.8, pad=6, fontweight='bold', color=NAVY)

    # --- PANEL C: Head-to-head 3D spatial & interface-edge comparison ---
    section_hdr(bg, 0.012, 0.332, 'C', 'Head-to-head 3D lesion boundary & false-edge comparison (coral = flagged edge, threshold 0.16)',
                'All edges match sealed T3 score', '#D94826')
    colsC = [(None, 'Ground Truth'), ('kugn', 'SUGN (ours)'), ('graph_wide', 'Wide Graph'),
             ('fno_official', 'FNO (192)'), ('disp_dnn', 'Disp. DNN'), ('tv', 'Total Variation')]
    rowsC = [('023000_0_2', 'inclusion', 'Inclusion\n(11 true edges)'),
             ('023000_2_2', 'voronoi', 'Voronoi\n(13 true edges)'),
             ('023000_5_2', 'uniform', 'Uniform control\n(0 true edges)')]
    leftC, rightC, topC, hC = 0.106, 0.968, 0.302, 0.095
    cwC = (rightC - leftC) / 6.0
    for r, (key, ftag, rlbl) in enumerate(rowsC):
        truth, lab = load_truth(key)
        true_m = lab[EDGE_L] != lab[EDGE_R]
        yb = topC - (r + 1) * hC
        bg.text(0.056, yb + hC * 0.50, rlbl, ha='center', va='center', fontsize=6.2, fontweight='bold', color=NAVY)
        for c, (m, clbl) in enumerate(colsC):
            arr = truth if m is None else pred_npz[m][SEAL['cases'].index(key)]
            vals = arr[0]
            cmask = true_m if m is None else _pred_edges(arr)
            ccol = 'white' if m is None else '#FF5A36'
            ax = fig.add_axes([leftC + c * cwC + 0.002, yb + 0.016, cwC - 0.004, hC - 0.020], frameon=False)
            x0, x1, y0, y1, _, _ = draw_3d_surface(
                ax, z23, vals, plt.cm.viridis, 30, 64, azim=-36, elev=36, thickness=2.2,
                edge_alpha=0.14, contour_mask=cmask, contour_color=ccol, contour_lw=1.35)
            ax.set(xlim=(x0 - 0.6, x1 + 0.6), ylim=(y0 - 0.6, y1 + 0.6), aspect='equal'); ax.axis('off')
            if r == 0:
                ax.set_title(clbl, fontsize=6.7, fontweight='bold', color=TEAL if m == 'kugn' else NAVY, pad=1)
            if m is None:
                lbl_b = f'{int(true_m.sum())} true edges'
            else:
                err = float(100.0 * np.mean(np.abs(vals / truth[0] - 1.0)))
                rc = next(x for x in C if (x['surface'], x['family'], x['cell'], x['method']) == ('23000', ftag, '2', m))
                assert np.isclose(err, float(rc['E']), atol=1e-4)
                fp_cnt = int((cmask & ~true_m).sum())
                if ftag == 'uniform':
                    lbl_b = f'E={err:.1f}% · FP {fp_cnt}/96'
                else:
                    lbl_b = f'E={err:.1f}% · F1 {float(rc["f1"]):.0f}%'
            ax.text(0.50, -0.02, lbl_b, transform=ax.transAxes, ha='center', va='top',
                    fontsize=5.4, fontweight='bold' if m == 'kugn' else 'normal',
                    color=TEAL if m == 'kugn' else INK2)


if __name__ == '__main__':
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
