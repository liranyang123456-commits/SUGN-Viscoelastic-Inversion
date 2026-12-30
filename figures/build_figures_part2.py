"""Build publication-grade experimental figures (Fig 3 to Fig 6) directly from sealed JSON/NPZ/CSV artifacts."""
from __future__ import annotations
import csv, hashlib, json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
NM = ROOT.parent / 'new_model'
EV1, EV2, EV3 = NM / 'eval', NM / 'eval2', NM / 'eval3'
CACHE = NM / 'work' / 'cache'
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)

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


TRI = build_72_triangles()


def load_truth(key: str) -> np.ndarray:
    f = CACHE / 'reference' / f'{key}.npz'
    assert hashlib.sha256(f.read_bytes()).hexdigest() == SEALS_R3[f'reference/{key}.npz']
    with np.load(f, allow_pickle=False) as d:
        return d['truth'].copy()


def load_geom(surf: int, cell: int) -> tuple[np.ndarray, float]:
    with np.load(CACHE / 'geom' / f'{surf:06d}_{cell}.npz', allow_pickle=False) as d:
        return d['z'].copy(), float(d['h'])


def draw_3d_surface(ax, z13, vals72, cmap, vmin, vmax, azim=-36, elev=36, thickness=2.6, edge_alpha=0.22):
    z7 = z13[::2, ::2]
    g = np.linspace(-12, 12, 7)
    X, Y = np.meshgrid(g, g)
    pts = np.stack([X.ravel(), Y.ravel(), -z7.ravel()], axis=-1)
    az, el = np.deg2rad(azim), np.deg2rad(elev)
    rv = np.array([-np.sin(az), np.cos(az), 0.0])
    dv = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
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
                a, b = r*7 + c, r*7 + c + 1
                patch_id = 2 * (6 * 0 + c)
            else:
                a, b = r*7 + c, (r+1)*7 + c
                patch_id = 2 * (6 * r + 5) + 1
            A, B = pts[a], pts[b]
            off = np.array([0.0, 0.0, thickness])
            P = np.array([A, B, B - off, A - off])
            col = np.array(cmap(norm(vals72[patch_id]))[:3]) * sh_s + (1 - sh_s) * np.array([0.12, 0.14, 0.18])
            polys.append(proj(P))
            cols.append(col)
            depth.append(float((P @ dv).mean()))
    order = np.argsort(depth)
    ax.add_collection(PolyCollection(
        [polys[i] for i in order],
        facecolors=[cols[i] for i in order],
        edgecolors=(1, 1, 1, edge_alpha),
        linewidths=0.22,
    ))
    xy = np.concatenate(polys, axis=0)
    return float(xy[:, 0].min()), float(xy[:, 0].max()), float(xy[:, 1].min()), float(xy[:, 1].max())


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
                       fontsize=5.3, fontweight='bold' if 'SUGN' in bname else 'normal', color=col,
                       arrowprops=dict(arrowstyle='-', color=col, lw=0.45, alpha=0.65) if abs(dx) > 15 or abs(dy) > 10 else None)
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
        ('kugn', 'SUGN', NAVY, 'o', (-26, 6)),
        ('sugn_lite', 'SUGN-lite', TEAL, '*', (-40, -14)),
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
    axI.set_xlim(4.8, 15.2)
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
        'kugn': (4, 6), 'sugn_lite': (4, -9), 'graph_wide': (-16, 6),
        'fno_official': (5, 2), 'tfno_official': (6, -9), 'fno': (-26, -9), 'disp_dnn': (-32, 3),
    }
    for m, lbl, col, mk in resp_pts[:7]:
        ae, dval = P3[m]['A_E'], ym[m]['D']
        axIns.scatter(ae, dval, s=26 if 'kugn' in m or 'sugn' in m else 20, marker=mk, color=col, ec=INK, lw=0.45, zorder=4)
        dx, dy = ins_offs[m]
        axIns.annotate(lbl.replace('In-house ', ''), (ae, dval), xytext=(dx, dy), textcoords='offset points',
                       fontsize=4.6, fontweight='bold' if 'SUGN' in lbl else 'normal', color=col)
    axIns.set_xlim(5.82, 7.72)
    axIns.set_ylim(17.10, 17.50)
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
        ('abl_origonly', 'Original pool only (4k)', TERRA),
        ('abl_noglobal', 'No global scale token', TERRA),
        ('c_base', 'No dropout, wd 0.03', AMBER),
        ('c_d1', 'Dropout 0.1 (vs 0.3)', AMBER),
        ('abl_nophys', 'No dynamic misfit (A1+A2)', BLUE),
        ('abl_K4', 'K = 4 stages (vs 8)', BLUE),
        ('abl_onelam', 'One GN damping level', BLUE),
        ('abl_nograd', 'No gradient channel', SLATE),
        ('c_d2w1', 'Dropout 0.2, wd 0.1', SLATE),
        ('abl_finalonly', 'No deep supervision', SLATE),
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
def build_fig6():
    z23, _ = load_geom(23000, 2)
    C = list(csv.DictReader((EV3 / 'cases.csv').open(encoding='utf-8')))
    pred_npz = np.load(PRED_PATH, allow_pickle=False)

    cols_spec = [
        (None, 'Ground Truth'),
        ('kugn', 'SUGN (ours)'),
        ('graph_wide', 'Wide Graph'),
        ('fno_official', 'Official FNO (192)'),
        ('fno_fem', 'In-house FNO+disp'),
        ('tv', 'Total Variation'),
    ]
    rows_spec = [
        ('023000_0_2', 'inclusion', 0, 'Inclusion (seen)\nModulus $E$', plt.cm.viridis, 28, 72, '$E$ (kPa)'),
        ('023000_0_2', 'inclusion', 1, 'Inclusion (seen)\n' + r'Viscosity $\eta$', plt.cm.magma, 2, 15, r'$\eta$ (kPa·s)'),
        ('023000_2_2', 'voronoi', 0, 'Voronoi (seen)\nModulus $E$', plt.cm.viridis, 26, 72, '$E$ (kPa)'),
        ('023000_3_2', 'nested', 0, 'Nested (held-out*)\nModulus $E$', plt.cm.viridis, 26, 72, '$E$ (kPa)'),
    ]

    fig = plt.figure(figsize=(9.2, 5.7), facecolor='white')
    nR, nC = len(rows_spec), len(cols_spec)
    left, right, top, bottom = 0.132, 0.905, 0.925, 0.045
    cw = (right - left) / nC
    ch = (top - bottom) / nR

    for r, (key, fam_tag, field_idx, row_lbl, cmap, vmin, vmax, cblbl) in enumerate(rows_spec):
        idx = SEAL['cases'].index(key)
        truth = load_truth(key)
        fig.text(0.012, top - (r + 0.50) * ch, row_lbl, va='center', ha='left', fontsize=7.0,
                 fontweight='bold', color=TERRA if 'held-out' in row_lbl else NAVY)
        for c, (m, col_lbl) in enumerate(cols_spec):
            ax = fig.add_axes([left + c * cw + 0.004, top - (r + 1) * ch + 0.018, cw - 0.008, ch - 0.032], frameon=False)
            arr = truth if m is None else pred_npz[m][idx]
            vals = arr[0] if field_idx == 0 else arr[0] * arr[1]
            tvals = truth[0] if field_idx == 0 else truth[0] * truth[1]
            err = float(100.0 * np.mean(np.abs(vals / tvals - 1.0)))
            if m is not None:
                row_csv = next(x for x in C if (x['surface'], x['family'], x['cell'], x['method']) == ('23000', fam_tag, '2', m))
                ref_err = float(row_csv['E'] if field_idx == 0 else row_csv['eta'])
                assert np.isclose(err, ref_err, atol=1e-4), (key, m, err, ref_err)
            x0, x1, y0, y1 = draw_3d_surface(ax, z23, vals, cmap, vmin, vmax, azim=-36, elev=36, thickness=2.4, edge_alpha=0.22)
            ax.set(xlim=(x0 - 0.8, x1 + 0.8), ylim=(y0 - 0.8, y1 + 0.8), aspect='equal')
            ax.axis('off')
            if r == 0:
                ax.set_title(col_lbl, fontsize=7.3, fontweight='bold', color=TEAL if m == 'kugn' else NAVY, pad=3)
            if m is not None:
                badge_fc = TEAL_LT if m == 'kugn' else '#F8FAFC'
                badge_ec = TEAL if m == 'kugn' else BORDER
                ax.text(0.50, -0.04, f'MAPE: {err:.1f}%', transform=ax.transAxes, ha='center', va='top',
                        fontsize=6.1, fontweight='bold' if m == 'kugn' else 'normal', color=NAVY,
                        bbox=dict(boxstyle='round,pad=0.18', fc=badge_fc, ec=badge_ec, lw=0.6))
            else:
                ax.text(0.50, -0.04, 'Reference', transform=ax.transAxes, ha='center', va='top',
                        fontsize=6.0, color=INK2)

    # Shared colorbars on right
    caxE = fig.add_axes([0.922, 0.56, 0.014, 0.30])
    cbE = fig.colorbar(plt.cm.ScalarMappable(mcolors.Normalize(26, 72), plt.cm.viridis), cax=caxE)
    cbE.set_ticks([30, 50, 70])
    cbE.ax.tick_params(labelsize=6.2)
    caxE.set_title('$E$\n(kPa)', fontsize=6.6, pad=5, fontweight='bold', color=NAVY)

    caxH = fig.add_axes([0.922, 0.14, 0.014, 0.30])
    cbH = fig.colorbar(plt.cm.ScalarMappable(mcolors.Normalize(2, 15), plt.cm.magma), cax=caxH)
    cbH.set_ticks([2, 8, 14])
    cbH.ax.tick_params(labelsize=6.2)
    caxH.set_title(r'$\eta$' + '\n(kPa·s)', fontsize=6.6, pad=5, fontweight='bold', color=NAVY)

    save_fig(fig, 'fig6_maps_3d')


if __name__ == '__main__':
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
