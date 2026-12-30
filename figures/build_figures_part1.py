"""Build publication-grade Fig 1 (3D SUGN framework) and Fig 2 (3D setup & T3 operator diagnostics).
All geometry, sensor traces, operator spectra, and map errors come directly from sealed T3 artifacts.
"""
from __future__ import annotations
import csv, hashlib, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
from PIL import Image

ROOT = Path(__file__).resolve().parent
NM = ROOT.parent / 'new_model'
EV3 = NM / 'eval3'
CACHE = NM / 'work' / 'cache'
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)

# Unified Nature/CMAME scientific palette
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
BG_CARD = '#F8FAFC'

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


def build_72_triangles() -> np.ndarray:
    v = np.arange(49).reshape(7, 7)[:-1, :-1].ravel()
    return (v[:, None, None] + np.array([[0, 1, 8], [0, 8, 7]])).reshape(72, 3)


TRI = build_72_triangles()
SEAL = json.loads((EV3 / 'predictions_seal.json').read_text(encoding='utf-8'))
PRED_PATH = EV3 / 'predictions.npz'
assert hashlib.sha256(PRED_PATH.read_bytes()).hexdigest() == SEAL['predictions']
SEALS_R3 = {
    name.removeprefix('*').replace('\\', '/'): digest
    for digest, name in (line.split(maxsplit=1) for line in (EV3 / 'TESTSET_r3.sha256').read_text().splitlines())
}


def load_truth(key: str) -> tuple[np.ndarray, np.ndarray]:
    f = CACHE / 'reference' / f'{key}.npz'
    assert hashlib.sha256(f.read_bytes()).hexdigest() == SEALS_R3[f'reference/{key}.npz']
    with np.load(f, allow_pickle=False) as d:
        return d['truth'].copy(), d['lab'].copy()


def load_geom(surf: int, cell: int) -> tuple[np.ndarray, float]:
    f = CACHE / 'geom' / f'{surf:06d}_{cell}.npz'
    with np.load(f, allow_pickle=False) as d:
        return d['z'].copy().astype(float), float(d['h'])


def iso_project(pts3d: np.ndarray, azim_deg: float = -38.0, elev_deg: float = 30.0):
    az, el = np.deg2rad(azim_deg), np.deg2rad(elev_deg)
    ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
    x, y, z = pts3d[..., 0], pts3d[..., 1], pts3d[..., 2]
    xr = ca * x - sa * y
    yr = sa * x + ca * y
    return np.stack([xr, -se * yr + ce * z], axis=-1), ce * yr + se * z


def shade_phong(base_rgb, normal: np.ndarray, light_dir: np.ndarray,
                ambient=0.54, diffuse=0.40, spec=0.14):
    n = normal / (np.linalg.norm(normal) + 1e-12)
    if n[2] < 0:
        n = -n
    l = light_dir / (np.linalg.norm(light_dir) + 1e-12)
    v = np.array([-0.35, -0.45, 0.82]); v /= np.linalg.norm(v)
    h = (l + v) / (np.linalg.norm(l + v) + 1e-12)
    ndotl = max(0.0, float(np.dot(n, l)))
    ndoth = max(0.0, float(np.dot(n, h))) ** 16
    rgb = np.asarray(base_rgb[:3]) * (ambient + diffuse * ndotl) + spec * ndoth
    return (*np.clip(rgb, 0.0, 1.0), 1.0)


def draw_3d_surface(ax, z13: np.ndarray, vals72: np.ndarray, cmap, vmin: float, vmax: float,
                    azim=-36.0, elev=34.0, thickness=3.0, edge_alpha=0.28, skirt_color='#7A4352'):
    g7 = np.linspace(-12, 12, 7)
    X7, Y7 = np.meshgrid(g7, g7)
    Z7 = -z13[::2, ::2] * 1.45
    pts = np.stack([X7.ravel(), Y7.ravel(), Z7.ravel()], axis=-1)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    light = np.array([-0.5, -0.55, 0.82])

    for chain, ndir in [([0,1,2,3,4,5,6], np.array([0.,-1.,0.])),
                        ([6,13,20,27,34,41,48], np.array([1.,0.,0.]))]:
        for i in range(len(chain) - 1):
            p0, p1 = pts[chain[i]], pts[chain[i+1]]
            q3 = np.array([[p0[0], p0[1], p0[2]-thickness], [p1[0], p1[1], p1[2]-thickness], p1, p0])
            p2, _ = iso_project(q3, azim, elev)
            col = shade_phong(mcolors.to_rgb(skirt_color), ndir, light, 0.45, 0.42, 0.04)
            ax.add_patch(Polygon(p2, closed=True, fc=col, ec='#4A222D', lw=0.35, zorder=2))

    polys = []
    for k, tidx in enumerate(TRI):
        p3 = pts[tidx]
        n = np.cross(p3[1] - p3[0], p3[2] - p3[0])
        col = shade_phong(cmap(norm(vals72[k])), n, light)
        p2, dep = iso_project(p3, azim, elev)
        polys.append((float(dep.mean()), p2, col))
    polys.sort(key=lambda item: item[0])
    pc = PolyCollection([x[1] for x in polys], facecolors=[x[2] for x in polys],
                        edgecolors=(1, 1, 1, edge_alpha), linewidths=0.38, zorder=4)
    ax.add_collection(pc)
    all_p2 = np.concatenate([x[1] for x in polys], axis=0)
    return all_p2[:,0].min(), all_p2[:,0].max(), all_p2[:,1].min(), all_p2[:,1].max()


def draw_iso_box(ax, x, y, w, h, dx, dy, fc_f, fc_t, fc_s, ec='#1E3A5F', lw=0.65, z=4):
    front = Polygon([(x,y),(x+w,y),(x+w,y+h),(x,y+h)], closed=True, fc=fc_f, ec=ec, lw=lw, zorder=z)
    top = Polygon([(x,y+h),(x+w,y+h),(x+w+dx,y+h+dy),(x+dx,y+h+dy)], closed=True, fc=fc_t, ec=ec, lw=lw, zorder=z)
    side = Polygon([(x+w,y),(x+w+dx,y+dy),(x+w+dx,y+h+dy),(x+w,y+h)], closed=True, fc=fc_s, ec=ec, lw=lw, zorder=z)
    ax.add_patch(side); ax.add_patch(top); ax.add_patch(front)


def panel_header(fig, x, y, w, badge, title, sub='', color=NAVY):
    ax = fig.add_axes([x, y, w, 0.032], frameon=False)
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    bw = 0.020 / w
    ax.add_patch(FancyBboxPatch((0, 0.16), bw, 0.70, boxstyle='round,pad=0.004,rounding_size=0.08', fc=color, ec='none'))
    ax.text(bw * 0.5, 0.51, badge, color='white', fontsize=8.0, fontweight='bold', ha='center', va='center')
    ax.text(bw + 0.011 / w, 0.52, title, color=INK, fontsize=8.0, fontweight='bold', ha='left', va='center')
    if sub:
        ax.text(0.998, 0.52, sub, color=INK2, fontsize=6.2, ha='right', va='center')
    ax.plot([0, 1], [0.04, 0.04], color=color, lw=0.9, alpha=0.35)


def save_fig(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    print('Saved', name)


# =============================================================================
# FIGURE 1: 3D Stereo-Inertial Physics-Informed SUGN Architecture
# =============================================================================
def build_fig1():
    z23, _ = load_geom(23000, 2)
    truth_inc, _ = load_truth('023000_0_2')
    with np.load(PRED_PATH, allow_pickle=False) as zp:
        idx_inc = SEAL['cases'].index('023000_0_2')
        pred_sugn = zp['kugn'][idx_inc]
    rig = np.load(CACHE / 'rig' / '023000.npz')
    imu = rig['imu'][0]  # contact 1, (151, 6)

    fig = plt.figure(figsize=(9.6, 8.8), facecolor='white')
    bg = fig.add_axes([0, 0, 1, 1], frameon=False)
    bg.set(xlim=(0, 1), ylim=(0, 1)); bg.axis('off')

    # 4 clean architectural cards
    cards = [
        (0.012, 0.615, 0.415, 0.372),  # A: 3D Sensing & Stereo-Inertial Front End
        (0.437, 0.615, 0.551, 0.372),  # B: Local Physics Surrogate & Multi-Scale Prior
        (0.012, 0.238, 0.976, 0.365),  # C: SUGN 3D Unrolled Scale-Token Graph Network
        (0.012, 0.012, 0.976, 0.214),  # D: 3D Constitutive Output & Decoupled Evaluation
    ]
    for cx, cy, cw, ch in cards:
        bg.add_patch(FancyBboxPatch((cx, cy), cw, ch, boxstyle='round,pad=0.002,rounding_size=0.010',
                                    fc=BG_CARD, ec=BORDER, lw=0.75, zorder=0))

    # --- PANEL A: 3D Laparoscopic Render + 200 Hz IMU ---
    panel_header(fig, 0.020, 0.948, 0.399, 'A', 'Stereo–inertial palpation front end', '4 contacts · 20/200 Hz', NAVY)
    axA = fig.add_axes([0.020, 0.728, 0.399, 0.214], frameon=False)
    img = np.asarray(Image.open(ROOT / 'assets' / 'scene_laparoscopy_3d.png').convert('RGB'))
    hs, ws, _ = img.shape
    crop = img[int(0.03*hs):int(0.95*hs), int(0.02*ws):int(0.98*ws)]
    axA.imshow(crop); axA.set(xlim=(0, crop.shape[1]), ylim=(crop.shape[0], 0)); axA.axis('off')
    cw, ch = crop.shape[1], crop.shape[0]
    pk = dict(boxstyle='round,pad=0.22', fc='white', ec=NAVY, lw=0.65, alpha=0.94)
    axA.annotate('200 Hz MEMS IMU', xy=(0.24*cw, 0.16*ch), xytext=(0.48*cw, 0.10*ch),
                 fontsize=5.8, fontweight='bold', color=NAVY, ha='center', va='center', bbox=pk,
                 arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.85))
    axA.annotate('Stereo scope\n(512×448, 5 mm)', xy=(0.30*cw, 0.43*ch), xytext=(0.15*cw, 0.73*ch),
                 fontsize=5.6, fontweight='bold', color=NAVY_MID, ha='center', va='center',
                 bbox=dict(boxstyle='round,pad=0.20', fc='white', ec=NAVY_MID, lw=0.6, alpha=0.94),
                 arrowprops=dict(arrowstyle='->', color=NAVY_MID, lw=0.8))
    axA.annotate('Creep probe\n(f1–f4; held f5, f6)', xy=(0.66*cw, 0.56*ch), xytext=(0.82*cw, 0.19*ch),
                 fontsize=5.6, fontweight='bold', color=TERRA, ha='center', va='center',
                 bbox=dict(boxstyle='round,pad=0.20', fc=TERRA_LT, ec=TERRA, lw=0.65, alpha=0.95),
                 arrowprops=dict(arrowstyle='->', color=TERRA, lw=0.85))
    axA.annotate('Heterogeneous\nKV layer (72 patches)', xy=(0.56*cw, 0.73*ch), xytext=(0.79*cw, 0.88*ch),
                 fontsize=5.6, fontweight='bold', color=TEAL, ha='center', va='center',
                 bbox=dict(boxstyle='round,pad=0.20', fc=TEAL_LT, ec=TEAL, lw=0.65, alpha=0.95),
                 arrowprops=dict(arrowstyle='->', color=TEAL, lw=0.85))

    # Real T3 Surface 23000 gyroscope trace
    axG = fig.add_axes([0.052, 0.635, 0.355, 0.072])
    t_ms = np.linspace(0, 750, len(imu))
    axG.plot(t_ms, np.rad2deg(imu[:, 3]), color=NAVY, lw=1.1, label=r'$\omega_x$')
    axG.plot(t_ms, np.rad2deg(imu[:, 4]), color=TEAL, lw=1.1, label=r'$\omega_y$')
    axG.plot(t_ms, np.rad2deg(imu[:, 5]), color=TERRA, lw=1.1, label=r'$\omega_z$')
    for s in (50, 150, 350, 750):
        axG.axvline(s, color=SLATE, lw=0.6, ls='--', alpha=0.55)
    axG.set_xlim(0, 750); axG.set_xticks([50, 150, 350, 750]); axG.set_xticklabels(['50', '150', '350', '750 ms'], fontsize=5.8)
    axG.set_ylabel('Gyro (°/s)', fontsize=5.8, labelpad=2); axG.tick_params(labelsize=5.6, length=2)
    axG.set_title('T3 Surface 23000 gyro stream → 0.0092° rot. / 0.0078 mm pos. RMS', fontsize=5.9, fontweight='bold', color=INK, pad=2)
    axG.legend(loc='upper right', frameon=False, ncol=3, fontsize=5.5, handlelength=1.0, columnspacing=0.6)
    axG.grid(axis='y', color='#E2E8F0', lw=0.45)
    axG.spines[['top', 'right']].set_visible(False)

    # --- PANEL B: Local Physics Surrogate, Schur Complement & Patch Graph ---
    panel_header(fig, 0.445, 0.948, 0.535, 'B', 'Local Schur-complement surrogate & 72-patch graph', 'No material labels used', TEAL)
    axB = fig.add_axes([0.445, 0.625, 0.535, 0.315], frameon=False)
    axB.set(xlim=(0, 1), ylim=(0, 1)); axB.axis('off')

    # Step 1 box: Ray residual + Bias elimination
    axB.add_patch(FancyBboxPatch((0.01, 0.63), 0.47, 0.34, boxstyle='round,pad=0.008,rounding_size=0.03', fc='white', ec=NAVY_MID, lw=0.75))
    axB.text(0.03, 0.92, '1. Translation & Gyro-Bias Elimination', fontsize=6.5, fontweight='bold', color=NAVY)
    axB.text(0.03, 0.80, r'• Ray residual: $e(x,b_g)=\kappa_r(I-TT^+)a(x,b_g)$', fontsize=5.8, color=INK)
    axB.text(0.03, 0.71, r'• Profile gyro bias $\delta\beta$ via Schur complement:', fontsize=5.8, color=INK)
    axB.text(0.245, 0.655, r'$Q = B_{xx}-B_{xb}B_{bb}^{-1}B_{bx},\;\; q = r_x-B_{xb}B_{bb}^{-1}r_\beta$',
             fontsize=5.9, fontweight='bold', color=TEAL, ha='center')

    # Step 2 box: Multi-scale Tikhonov Ladder
    axB.add_patch(FancyBboxPatch((0.01, 0.04), 0.47, 0.53, boxstyle='round,pad=0.008,rounding_size=0.03', fc='white', ec=TEAL, lw=0.75))
    axB.text(0.03, 0.52, '2. Multi-Scale Tikhonov Ladder & Features', fontsize=6.5, fontweight='bold', color=NAVY)
    axB.text(0.03, 0.43, r'$x_\alpha^{\mathrm{Tik}}=(Q+\alpha S^{-2})^{-1}(Qx_b+q)$', fontsize=5.9, color=INK)
    ladders = [('α = 0.12', '#0D3B56', 'sharp detail'), ('α = 0.60', '#007268', 'init x₀ (anchor)'),
               ('α = 3.00', '#2563EB', 'mid smooth'), ('α = 15.0', '#64748B', 'strong prior')]
    for idx_l, (la, col_l, d_l) in enumerate(ladders):
        yy = 0.33 - idx_l * 0.072
        axB.add_patch(FancyBboxPatch((0.03, yy), 0.43, 0.056, boxstyle='round,pad=0.004,rounding_size=0.02', fc=col_l, ec='none'))
        axB.text(0.11, yy+0.028, la, color='white', fontsize=5.6, fontweight='bold', ha='center', va='center')
        axB.text(0.31, yy+0.028, d_l, color='#F1F5F9', fontsize=5.3, ha='center', va='center')
    axB.text(0.03, 0.06, '+ 9-basis x_b, grad, diag(Q), geom, RMS → X ∈ ℝ⁷²ˣ²⁰', fontsize=5.35, color=INK2)

    # Right side of B: Physics insight + 72-patch dual graph
    axB.add_patch(FancyBboxPatch((0.51, 0.52), 0.48, 0.45, boxstyle='round,pad=0.008,rounding_size=0.03', fc=BLUE_LT, ec=BLUE, lw=0.75))
    axB.text(0.53, 0.91, 'Physical Structure Guiding SUGN', fontsize=6.5, fontweight='bold', color=NAVY)
    axB.text(0.53, 0.78, '• Near-Kronecker coupling (T3 med. 1.35%):',
             fontsize=5.7, fontweight='bold', color=INK)
    axB.text(0.55, 0.69, r'$SQS \approx (D_s\Psi^\top\Psi D_s)\otimes(G^\top W_s G)$ → pair $(E,\tau)$',
             fontsize=5.55, color=INK2)
    axB.text(0.53, 0.59, r'• Exact modulus scaling: $F(cE,\tau)=c^{-1}F(E,\tau)$',
             fontsize=5.7, fontweight='bold', color=TEAL)
    axB.text(0.55, 0.535, '→ motivates global scale-token broadcast', fontsize=5.5, color=INK2)

    # Dual graph inset (cleanly separated from captions)
    axBg = fig.add_axes([0.712, 0.642, 0.118, 0.122], frameon=False)
    axBg.set(xlim=(-0.06, 1.06), ylim=(-0.06, 1.06), aspect='equal'); axBg.axis('off')
    xg, yg = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 1, 7))
    pg = np.column_stack([xg.ravel(), yg.ravel()])
    cents = pg[TRI].mean(1)
    am = np.zeros((72, 49)); am[np.arange(72)[:, None], TRI] = 1.0
    adj = (am @ am.T == 2)
    for tidx in TRI:
        axBg.add_patch(Polygon(pg[tidx], closed=True, fc='#E2E8F0', ec='#CBD5E1', lw=0.45, zorder=1))
    ii, jj = np.where(np.triu(adj, 1))
    for u, v in zip(ii, jj):
        axBg.plot([cents[u,0], cents[v,0]], [cents[u,1], cents[v,1]], color=NAVY_MID, lw=0.55, alpha=0.6, zorder=2)
    axBg.scatter(cents[:,0], cents[:,1], s=7, c=TEAL, edgecolors='white', lw=0.3, zorder=3)
    axB.text(0.75, 0.455, '72-patch dual graph (96 interior edges)', fontsize=5.7, fontweight='bold', color=NAVY, ha='center')
    axB.text(0.84, 0.25, 'Message streams:\n• Self: $z$\n• 1-hop: ' + r'$\tilde{A}z$' + '\n• 2-hop: ' + r'$\tilde{A}^2z$' + '\n• Global: ' + r'$\mathbf{1}\bar{z}^\top$',
             fontsize=5.35, color=TEAL, ha='left', va='center', fontweight='bold', linespacing=1.35)

    # --- PANEL C: Isometric 3D Unrolled Scale-Token Graph Network (SUGN) ---
    panel_header(fig, 0.020, 0.566, 0.960, 'C',
                 'Scale-Token Unrolled Graph Network (SUGN): K = 8 stages (width 128, 1.88M params)',
                 'Deeply supervised material loss Lm', BLUE)
    axC = fig.add_axes([0.018, 0.244, 0.964, 0.316], frameon=False)
    axC.set(xlim=(0, 1), ylim=(0, 1)); axC.axis('off')

    # Left: Initial Embedding 3D block
    draw_iso_box(axC, 0.018, 0.44, 0.032, 0.32, 0.014, 0.042, '#1E4E75', '#3B82C4', '#0F2C45')
    axC.text(0.040, 0.85, 'Patch Features\n' + r'$X\in\mathbb{R}^{72\times 20}$', fontsize=6.1, fontweight='bold', color=INK, ha='center')
    axC.text(0.040, 0.36, 'MLP Lift\n' + r'$h_0\in\mathbb{R}^{72\times 128}$', fontsize=5.7, color=INK2, ha='center')
    axC.annotate('', xy=(0.095, 0.60), xytext=(0.068, 0.60), arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.2))

    # Anchor start x0
    axC.add_patch(FancyBboxPatch((0.012, 0.08), 0.080, 0.17, boxstyle='round,pad=0.005,rounding_size=0.02', fc=TEAL_LT, ec=TEAL, lw=0.75))
    axC.text(0.052, 0.165, 'Init Map\n' + r'$x_0 = x_{0.6}^{\mathrm{Tik}}$', fontsize=5.9, fontweight='bold', color=TEAL, ha='center', va='center')
    axC.annotate('', xy=(0.115, 0.165), xytext=(0.094, 0.165), arrowprops=dict(arrowstyle='->', color=TEAL, lw=1.1))

    # Main Unrolled Stage k Container (highlighted 3D architecture)
    axC.add_patch(FancyBboxPatch((0.105, 0.06), 0.655, 0.88, boxstyle='round,pad=0.006,rounding_size=0.018',
                                 fc='white', ec=BLUE, lw=1.15, zorder=1))
    axC.add_patch(FancyBboxPatch((0.105, 0.85), 0.655, 0.09, boxstyle='round,pad=0.003,rounding_size=0.014',
                                 fc='#EFF6FF', ec=BLUE, lw=0.8, zorder=2))
    axC.text(0.122, 0.895, 'Unrolled Stage $k$  ($k = 0,\ldots,7$ · independent weights per stage)',
             fontsize=6.5, fontweight='bold', color=NAVY, va='center', zorder=3)
    axC.text(0.745, 0.895, r'Recurrent state $(h_k, x_k) \to (h_{k+1}, x_{k+1})$', fontsize=5.9, color=BLUE, ha='right', va='center', zorder=3)

    # Sub-block 1: Physics Stage Inputs U_k
    axC.add_patch(FancyBboxPatch((0.120, 0.25), 0.165, 0.54, boxstyle='round,pad=0.005,rounding_size=0.016',
                                 fc='#F8FAFC', ec=NAVY_MID, lw=0.8, zorder=2))
    axC.text(0.202, 0.75, 'Stage Inputs $U_k$ (12 ch)', fontsize=6.1, fontweight='bold', color=NAVY, ha='center', zorder=3)
    ch_items = [
        ('Current $Px_k$ (2 ch)', '#1E4E75', 0.64),
        ('Scaled grad $PD^{-1/2}g_k$ (2 ch)', '#007268', 0.52),
        ('3× Damped GN $Ps_{kj}$ (6 ch)*', '#C2410C', 0.40),
        ('9-basis anchor $Px_b$ (2 ch)', '#475569', 0.28),
    ]
    for lbl_c, col_c, yy in ch_items:
        axC.add_patch(FancyBboxPatch((0.128, yy), 0.149, 0.088, boxstyle='round,pad=0.003,rounding_size=0.015', fc=col_c, ec='none', zorder=3))
        axC.text(0.202, yy+0.044, lbl_c, color='white', fontsize=5.35, fontweight='bold', ha='center', va='center', zorder=4)

    # SUGN-lite callout below Stage Inputs
    axC.add_patch(FancyBboxPatch((0.120, 0.095), 0.165, 0.125, boxstyle='round,pad=0.004,rounding_size=0.014',
                                 fc=TERRA_LT, ec=TERRA, lw=0.75, ls='--', zorder=2))
    axC.text(0.202, 0.158, '*SUGN-lite: zeroes $s_{kj}$\n(no linear solves · 10× batch speed)',
             fontsize=5.2, fontweight='bold', color=TERRA, ha='center', va='center', zorder=3)

    axC.annotate('', xy=(0.312, 0.54), xytext=(0.287, 0.54), arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.2, zorder=5))

    # Sub-block 2: 3D Multi-Hop + Scale-Token Graph Block
    axC.add_patch(FancyBboxPatch((0.315, 0.14), 0.265, 0.67, boxstyle='round,pad=0.005,rounding_size=0.016',
                                 fc=TEAL_LT, ec=TEAL, lw=0.95, zorder=2))
    axC.text(0.448, 0.77, 'Scale-Token Graph Block', fontsize=6.4, fontweight='bold', color=NAVY, ha='center', zorder=3)
    axC.text(0.448, 0.71, r'$z = h_k + \mathcal{I}_k(U_k) \in \mathbb{R}^{72\times 128}$', fontsize=5.7, color=INK2, ha='center', zorder=3)

    # Four parallel 3D isometric tensor streams inside the Graph Block
    streams = [
        (0.332, 'Self\n$z$', '#2563EB', '#60A5FA', '#1D4ED8'),
        (0.390, '1-hop\n' + r'$\tilde{A}z$', '#0D9488', '#5EEAD4', '#0F766E'),
        (0.448, '2-hop\n' + r'$\tilde{A}^2z$', '#0891B2', '#67E8F9', '#0E7490'),
        (0.506, 'Scale\n' + r'$\mathbf{1}\bar{z}^\top$', '#D97706', '#FCD34D', '#B45309'),
    ]
    for sx, slbl, cf, ct, cs in streams:
        draw_iso_box(axC, sx, 0.45, 0.036, 0.14, 0.010, 0.030, cf, ct, cs, ec=NAVY, lw=0.55, z=4)
        axC.text(sx+0.022, 0.415, slbl, fontsize=5.4, fontweight='bold', color=INK, ha='center', va='top', zorder=5)

    # Concat + SiLU MLP + LayerNorm 3D block
    draw_iso_box(axC, 0.326, 0.21, 0.236, 0.095, 0.010, 0.024, '#0F2C45', '#2A5B84', '#091B2B', ec='#0F2C45', lw=0.6, z=4)
    axC.text(0.444, 0.258, 'Concat [4×128] → 2-Layer SiLU + Drop(0.3) + LN → FFN',
             fontsize=4.95, fontweight='bold', color='white', ha='center', va='center', zorder=5)
    axC.text(0.448, 0.165, 'Global broadcast fixes specimen-wide modulus scale', fontsize=5.2, fontweight='bold', color=AMBER, ha='center', zorder=5)

    axC.annotate('', xy=(0.605, 0.50), xytext=(0.582, 0.50), arrowprops=dict(arrowstyle='->', color=TEAL, lw=1.2, zorder=5))

    # Sub-block 3: Bounded Residual Update
    draw_iso_box(axC, 0.610, 0.43, 0.115, 0.20, 0.014, 0.034, '#1E4E75', '#3B82C4', '#0F2C45', z=4)
    axC.text(0.668, 0.53, 'Zero-Init Head\n' + r'$\mathcal{H}_k(h_{k+1})$' + '\n' + r'$\sigma_k\tanh(\cdot)$', fontsize=5.5, fontweight='bold', color='white', ha='center', va='center', zorder=5)
    axC.add_patch(FancyBboxPatch((0.603, 0.21), 0.142, 0.16, boxstyle='round,pad=0.004,rounding_size=0.015', fc='#EFF6FF', ec=BLUE, lw=0.8, zorder=3))
    axC.text(0.674, 0.29, r'$x_{k+1}=\mathrm{clip}_{1.6}(x_k+\Delta x_k)$' + '\n' + r'$\hat{\theta}_k=\theta_0\odot\exp(Px_k)$',
             fontsize=5.35, fontweight='bold', color=NAVY, ha='center', va='center', zorder=4)
    axC.annotate('', xy=(0.672, 0.375), xytext=(0.672, 0.425), arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.0, zorder=5))

    # Loop-back arrow inside stage container
    axC.plot([0.674, 0.674, 0.298, 0.298], [0.205, 0.085, 0.085, 0.54], color=BLUE, lw=1.1, ls='-', zorder=3)
    axC.annotate('', xy=(0.287, 0.54), xytext=(0.298, 0.54), arrowprops=dict(arrowstyle='->', color=BLUE, lw=1.1, zorder=4))
    axC.text(0.485, 0.102, 'Repeat for k = 0 … 7 (deeply supervised intermediate maps)', fontsize=5.3, fontweight='bold', color=BLUE, ha='center', zorder=4)

    # Right of Stage container: Deep Supervision & 3-Seed Geometric Mean
    axC.annotate('', xy=(0.785, 0.62), xytext=(0.761, 0.62), arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.2))
    axC.annotate('', xy=(0.785, 0.28), xytext=(0.761, 0.28), arrowprops=dict(arrowstyle='->', color=TEAL, lw=1.2))

    axC.add_patch(FancyBboxPatch((0.788, 0.48), 0.200, 0.44, boxstyle='round,pad=0.006,rounding_size=0.018', fc=TEAL_LT, ec=TEAL, lw=0.9))
    axC.text(0.888, 0.87, 'Direct Material Supervision', fontsize=6.2, fontweight='bold', color=TEAL, ha='center')
    axC.text(0.888, 0.74, r'$L = \sum_{k=1}^8 w_k L_m(\hat{\theta}_k,\theta)$' + '\n' + r'$w_k = k / 36$',
             fontsize=5.8, fontweight='bold', color=NAVY, ha='center', va='center')
    axC.text(0.888, 0.57, r'Penalizes $d_E, d_\tau, d_\eta=d_E+d_\tau$' + '\nNo displacement loss\n(avoids mesh-error compensation)',
             fontsize=5.25, color=INK, ha='center', va='center', linespacing=1.3)

    axC.add_patch(FancyBboxPatch((0.788, 0.08), 0.200, 0.34, boxstyle='round,pad=0.006,rounding_size=0.018', fc='white', ec=NAVY, lw=0.85))
    axC.text(0.888, 0.37, '3-Seed Geometric Mean', fontsize=6.2, fontweight='bold', color=NAVY, ha='center')
    axC.text(0.888, 0.22, 'Seeds {11, 23, 37} frozen on val.\nSHA-256 sealed before scoring\n' + r'T3: $A_E=5.99\%$, $A_\eta=11.26\%$',
             fontsize=5.4, color=INK, ha='center', va='center', linespacing=1.35)

    # --- PANEL D: 3D Recovered Maps (Surface 23000) + Key Headline ---
    panel_header(fig, 0.020, 0.190, 0.960, 'D',
                 '3D constitutive field recovery on sealed T3 Surface 23000 (Inclusion, 4 mm, 2 mm band)',
                 'Map-space recovery vs withheld-load verification', NAVY)
    err_E_inc = 100.0 * float(np.mean(np.abs(pred_sugn[0] / truth_inc[0] - 1.0)))
    err_H_inc = 100.0 * float(np.mean(np.abs((pred_sugn[0] * pred_sugn[1]) / (truth_inc[0] * truth_inc[1]) - 1.0)))
    maps_d = [
        (0.024, truth_inc[0], plt.cm.viridis, 28, 72, 'Ground truth $E$'),
        (0.155, pred_sugn[0], plt.cm.viridis, 28, 72, rf'SUGN $\hat{{E}}$ ({err_E_inc:.1f}%)'),
        (0.320, truth_inc[0]*truth_inc[1], plt.cm.magma, 2, 14, r'Ground truth $\eta$'),
        (0.451, pred_sugn[0]*pred_sugn[1], plt.cm.magma, 2, 14, rf'SUGN $\hat{{\eta}}$ ({err_H_inc:.1f}%)'),
    ]
    for xm, vals, cm, lo, hi, ttl in maps_d:
        axm = fig.add_axes([xm, 0.036, 0.120, 0.132], frameon=False)
        x0, x1, y0, y1 = draw_3d_surface(axm, z23, vals, cm, lo, hi, azim=-36, elev=36, thickness=2.6, edge_alpha=0.25)
        axm.set(xlim=(x0-1.0, x1+1.0), ylim=(y0-0.8, y1+0.8), aspect='equal'); axm.axis('off')
        axm.set_title(ttl, fontsize=6.4, fontweight='bold', color=INK, pad=1)

    caxE = fig.add_axes([0.055, 0.024, 0.185, 0.010])
    cbE = fig.colorbar(plt.cm.ScalarMappable(mcolors.Normalize(28, 72), plt.cm.viridis), cax=caxE, orientation='horizontal')
    cbE.set_ticks([30, 50, 70]); cbE.ax.tick_params(labelsize=5.4, length=1.8, pad=1); cbE.set_label('$E$ (kPa)', fontsize=5.6, labelpad=1)

    caxH = fig.add_axes([0.352, 0.024, 0.185, 0.010])
    cbH = fig.colorbar(plt.cm.ScalarMappable(mcolors.Normalize(2, 14), plt.cm.magma), cax=caxH, orientation='horizontal')
    cbH.set_ticks([2, 8, 14]); cbH.ax.tick_params(labelsize=5.4, length=1.8, pad=1); cbH.set_label(r'$\eta$ (kPa·s)', fontsize=5.6, labelpad=1)

    # Right summary box in Panel D
    axDs = fig.add_axes([0.590, 0.024, 0.388, 0.155], frameon=False)
    axDs.set(xlim=(0, 1), ylim=(0, 1)); axDs.axis('off')
    axDs.add_patch(FancyBboxPatch((0, 0.02), 1.0, 0.96, boxstyle='round,pad=0.008,rounding_size=0.03', fc='white', ec=TEAL, lw=0.85))
    axDs.text(0.04, 0.88, 'Sealed Round-3 Benchmark Takeaways (40 surfaces, 960 conditions)', fontsize=6.4, fontweight='bold', color=NAVY)
    axDs.text(0.04, 0.72,
              '1. Beats all 17 primary comparators on paired (' + r'$A_E, A_\eta$' + '): 5.99% / 11.26%\n'
              '   vs Wide graph (6.33/11.76%), FNO-192 (6.30/11.65%), TFNO-192 (6.31/11.64%).\n'
              '2. Scale token drives accuracy (+0.0172 val penalty if removed); omitting GN solves\n'
              '   (SUGN-lite: 6.00/11.24%) preserves blind accuracy with 9.9× batch GPU speedup.\n'
              '3. Withheld-load response $D$ compresses learned methods to 17.17–17.41%,\n'
              '   confirming that response fit is a weak proxy for constitutive map fidelity.',
              fontsize=5.55, color=INK, va='top', linespacing=1.35)

    save_fig(fig, 'fig1_framework')


# =============================================================================
# FIGURE 2: 3D Benchmark Geometry, Supports, Loading & T3 Operator Diagnostics
# =============================================================================
def build_fig2():
    z23, thick = load_geom(23000, 3)  # 8 mm thickness for dramatic 3D side walls
    z_pos = -z23
    truth_vor, _ = load_truth('023000_2_3')
    E_vor = truth_vor[0]

    # Compute T3 operator Kronecker diagnostics directly on all 960 T3 obs files
    S_vec = np.concatenate([np.full(72, 0.48), np.full(72, 0.65)])
    S_mat = np.diag(S_vec)
    ai, bi = np.triu_indices(144)
    kron_res, rhos = [], []
    eigs_base, eigs_band = [], []
    df_meas = {a: [] for a in (0.12, 0.6, 3.0, 15.0)}
    for i in range(23000, 23040):
        for f_idx in range(6):
            for cell in range(4):
                fp = CACHE / 'obs' / f'{i:06d}_{f_idx}_{cell}.npz'
                o = np.load(fp)
                Q = np.zeros((144, 144)); Q[ai, bi] = Q[bi, ai] = o['Q']
                HS = S_mat @ Q @ S_mat
                R = np.stack([HS[:72,:72].ravel(), HS[:72,72:].ravel(), HS[72:,:72].ravel(), HS[72:,72:].ravel()], axis=0)
                U, sv, _ = np.linalg.svd(R, full_matrices=False)
                kron_res.append(100.0 * np.sqrt(np.sum(sv[1:]**2)) / np.sqrt(np.sum(sv**2)))
                A2 = U[:, 0].reshape(2, 2)
                if A2[0, 0] < 0: A2 = -A2
                rhos.append(A2[0, 1] / np.sqrt(A2[0, 0] * A2[1, 1]))
                w = np.linalg.eigvalsh(HS)[::-1]
                if cell < 2:
                    eigs_base.append(w)
                else:
                    eigs_band.append(w)
                for alpha in df_meas:
                    df_meas[alpha].append(float(np.sum(w / (w + alpha))))

    eigs_base = np.array(eigs_base)
    eigs_band = np.array(eigs_band)
    med_kron = float(np.median(kron_res))
    p95_kron = float(np.percentile(kron_res, 95))
    med_rho = float(np.median(rhos))

    fig = plt.figure(figsize=(9.2, 5.2), facecolor='white')

    # --- (a) 3D Specimen with Oblique Contact Loads ---
    axA = fig.add_axes([0.01, 0.44, 0.37, 0.50]); axA.set_aspect('equal'); axA.axis('off')
    fig.text(0.015, 0.968, '(a) 3D curved specimen & oblique contacts', fontsize=7.9, fontweight='bold', color=NAVY)
    n = 13; g = np.linspace(-12, 12, n); X, Y = np.meshgrid(g, g)
    az, el = np.deg2rad(-56), np.deg2rad(30)
    rv = np.array([-np.sin(az), np.cos(az), 0])
    dv = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
    uv = np.cross(dv, rv)
    proj = lambda P: np.stack([np.asarray(P) @ rv, np.asarray(P) @ uv], -1)
    light = np.array([0.25, -0.35, 0.9]); light /= np.linalg.norm(light)
    ecmap = mcolors.LinearSegmentedColormap.from_list('E', ['#EBF4FF', '#93C5FD', '#3B82F6', '#1D4ED8', '#0F2C45'])
    enorm = mcolors.Normalize(26, 72)

    def patch_of(p):
        c = np.clip(((p + 12) // 4).astype(int), 0, 5); f = (p + 12) / 4 - c
        return 2 * (6 * c[:, 1] + c[:, 0]) + (f[:, 1] > f[:, 0]).astype(int)

    polys, cols, depth = [], [], []
    def addp(P, e, sh):
        P = np.asarray(P, float)
        c = np.array(ecmap(enorm(e))[:3]) * sh + (1 - sh) * np.array([0.22, 0.24, 0.28])
        polys.append(proj(P)); cols.append(c); depth.append((P @ dv).mean())

    for i in range(n - 1):
        for j in range(n - 1):
            q = [(i,j),(i,j+1),(i+1,j+1),(i+1,j)]
            for t in ((0,1,2),(0,2,3)):
                P = np.array([[X[q[k]], Y[q[k]], z_pos[q[k]]] for k in t])
                m = P[:, :2].mean(0)
                nn = np.cross(P[1]-P[0], P[2]-P[0]); nn /= np.linalg.norm(nn)
                addp(P, E_vor[patch_of(m[None])[0]], 0.78 + 0.22 * np.clip(nn @ light, 0, 1))
    for side in ('y', 'x'):
        for j in range(n - 1):
            for k in range(4):
                a, b = ((0, j), (0, j+1)) if side == 'y' else ((j, n-1), (j+1, n-1))
                inn = np.array([0, 1e-3]) if side == 'y' else np.array([-1e-3, 0])
                A = np.array([X[a], Y[a], z_pos[a]]); B = np.array([X[b], Y[b], z_pos[b]])
                lo, hi = np.array([0,0,thick*k/4]), np.array([0,0,thick*(k+1)/4])
                addp([A-lo, B-lo, B-hi, A-hi], E_vor[patch_of(((A+B)/2)[None,:2]+inn)[0]], 0.70 if side=='y' else 0.58)
    ord_i = np.argsort(depth)
    axA.add_collection(PolyCollection([polys[i] for i in ord_i], facecolors=[cols[i] for i in ord_i],
                                      edgecolors=(1,1,1,0.42), linewidths=0.25))
    zi = lambda p: float(np.interp(p[0], g, [np.interp(p[1], g, z_pos[:, k]) for k in range(n)]))
    cent = np.array([[-5.76,-5.52],[5.64,-6.12],[-5.16,6.12],[5.88,5.28],[0.24,-1.08],[-3.36,0.96]])
    dirs = np.array([[.4,.1,1],[-.25,.5,1],[.3,-.4,1],[-.5,-.15,1],[.65,-.45,1],[-.65,.36,1]])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    peaks = np.array([35, 43, 40, 37, 45, 39.])
    for k in range(6):
        p = np.r_[cent[k], zi(cent[k])]; v = dirs[k] * [1, 1, -1]; L = 5.4 * peaks[k] / 40
        tip, tail = proj(p), proj(p - L * v); held = k >= 4
        col_a = TERRA if held else NAVY
        axA.add_patch(FancyArrowPatch(tail, tip, arrowstyle='-|>', mutation_scale=7.5, lw=1.35, color=col_a, zorder=6))
        off = {4: [-0.8, 0.2], 5: [0.8, 0.5]}.get(k, [0, 0.65])
        axA.text(*(tail + off), f'$f_{k+1}$', ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=col_a,
                 path_effects=[pe.withStroke(linewidth=1.8, foreground='white')], zorder=7)
    xy0 = np.concatenate(polys)
    axA.set(xlim=(xy0[:,0].min()-1.2, xy0[:,0].max()+1.2), ylim=(xy0[:,1].min()-2.2, xy0[:,1].max()+4.8))
    a_pt, b_pt = proj([-12,-12,z_pos[0,0]-thick-1.2]), proj([12,-12,z_pos[0,-1]-thick-1.2])
    axA.annotate('', a_pt, b_pt, arrowprops=dict(arrowstyle='<->', lw=0.75, color=INK2))
    axA.text(*((a_pt+b_pt)/2 + [-0.5,-0.8]), '24 mm (72 patches)', ha='center', va='top', fontsize=6.6, color=INK2,
             rotation=np.degrees(np.arctan2(*(b_pt-a_pt)[::-1])))
    cax = fig.add_axes([0.035, 0.875, 0.125, 0.016])
    cb = fig.colorbar(plt.cm.ScalarMappable(enorm, ecmap), cax=cax, orientation='horizontal')
    cb.set_ticks([30, 50, 70]); cb.ax.tick_params(labelsize=6.0, length=2, pad=1); cax.set_title('$E$ (kPa)', fontsize=6.5, pad=2)

    # --- (b) Supports & Mesh Diagonals ---
    fig.text(0.398, 0.968, '(b) Supports & mesh-orientation split', fontsize=7.9, fontweight='bold', color=NAVY)
    ij = np.abs(np.stack([X, Y])).max(0)
    for q, (nm, mask, col_s, cnt) in enumerate([('Base clamp', ij < 99, NAVY_MID, '169 fixed nodes'),
                                                ('2 mm band', ij >= 10 - 1e-9, TEAL, '88 fixed nodes')]):
        ax = fig.add_axes([0.405 + 0.145*q, 0.72, 0.118, 0.195]); ax.set_aspect('equal'); ax.axis('off')
        ax.add_patch(Rectangle((-12,-12), 24, 24, fc='#F1F5F9', ec=SLATE, lw=0.6))
        if q == 0:
            ax.add_patch(Rectangle((-12,-12), 24, 24, fc=col_s, alpha=0.18, ec='none'))
        else:
            for Rr in ((-12,-12,24,2),(-12,10,24,2),(-12,-10,2,20),(10,-10,2,20)):
                ax.add_patch(Rectangle(Rr[:2], *Rr[2:], fc=col_s, alpha=0.28, ec='none'))
        ax.plot(X[~mask], Y[~mask], '.', ms=1.8, color='#94A3B8')
        ax.plot(X[mask], Y[mask], '.', ms=3.2, color=col_s)
        ax.set(xlim=(-13,13), ylim=(-13,13)); ax.set_title(nm, fontsize=7.2, fontweight='bold', color=INK, pad=2)
        ax.text(0, -14.2, cnt, ha='center', va='top', fontsize=6.3, color=INK2)

    for q, (nm, flip, col_m) in enumerate([(r'$\mathcal{T}_M$ (data gen.)', True, TERRA),
                                           (r'$\mathcal{T}_S$ (estimators)', False, BLUE)]):
        ax = fig.add_axes([0.405 + 0.145*q, 0.48, 0.118, 0.175]); ax.set_aspect('equal'); ax.axis('off')
        L = [[(i,0),(i,4)] for i in range(5)] + [[(0,i),(4,i)] for i in range(5)]
        L += [[(i,j+1),(i+1,j)] if flip else [(i,j),(i+1,j+1)] for i in range(4) for j in range(4)]
        ax.add_collection(LineCollection(L, colors=col_m, linewidths=0.75))
        ii, jj = np.meshgrid(range(5), range(5)); ax.plot(ii.ravel(), jj.ravel(), '.', ms=2.5, color=INK)
        ax.set(xlim=(-0.2,4.2), ylim=(-0.2,4.2)); ax.set_title(nm, fontsize=6.9, fontweight='bold', color=col_m, pad=2)
    fig.text(0.535, 0.46, 'Mirrored vs. standard P1 diagonals + elementwise truth', ha='center', fontsize=6.3, color=INK2)

    # --- (c) Force Histories & Readout Schedule ---
    fig.text(0.710, 0.968, '(c) Loading & readout schedule', fontsize=7.9, fontweight='bold', color=NAVY)
    axC = fig.add_axes([0.725, 0.54, 0.255, 0.36])
    for f in (35, 43, 40, 37):
        axC.plot([0, 0, 0.75], [0, f, f], color=NAVY_MID, lw=1.0, alpha=0.65)
    for s in (0.05, 0.15, 0.35, 0.75):
        axC.plot([s], [0], marker='^', ms=4.5, color=TEAL, clip_on=False, zorder=6)
    sw = np.array([0, .1, .35, .65, .85, 1.1]); lv = 45 * np.array([.55, 1, 0, .7, 0])
    axC.step(np.r_[0, sw], np.r_[0, lv, 0], where='post', color=PURPLE, lw=1.25, ls='--')
    axC.plot(0.05*np.array([0,3,5,9,11,16,19,22]), 39*np.array([0,1,1,0,0,.6,0,0]), color=TERRA, lw=1.35)
    axC.set(xlim=(0, 1.12), ylim=(0, 50), xlabel='Time (s)', ylabel='Peak contact force (mN)')
    axC.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); axC.spines[['top','right']].set_visible(False)
    axC.grid(axis='y', color='#E2E8F0', lw=0.5)
    hd = [Line2D([],[],color=NAVY_MID,lw=1.1), Line2D([],[],marker='^',color=TEAL,lw=0,ms=4.5),
          Line2D([],[],color=PURPLE,lw=1.25,ls='--'), Line2D([],[],color=TERRA,lw=1.35)]
    axC.legend(hd, ['Cal. $f_1$–$f_4$', 'Readouts', 'Withheld $f_5$', 'Withheld $f_6$'],
               loc='upper right', frameon=True, facecolor='white', edgecolor=BORDER, fontsize=5.8, handlelength=1.4)

    # --- (d) T3 Operator Spectral & Kronecker Structure (Real T3 960 operators) ---
    fig.text(0.015, 0.395, '(d) Prior-whitened Hessian $SQS$ spectrum across all 960 T3 operators', fontsize=8.2, fontweight='bold', color=NAVY)
    axD1 = fig.add_axes([0.070, 0.085, 0.385, 0.275])
    idx_k = np.arange(1, 145)
    for arr, col_e, lbl_e in [(eigs_band, TEAL, '2 mm band (n=480)'), (eigs_base, NAVY_MID, 'Base clamp (n=480)')]:
        med = np.median(arr, axis=0)
        q25, q75 = np.percentile(arr, [25, 75], axis=0)
        axD1.semilogy(idx_k, med, color=col_e, lw=1.6, label=lbl_e)
        axD1.fill_between(idx_k, q25, q75, color=col_e, alpha=0.18)
    for al in (0.12, 0.6, 3.0, 15.0):
        axD1.axhline(al, color=SLATE, lw=0.6, ls=':', alpha=0.75)
        axD1.text(143, al*1.12, rf'$\alpha={al:g}$', fontsize=5.8, color=SLATE, ha='right')
    axD1.set(xlim=(1, 144), ylim=(1e-4, 1e2), xlabel='Eigenmode index $k$', ylabel=r'Eigenvalue $\lambda_k(SQS)$')
    axD1.legend(loc='lower left', frameon=True, facecolor='white', edgecolor=BORDER, fontsize=6.4)
    axD1.grid(True, which='major', color='#E2E8F0', lw=0.5); axD1.spines[['top','right']].set_visible(False)

    # --- (e) Nearest-Kronecker Diagnostic Histogram on T3 ---
    fig.text(0.508, 0.395, '(e) Kronecker fidelity on T3', fontsize=7.9, fontweight='bold', color=NAVY)
    axD2 = fig.add_axes([0.545, 0.085, 0.210, 0.275])
    axD2.hist(kron_res, bins=26, color=BLUE, alpha=0.75, edgecolor='white', lw=0.4)
    axD2.axvline(med_kron, color=TERRA, lw=1.4, ls='--')
    axD2.text(med_kron + 0.06, axD2.get_ylim()[1]*0.82, f'Median\n{med_kron:.2f}%\n(p95: {p95_kron:.2f}%)',
              fontsize=6.2, fontweight='bold', color=TERRA)
    axD2.set(xlabel='Kronecker rel. residual (%)', ylabel='Count (T3 cases)')
    axD2.spines[['top','right']].set_visible(False); axD2.grid(axis='y', color='#E2E8F0', lw=0.5)

    # --- (f) Effective degrees of freedom across Tikhonov ladder ---
    fig.text(0.785, 0.395, '(f) Effective DoF ladder', fontsize=7.9, fontweight='bold', color=NAVY)
    axD3 = fig.add_axes([0.818, 0.085, 0.165, 0.275])
    alphas = [0.12, 0.6, 3.0, 15.0]
    means_df = [np.mean(df_meas[a]) for a in alphas]
    bars = axD3.bar([str(a) for a in alphas], means_df, color=['#0D3B56','#007268','#2563EB','#64748B'], width=0.58)
    for b, val in zip(bars, means_df):
        axD3.text(b.get_x()+b.get_width()/2, val+1.8, f'{val:.1f}', ha='center', fontsize=6.4, fontweight='bold', color=INK)
    axD3.set(ylim=(0, 86), xlabel=r'Tikhonov $\alpha$', ylabel=r'Effective DoF $\mathrm{df}(\alpha)$')
    axD3.set_title(rf'Temporal $\rho={med_rho:.4f}$', fontsize=6.8, fontweight='bold', color=TEAL, pad=4)
    axD3.spines[['top','right']].set_visible(False); axD3.grid(axis='y', color='#E2E8F0', lw=0.5)

    save_fig(fig, 'fig2_setup_operator')


if __name__ == '__main__':
    build_fig1()
    build_fig2()
