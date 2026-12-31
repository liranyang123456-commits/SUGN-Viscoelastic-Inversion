"""Build publication-grade Fig 1 (minimal-text visual SUGN framework) and Fig 2 (3D setup & T3 operator diagnostics).
All geometry, stereo renders, sensor traces, creep fields, operator spectra, and map errors come from sealed T3 artifacts.
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch, Rectangle, Circle
from matplotlib.lines import Line2D
from PIL import Image

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
NM = ROOT.parent / 'new_model'
EV3 = NM / 'eval3'
CACHE = NM / 'work' / 'cache'
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)

# Add simulator modules for exact procedural stereo endoscopic rendering
for p in (REPO / 'media_v3' / 'core' / 'image', REPO / 'media_v6',
          REPO / 'media_v7', REPO / 'media_v8' / 'field', REPO / 'media_v13' / 'mixture'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import create as sim_create
import imaging as sim_img

# Restrained Nature/CMAME scientific palette (clean white canvas, no rainbow/tinted clutter)
NAVY = '#14293E'
STEEL = '#2B5B84'
TEAL = '#007268'
CORAL = '#D94826'
SLATE = '#64748B'
INK = '#111827'
INK2 = '#475569'
RULE = '#CBD5E1'
LIGHT = '#F1F5F9'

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


def interior_edges(tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.triu_indices(len(tri), 1)
    sh = (tri[a, :, None] == tri[b, None, :]).sum((1, 2))
    return a[sh == 2], b[sh == 2]


TRI = build_72_triangles()
EDGE_L, EDGE_R = interior_edges(TRI)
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
    with np.load(CACHE / 'geom' / f'{surf:06d}_{cell}.npz', allow_pickle=False) as d:
        return d['z'].copy().astype(float), float(d['h'])


def tint_endoscope(gray: np.ndarray, glare: bool = False) -> np.ndarray:
    """Convert simulated grayscale tissue frame to realistic endoscopic mucosa RGB preserving texture."""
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
        spec = (0.28 * g1 + 0.48 * g2) * mask
        rgb = np.clip(rgb + spec[..., None], 0.0, 1.0)
    return rgb


def render_t3_stereo(surf: int, key: str, k_obs: int, glare_right: bool = True):
    """Render exact simulated left/right endoscopic frames and aligned pixel markers for sealed T3 case."""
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
    # Exact pixel coordinates of rest and deformed 49 markers in camera frame
    q_rest = x49 @ A.T + t
    uvL0 = sim_img.proj(q_rest, 0)
    uvL = obs['uv'][k_obs, :, :2] * 540.0 + sim_img.CP
    uvR = obs['uv'][k_obs, :, 2:] * 540.0 + sim_img.CP
    return tint_endoscope(imL, False), tint_endoscope(imR, glare_right), uvL0, uvL, uvR, disp, x49


def iso_project(pts3d: np.ndarray, azim_deg: float = -38.0, elev_deg: float = 33.0):
    az, el = np.deg2rad(azim_deg), np.deg2rad(elev_deg)
    ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
    x, y, z = pts3d[..., 0], pts3d[..., 1], pts3d[..., 2]
    xr = ca * x - sa * y
    yr = sa * x + ca * y
    return np.stack([xr, -se * yr + ce * z], axis=-1), ce * yr + se * z


def shade_phong(base_rgb, normal: np.ndarray, light_dir: np.ndarray,
                ambient=0.58, diffuse=0.36, spec=0.10):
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
                    azim=-36.0, elev=34.0, thickness=2.8, edge_alpha=0.22,
                    skirt_color='#8C5863', contour_mask=None, contour_color='white',
                    contour_lw=1.35, z_offset=None, disp49=None, disp_scale=1.0):
    g7 = np.linspace(-12, 12, 7)
    X7, Y7 = np.meshgrid(g7, g7)
    Z7 = -z13[::2, ::2] * 1.40
    if disp49 is not None:
        X7 = X7 + disp49[:, 0].reshape(7, 7) * disp_scale
        Y7 = Y7 + disp49[:, 1].reshape(7, 7) * disp_scale
        Z7 = Z7 - disp49[:, 2].reshape(7, 7) * disp_scale
    if z_offset is not None:
        Z7 = Z7 + z_offset
    pts = np.stack([X7.ravel(), Y7.ravel(), Z7.ravel()], axis=-1)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    light = np.array([-0.42, -0.50, 0.85])

    for chain, ndir in [([0, 1, 2, 3, 4, 5, 6], np.array([0., -1., 0.])),
                        ([6, 13, 20, 27, 34, 41, 48], np.array([1., 0., 0.]))]:
        for i in range(len(chain) - 1):
            p0, p1 = pts[chain[i]], pts[chain[i + 1]]
            q3 = np.array([[p0[0], p0[1], p0[2] - thickness], [p1[0], p1[1], p1[2] - thickness], p1, p0])
            p2, _ = iso_project(q3, azim, elev)
            col = shade_phong(mcolors.to_rgb(skirt_color), ndir, light, 0.48, 0.38, 0.03)
            ax.add_patch(Polygon(p2, closed=True, fc=col, ec='#5B343E', lw=0.30, zorder=2))

    polys = []
    for k, tidx in enumerate(TRI):
        p3 = pts[tidx]
        n = np.cross(p3[1] - p3[0], p3[2] - p3[0])
        col = shade_phong(cmap(norm(vals72[k])), n, light)
        p2, dep = iso_project(p3, azim, elev)
        polys.append((float(dep.mean()), p2, col))
    polys.sort(key=lambda item: item[0])
    pc = PolyCollection([x[1] for x in polys], facecolors=[x[2] for x in polys],
                        edgecolors=(1, 1, 1, edge_alpha), linewidths=0.30, zorder=4)
    ax.add_collection(pc)

    if contour_mask is not None:
        segs = []
        for a, b in zip(EDGE_L[contour_mask], EDGE_R[contour_mask]):
            shared = np.intersect1d(TRI[a], TRI[b])
            if len(shared) == 2:
                p2, _ = iso_project(pts[shared], azim, elev)
                segs.append(p2)
        if segs:
            ax.add_collection(LineCollection(segs, colors=contour_color, linewidths=contour_lw,
                                             capstyle='round', zorder=6))

    all_p2 = np.concatenate([x[1] for x in polys], axis=0)
    return (float(all_p2[:, 0].min()), float(all_p2[:, 0].max()),
            float(all_p2[:, 1].min()), float(all_p2[:, 1].max()), pts)


def draw_iso_box(ax, x, y, w, h, dx, dy, fc_f, fc_t, fc_s, ec=NAVY, lw=0.65, z=4):
    front = Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], closed=True, fc=fc_f, ec=ec, lw=lw, zorder=z)
    top = Polygon([(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)], closed=True, fc=fc_t, ec=ec, lw=lw, zorder=z)
    side = Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)], closed=True, fc=fc_s, ec=ec, lw=lw, zorder=z)
    ax.add_patch(side); ax.add_patch(top); ax.add_patch(front)


def section_title(bg, x, y, badge, title, right_note='', color=NAVY):
    bw = 0.020
    bg.add_patch(FancyBboxPatch((x, y - 0.011), bw, 0.025, boxstyle='round,pad=0.001,rounding_size=0.004',
                                fc=color, ec='none', zorder=5))
    bg.text(x + bw * 0.5, y + 0.0015, badge, color='white', fontsize=7.6, fontweight='bold', ha='center', va='center', zorder=6)
    bg.text(x + bw + 0.008, y + 0.0015, title, color=INK, fontsize=8.2, fontweight='bold', ha='left', va='center', zorder=6)
    if right_note:
        bg.text(right_note[0], y + 0.0015, right_note[1], color=INK2, fontsize=6.4, ha='right', va='center', zorder=6)


def draw_graph_glyph(ax, cx, cy, r, mode):
    """Draw minimal node-link icon explaining Self / 1-hop / 2-hop / Global scale pooling."""
    pts = {
        'c': (cx, cy),
        'n1': (cx - r * 0.85, cy + r * 0.45), 'n2': (cx + r * 0.85, cy + r * 0.45), 'n3': (cx, cy - r * 0.90),
        'm1': (cx - r * 1.45, cy - r * 0.15), 'm2': (cx + r * 1.45, cy - r * 0.15),
        'm3': (cx, cy + r * 1.15), 'm4': (cx - r * 0.72, cy - r * 1.25), 'm5': (cx + r * 0.72, cy - r * 1.25),
    }
    if mode == 'self':
        ax.scatter([cx], [cy], s=26, color=STEEL, ec='white', lw=0.6, zorder=6)
    elif mode == 'hop1':
        for k in ('n1', 'n2', 'n3'):
            ax.plot([cx, pts[k][0]], [cy, pts[k][1]], color=TEAL, lw=0.95, zorder=5)
            ax.scatter([pts[k][0]], [pts[k][1]], s=14, color='#7AC4BC', ec=TEAL, lw=0.5, zorder=6)
        ax.scatter([cx], [cy], s=26, color=TEAL, ec='white', lw=0.6, zorder=7)
    elif mode == 'hop2':
        for a, b in [('c','n1'),('c','n2'),('c','n3'),('n1','m1'),('n2','m2'),('n1','m3'),('n2','m3'),('n3','m4'),('n3','m5')]:
            ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=NAVY, lw=0.75, alpha=0.75, zorder=5)
        for k in ('m1','m2','m3','m4','m5'):
            ax.scatter([pts[k][0]], [pts[k][1]], s=9, color='#CBD5E1', ec=NAVY, lw=0.45, zorder=6)
        for k in ('n1','n2','n3'):
            ax.scatter([pts[k][0]], [pts[k][1]], s=12, color=STEEL, ec='white', lw=0.4, zorder=6)
        ax.scatter([cx], [cy], s=24, color=NAVY, ec='white', lw=0.6, zorder=7)
    elif mode == 'global':
        angles = np.linspace(0, 2 * np.pi, 7, endpoint=False)
        for ang in angles:
            px, py = cx + r * 1.18 * np.cos(ang), cy + r * 1.05 * np.sin(ang)
            ax.plot([cx, px], [cy, py], color=CORAL, lw=0.75, alpha=0.75, zorder=5)
            ax.scatter([px], [py], s=9, color='#F7B7A8', ec=CORAL, lw=0.45, zorder=6)
        ax.scatter([cx], [cy], s=30, color=CORAL, ec='white', lw=0.7, zorder=7)


def save_fig(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=300, bbox_inches='tight', pad_inches=0.04, facecolor='white')
    plt.close(fig)
    print('Saved', name)


def compute_coarse_tik(surf_key: str) -> np.ndarray:
    obs = np.load(CACHE / 'obs' / f'{surf_key}.npz', allow_pickle=False)
    S_inv2 = np.diag(1.0 / np.r_[np.full(72, 0.48), np.full(72, 0.65)] ** 2)
    ai, bi = np.triu_indices(144)
    Q = np.zeros((144, 144)); Q[ai, bi] = Q[bi, ai] = obs['Q']
    xb = np.r_[np.log(obs['theta'][0] / 45.0), np.log(obs['theta'][1] / 0.15)]
    x0 = np.linalg.solve(Q + 0.6 * S_inv2, Q @ xb + obs['q'])
    return np.stack([45.0 * np.exp(x0[:72]), 0.15 * np.exp(x0[72:])])


def build_fig1():
    key = '023000_0_2'
    z23, _ = load_geom(23000, 2)
    truth_inc, lab_inc = load_truth(key)
    true_edge_mask = lab_inc[EDGE_L] != lab_inc[EDGE_R]
    coarse_th = compute_coarse_tik(key)
    with np.load(PRED_PATH, allow_pickle=False) as zp:
        pred_sugn = zp['kugn'][SEAL['cases'].index(key)]
    rig = np.load(CACHE / 'rig' / '023000.npz', allow_pickle=False)
    imu = rig['imu'][3]  # f4 gyro stream (151, 6)
    imL, imR, uvL0, uvL, uvR, disp_k13, _ = render_t3_stereo(23000, key, 13, glare_right=True)

    fig = plt.figure(figsize=(9.8, 5.75), facecolor='white')
    bg = fig.add_axes([0, 0, 1, 1], frameon=False)
    bg.set(xlim=(0, 1), ylim=(0, 1)); bg.axis('off')

    # Clean hairline structural dividers only (no tinted cards)
    bg.plot([0.012, 0.988], [0.495, 0.495], color=RULE, lw=0.9, zorder=1)
    bg.plot([0.358, 0.358], [0.515, 0.975], color=RULE, lw=0.75, zorder=1)
    bg.plot([0.742, 0.742], [0.515, 0.975], color=RULE, lw=0.75, zorder=1)
    bg.plot([0.525, 0.525], [0.025, 0.475], color=RULE, lw=0.75, zorder=1)

    # --- A: Clinical 3D Laparoscopic Palpation Scene ---
    section_title(bg, 0.012, 0.962, 'A', 'Palpation scene', '', NAVY)
    axA = fig.add_axes([0.012, 0.520, 0.336, 0.415], frameon=False)
    img = np.asarray(Image.open(ROOT / 'assets' / 'scene_laparoscopy_3d.png').convert('RGB'))
    hs, ws, _ = img.shape
    crop = img[int(0.03 * hs):int(0.95 * hs), int(0.02 * ws):int(0.97 * ws)]
    axA.imshow(crop); axA.set(xlim=(0, crop.shape[1]), ylim=(crop.shape[0], 0)); axA.axis('off')
    cw, ch = crop.shape[1], crop.shape[0]
    pk = dict(boxstyle='round,pad=0.18', fc='white', ec=NAVY, lw=0.65, alpha=0.94)
    axA.annotate('200 Hz IMU', xy=(0.24*cw, 0.16*ch), xytext=(0.48*cw, 0.09*ch),
                 fontsize=6.4, fontweight='bold', color=NAVY, ha='center', va='center', bbox=pk,
                 arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.9))
    axA.annotate('Stereo scope', xy=(0.30*cw, 0.44*ch), xytext=(0.18*cw, 0.79*ch),
                 fontsize=6.2, fontweight='bold', color=STEEL, ha='center', va='center',
                 bbox=dict(boxstyle='round,pad=0.16', fc='white', ec=STEEL, lw=0.6, alpha=0.94),
                 arrowprops=dict(arrowstyle='->', color=STEEL, lw=0.85))
    axA.annotate('Probe $f_1$–$f_4$', xy=(0.66*cw, 0.56*ch), xytext=(0.82*cw, 0.17*ch),
                 fontsize=6.2, fontweight='bold', color=CORAL, ha='center', va='center',
                 bbox=dict(boxstyle='round,pad=0.16', fc='white', ec=CORAL, lw=0.65, alpha=0.94),
                 arrowprops=dict(arrowstyle='->', color=CORAL, lw=0.85))
    axA.annotate('Subsurface\nlesion', xy=(0.56*cw, 0.73*ch), xytext=(0.80*cw, 0.87*ch),
                 fontsize=6.2, fontweight='bold', color=TEAL, ha='center', va='center',
                 bbox=dict(boxstyle='round,pad=0.16', fc='white', ec=TEAL, lw=0.65, alpha=0.94),
                 arrowprops=dict(arrowstyle='->', color=TEAL, lw=0.85))

    # --- B: Rendered Stereo Endoscopic Pair + 200 Hz Gyro ---
    section_title(bg, 0.369, 0.962, 'B', 'Stereo endoscopy & IMU', (0.732, '512×448 · 20/200 Hz'), TEAL)
    for idx_e, (im_e, uv_e, lbl_e, draw_flow) in enumerate([
        (imL, uvL, 'Left eye + flow (×18)', True),
        (imR, uvR, 'Right eye (+glare)', False),
    ]):
        axE = fig.add_axes([0.369 + idx_e * 0.184, 0.678, 0.174, 0.246], frameon=False)
        axE.imshow(im_e)
        axE.scatter(uv_e[:, 0], uv_e[:, 1], s=9, fc='none', ec='white', lw=0.75, alpha=0.92, zorder=4)
        if draw_flow:
            dpx = (uvL - uvL0) * 18.0
            axE.quiver(uvL0[:, 0], uvL0[:, 1], dpx[:, 0], dpx[:, 1], angles='xy', scale_units='xy',
                       scale=1.0, color='#FDE047', width=0.0085, headwidth=3.6, headlength=4.0, zorder=5)
        axE.set(xlim=(25, 487), ylim=(422, 26)); axE.axis('off')
        axE.set_title(lbl_e, fontsize=6.6, fontweight='bold', color=INK, pad=2)
        for sp in axE.spines.values():
            sp.set_visible(True); sp.set_color(RULE); sp.set_linewidth(0.7)

    axG = fig.add_axes([0.402, 0.542, 0.320, 0.106])
    t_ms = np.linspace(0, 750, len(imu))
    axG.plot(t_ms, np.rad2deg(imu[:, 3]), color=NAVY, lw=1.15, label=r'$\omega_x$')
    axG.plot(t_ms, np.rad2deg(imu[:, 4]), color=TEAL, lw=1.15, label=r'$\omega_y$')
    axG.plot(t_ms, np.rad2deg(imu[:, 5]), color=CORAL, lw=1.15, label=r'$\omega_z$')
    for s in (50, 150, 350, 750):
        axG.axvline(s, color=SLATE, lw=0.55, ls=':', alpha=0.65)
    axG.set(xlim=(0, 750), xticks=[50, 150, 350, 750])
    axG.set_xticklabels(['50', '150', '350', '750 ms'], fontsize=6.0)
    axG.set_ylabel('Gyro (°/s)', fontsize=6.1, labelpad=2)
    axG.tick_params(labelsize=5.9, length=2)
    axG.legend(loc='upper right', frameon=False, ncol=3, fontsize=5.8, handlelength=1.0, columnspacing=0.6)
    axG.grid(axis='y', color=LIGHT, lw=0.6)
    axG.spines[['top', 'right']].set_visible(False)
    bg.text(0.550, 0.655, '200 Hz gyro · 49 tracked markers', fontsize=6.0, color=INK2, ha='center', fontweight='bold')

    # --- C: 3D Creep Deformation & 72-Patch Dual Graph ---
    section_title(bg, 0.753, 0.962, 'C', '3D creep & patch graph', '', STEEL)
    axC3 = fig.add_axes([0.756, 0.680, 0.220, 0.245], frameon=False)
    mag_k13 = np.linalg.norm(disp_k13, axis=-1)
    mag_tri = mag_k13[TRI].mean(axis=1)
    x0, x1, y0, y1, pts_d = draw_3d_surface(
        axC3, z23, mag_tri, plt.cm.YlOrRd, 0.0, 0.145, azim=-36, elev=34,
        thickness=2.6, edge_alpha=0.28, skirt_color='#94A3B8', disp49=disp_k13, disp_scale=18.0
    )
    pk_node = int(np.argmax(mag_k13))
    tip_2d, _ = iso_project(pts_d[pk_node], -36, 34)
    axC3.annotate('', xy=tip_2d, xytext=(tip_2d[0] + 2.8, tip_2d[1] + 6.2),
                  arrowprops=dict(arrowstyle='-|>', color=NAVY, lw=1.6, mutation_scale=10), zorder=8)
    axC3.text(tip_2d[0] + 3.2, tip_2d[1] + 5.6, '$f_4$', fontsize=7.2, fontweight='bold', color=NAVY,
              path_effects=[pe.withStroke(linewidth=2.0, foreground='white')], zorder=9)
    axC3.set(xlim=(x0 - 1.2, x1 + 1.8), ylim=(y0 - 0.8, y1 + 5.8), aspect='equal'); axC3.axis('off')
    caxD = fig.add_axes([0.785, 0.666, 0.165, 0.012])
    cbD = fig.colorbar(plt.cm.ScalarMappable(mcolors.Normalize(0, 0.155), plt.cm.YlOrRd), cax=caxD, orientation='horizontal')
    cbD.set_ticks([0, 0.08, 0.15]); cbD.ax.tick_params(labelsize=5.5, length=1.6, pad=1.5)
    cbD.set_label('Creep |u| (mm, ×18)', fontsize=5.8, labelpad=3)

    # Compact 72-patch dual graph directly below 3D creep
    axCg = fig.add_axes([0.770, 0.514, 0.105, 0.118], frameon=False)
    axCg.set(xlim=(-0.06, 1.06), ylim=(-0.06, 1.06), aspect='equal'); axCg.axis('off')
    xg, yg = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 1, 7))
    pg = np.column_stack([xg.ravel(), yg.ravel()]); cents = pg[TRI].mean(1)
    for tidx in TRI:
        axCg.add_patch(Polygon(pg[tidx], closed=True, fc=LIGHT, ec='#CBD5E1', lw=0.45, zorder=1))
    for u, v in zip(EDGE_L, EDGE_R):
        axCg.plot([cents[u, 0], cents[v, 0]], [cents[u, 1], cents[v, 1]], color=STEEL, lw=0.6, alpha=0.65, zorder=2)
    axCg.scatter(cents[:, 0], cents[:, 1], s=7.5, c=TEAL, edgecolors='white', lw=0.25, zorder=3)
    bg.text(0.882, 0.575, '72 patches\n96 edges', fontsize=6.5, fontweight='bold', color=NAVY, va='center', ha='left', linespacing=1.35)

    # --- D: SUGN Minimal-Text Visual Pipeline ---
    section_title(bg, 0.012, 0.462, 'D', 'SUGN: 8-stage refinement', (0.512, '1.88M params'), STEEL)
    axD = fig.add_axes([0.012, 0.026, 0.502, 0.415], frameon=False)
    axD.set(xlim=(0, 1), ylim=(0, 1)); axD.axis('off')

    # Left: Input tensor slab (coarse init + patch graph)
    draw_iso_box(axD, 0.022, 0.40, 0.072, 0.24, 0.022, 0.055, '#E2E8F0', '#F8FAFC', '#CBD5E1', ec=NAVY, lw=0.75, z=4)
    axD.text(0.058, 0.52, '72×20\nPatch\ninputs', fontsize=6.0, fontweight='bold', color=NAVY, ha='center', va='center', zorder=7)
    axD.text(0.064, 0.30, 'Coarse init', fontsize=5.8, color=INK2, ha='center', va='center', zorder=7)
    axD.annotate('', xy=(0.165, 0.52), xytext=(0.122, 0.52), arrowprops=dict(arrowstyle='-|>', color=NAVY, lw=1.2, mutation_scale=10))

    # Center: Clean white rounded stage box (no heavy tint)
    axD.add_patch(FancyBboxPatch((0.172, 0.20), 0.618, 0.68, boxstyle='round,pad=0.008,rounding_size=0.028',
                                 fc='white', ec=STEEL, lw=1.15, zorder=1))
    axD.text(0.481, 0.835, 'Unrolled Stage (×8)', fontsize=7.4, fontweight='bold', color=STEEL, ha='center', va='center')
    axD.plot([0.20, 0.76], [0.79, 0.79], color=RULE, lw=0.7, zorder=2)

    # 4 large node-link message streams
    streams = [
        (0.260, 'self', 'Self', STEEL),
        (0.407, 'hop1', '1-hop', TEAL),
        (0.554, 'hop2', '2-hop', NAVY),
        (0.701, 'global', 'Scale token', CORAL),
    ]
    axD.set_aspect('auto')
    for sx, mode, lbl, col in streams:
        # Subtle circle frame only for the icon (white bg)
        ax_g = fig.add_axes([0.012 + (sx - 0.056) * 0.502, 0.026 + 0.495 * 0.415, 0.112 * 0.502, 0.255 * 0.415], frameon=False)
        ax_g.set(xlim=(-1.75, 1.75), ylim=(-1.55, 1.55), aspect='equal'); ax_g.axis('off')
        draw_graph_glyph(ax_g, 0.0, 0.0, 0.95, mode)
        axD.text(sx, 0.470, lbl, fontsize=6.2, fontweight='bold', color=col, ha='center', va='top')
        axD.annotate('', xy=(sx, 0.365), xytext=(sx, 0.422), arrowprops=dict(arrowstyle='-|>', color=col, lw=1.0, mutation_scale=8))

    # Global scale emphasis underline
    axD.text(0.701, 0.742, 'global scale', fontsize=5.3, fontweight='bold', color=CORAL, ha='center', va='center')

    # Merge & residual update bar
    axD.add_patch(FancyBboxPatch((0.205, 0.245), 0.552, 0.112, boxstyle='round,pad=0.004,rounding_size=0.018',
                                 fc=NAVY, ec='none', zorder=3))
    axD.text(0.481, 0.301, 'Fuse streams  →  bounded patch update', color='white', fontsize=6.4, fontweight='bold', ha='center', va='center', zorder=4)

    # Loop-back arrow indicating 8 repeated stages
    axD.plot([0.757, 0.772, 0.772, 0.145, 0.145], [0.301, 0.301, 0.105, 0.105, 0.52], color=STEEL, lw=1.05, ls='--', zorder=2)
    axD.annotate('', xy=(0.169, 0.52), xytext=(0.145, 0.52), arrowprops=dict(arrowstyle='-|>', color=STEEL, lw=1.05, mutation_scale=9))
    axD.text(0.460, 0.064, 'Log-material supervision at every stage (no displacement loss)',
             fontsize=5.8, color=INK2, ha='center', va='center', fontweight='bold')

    # Right: Output & SUGN-lite speed badge
    axD.annotate('', xy=(0.848, 0.52), xytext=(0.798, 0.52), arrowprops=dict(arrowstyle='-|>', color=TEAL, lw=1.3, mutation_scale=10))
    draw_iso_box(axD, 0.858, 0.42, 0.082, 0.21, 0.022, 0.050, TEAL, '#35A096', '#00564E', ec=NAVY, lw=0.7)
    axD.text(0.899, 0.525, '3D\nE, η', fontsize=6.8, fontweight='bold', color='white', ha='center', va='center', zorder=6)
    axD.add_patch(FancyBboxPatch((0.835, 0.205), 0.155, 0.135, boxstyle='round,pad=0.005,rounding_size=0.018',
                                 fc='white', ec=TEAL, lw=0.9, ls='--', zorder=3))
    axD.text(0.912, 0.272, 'SUGN-lite\n9.9× faster', fontsize=5.8, fontweight='bold', color=TEAL, ha='center', va='center', linespacing=1.25)

    # --- E: 3D Recovered Stiffness & Viscosity (Surface 23000) ---
    section_title(bg, 0.536, 0.462, 'E', '3D lesion recovery (Surface 23000)', (0.986, 'Inclusion · 4 mm'), TEAL)
    def mape_pct(est, tru):
        return 100.0 * float(np.mean(np.abs(est / tru - 1.0)))

    rows_e = [
        ('E\n(kPa)', 0, plt.cm.viridis, 32, 65, [35, 50, 65], 0.258),
        ('η\n(kPa·s)', 1, plt.cm.magma, 3.0, 9.5, [3, 6, 9], 0.060),
    ]
    col_defs = [
        ('Coarse init', coarse_th, INK2),
        ('SUGN (ours)', pred_sugn, TEAL),
        ('Ground truth', truth_inc, NAVY),
    ]
    for r_idx, (rlbl, fidx, cmap, lo, hi, ticks, y_bot) in enumerate(rows_e):
        bg.text(0.550, y_bot + 0.072, rlbl, fontsize=6.4, fontweight='bold', color=NAVY, ha='center', va='center')
        t_arr = truth_inc[0] if fidx == 0 else truth_inc[0] * truth_inc[1]
        for c_idx, (clbl, th_arr, c_col) in enumerate(col_defs):
            x_l = 0.580 + c_idx * 0.119
            axm = fig.add_axes([x_l, y_bot, 0.114, 0.145], frameon=False)
            vals = th_arr[0] if fidx == 0 else th_arr[0] * th_arr[1]
            x0, x1, y0, y1, _ = draw_3d_surface(
                axm, z23, vals, cmap, lo, hi, azim=-36, elev=36,
                thickness=2.4, edge_alpha=0.18, contour_mask=true_edge_mask,
                contour_color='white', contour_lw=1.15
            )
            axm.set(xlim=(x0 - 0.8, x1 + 0.8), ylim=(y0 - 0.8, y1 + 0.8), aspect='equal'); axm.axis('off')
            if r_idx == 0:
                axm.set_title(clbl, fontsize=6.8, fontweight='bold', color=c_col, pad=2)
            if c_idx < 2:
                err = mape_pct(vals, t_arr)
                axm.text(0.50, -0.02, f'MAPE {err:.1f}%', transform=axm.transAxes, ha='center', va='top',
                         fontsize=6.0, fontweight='bold' if c_idx == 1 else 'normal',
                         color=TEAL if c_idx == 1 else INK2)
            else:
                axm.text(0.50, -0.02, 'True contour', transform=axm.transAxes, ha='center', va='top',
                         fontsize=5.8, color=INK2)
        cax = fig.add_axes([0.942, y_bot + 0.022, 0.011, 0.102])
        cb = fig.colorbar(plt.cm.ScalarMappable(mcolors.Normalize(lo, hi), cmap), cax=cax)
        cb.set_ticks(ticks); cb.ax.tick_params(labelsize=5.6, length=1.8, pad=1)

    bg.text(0.758, 0.018, 'T3 (960 cases): 5.99% E · 11.26% η  (beats all 17 primary baselines)',
            fontsize=6.1, fontweight='bold', color=NAVY, ha='center', va='center')

    save_fig(fig, 'fig1_framework')


def build_fig2():
    z23, thick = load_geom(23000, 3)
    z_pos = -z23
    truth_vor, _ = load_truth('023000_2_3')
    E_vor = truth_vor[0]

    S_vec = np.concatenate([np.full(72, 0.48), np.full(72, 0.65)])
    S_mat = np.diag(S_vec)
    ai, bi = np.triu_indices(144)
    kron_res, rhos, eigs_base, eigs_band = [], [], [], []
    df_meas = {a: [] for a in (0.12, 0.6, 3.0, 15.0)}
    for i in range(23000, 23040):
        for f_idx in range(6):
            for cell in range(4):
                o = np.load(CACHE / 'obs' / f'{i:06d}_{f_idx}_{cell}.npz')
                Q = np.zeros((144, 144)); Q[ai, bi] = Q[bi, ai] = o['Q']
                HS = S_mat @ Q @ S_mat
                R = np.stack([HS[:72, :72].ravel(), HS[:72, 72:].ravel(),
                              HS[72:, :72].ravel(), HS[72:, 72:].ravel()], axis=0)
                U, sv, _ = np.linalg.svd(R, full_matrices=False)
                kron_res.append(100.0 * np.sqrt(np.sum(sv[1:]**2)) / np.sqrt(np.sum(sv**2)))
                A2 = U[:, 0].reshape(2, 2)
                if A2[0, 0] < 0:
                    A2 = -A2
                rhos.append(A2[0, 1] / np.sqrt(A2[0, 0] * A2[1, 1]))
                w = np.linalg.eigvalsh(HS)[::-1]
                (eigs_base if cell < 2 else eigs_band).append(w)
                for alpha in df_meas:
                    df_meas[alpha].append(float(np.sum(w / (w + alpha))))

    eigs_base = np.array(eigs_base)
    eigs_band = np.array(eigs_band)
    med_kron = float(np.median(kron_res))
    p95_kron = float(np.percentile(kron_res, 95))
    med_rho = float(np.median(rhos))

    fig = plt.figure(figsize=(9.2, 5.05), facecolor='white')

    # --- (a) 3D Specimen with Oblique Contact Loads ---
    axA = fig.add_axes([0.01, 0.45, 0.36, 0.49]); axA.set_aspect('equal'); axA.axis('off')
    fig.text(0.015, 0.968, '(a) 3D curved specimen & oblique contacts', fontsize=7.9, fontweight='bold', color=NAVY)
    n = 13; g = np.linspace(-12, 12, n); X, Y = np.meshgrid(g, g)
    az, el = np.deg2rad(-56), np.deg2rad(30)
    rv = np.array([-np.sin(az), np.cos(az), 0.0])
    dv = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    uv = np.cross(dv, rv)
    proj = lambda P: np.stack([np.asarray(P) @ rv, np.asarray(P) @ uv], -1)
    light = np.array([0.25, -0.35, 0.9]); light /= np.linalg.norm(light)
    ecmap = mcolors.LinearSegmentedColormap.from_list('E', ['#EEF4FA', '#9EC1DF', '#4A89B8', '#205582', '#102A43'])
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
            q = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
            for t in ((0, 1, 2), (0, 2, 3)):
                P = np.array([[X[q[k]], Y[q[k]], z_pos[q[k]]] for k in t])
                m = P[:, :2].mean(0)
                nn = np.cross(P[1] - P[0], P[2] - P[0]); nn /= np.linalg.norm(nn)
                addp(P, E_vor[patch_of(m[None])[0]], 0.78 + 0.22 * np.clip(nn @ light, 0, 1))
    for side in ('y', 'x'):
        for j in range(n - 1):
            for k in range(4):
                a, b = ((0, j), (0, j + 1)) if side == 'y' else ((j, n - 1), (j + 1, n - 1))
                inn = np.array([0, 1e-3]) if side == 'y' else np.array([-1e-3, 0])
                A = np.array([X[a], Y[a], z_pos[a]]); B = np.array([X[b], Y[b], z_pos[b]])
                lo, hi = np.array([0, 0, thick * k / 4]), np.array([0, 0, thick * (k + 1) / 4])
                addp([A - lo, B - lo, B - hi, A - hi], E_vor[patch_of(((A + B) / 2)[None, :2] + inn)[0]], 0.70 if side == 'y' else 0.58)
    ord_i = np.argsort(depth)
    axA.add_collection(PolyCollection([polys[i] for i in ord_i], facecolors=[cols[i] for i in ord_i],
                                      edgecolors=(1, 1, 1, 0.42), linewidths=0.25))
    zi = lambda p: float(np.interp(p[0], g, [np.interp(p[1], g, z_pos[:, k]) for k in range(n)]))
    cent = np.array([[-5.76, -5.52], [5.64, -6.12], [-5.16, 6.12], [5.88, 5.28], [0.24, -1.08], [-3.36, 0.96]])
    dirs = np.array([[.4, .1, 1], [-.25, .5, 1], [.3, -.4, 1], [-.5, -.15, 1], [.65, -.45, 1], [-.65, .36, 1]])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    peaks = np.array([35, 43, 40, 37, 45, 39.])
    for k in range(6):
        p = np.r_[cent[k], zi(cent[k])]; v = dirs[k] * [1, 1, -1]; L = 5.4 * peaks[k] / 40
        tip, tail = proj(p), proj(p - L * v); held = k >= 4
        col_a = CORAL if held else NAVY
        axA.add_patch(FancyArrowPatch(tail, tip, arrowstyle='-|>', mutation_scale=7.5, lw=1.35, color=col_a, zorder=6))
        off = {4: [-0.8, 0.2], 5: [0.8, 0.5]}.get(k, [0, 0.65])
        axA.text(*(tail + off), f'$f_{k+1}$', ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=col_a,
                 path_effects=[pe.withStroke(linewidth=1.8, foreground='white')], zorder=7)
    xy0 = np.concatenate(polys)
    axA.set(xlim=(xy0[:, 0].min() - 1.2, xy0[:, 0].max() + 1.2), ylim=(xy0[:, 1].min() - 2.2, xy0[:, 1].max() + 4.8))
    a_pt, b_pt = proj([-12, -12, z_pos[0, 0] - thick - 1.2]), proj([12, -12, z_pos[0, -1] - thick - 1.2])
    axA.annotate('', a_pt, b_pt, arrowprops=dict(arrowstyle='<->', lw=0.75, color=INK2))
    axA.text(*((a_pt + b_pt) / 2 + [-0.5, -0.8]), '24 mm (72 patches)', ha='center', va='top', fontsize=6.5, color=INK2,
             rotation=np.degrees(np.arctan2(*(b_pt - a_pt)[::-1])))
    cax = fig.add_axes([0.032, 0.875, 0.125, 0.015])
    cb = fig.colorbar(plt.cm.ScalarMappable(enorm, ecmap), cax=cax, orientation='horizontal')
    cb.set_ticks([30, 50, 70]); cb.ax.tick_params(labelsize=6.0, length=2, pad=1); cax.set_title('$E$ (kPa)', fontsize=6.5, pad=2)

    # --- (b) Supports & Mesh Diagonals ---
    fig.text(0.395, 0.968, '(b) Supports & mesh-orientation split', fontsize=7.9, fontweight='bold', color=NAVY)
    ij = np.abs(np.stack([X, Y])).max(0)
    for q, (nm, mask, col_s, cnt) in enumerate([('Base clamp', ij < 99, STEEL, '169 fixed nodes'),
                                                ('2 mm band', ij >= 10 - 1e-9, TEAL, '88 fixed nodes')]):
        ax = fig.add_axes([0.402 + 0.145 * q, 0.725, 0.120, 0.195]); ax.set_aspect('equal'); ax.axis('off')
        ax.add_patch(Rectangle((-12, -12), 24, 24, fc=LIGHT, ec=SLATE, lw=0.6))
        if q == 0:
            ax.add_patch(Rectangle((-12, -12), 24, 24, fc=col_s, alpha=0.16, ec='none'))
        else:
            for Rr in ((-12, -12, 24, 2), (-12, 10, 24, 2), (-12, -10, 2, 20), (10, -10, 2, 20)):
                ax.add_patch(Rectangle(Rr[:2], *Rr[2:], fc=col_s, alpha=0.22, ec='none'))
        ax.plot(X[~mask], Y[~mask], '.', ms=1.8, color='#94A3B8')
        ax.plot(X[mask], Y[mask], '.', ms=3.2, color=col_s)
        ax.set(xlim=(-13, 13), ylim=(-13, 13)); ax.set_title(nm, fontsize=7.2, fontweight='bold', color=INK, pad=2)
        ax.text(0, -14.2, cnt, ha='center', va='top', fontsize=6.3, color=INK2)

    for q, (nm, flip, col_m) in enumerate([(r'$\mathcal{T}_M$ (data gen.)', True, CORAL),
                                           (r'$\mathcal{T}_S$ (estimators)', False, STEEL)]):
        ax = fig.add_axes([0.402 + 0.145 * q, 0.485, 0.120, 0.175]); ax.set_aspect('equal'); ax.axis('off')
        L = [[(i, 0), (i, 4)] for i in range(5)] + [[(0, i), (4, i)] for i in range(5)]
        L += [[(i, j + 1), (i + 1, j)] if flip else [(i, j), (i + 1, j + 1)] for i in range(4) for j in range(4)]
        ax.add_collection(LineCollection(L, colors=col_m, linewidths=0.80))
        ii, jj = np.meshgrid(range(5), range(5)); ax.plot(ii.ravel(), jj.ravel(), '.', ms=2.5, color=INK)
        ax.set(xlim=(-0.2, 4.2), ylim=(-0.2, 4.2)); ax.set_title(nm, fontsize=6.9, fontweight='bold', color=col_m, pad=2)
    fig.text(0.533, 0.462, 'Mirrored vs. standard P1 diagonals + elementwise truth', ha='center', fontsize=6.2, color=INK2)

    # --- (c) Force Histories & Readout Schedule ---
    fig.text(0.710, 0.968, '(c) Loading & readout schedule', fontsize=7.9, fontweight='bold', color=NAVY)
    axC = fig.add_axes([0.725, 0.542, 0.258, 0.365])
    for f in (35, 43, 40, 37):
        axC.plot([0, 0, 0.75], [0, f, f], color=STEEL, lw=1.0, alpha=0.65)
    for s in (0.05, 0.15, 0.35, 0.75):
        axC.plot([s], [0], marker='^', ms=4.5, color=TEAL, clip_on=False, zorder=6)
    sw = np.array([0, .1, .35, .65, .85, 1.1]); lv = 45 * np.array([.55, 1, 0, .7, 0])
    axC.step(np.r_[0, sw], np.r_[0, lv, 0], where='post', color='#6D28D9', lw=1.25, ls='--')
    axC.plot(0.05 * np.array([0, 3, 5, 9, 11, 16, 19, 22]), 39 * np.array([0, 1, 1, 0, 0, .6, 0, 0]), color=CORAL, lw=1.35)
    axC.set(xlim=(0, 1.12), ylim=(0, 50), xlabel='Time (s)', ylabel='Peak contact force (mN)')
    axC.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); axC.spines[['top', 'right']].set_visible(False)
    axC.grid(axis='y', color='#E2E8F0', lw=0.5)
    hd = [Line2D([], [], color=STEEL, lw=1.1), Line2D([], [], marker='^', color=TEAL, lw=0, ms=4.5),
          Line2D([], [], color='#6D28D9', lw=1.25, ls='--'), Line2D([], [], color=CORAL, lw=1.35)]
    axC.legend(hd, ['Cal. $f_1$–$f_4$', 'Readouts', 'Withheld $f_5$', 'Withheld $f_6$'],
               loc='upper right', frameon=True, facecolor='white', edgecolor=RULE, fontsize=5.8, handlelength=1.4)

    # --- (d) T3 Operator Spectral Structure ---
    fig.text(0.015, 0.398, '(d) Prior-whitened Hessian $SQS$ spectrum (all 960 T3 operators)', fontsize=8.0, fontweight='bold', color=NAVY)
    axD1 = fig.add_axes([0.068, 0.085, 0.388, 0.278])
    idx_k = np.arange(1, 145)
    for arr, col_e, lbl_e in [(eigs_band, TEAL, '2 mm band (n=480)'), (eigs_base, NAVY, 'Base clamp (n=480)')]:
        med = np.median(arr, axis=0)
        q25, q75 = np.percentile(arr, [25, 75], axis=0)
        axD1.semilogy(idx_k, med, color=col_e, lw=1.6, label=lbl_e)
        axD1.fill_between(idx_k, q25, q75, color=col_e, alpha=0.16)
    for al in (0.12, 0.6, 3.0, 15.0):
        axD1.axhline(al, color=SLATE, lw=0.6, ls=':', alpha=0.75)
        axD1.text(143, al * 1.12, rf'$\alpha={al:g}$', fontsize=5.8, color=SLATE, ha='right')
    axD1.set(xlim=(1, 144), ylim=(1e-4, 1e2), xlabel='Eigenmode index $k$', ylabel=r'Eigenvalue $\lambda_k(SQS)$')
    axD1.legend(loc='lower left', frameon=True, facecolor='white', edgecolor=RULE, fontsize=6.4)
    axD1.grid(True, which='major', color='#E2E8F0', lw=0.5); axD1.spines[['top', 'right']].set_visible(False)

    # --- (e) Nearest-Kronecker Diagnostic Histogram ---
    fig.text(0.506, 0.398, '(e) Kronecker fidelity on T3', fontsize=7.9, fontweight='bold', color=NAVY)
    axD2 = fig.add_axes([0.542, 0.085, 0.212, 0.278])
    axD2.hist(kron_res, bins=26, color=STEEL, alpha=0.84, edgecolor='white', lw=0.45)
    axD2.axvline(med_kron, color=CORAL, lw=1.4, ls='--')
    axD2.text(med_kron + 0.05, axD2.get_ylim()[1] * 0.80, f'Median\n{med_kron:.2f}%\n(p95: {p95_kron:.2f}%)',
              fontsize=6.2, fontweight='bold', color=CORAL)
    axD2.set(xlabel='Kronecker rel. residual (%)', ylabel='Count (T3 cases)')
    axD2.spines[['top', 'right']].set_visible(False); axD2.grid(axis='y', color='#E2E8F0', lw=0.5)

    # --- (f) Effective DoF ladder (unified single hue, anchor highlighted in TEAL) ---
    fig.text(0.785, 0.398, '(f) Effective DoF ladder', fontsize=7.9, fontweight='bold', color=NAVY)
    axD3 = fig.add_axes([0.818, 0.085, 0.165, 0.278])
    alphas = [0.12, 0.6, 3.0, 15.0]
    means_df = [np.mean(df_meas[a]) for a in alphas]
    bar_cols = [STEEL, TEAL, STEEL, STEEL]
    bars = axD3.bar([str(a) for a in alphas], means_df, color=bar_cols, width=0.56, edgecolor='white', lw=0.5)
    for b, val, a in zip(bars, means_df, alphas):
        lbl = f'{val:.1f}' + ('*' if a == 0.6 else '')
        axD3.text(b.get_x() + b.get_width() / 2, val + 1.8, lbl, ha='center', fontsize=6.4,
                  fontweight='bold', color=TEAL if a == 0.6 else INK)
    axD3.set(ylim=(0, 86), xlabel=r'Tikhonov $\alpha$ (* = init $x_0$)', ylabel=r'Effective DoF $\mathrm{df}(\alpha)$')
    axD3.set_title(rf'Temporal $\rho={med_rho:.4f}$', fontsize=6.8, fontweight='bold', color=TEAL, pad=4)
    axD3.spines[['top', 'right']].set_visible(False); axD3.grid(axis='y', color='#E2E8F0', lw=0.5)

    save_fig(fig, 'fig2_setup_operator')


if __name__ == '__main__':
    build_fig1()
    build_fig2()
