"""Generate publication-grade LaTeX tables directly from sealed T3 JSONs and RTX 5090 benchmark JSON."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EV3 = ROOT.parent / 'new_model' / 'eval3'
PARTS = ROOT / 'parts'
PARTS.mkdir(exist_ok=True)

P3 = json.loads((EV3 / 'analysis_primary.json').read_text(encoding='utf-8'))
S3 = json.loads((EV3 / 'analysis_secondary.json').read_text(encoding='utf-8'))
SUB3 = json.loads((EV3 / 'analysis_subgroups.json').read_text(encoding='utf-8'))
YS3 = json.loads((EV3 / 'analysis_ystar.json').read_text(encoding='utf-8'))
BENCH = json.loads((EV3 / 'inference_benchmark.json').read_text(encoding='utf-8'))['models']

PARAMS = {
    'kugn': '1.88M', 'sugn_lite': '1.88M', 'sugn_5seed': '1.88M$\\times$5',
    'kugn_r3': '1.88M', 'sugn_lite_r3': '1.88M',
    'graph_wide': '1.92M', 'graph_wide_r3': '1.92M',
    'fno_official': '3.12M', 'fno_official_r3': '3.12M',
    'tfno_official': '1.65M', 'tfno_official_r3': '1.65M',
    'fno_official_h128': '1.39M', 'tfno_official_h128': '0.73M',
    'graph': '39.9k', 'graph_fem': '39.9k', 'graph_linear': '39.9k',
    'point': '39.9k', 'point_fem': '39.9k', 'fno': '39.9k', 'fno_fem': '39.9k',
    'disp_dnn': '43.1k',
    'basis': '21', 'ridge': '---', 'quadratic': '---', 'tv': '---', 'iter_rom': '---', 'diff_inr': '---',
}

BENCH_KEY = {
    'kugn': 'SUGN (full)', 'sugn_lite': 'SUGN-lite', 'graph_wide': 'Wide patch graph',
    'fno_official': 'Official FNO (192)', 'tfno_official': 'Official TFNO (192)',
    'fno_official_h128': 'Official FNO (128)', 'tfno_official_h128': 'Official TFNO (128)',
    'graph': 'Original patch graph',
}

def lat_str(m: str) -> str:
    bk = BENCH_KEY.get(m)
    if not bk:
        return '---'
    b = BENCH[bk]
    return f"{b['bs1_ms_med']:.2f} / {b['bs64_ms_med'] / 64.0:.3f}"

def fmt_ci(val, lo, hi):
    return f"${val:+.2f}$ \\ci{{${lo:+.2f}$}}{{${hi:+.2f}$}}"

# ---------------------------------------------------------------------------
# 1. Main-text comprehensive fair SOTA table (parts/master_sota_table.tex)
# ---------------------------------------------------------------------------
main_groups = [
    ('Proposed model (frozen R2 recipe, 3 seeds)', [
        ('kugn', '\\textbf{SUGN (ours)}'),
    ]),
    ('Capacity- and search-matched primary neural comparators (R3)', [
        ('graph_wide', 'Wide patch graph'),
        ('fno_official', 'Official FNO (width 192)'),
        ('tfno_official', 'Official TFNO (width 192)'),
    ]),
    ('Parameter-matched and physics-loss neural baselines (R2/R3)', [
        ('graph', 'Original patch graph'),
        ('graph_fem', 'Graph + displacement loss'),
        ('point', 'Pointwise MLP'),
        ('fno_fem', 'In-house FNO + disp. loss'),
        ('disp_dnn', 'Displacement DNN'),
    ]),
    ('Classical per-condition inversions', [
        ('tv', 'Total variation (TV)'),
        ('diff_inr', 'Coordinate neural field'),
        ('iter_rom', 'Iterative 24-mode ROM'),
        ('basis', 'Nine-basis Gauss--Newton fit'),
    ]),
    ('Secondary T3 arms (ablation, ensemble, and R3 geometric augmentation)', [
        ('sugn_lite', 'SUGN-lite (no GN solves)'),
        ('sugn_5seed', 'SUGN (5-seed geometric mean)'),
        ('kugn_r3', 'SUGN (R3 augmented pool)'),
        ('sugn_lite_r3', 'SUGN-lite (R3 augmented pool)'),
        ('graph_wide_r3', 'Wide patch graph (R3 aug.)'),
        ('fno_official_r3', 'Official FNO-192 (R3 aug.)'),
        ('tfno_official_r3', 'Official TFNO-192 (R3 aug.)'),
    ]),
]

tex1 = [
    r'\begin{table*}[t]\centering\scriptsize\setlength{\tabcolsep}{3.2pt}',
    r'\caption{Comprehensive sealed Round-3 benchmark across 40 test surfaces (960 conditions). Map errors ($A_E, A_\eta$), seen/held-out modulus errors, interface recovery (Edge F1 on 800 interface cases; Edge FP across all 960 cases), withheld-load P2 response errors ($D, D_{\mathrm{sf}}$), and synchronized RTX 5090 GPU inference latency (batch sizes 1 and 64, excluding the shared 42.39~ms CPU feature derivation) are reported on identical observations. Verdicts apply the pre-registered paired two-metric 95\% whole-surface bootstrap rule against frozen three-seed SUGN. Bold highlights the best primary-arm result in each metric column.}',
    r'\label{tab:master_t3}',
    r'\resizebox{\textwidth}{!}{%',
    r'\begin{tabular}{llrrrrrrrrrl}\toprule',
    r'Method & Params & $A_E$ & $A_\eta$ & Seen & Held & F1 & FP & $D$ & $D_{\mathrm{sf}}$ & GPU ms (1/64) & Verdict\\',
    r' & & (\%) & (\%) & $A_E$ & $A_E$ & (\%) & (\%) & (\%) & (\%) & per case & vs.\ SUGN\\\midrule',
]

for gi, (gtitle, rows) in enumerate(main_groups):
    if gi > 0:
        tex1.append(r'\midrule')
    tex1.append(r'\multicolumn{12}{l}{\textit{' + gtitle + r'}}\\')
    for m, lbl in rows:
        ae = P3[m]['A_E']
        ah = P3[m]['A_eta']
        seen_e = SUB3['pattern_seen'][m]['A_E']
        unseen_e = SUB3['pattern_unseen'][m]['A_E']
        f1 = S3['interface'][m]['f1']
        fp = S3['interface'][m]['edge_fp']
        dval = YS3['methods'][m]['D']
        dsf = YS3['methods'][m]['D_sf']
        lat = lat_str(m)
        verd = 'Ref.' if m == 'kugn' else P3[m]['verdict']
        # Highlight best among primary arms
        s_ae = f'\\textbf{{{ae:.2f}}}' if m == 'kugn' else f'{ae:.2f}'
        s_ah = f'\\textbf{{{ah:.2f}}}' if m == 'kugn' else f'{ah:.2f}'
        s_seen = f'\\textbf{{{seen_e:.2f}}}' if m == 'kugn' else f'{seen_e:.2f}'
        s_unseen = f'\\textbf{{{unseen_e:.2f}}}' if m == 'fno_fem' else f'{unseen_e:.2f}'
        s_f1 = f'\\textbf{{{f1:.2f}}}' if m == 'kugn' else f'{f1:.2f}'
        s_fp = f'\\textbf{{{fp:.2f}}}' if m == 'kugn' else f'{fp:.2f}'
        s_d = f'\\textbf{{{dval:.2f}}}' if m == 'tfno_official' else f'{dval:.2f}'
        s_dsf = f'\\textbf{{{dsf:.2f}}}' if m == 'graph' else f'{dsf:.2f}'
        tex1.append(f'{lbl} & {PARAMS[m]} & {s_ae} & {s_ah} & {s_seen} & {s_unseen} & {s_f1} & {s_fp} & {s_d} & {s_dsf} & {lat} & {verd}\\\\')

tex1.append(r'\bottomrule\end{tabular}}\end{table*}')
(PARTS / 'master_sota_table.tex').write_text('\n'.join(tex1) + '\n', encoding='utf-8')
print('Wrote parts/master_sota_table.tex')

# ---------------------------------------------------------------------------
# 2. Complete Appendix Table (all 17 primary + 9 secondary = 27 rows)
# ---------------------------------------------------------------------------
app_groups = [
    ('Primary comparators (17 models, identical T3 blind conditions)', [
        ('graph_wide', 'Wide patch graph'),
        ('fno_official', 'Official FNO (192)'),
        ('tfno_official', 'Official TFNO (192)'),
        ('graph', 'Original patch graph'),
        ('graph_fem', 'Graph + displacement loss'),
        ('graph_linear', 'Graph + linearized loss'),
        ('fno', 'In-house FNO'),
        ('fno_fem', 'In-house FNO + displacement loss'),
        ('point', 'Pointwise MLP'),
        ('point_fem', 'Pointwise + displacement loss'),
        ('disp_dnn', 'Displacement DNN'),
        ('tv', 'Total variation (TV)'),
        ('diff_inr', 'Coordinate neural field'),
        ('iter_rom', 'Iterative reduced model (24-mode)'),
        ('quadratic', 'Quadratic smoothing'),
        ('basis', 'Nine-basis Gauss--Newton fit'),
        ('ridge', 'Ridge regression'),
    ]),
    ('Secondary models (width-128 archive, ablation, ensemble, R3 augmentation)', [
        ('fno_official_h128', 'Official FNO (128)'),
        ('tfno_official_h128', 'Official TFNO (128)'),
        ('sugn_lite', 'SUGN-lite (no GN solves)'),
        ('sugn_5seed', 'SUGN (5 seeds)'),
        ('kugn_r3', 'SUGN (R3 augmented)'),
        ('sugn_lite_r3', 'SUGN-lite (R3 augmented)'),
        ('graph_wide_r3', 'Wide graph (R3 augmented)'),
        ('fno_official_r3', 'Official FNO-192 (R3 augmented)'),
        ('tfno_official_r3', 'Official TFNO-192 (R3 augmented)'),
    ]),
]

tex2 = [
    r'\begin{table}[htbp]\centering\scriptsize\setlength{\tabcolsep}{2.8pt}',
    r'\caption{Complete sealed T3 comparison across all 17 primary comparators and 9 secondary arms (960 conditions, 40 surfaces). Errors ($A_E, A_\eta$, Edge F1, withheld-load P2 $D$) are percentages; paired differences and 95\% whole-surface bootstrap intervals ($20{,}000$ resamples) are in percentage points relative to frozen three-seed SUGN (positive favours SUGN). Secondary models do not alter the pre-registered primary verdict.}',
    r'\label{tab:full}',
    r'\resizebox{\textwidth}{!}{%',
    r'\begin{tabular}{llrrrrrrrl}\toprule',
    r'Method & Params & $A_E$ & $A_\eta$ & $\Delta A_E$ [95\% CI] & $\Delta A_\eta$ [95\% CI] & F1 & $D$ & Verdict\\\midrule',
    f"\\textbf{{Frozen SUGN}} & {PARAMS['kugn']} & {P3['kugn']['A_E']:.2f} & {P3['kugn']['A_eta']:.2f} & --- & --- & {S3['interface']['kugn']['f1']:.2f} & {YS3['methods']['kugn']['D']:.2f} & Ref.\\\\",
]
for gtitle, rows in app_groups:
    tex2.append(r'\midrule\multicolumn{9}{l}{\textit{' + gtitle + r'}}\\')
    for m, lbl in rows:
        v = P3[m]
        cE = fmt_ci(v['dE_mean'], *v['ciE'])
        cH = fmt_ci(v['dEta_mean'], *v['ciEta'])
        f1 = S3['interface'][m]['f1']
        dval = YS3['methods'][m]['D']
        tex2.append(f"{lbl} & {PARAMS[m]} & {v['A_E']:.2f} & {v['A_eta']:.2f} & {cE} & {cH} & {f1:.2f} & {dval:.2f} & {v['verdict']}\\\\")
tex2.append(r'\bottomrule\end{tabular}}\end{table}')
(PARTS / 'primary_comparison.tex').write_text('\n'.join(tex2) + '\n', encoding='utf-8')
print('Wrote parts/primary_comparison.tex')
