"""Figures for the course report, drawn from results/paper_numbers.json only (no recomputation): Figure 1 (the depth curve),
Figure 2 (the calibration and one test batch), Figures S2 to S6 (what TokAlign and LayerAlign add, the drift by depth, entropy against
accuracy for every pair, how many images the calibration needs, accuracy against compute and time).

Each figure is written at its final inserted width (the report includes it with that exact width), so every text
element is 8 pt, i.e. the 10 pt body size minus 2 pt. Vector PDF with embedded TrueType fonts + PNG preview.
Colours: green for TokAlign, blue for LayerAlign, the cascade and ImageNet-C, orange for ImageNet-C-bar, greys for the other
methods (squares for the gradient-based ones).
Usage: python3 paper/make_figures.py
"""
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = json.loads((ROOT / 'results' / 'paper_numbers.json').read_text())
OUT = Path(__file__).resolve().parent / 'figures'; OUT.mkdir(exist_ok=True)

# Times New Roman (TrueType) to match the ICML body font; registered explicitly because matplotlib's cache may miss
# user-installed fonts, and a TrueType face embeds cleanly as Type 42 (an OpenType-CFF fallback does not)
from matplotlib import font_manager
for f in (Path.home() / '.local/share/fonts/msttcore').glob('times*.ttf'):
    font_manager.fontManager.addfont(str(f))
FS = 8                       # the only font size used in every figure
COL, FULL = 3.25, 6.75       # ICML column and text widths (in)
C = {'accent': '#2a6fbf', 'accent_light': '#a9c8ea', 'host': '#7a7a7a', 'host_dark': '#4a4a4a', 'host_light': '#c4c4c4',
     'ink': '#111111', 'grid': '#e2e2e2', 'zero': '#555555', 'cbar': '#d9822b'}   # cbar: ImageNet-C-bar wherever the two benchmarks share a plot
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif'], 'mathtext.fontset': 'stix',
    'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'legend.fontsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': C['ink'], 'axes.linewidth': 0.6,
    'xtick.color': C['ink'], 'ytick.color': C['ink'], 'text.color': C['ink'], 'axes.labelcolor': C['ink'],
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'legend.frameon': False, 'hatch.linewidth': 0.6})


def save(fig, name):
    # no bbox_inches='tight': the PDF keeps the figsize so that \includegraphics at that width does not rescale text
    fig.savefig(OUT / f'{name}.pdf'); fig.savefig(OUT / f'{name}.png', dpi=220); plt.close(fig)


def seg_name(key, short=False):
    cell = key.split('@')[0]
    if cell == 'clean':
        return 'clean'
    name, sev = cell.rsplit('-', 1)
    name = {'gaussian_noise': 'Gaussian', 'shot_noise': 'shot', 'impulse_noise': 'impulse', 'defocus_blur': 'defocus',
            'glass_blur': 'glass', 'motion_blur': 'motion', 'zoom_blur': 'zoom', 'elastic_transform': 'elastic',
            'jpeg_compression': 'JPEG'}.get(name, name)
    if short:
        name = {'defocus': 'defoc.', 'contrast': 'contr.', 'brightness': 'bright.'}.get(name, name)
    return f'{name}\n{sev}'


# ---------- Figure 1 (introduction): the 12 candidates on design cells, ViT-B/16, against TokAlign alone: (a) accuracy, (b) entropy
T = D['two_site']; SITES = ('pixel',) + tuple(f'b{k}' for k in range(1, 12)); xs = np.arange(len(SITES))   # LayerAlign after block 12 changes nothing (its patch tokens never reach the head)
GROUPS = {'noise': ('gaussian_noise', 'shot_noise', 'impulse_noise'), 'blur': ('defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur'),
          'weather': ('snow', 'frost', 'fog', 'brightness'), 'digital': ('contrast', 'elastic_transform', 'pixelate', 'jpeg_compression')}
sw = T['sweep_vitb']
LF = {b: D['exit']['site_choice'][b]['label_free'] for b in ('inc', 'cbar')}
# Figure 1: the frozen ViT-B/16 with NEO on the dev cells, colour = benchmark (blue ImageNet-C, orange ImageNet-C-bar).
# (a) top-1 gain over the frozen ViT with NEO alone (the zero line), (b) mean entropy on the unlabeled dev images,
# both over the 12 candidates: TokAlign alone ("none", x = 0, set apart by a thin line) and TokAlign + LayerAlign after
# block k. Each curve has its star (most accurate, a) and its ring (lowest entropy, b), in its colour, joined by a dotted
# connector, so the claim of the figure is one vertical line per benchmark.
from matplotlib.patches import ConnectionPatch
TOK_C = '#1f8a70'                                                # TokAlign's colour in Figure 2 (used by Figure S2)
blocks = np.arange(1, 12)
arms = ['px'] + [f'px+b{k}' for k in blocks]; X = np.arange(12)
SC = D['exit']['site_choice']
fig, (ax, axe) = plt.subplots(2, 1, figsize=(COL, 2.30), layout='constrained', sharex=True, gridspec_kw={'height_ratios': [1.15, 1]})  # drawn at the column width: 8 pt text stays 8 pt
fig.get_layout_engine().set(h_pad=0.02, hspace=0.05)
for a in (ax, axe):
    a.axvline(0.5, color=C['host_light'], lw=0.6, zorder=1)
    a.grid(True, axis='y', color=C['grid'], lw=0.5); a.set_axisbelow(True)
ax.axhline(0, color=C['zero'], lw=0.6, zorder=1)
ax.text(12.45, -0.35, 'frozen ViT + NEO', color=C['zero'], ha='right', va='top')   # the zero line: NEO alone, no alignment
def draw(axis, ys, col, mk):
    axis.plot([0], [ys[0]], marker=mk, ms=3.0, color=col, ls='none', zorder=3)                                   # TokAlign alone
    axis.plot(X[1:], ys[1:], marker=mk, ms=3.0, lw=1.0, color=col, zorder=3)
picks = {}
for b, col, mk in (('inc', C['accent'], 'o'), ('cbar', C['cbar'], 's')):
    E, A = LF[b]['trunk_mean_entropy'], LF[b]['trunk_accuracy']; neo = SC[b]['fixed_mean']['neo']
    gain = [A[x] - neo for x in arms]; ent = [E[x] for x in arms]
    if b == 'inc':
        assert max(abs(gain[i] - sw['frozen_tok_gain'][s_]) for i, s_ in enumerate(SITES)) < 0.02, 'Figure 1: the calibration predictions match the sweep'
    kbest, kmin = int(np.argmax(gain)), int(np.argmin(ent)); picks[b] = (kbest, kmin)
    draw(ax, gain, col, mk); draw(axe, ent, col, mk)
    ax.scatter([X[kbest]], [gain[kbest]], marker='*', s=64, color=col, edgecolors=C['ink'], linewidths=0.5, zorder=6)
    axe.scatter([X[kmin]], [ent[kmin]], marker='o', s=66, facecolors='none', edgecolors=col, linewidths=1.3, zorder=6)
    fig.add_artist(ConnectionPatch((X[kbest], gain[kbest]), (X[kmin], ent[kmin]), 'data', 'data', axesA=ax, axesB=axe,
                                   color=col, lw=0.9, ls=(0, (1, 1.5)), zorder=2))
assert all(kb == km and kb > 0 for kb, km in picks.values()), ('Figure 1: on both benchmarks the lowest-entropy candidate is the most accurate one, after a block', picks)
ax.text(7.5, 6.95, '$\\bigstar$ most accurate\n    (with labels)', ha='left', va='top', linespacing=1.05)        # top right, above every curve
axe.text(7.5, 1.215, '$\\bigcirc$ lowest entropy\n    (no labels)', ha='left', va='top', linespacing=1.05)   # bottom right, below every curve
ax.set_ylabel('top-1 gain (pt)'); ax.set_yticks([-2, 0, 2, 4, 6]); ax.set_ylim(-3.0, 7.2)
ax.text(0.012, 0.97, '(a)', transform=ax.transAxes, ha='left', va='top')
axe.set_ylabel('entropy (nat)'); axe.set_yticks([1.2, 1.4, 1.6, 1.8]); axe.set_ylim(0.88, 1.95)
axe.text(0.012, 0.97, '(b)', transform=axe.transAxes, ha='left', va='top')
axe.set_xticks(X); axe.set_xticklabels(['none'] + [str(k) for k in blocks]); axe.set_xlim(-0.6, 11.6)
axe.set_xlabel('LayerAlign block (TokAlign and NEO always on)')
L2D = plt.Line2D
handles = [L2D([], [], color=C['accent'], lw=1.0, marker='o', ms=3.0, label='ImageNet-C'),
           L2D([], [], color=C['cbar'], lw=1.0, marker='s', ms=3.0, label=r'ImageNet-$\overline{\mathrm{C}}$')]
fig.legend(handles=handles, loc='outside upper center', ncol=2, handlelength=1.8, columnspacing=1.6, handletextpad=0.4, borderaxespad=0.0)
save(fig, 'depth_curve')

# ---------- Figure S (supplement): the 12 candidates by corruption family (frozen ViT with NEO), against TokAlign with NEO (no LayerAlign) as in Figure 1
PT = sw['frozen_tok_per_cell']
cand_gain = lambda s, co: np.mean([PT[s][f'{co}-{sev}'] - sw['neo_per_cell'][f'{co}-{sev}'] for sev in (3, 5)])
FAM_C = {'noise': '#d95f02', 'blur': '#7b3294', 'weather': '#a6761d', 'digital': '#4d4d4d'}   # neither TokAlign green nor LayerAlign blue

# ---------- Figure S2 (a, b): TokAlign with NEO against NEO alone on the calibration set, the step before LayerAlign in (c).
# (a) ViT-B/16 by corruption family over the 30 ImageNet-C domains (make_numbers.py: cf.tok.<family>), (b) the 8
# model-corruption pairs (make_numbers.py: tok.d.win.corr.n, the same expressions)
fam_tok = {g: np.mean([cand_gain('pixel', co) for co in cos]) for g, cos in GROUPS.items()}
SCx, RVx, CA = D['exit']['site_choice'], D['rule']['vits'], D['ca']
EIGHT = ('vitb_inc', 'vits_inc', 'deitb_inc', 'deits_inc', 'vitb_cbar', 'vits_cbar', 'deitb_cbar', 'deits_cbar')
tokc = {'vitb_inc': SCx['inc']['label_free']['trunk_accuracy']['px'] - SCx['inc']['fixed_mean']['neo'],
        'vitb_cbar': SCx['cbar']['label_free']['trunk_accuracy']['px'] - SCx['cbar']['fixed_mean']['neo'],
        'vits_inc': RVx['pick_t6']['trunk_accuracy']['px'] - RVx['sweep']['episodic']['neo']}
tokc.update({k: CA[k]['signal']['trunk_accuracy']['px'] - CA[k]['sweep']['episodic']['neo'] for k in EIGHT if k not in tokc})
assert min(fam_tok.values()) > 0 and [k for k in EIGHT if tokc[k] <= 0] == ['deitb_cbar'], (fam_tok, tokc)
fig, (axa, axb) = plt.subplots(1, 2, figsize=(FULL, 1.7), layout='constrained', sharey=True, gridspec_kw={'width_ratios': [4, 7.6]})   # drawn at the text width it is included at
for axis in (axa, axb):
    axis.axhline(0, color=C['host'], lw=0.9, zorder=1)
    axis.grid(True, axis='y', color=C['grid'], lw=0.5); axis.set_axisbelow(True); axis.tick_params(axis='x', length=0)
def bars(axis, xpos, vals, cols):
    axis.bar(xpos, vals, width=0.62, color=cols, zorder=3)
    for x, y in zip(xpos, vals):
        lab = f"{Decimal(format(y, '.9f')).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP):+}".replace('-', '\u2212')   # ties half up, as paper/make_numbers.py prints
        axis.text(x, y + (0.12 if y >= 0 else -0.12), lab, ha='center', va='bottom' if y >= 0 else 'top')
bars(axa, range(4), list(fam_tok.values()), [FAM_C[g] for g in GROUPS])
axa.set_xticks(range(4)); axa.set_xticklabels(list(GROUPS)); axa.set_xlim(-0.55, 3.55)
axa.set_title('(a) ViT-B/16 on ImageNet-C', loc='left'); axa.set_ylabel('$\\Delta$ top-1 over NEO (pt)')
xb = [0, 1, 2, 3, 4.5, 5.5, 6.5, 7.5]; bench_c = [C['accent']] * 4 + [C['cbar']] * 4
bars(axb, xb, [tokc[k] for k in EIGHT], bench_c)
axb.set_xticks(xb); axb.set_xticklabels(['ViT-B', 'ViT-S', 'DeiT-B', 'DeiT-S'] * 2); axb.set_xlim(-0.55, 8.05)
for t, col in zip(axb.get_xticklabels(), bench_c):
    t.set_color(col)
axb.set_title('(b) the 8 model-corruption pairs', loc='left')
axb.legend(handles=[Rectangle((0, 0), 1, 1, color=C['accent'], label='ImageNet-C'), Rectangle((0, 0), 1, 1, color=C['cbar'], label=r'ImageNet-$\overline{\mathrm{C}}$')],
           loc='upper right', handlelength=1.0, handletextpad=0.4, borderaxespad=0.1)
axa.set_ylim(-1.6, 4.3); axa.set_yticks([-1, 0, 1, 2, 3, 4])
save(fig, 'tok_vs_neo')

# ---------- Figure S2 (c): LayerAlign on top, by block and corruption family
styles = {'noise': (FAM_C['noise'], '-', 'o'), 'blur': (FAM_C['blur'], '-', 's'), 'weather': (FAM_C['weather'], '-', '^'), 'digital': (FAM_C['digital'], '--', 'D')}
fig, axf = plt.subplots(figsize=(FULL, 1.9), layout='constrained')   # drawn at the text width it is included at, below (a) and (b)
axf.axhline(0, color=TOK_C, lw=0.9, zorder=1)
for g, cos in GROUPS.items():
    col, ls, mk = styles[g]
    tok = np.mean([cand_gain('pixel', co) for co in cos])
    axf.plot(blocks, [np.mean([cand_gain(f'b{k}', co) for co in cos]) - tok for k in blocks], marker=mk, ms=3.0, lw=1.0, color=col, ls=ls, label=g, zorder=3)
axf.text(11.35, -0.75, 'TokAlign + NEO', color=TOK_C, ha='right', va='top')
noise_add = [np.mean([cand_gain(f'b{k}', co) for co in GROUPS['noise']]) - np.mean([cand_gain('pixel', co) for co in GROUPS['noise']]) for k in blocks]
YLO = -6.0; axf.set_ylim(YLO, 9.0)   # the y-axis is cut at -6 so the other families stay readable; noise below it is written out
off = [(k, v) for k, v in zip(blocks, noise_add) if v < YLO]
axf.text(11.35, YLO + 0.4, f'noise, blocks 1 to {off[-1][0]}: ' + ', '.join(f'{v:.1f}'.replace('-', '\u2212') for _, v in off), color=FAM_C['noise'], ha='right', va='bottom')
axf.set_ylabel('$\\Delta$ top-1 (pt)'); axf.legend(loc='upper right', ncol=4, handlelength=1.6, columnspacing=0.8, borderaxespad=0.1, handletextpad=0.3)
axf.grid(True, axis='y', color=C['grid'], lw=0.5); axf.set_axisbelow(True)
axf.set_xticks(blocks); axf.set_xlim(0.5, 11.5); axf.set_xlabel('LayerAlign block (TokAlign and NEO always on)')
axf.set_title('(c) adding LayerAlign after block $k$, ViT-B/16 on ImageNet-C', loc='left')
save(fig, 'depth_family')

# ---------- Figure S3: where the shift appears: z of the spectral drift at every site, and the best site per corruption
dr = T['drift_vitb']; K = dr['k_batches']
CORR_ORDER = [co for g in GROUPS.values() for co in g]
Z = np.array([[np.mean([dr['z_spec_first_k'][f'{co}-{sev}'][s] for sev in (3, 5)]) for s in SITES] for co in CORR_ORDER])
best = [max(SITES, key=lambda s: cand_gain(s, co)) for co in CORR_ORDER]   # the most accurate of the 12 candidates
fig, ax = plt.subplots(figsize=(4.5, 2.5), layout='constrained')   # drawn at the 4.5 in it is included at: 8 pt text stays 8 pt
im = ax.imshow(np.log10(np.clip(Z, 1, None)), cmap='Purples', aspect='auto', vmin=0, vmax=max(2.0, float(np.log10(Z.max()))))
ax.scatter([SITES.index(b) for b in best], np.arange(len(CORR_ORDER)), marker='o', s=14, facecolors='white', edgecolors=C['ink'], linewidths=0.6, zorder=3, label='most accurate candidate')
ax.scatter(Z.argmax(1), np.arange(len(CORR_ORDER)), marker='s', s=46, facecolors='none', edgecolors=C['ink'], linewidths=0.8, zorder=4, label='largest drift')
ax.set_xticks(xs); ax.set_xticklabels(['px'] + [s[1:] for s in SITES[1:]]); ax.set_xlabel('drift measured at the pixels (px) or after block $k$')
ax.set_yticks(np.arange(len(CORR_ORDER))); ax.set_yticklabels([seg_name(co + '-5').split('\n')[0] for co in CORR_ORDER]); ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05); cb.set_label(f'drift z (first {K} batches), log$_{{10}}$'); cb.outline.set_visible(False)
ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), borderaxespad=0.0, handletextpad=0.3, ncol=2)
save(fig, 'drift_depth')

# ---- Figure 2: (a) the calibration from real design data, (b) one batch of the calibrated cascade; full text width
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
TOK = '#1f8a70'                                               # TokAlign, the map at the pixels
LAY, LAY_FILL = C['accent'], '#dce8f6'                        # LayerAlign, the same map after a block
W, H = FULL, 1.68
LFI = D['exit']['site_choice']['inc']['label_free']
fig = plt.figure(figsize=(W, H))
def fx(x):                                                    # figure x (in) -> fraction
    return x / W
# ---------- (a) calibration: the 12 candidates (TokAlign always on, LayerAlign after block k) -> (1) main block -> (2) branches
fig.text(fx(0.02), 1.60 / H, '(a) calibration, once, on the unlabeled calibration set', ha='left', va='center', color=C['host_dark'])
TY = 1.40                                                     # one height for the three headers of (a), just above the plot tops
fig.text(fx(0.05), TY / H, '12 candidates', ha='left', va='center')
CW, CG, X0S = 0.046, 0.013, 0.36                              # block cell width and gap (in), left edge of the twelve blocks
def strip(y, k):
    """One candidate: TokAlign at the pixels (green), the twelve blocks (gray), LayerAlign after block k (blue, none if k is None)."""
    fig.patches.append(Rectangle((fx(X0S - 0.045), (y - 0.035) / H), 0.022 / W, 0.07 / H, transform=fig.transFigure, fc=TOK, ec='none'))
    x = X0S
    for j in range(1, 13):
        fig.patches.append(Rectangle((fx(x), (y - 0.028) / H), CW / W, 0.056 / H, transform=fig.transFigure, fc='#dedede', ec=C['host'], lw=0.4))
        x += CW + CG
        if k == j:
            fig.patches.append(Rectangle((fx(x - CG - 0.004), (y - 0.04) / H), (CG + 0.008) / W, 0.08 / H, transform=fig.transFigure, fc=LAY, ec='none', zorder=3))
    fig.text(fx(X0S - 0.07), y / H, 'none' if k is None else str(k), ha='right', va='center')
YC = 0.86                                                     # vertical centre of the plots and of every arrow in (a)
fig.patches.append(FancyArrowPatch((fx(1.11), YC / H), (fx(1.23), YC / H), transform=fig.transFigure, arrowstyle='-|>', mutation_scale=6, lw=0.7, color=C['host_dark'], shrinkA=0, shrinkB=0))
ks = list(range(1, 12))                                       # main-block candidates: LayerAlign after blocks 1 to 11
a1 = fig.add_axes([fx(1.46), 0.40 / H, 0.80 / W, 0.92 / H])
ent = [LFI['trunk_mean_entropy'][f'px+b{k}'] for k in ks]; kt = ks[int(np.argmin(ent))]
a1.axvline(0.5, color=C['host_light'], lw=0.5, zorder=1)                    # TokAlign alone ('none') stands apart from the blocks
a1.plot([0], [LFI['trunk_mean_entropy']['px']], marker='o', ms=2.6, color=LAY, ls='none')
a1.plot(ks, ent, marker='o', ms=2.6, lw=0.9, color=LAY)
a1.scatter([kt], [min(ent)], marker='o', s=60, facecolors='none', edgecolors=LAY, linewidths=1.0, zorder=4)
a1.annotate(f'main = {kt}', (kt, min(ent)), xytext=(0.62, 0.92), textcoords='axes fraction', ha='center', va='top', color=LAY,
            arrowprops=dict(arrowstyle='-', color=LAY, lw=0.6, shrinkA=0, shrinkB=5))
a1.set_ylabel('mean entropy', labelpad=2)
a1.set_xticks([0, 6, 11]); a1.set_xticklabels(['none', '6', '11']); a1.set_yticks([]); a1.set_xlabel('LayerAlign block', labelpad=1)
a1.set_xlim(-0.8, 11.8); a1.grid(True, axis='y', color=C['grid'], lw=0.5)
fig.patches.append(FancyArrowPatch((fx(2.31), YC / H), (fx(2.43), YC / H), transform=fig.transFigure, arrowstyle='-|>', mutation_scale=6, lw=0.7, color=C['host_dark'], shrinkA=0, shrinkB=0))
a2 = fig.add_axes([fx(2.79), 0.40 / H, 0.56 / W, 0.92 / H])
me = LFI['second_opinion_mixture_entropy']
others = [k for k in range(1, 12) if k != kt]                # branch selection searches blocks 1 to 11
M = np.full((len(others), len(others)), np.nan)
for i, ka in enumerate(others):
    for j, kb in enumerate(others):
        if ka < kb:
            M[i, j] = me[f'px+b{ka}|px+b{kb}']
pa, pb = sorted(int(x[4:]) for x in LFI['second_opinion_pick_pair'].split('|'))
a2.imshow(np.ma.masked_invalid(M), cmap='Blues_r', aspect='auto', interpolation='nearest')
a2.add_patch(Rectangle((others.index(pb) - 0.5, others.index(pa) - 0.5), 1, 1, fill=False, ec=LAY, lw=1.2, zorder=4))
a2.annotate(f'branches\n{pa}, {pb}', (others.index(pb), others.index(pa)), xytext=(0.03, 0.11), textcoords='axes fraction', ha='left', va='center', color=LAY,
            linespacing=1.0, arrowprops=dict(arrowstyle='-', color=LAY, lw=0.6, shrinkA=0, shrinkB=4))
a2.set_xticks([others.index(k) for k in (1, 11)]); a2.set_xticklabels(['1', '11']); a2.set_yticks([others.index(k) for k in (1, 11)]); a2.set_yticklabels(['1', '11'])
a2.set_xlabel('deeper block', labelpad=1); a2.set_ylabel('shallower', labelpad=1)
for a_ in (a1, a2):
    for sp in ('top', 'right'):
        a_.spines[sp].set_visible(False)
fig.canvas.draw(); _r = fig.canvas.get_renderer()
_bb = a1.xaxis.label.get_window_extent(_r); YL = (_bb.y0 + _bb.y1) / 2 / fig.dpi   # the x labels' line (in)
for y, col, t in ((YL + 0.13, TOK, 'TokAlign, always on'), (YL, LAY, 'LayerAlign after block $k$')):   # the one colour key, its last line level with the x labels
    fig.patches.append(Rectangle((fx(0.06), (y - 0.035) / H), 0.022 / W, 0.07 / H, transform=fig.transFigure, fc=col, ec='none'))
    fig.text(fx(0.11), y / H, t, ha='left', va='center')
R0 = TY - 0.21; R1 = R0 - 0.14; DY = (R1 - (YL + 0.13 + 0.19)) / 4  # rows from under the header down to the key
for y, k in ((R0, None), (R1, 1), (R1 - 2 * DY, 6), (R1 - 4 * DY, 11)):
    strip(y, k)
for y in (R1 - DY, R1 - 3 * DY):
    fig.text(fx(X0S + 6 * (CW + CG) - CG / 2), y / H, '$\\vdots$', ha='center', va='center', color=C['host_dark'])
for a_, t in ((a1, '1. main block'), (a2, '2. branch blocks')):   # left edge of the header = left edge of the rotated y label
    fig.text(a_.yaxis.label.get_window_extent(_r).x0 / fig.bbox.width, TY / H, t, ha='left', va='center')
# ---------- (b) deployment, laid out left to right with one arrow length G between consecutive boxes
XB, SX = 3.50, 1.0
YT, YM, YB, BH = 1.09, 0.66, 0.23, 0.23                        # top row level with the plot tops of (a), bottom row with their axes
G = 0.08                                                       # arrow length between boxes (in)
def tx(x):
    return (XB + SX * x) / W
def fbox(x0, x1, y, text, fc='#ececec', ec=None):
    fig.patches.append(FancyBboxPatch((tx(x0), y / H), SX * (x1 - x0) / W, BH / H, boxstyle='round,pad=0,rounding_size=0.006', transform=fig.transFigure,
                                      fc=fc, ec=ec or C['host'], lw=0.8))
    fig.text((tx(x0) + tx(x1)) / 2, (y + BH / 2) / H, text, ha='center', va='center', fontsize=FS - 0.5)   # 7.5 pt inside the boxes of (b)
def fbar(x0, y, col):
    fig.patches.append(Rectangle((tx(x0), y / H), SX * 0.05 / W, BH / H, transform=fig.transFigure, fc=col, ec='none'))
def farrow(x0, y0, x1, y1, ls='-', col=None):
    fig.patches.append(FancyArrowPatch((tx(x0), y0 / H), (tx(x1), y1 / H), transform=fig.transFigure, arrowstyle='-|>', mutation_scale=6,
                                       lw=0.7, color=col or C['host_dark'], ls=ls, shrinkA=0, shrinkB=0))
fig.text(tx(0.01), 1.60 / H, '(b) deployment: one test batch', ha='left', va='center', color=C['host_dark'])
fig.text(tx(0.01), (YT + BH / 2) / H, 'main\npath', ha='left', va='center')
fig.text(tx(0.01), (YM + BH / 2) / H, 'branch,\nblock 11', ha='left', va='center', linespacing=1.0)
fig.text(tx(0.01), (YB + BH / 2) / H, 'branch,\nblock 4', ha='left', va='center', linespacing=1.0)
# main path: TokAlign | embed -> blocks 1-4 -> 5-6 | LayerAlign | 7-12 -> NEO -> H > theta? -> output
TB = 0.33; EM0, EM1 = TB + 0.07, TB + 0.45
B40, B41 = EM1 + G, EM1 + G + 0.28; B60, B61 = B41 + G, B41 + G + 0.27; LB = B61 + 0.01; B120, B121 = LB + 0.07, LB + 0.07 + 0.46
NEO0, NEO1 = B121 + G, B121 + G + 0.26; HX0, HX1 = NEO1 + G, NEO1 + G + 0.32; MX0, MX1 = NEO1 + G, NEO1 + G + 0.45
mid = YT + BH / 2
fbar(TB, YT, TOK); fbox(EM0, EM1, YT, 'embed'); farrow(EM1, mid, B40, mid)
fbox(B40, B41, YT, '1–4'); farrow(B41, mid, B60, mid)
fbox(B60, B61, YT, '5–6'); fbar(LB, YT, LAY); fbox(B120, B121, YT, '7–12'); farrow(B121, mid, NEO0, mid)
fbox(NEO0, NEO1, YT, 'NEO', fc='white'); farrow(NEO1, mid, HX0, mid)
fbox(HX0, HX1, YT, r'$H>\theta$?', fc=LAY_FILL, ec=LAY)
farrow(HX1, mid, HX1 + G, mid, col=LAY); fig.text(tx(HX1 + G + 0.02), mid / H, 'output', ha='left', va='center')
fig.text(tx(HX1 + 0.02), (mid + 0.05) / H, 'no', ha='left', va='bottom', color=LAY)
# branch after block 11: the tokens after block 6, before LayerAlign, run blocks 7-11, LayerAlign, block 12
K70, K71 = B120, B120 + 0.24; K12 = K71 + 0.07
farrow(B61 - 0.05, YT, K70, YM + BH / 2, ls='--', col=LAY)
fbox(K70, K71, YM, '7–11'); fbar(K71 + 0.01, YM, LAY); fbox(K12 + 0.01, B121, YM, '12'); farrow(B121, YM + BH / 2, NEO0, YM + BH / 2); fbox(NEO0, NEO1, YM, 'NEO', fc='white')
# branch after block 4: the saved tokens after block 4 get LayerAlign, then blocks 5-12
farrow(B41 - 0.05, YT, B60 - 0.02, YB + BH, ls='--', col=LAY)
fbar(B60 - 0.04, YB, LAY); fbox(B60 + 0.03, B121, YB, '5–12'); farrow(B121, YB + BH / 2, NEO0, YB + BH / 2); fbox(NEO0, NEO1, YB, 'NEO', fc='white')
fig.patches.append(FancyBboxPatch((tx(MX0), YB / H), SX * (MX1 - MX0) / W, (YM + BH - YB) / H, boxstyle='round,pad=0,rounding_size=0.006', transform=fig.transFigure,
                                  fc=LAY_FILL, ec=LAY, lw=0.8))
fig.text((tx(MX0) + tx(MX1)) / 2, (YB + YM + BH) / 2 / H, 'average\n' + r'$w_a{\propto}e^{-H_a}$', ha='center', va='center', linespacing=1.1)
farrow(NEO1, YM + BH / 2, MX0, YM + BH / 2); farrow(NEO1, YB + BH / 2, MX0, YB + BH / 2)
xy = (HX0 + HX1) / 2
farrow(xy, YT, xy, YM + BH, ls='--', col=LAY); fig.text(tx(xy + 0.04), (YT - 0.045) / H, 'yes', ha='left', va='center', color=LAY)   # above the dashed border
farrow(MX1 - 0.06, YM + BH, MX1 - 0.06, mid - 0.08, col=LAY)
# the dashed box holds what runs only for uncertain images: branch 4's LayerAlign (left of the box) aligns every image of the batch
BX0 = B60 - 0.04 + 0.05 + 0.015
fig.patches.append(FancyBboxPatch((tx(BX0), (YB - 0.06) / H), SX * (MX1 + 0.05 - BX0) / W, (YM + BH + 0.08 - YB + 0.06) / H, boxstyle='round,pad=0,rounding_size=0.008', transform=fig.transFigure,
                                  fc='none', ec=LAY, lw=0.7, ls='--'))
fig.text(tx(BX0 + 0.03), (YM + YB + BH) / 2 / H, r'only if $H>\theta$', ha='left', va='center', color=LAY)   # between the two branch rows
assert tx(HX1 + G + 0.36) < 1.0, 'Figure 2 (b): "output" would leave the figure'
save(fig, 'overview')


# ---------- Figure (supplement, main-text subset): the calibration signal across models and shifts. Per pair: accuracy of the
# pixel-plus-block versions (labels, only to check) and their mean prediction entropy (the signal), the pick circled, the best starred.
def signal_panels():
    """One panel per model-shift pair, rows = models, columns = shifts (C, C-bar, R, Sketch); None where the pair was not run."""
    LFV = D['exit']['site_choice']; RL = D['rule']; CA = D.get('ca', {})
    fixed = {'vitb_inc': LFV['inc']['label_free'], 'vits_inc': RL['vits']['pick_t6'], 'vitb_cbar': LFV['cbar']['label_free']}
    names = {'vitb': 'ViT-B', 'vits': 'ViT-S', 'deitb': 'DeiT-B', 'deits': 'DeiT-S', 'inc': 'C', 'cbar': '$\\overline{\\mathrm{C}}$', 'sketch': 'S', 'r': 'R'}
    grid = []
    for m in ('vitb', 'vits', 'deitb', 'deits'):
        for ds in ('inc', 'cbar', 'r', 'sketch'):
            key = f'{m}_{ds}'
            lf = fixed.get(key) or (CA[key]['signal'] if key in CA else None)
            neo = (LFV[ds]['fixed_mean']['neo'] if key in ('vitb_inc', 'vitb_cbar') else RL['vits']['sweep']['episodic']['neo'] if key == 'vits_inc'
                   else CA[key]['sweep']['episodic']['neo'] if key in CA else None)   # the frozen ViT with NEO alone on the calibration set, as in Figure 1
            grid.append((f'{names[m]}, {names[ds]}', lf if lf is not None and 'trunk_mean_entropy' in lf else None, neo))
    return grid
PANELS = signal_panels()
arms = ['px'] + [f'px+b{k}' for k in range(1, 12)]
ncol = 4; nrow = 4
fig, axes = plt.subplots(nrow, ncol, figsize=(FULL, 1.35 * nrow), layout='constrained')
for ax, (title, lf, neo) in zip(axes.flat, PANELS):
    if lf is None:
        ax.set_visible(False); continue
    acc = [lf['trunk_accuracy'][a] for a in arms]; ent = [lf['trunk_mean_entropy'][a] for a in arms]
    kpick, kbest = arms.index(lf['trunk_pick_by_entropy']), arms.index(lf['trunk_best_by_accuracy'])
    ax.axvline(0.5, color=C['host_light'], lw=0.5, zorder=1)                     # 'none' (TokAlign alone) stands apart from the blocks
    ax.axhline(neo, color=C['zero'], lw=0.8, zorder=2)                            # the frozen ViT with NEO alone (Figure 1's zero line)
    ax.plot(xs[:1], acc[:1], marker='o', ms=2.2, color=C['ink'], ls='none'); ax.plot(xs[1:], acc[1:], marker='o', ms=2.2, lw=0.9, color=C['ink'])
    ax.scatter([kbest], [acc[kbest]], marker='*', s=55, color=C['ink'], zorder=5)
    ax2 = ax.twinx(); ax2.plot(xs[:1], ent[:1], marker='s', ms=2.0, color=C['accent'], ls='none'); ax2.plot(xs[1:], ent[1:], marker='s', ms=2.0, lw=0.9, color=C['accent'], ls='--'); ax2.scatter([kpick], [ent[kpick]], marker='o', s=60, facecolors='none', edgecolors=C['accent'], linewidths=1.0, zorder=5)
    ax2.tick_params(axis='y', colors=C['accent'], length=2); ax2.spines['right'].set_visible(True); ax2.spines['right'].set_color(C['accent'])
    rho = lf['trunk_spearman_confidence_accuracy']; rho_s = '0.00' if abs(rho) < 0.005 else f'{rho:+.2f}'.replace('-', '\u2212')   # a zero without a sign and a true minus, as in the tables
    ax.set_title(f"{title}, $\\rho$ {rho_s}", loc='left', pad=2)
    ax.locator_params(axis='y', nbins=4); ax2.locator_params(axis='y', nbins=3)
    ax.margins(y=0.16); ax2.margins(y=0.16)                                         # the star and the circle stay inside the frame
    ax.set_xticks([0, 3, 6, 9, 11]); ax.set_xticklabels(['none', '3', '6', '9', '11']); ax.tick_params(length=2)
    ax.grid(True, axis='y', color=C['grid'], lw=0.5); ax.set_axisbelow(True)
for ax in axes[:, 0] if nrow > 1 else [axes[0]]:
    ax.set_ylabel('top-1 (%)')
fig.supxlabel('LayerAlign block (TokAlign and NEO always on)', fontsize=FS)
axes.flat[0].plot([], [], marker='o', ms=2.2, lw=0.9, color=C['ink'], label='accuracy (labels, check only)'); axes.flat[0].plot([], [], marker='s', ms=2.0, lw=0.9, color=C['accent'], ls='--', label='mean entropy (no labels)')
axes.flat[0].scatter([], [], marker='*', s=40, color=C['ink'], label='most accurate'); axes.flat[0].scatter([], [], marker='o', s=40, facecolors='none', edgecolors=C['accent'], label='selected (lowest entropy)')
axes.flat[0].plot([], [], color=C['zero'], lw=0.8, label='frozen ViT + NEO')
fig.legend(loc='outside upper center', ncol=5, handlelength=1.6, columnspacing=1.0, frameon=False)
save(fig, 'signal_grid')

# ---------- Figure (supplement): how many unlabeled images the calibration needs (ViT-B/16, from the saved design predictions)
SS = D['rule']['sample_size']
fig, (b1, b2) = plt.subplots(1, 2, figsize=(FULL, 1.9), layout='constrained', sharey=True, gridspec_kw={'width_ratios': [1.6, 1]})   # (a) spans 16 to 2,000
for b, col, mk, lab in (('inc', C['accent'], 'o', 'ImageNet-C'), ('cbar', C['cbar'], 's', r'ImageNet-$\overline{\mathrm{C}}$')):
    pooled = SS[b]['pooled_first_n_per_cell']; ns = sorted(int(n) for n in pooled)
    b1.plot(ns, [pooled[str(n)]['gain_over_pair'] for n in ns], marker=mk, ms=3, lw=1.0, color=col, label=lab)
    own = [n for n in ns if pooled[str(n)].get('own_runs_at_batch_n')]          # 16 and 32: the candidates run on those images alone
    b1.plot(own, [pooled[str(n)]['gain_over_pair'] for n in own], marker=mk, ms=3.6, ls='none', mfc='white', mec=col, mew=1.0, zorder=4)
    b1.axhline(SS[b]['full_rule']['gain_over_pair'], color=col, lw=0.6, ls=':')
    prev = None
    for n in ns:                                                 # the blocks picked, written where the pick changes
        d = pooled[str(n)]; pick = '{}/{},{}'.format(*(x[4:] for x in (d['trunk'], d['shallower'], d['deeper'])))
        if pick != prev:
            below = b == 'cbar' and n == 640                        # the one label that would sit on the curve if written above its point
            b1.annotate(pick, (n, d['gain_over_pair']), xytext=(0, -9 if below else 5), textcoords='offset points', ha='center', va='top' if below else 'bottom', fontsize=FS, color=col)
        prev = pick
    per = SS[b]['per_cell_first_k_batches']; Ks = sorted(int(k) for k in per)
    b2.plot([per[str(k)]['images_per_cell'] for k in Ks], [per[str(k)]['gain_over_pair'] for k in Ks], marker=mk, ms=3, lw=1.0, color=col, label=lab)
    b2.axhline(SS[b]['full_rule']['gain_over_pair'], color=col, lw=0.6, ls=':')
b1.set_xscale('log'); b1.set_xticks([16, 32, 64, 128, 192, 320, 640, 1280, 2000]); b1.set_xticklabels(['16', '32', '64', '128', '192', '320', '640', '1,280', '2,000']); b1.minorticks_off()
b1.set_xlabel('calibration images per domain'); b1.set_ylabel('gain over block-6 main path (pt)'); b1.set_title('(a) one calibration per benchmark', loc='left')
b2.set_xscale('log'); b2.set_xticks([64, 128, 192, 320, 640]); b2.set_xticklabels(['64', '128', '192', '320', '640']); b2.minorticks_off()
b2.set_xlabel('first images per domain (batches of 64)'); b2.set_title('(b) one calibration per domain', loc='left')
for b in (b1, b2):
    b.grid(True, axis='y', color=C['grid'], lw=0.5); b.set_axisbelow(True)
ylo, yhi = b1.get_ylim(); b1.set_ylim(ylo, yhi + 0.3 * (yhi - ylo))   # room above the curves for the legend
b1.legend(loc='upper left', ncol=2, handlelength=1.6, columnspacing=1.0, borderaxespad=0.1)
save(fig, 'calibration_size')
# ---------- Figure (supplement): accuracy against compute (forward passes, paper/compute_cost.py) and against time per batch
# (rule/timing and rule/timing_others, six test cells, every method timed in the setting of its accuracy runs), each point at its accuracy on
# the 30 test cells of tab:others: NEO, TokAlign, the main path, the cascade, ETA and SAR with NEO, PEA, PEA with views, FOA.
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_cost import VITB_GMACS, forward_passes
TM, TO = D['rule']['timing'], D['rule']['timing_others']; RL4 = D['rule']['held4']; EX4 = D['exit']['held4']['inc']
H4, XT = D['two_site']['held4_vitb']['episodic'], D['extra']
ACC = {'neo': H4['neo'], 'tok': H4['tok'], 'pair': EX4['episodic']['tok+place_b6'], 'b4b11': RL4['inc']['episodic']['rule_t6_b4b11'],
       'eta': H4['eta+neo'], 'sar': XT['sar_held4']['episodic']['sar+neo'],
       'pea': XT['pea_held4']['episodic']['pea'], 'peaviews': XT['pea_held4']['episodic']['pea_aug'], 'foa': XT['foa_held4']['episodic']['foa']}
FP = forward_passes(RL4['inc']['routed']['rule_t6_b4b11'], RL4['inc_abl']['routed']['rule_t6_b4'], RL4['inc_abl']['routed']['rule_t6_b11'],
                    D['rule']['random']['inc']['routed']['rule_t6_b4b11_random'])
pts = [  # (label, compute key, timing entry, colour, marker, filled, label placement for (a) and (b): ('offset', dx, dy) in points or ('data', x, y) with a leader line)
    ('NEO', 'neo', TM['neo'], C['host_dark'], 'o', True, ('offset', 0, -8), ('offset', 0, -8)),
    ('TokAlign', 'tok', TM['tok'], TOK_C, 'o', True, ('data', 1.3, 62.6), ('data', 0.93, 65.7)),
    ('main path', 'pair', TM['tok+place_b6'], C['accent'], 'o', True, ('data', 1.3, 64.6), ('data', 1.0, 68.6)),
    ('cascade', 'b4b11', TM['rule_t6_b4b11'], C['accent'], 'o', True, ('data', 1.9, 68.4), ('data', 3.6, 69.2)),
    ('ETA', 'eta', TM['eta+neo'], C['host_dark'], 's', True, ('offset', 0, -8), ('offset', 0, -8)),
    ('SAR', 'sar', TM['sar+neo'], C['host_dark'], 's', True, ('offset', 7, -3), ('offset', 7, -3)),
    ('PEA', 'pea', TO['pea'], C['host_dark'], 'o', True, ('offset', 0, 6), ('offset', 0, 6)),
    ('PEA with views', 'peaviews', TO['pea_aug'], C['host_dark'], 'o', True, ('offset', 0, -8), ('offset', 0, -8)),
    ('FOA', 'foa', TO['foa'], C['host_dark'], 'o', True, ('offset', 0, 6), ('offset', 0, 6)),
]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.4), layout='constrained', sharey=True)
for ax, panel in ((a1, 0), (a2, 1)):
    xs_, ys_ = [], []
    for lab, key, t, col, mk, filled, place_a, place_b in pts:
        x = FP[key] * VITB_GMACS if panel == 0 else t['x_neo']; y = ACC[key]; place = place_a if panel == 0 else place_b
        ax.scatter([x], [y], marker=mk, s=28, facecolors=col if filled else 'white', edgecolors=col, linewidths=1.0, zorder=3)
        if place[0] == 'offset':
            dx, dy = place[1:]
            ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords='offset points', ha='center' if dx == 0 else ('left' if dx > 0 else 'right'),
                        va='bottom' if dy > 0 else 'top', color=col)
        else:
            ax.annotate(lab, (x, y), xytext=(place[1] * (VITB_GMACS if panel == 0 else 1), place[2]), textcoords='data', ha='left', va='center', color=col,
                        arrowprops=dict(arrowstyle='-', color=C['host_light'], lw=0.6, shrinkA=0, shrinkB=3))
        xs_.append(x); ys_.append(y)
    ax.set_xscale('log'); ax.minorticks_off()
    if panel == 0:
        ax.set_xlim(0.72 * VITB_GMACS, 45 * VITB_GMACS); ax.set_xticks([20, 30, 50, 100, 200, 500]); ax.set_xticklabels(['20', '30', '50', '100', '200', '500'])
    else:
        ax.set_xlim(0.72, 45); ax.set_xticks([1, 2, 3, 5, 10, 30]); ax.set_xticklabels(['1', '2', '3', '5', '10', '30'])
    ax.grid(True, color=C['grid'], lw=0.5); ax.set_axisbelow(True)
    ax.set_ylim(min(ys_) - 1.5, max(ys_) + 2.5)
a1.set_xlabel('GMACs per image (log scale)'); a1.set_ylabel('top-1 (%), 30 test domains')
a2.set_xlabel('time per batch relative to NEO (log scale)')
a1.set_title('(a) accuracy against compute', loc='left'); a2.set_title('(b) accuracy against wall-clock time', loc='left')
save(fig, 'frontier')
print('figures written:', sorted(p.name for p in OUT.glob('*.pdf')))
