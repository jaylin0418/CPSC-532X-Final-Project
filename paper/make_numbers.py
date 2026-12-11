"""Writes paper/numbers.tex: every result number printed in the course report (paper/report/report.tex) as a macro \\pn{<key>}, formatted from results/paper_numbers.json. Differences, ranges and
counts are computed here from the stored values; the format of each number is the one the report prints. Hyper-
parameters, data sizes and numbers quoted from other papers stay literal in the .tex files (see
results/number_inventory.csv for the source of every number). Every claim the text makes about the numbers (which method
is above which, on how many pairs) is asserted here, so a changed score that breaks a sentence stops the build.

Key names keep the names of the code: 'design' or 'd' is the calibration set, 'held4', 'h' or 'heldout4' the test set, 'pair'
or 'base' the main path, 'stack' or 'casc' the cascade, 'px' or 'tok' TokAlign without LayerAlign, 'routed' the uncertain share.
Usage: python3 paper/make_numbers.py
"""
import json
import sys
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
J = json.loads((ROOT / 'results' / 'paper_numbers.json').read_text())
OUT = Path(__file__).resolve().parent / 'numbers.tex'
CORR = ('gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur', 'snow',
        'frost', 'fog', 'brightness', 'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression')
N = {}


def v(path):
    x = J
    for k in path.split('/'):
        x = x[k]
    return x


def fmt(x, spec):
    """Python format spec; 'up' + spec rounds half up on the shortest decimal form of x (how a value read off a table
    by hand is rounded)."""
    if spec.startswith('up'):
        q = Decimal(1).scaleb(-int(spec[-2]))
        return str(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))
    m = re.fullmatch(r'(\+?)\.(\d)f', spec)
    if m and isinstance(x, (int, float)) and np.isfinite(x):   # half up on the exact value: scores are means of multiples of 0.05, so ties are common
        d = Decimal(format(x, '.9f')).quantize(Decimal(1).scaleb(-int(m.group(2))), rounding=ROUND_HALF_UP)
        d = d.copy_abs() if d == 0 else d                          # no negative zero
        s = ('+' if m.group(1) and d >= 0 else '') + str(d)
    else:
        s = format(x, spec)
    return re.sub(r'^[+-](0(\.0+)?)$', r'\1', s)   # a zero prints without a sign


def put(key, x, spec='.2f'):
    assert key not in N, key
    N[key] = fmt(x, spec)


def P(x, nd=2):
    """x as it is printed (half up, nd decimals)."""
    return float(fmt(x, f'.{nd}f'))


def dP(a, b, nd=2):
    """A printed difference: the difference of the two operands as they are printed, so that it equals what a reader computes
    from them (an exact tie such as 66.995 prints 67.00, so 67.00 - 62.09 gives +4.91, not the unrounded +4.90)."""
    return P(a, nd) - P(b, nd)


def build():
    """Fills N with every printed number (key -> text)."""
    N.clear()
    # ---------------- Table S4: every method alone and with TokAlign in front (ImageNet-C test set, ViT-B/16)
    H4 = {'neo': 'two_site/held4_vitb', 'eta': 'two_site/held4_vitb', 'sar': 'extra/sar_held4', 'foa': 'extra/foa_held4', 'pea': 'extra/pea_held4', 'peaviews': 'extra/pea_held4'}
    hosts = {h: (f'{H4[h]}/episodic/{a}', f'{H4[h]}/episodic/{t}')   # key: (alone, with TokAlign)
             for h, a, t in (('neo', 'neo', 'tok'), ('eta', 'eta+neo', 'tok+eta+neo'), ('sar', 'sar+neo', 'tok+sar+neo'), ('foa', 'foa', 'tok+foa'),
                             ('pea', 'pea', 'tok+pea'), ('peaviews', 'pea_aug', 'tok+pea_aug'))}
    gain = {h: v(p[1]) - v(p[0]) for h, p in hosts.items()}
    for h, p in hosts.items():
        put(f'u.{h}.alone', v(p[0])); put(f'u.{h}.tok', v(p[1]))
    put('u.peaviews.gain', gain['peaviews'], '+.2f')
    put('u.main', v('two_site/held4_vitb/episodic/tok+place_b6'))   # the main path of Table 1
    ex = json.loads((ROOT / 'paper' / 'figures' / 'example_numbers.json').read_text())
    put('fig.s1.routed', 100 * ex['trunk_entropy']['routed_share_of_the_run'], '.1f')   # Figure S1: the uncertain share of its domain
    put('fig.s1.shrink', 100 * ex['cells']['gaussian_noise-5']['source_share_of_shrunk_cov'], '.1f')   # Figure S1: the source share of its shrunk covariance (eq. 1)
    casc = v('rule/held4/inc/episodic/rule_t6_b4b11')
    assert casc > max([v(p[0]) for p in hosts.values()] + [v('two_site/held4_vitb/episodic/tok+place_b6')]), 'tab:others bold and Results: the cascade is the best alone, above ETA, SAR, PEA and FOA'
    assert max(hosts, key=lambda h: v(hosts[h][1])) == 'eta', 'tab:others bolds ETA with NEO and TokAlign in the + TokAlign column'
    assert max(('eta', 'sar', 'foa', 'pea', 'peaviews'), key=lambda h: v(hosts[h][0])) == 'eta', 'Results: alone, ETA with NEO is the best of ETA, SAR, PEA and FOA ("at most u.eta.alone for them")'
    noviews = ('neo', 'eta', 'sar', 'foa', 'pea')
    put('u.range.lo', min(gain[h] for h in noviews), '+.2f'); put('u.range.hi', max(gain[h] for h in noviews), '+.2f')

    # ---------------- cost: the MACs of one ViT-B/16 forward pass
    from compute_cost import ALIGN, VITB_GMACS
    put('cost.gmacs', VITB_GMACS)
    put('cost.mainpath.pct', 100 * 2 * ALIGN, '.1f')                     # the main path's two alignments (covariance update and map each), in percent of a forward pass

    # ---------------- PEA on the calibration set with 3,000 and 20,000 source images (Section F)
    for k, p in (('pea.3k', 'pea_3k/pea'), ('pea.20k', 'pea_20k/pea')):
        put(k, v(f'design_vitb/{p}'), '.1f')

    two_site()
    early_exit()
    rule()
    models_datasets()
    splits()
    across()
    claims()
    return N


SITES = ('pixel',) + tuple(f'b{k}' for k in range(1, 12))   # the placements: the pixels and blocks 1 to 11 (after block 12 LayerAlign changes nothing)
GROUPS = {'noise': ('gaussian_noise', 'shot_noise', 'impulse_noise'), 'blur': ('defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur'),
          'weather': ('snow', 'frost', 'fog', 'brightness'), 'digital': ('contrast', 'elastic_transform', 'pixelate', 'jpeg_compression')}


EIGHT = ('vitb_inc', 'vits_inc', 'deitb_inc', 'deits_inc', 'vitb_cbar', 'vits_cbar', 'deitb_cbar', 'deits_cbar')   # the 8 model-corruption pairs, the rows of Table 3


def claims():
    """Claims of the text that rest on several printed numbers, checked on the printed values."""
    def G(k):
        x = N[k].replace('\\ensuremath{-}', '-').replace('\\ensuremath{', '').replace('}', '').replace(',', '')
        return float(x)
    # Table S2 branch gains: the difference of the printed accuracies (Tables 1, 2, S2) or of the printed Table 3 gains, the exact gain otherwise
    for key, r in v('rule')['review']['pairs'].items():
        if key in ('vitb_inc', 'vitb_cbar') or key.endswith(('_r', '_sketch')):
            g = dP(r['cascade'], r['main'])
        elif key in ('vits_inc', 'vits_cbar', 'deitb_inc', 'deitb_cbar', 'deits_inc', 'deits_cbar'):   # the other Table 3 rows
            g = G(f'ax.{key}.stack') - G(f'ax.{key}.base')
        else:
            g = r['gain']
        put(f'rc.{key}.gain', g, '+.2f')
    # Results and Conclusion: the cascade needs fewer GMACs per image than every other method of Table S4, and less than half of ETA's
    others = [G(f'rl.macs.{m}') for m in ('eta', 'sar', 'pea', 'peaviews', 'foa')]
    assert G('rl.macs.b4b11') < min(others) and G('rl.macs.b4b11') < G('rl.macs.eta') / 2, ('GMACs claims', G('rl.macs.b4b11'), others)
    for b, cb in (('inc', 'inc'), ('cbar', 'cb')):
        # Results heading "Each step improves accuracy on the corruptions" (Table 1)
        steps = [G(f'ex.h.{cb}.neo'), G(f'ex.h.{cb}.tok'), G(f'ex.h.{cb}.pair'), G(f'rl.h.{b}.b4b11')]
        assert steps == sorted(steps) and len(set(steps)) == 4, ('Results: each step improves accuracy', b, steps)
        # Results (Table 1): each branch alone adds less than the two together, their gains are partly additive, random images keep less than half
        g2, ga, gb = G(f'rl.h.{b}.b4b11.gain'), G(f'rl.h.{b}.b4.gain'), G(f'rl.h.{b}.b11.gain')
        assert max(ga, gb) < g2 < ga + gb, ('Results: single branches and additivity', b, g2, ga, gb)
        assert G(f'rl.ctl.{b}.random.gain') < g2 / 2, ('Results: random images keep less than half of the branch gain', b)
    # Results: the cascade outperforms ETA, SAR, PEA and FOA, alone and with TokAlign in front of them (Table S4)
    others = [G(f'u.{h}.{w}') for h in ('neo', 'eta', 'sar', 'foa', 'pea', 'peaviews') for w in ('alone', 'tok')]
    assert G('rl.h.inc.b4b11') > max(others), ('Results: the cascade above every other method, also with TokAlign in front', others)
    # D.2: on ImageNet-C-bar only blue noise loses
    cb = ('blue_noise_sample', 'brownish_noise', 'caustic_refraction', 'checkerboard_cutout', 'cocentric_sine_waves', 'inverse_sparkles', 'perlin_noise', 'plasma_noise', 'single_frequency_greyscale', 'sparkles')
    assert [c for c in cb if G(f'rl.h.cfam.{c}.gain') < 0] == ['blue_noise_sample'], 'D.2: blue noise is the only loss on C-bar'


def two_site():
    """The 12 candidates and the drift by depth (ViT-B/16, ImageNet-C calibration set), and the main path inside ETA (test set)."""
    T = v('two_site')
    sw, dr, d = T['sweep_vitb'], T['drift_vitb'], T['design_vitb']
    fam_gain = lambda per_cell, base, co: np.mean([per_cell[f'{co}-{s}'] - base[f'{co}-{s}'] for s in (3, 5)])
    # ---- the 12 candidates by family and per corruption (Figures S2 and S3): TokAlign without LayerAlign ('pixel') or TokAlign + LayerAlign after block k = 1..11
    PT = sw['frozen_tok_per_cell']; BL = [f'b{k}' for k in range(1, 12)]
    cfam = lambda s, g: np.mean([fam_gain(PT[s], sw['neo_per_cell'], co) for co in GROUPS[g]])
    for g in GROUPS:
        put(f'cf.tok.{g}', cfam('pixel', g), '+.1f')
    assert min(cfam('pixel', g) for g in GROUPS) > 0, 'C.1 and Figure S2a: adding TokAlign to NEO gains on every corruption family'
    add = {g: {s: cfam(s, g) - cfam('pixel', g) for s in BL} for g in GROUPS}
    assert max(add['noise'][s] for s in BL[:11]) <= 0, ('Figure S2: on noise no block of LayerAlign adds to TokAlign', add['noise'])
    put('cf.noise.min', -min(add['noise'].values()), '.1f')
    others = ('blur', 'weather', 'digital'); best_add = {g: max(BL, key=add[g].get) for g in others}
    assert all(b in ('b4', 'b5', 'b6', 'b7') for b in best_add.values()), ('Figure S2: the other families gain most after one of blocks 4 to 7', best_add)
    put('cf.add.hi', max(add[g][best_add[g]] for g in others), '+.1f')
    cbest = {co: max(['pixel'] + BL, key=lambda s: fam_gain(PT[s], sw['neo_per_cell'], co)) for co in CORR}
    put('cf.best.mid.n', sum(cbest[co] in ('b3', 'b4', 'b5', 'b6', 'b7', 'b8') for co in CORR), 'd')
    # ---- drift by depth (Figure S3): z of the spectral drift over the first k batches
    put('ts.dr.k', dr['k_batches'], 'd')
    assert dr['k_batches'] == 5, 'C.2: the drift reads the first 5 batches of a domain'
    zco = lambda co, s: np.mean([dr['z_spec_first_k'][f'{co}-{sev}'][s] for sev in (3, 5)])
    put('ts.dr.pixelmax.n', sum(zco(co, 'pixel') >= max(zco(co, s) for s in SITES) for co in CORR), 'd')   # the pixels are the placement of the largest drift
    put('ts.d.gain.twosite', dP(d['episodic']['tok+place_b6'], d['episodic']['neo']), '+.2f')   # the main path with block 6
    # Figure 1a and C.3: what LayerAlign after block k adds to TokAlign without LayerAlign (calibration set)
    ft = sw['frozen_tok_gain']; add = {k: ft[f'b{k}'] - ft['pixel'] for k in range(1, 12)}
    put('ts.cand.mid.lo', min(add[k] for k in range(4, 9)), '+.2f'); put('ts.cand.mid.hi', max(add[k] for k in range(4, 9)), '+.2f')
    put('ts.cand.early.max', -min(add[k] for k in (1, 2, 3)), '.2f')
    assert all(add[k] < 0 for k in (1, 2, 3)) and min(add[k] for k in range(4, 9)) > max(add[k] for k in (1, 2, 3, 9, 10, 11)), \
        ('C.3: LayerAlign adds most after blocks 4 to 8 and falls below TokAlign without LayerAlign after blocks 1 to 3', add)
    assert abs(ft['pixel'] - (d['episodic']['tok'] - d['episodic']['neo'])) < 1e-9 and abs(ft['b6'] - (d['episodic']['tok+place_b6'] - d['episodic']['neo'])) < 1e-9
    # C.2: with TokAlign on, the LayerAlign block of largest drift after TokAlign (first batches of each domain), per domain and
    # per benchmark (largest mean over the domains), against the lowest-entropy block 6; gains over NEO on the calibration set
    zt = dr['z_spec_first_k_after_tok']; ftc, neo_c = sw['frozen_tok_per_cell'], sw['neo_per_cell']
    dcells = [c for c in zt if c != 'clean']; blks = [s for s in dr['sites'] if s not in ('pixel', 'b12')]   # the LayerAlign candidates, blocks 1 to 11
    gdom = float(np.mean([ftc[max(blks, key=lambda s: zt[c][s])][c] - neo_c[c] for c in dcells]))
    kb = max(blks, key=lambda s: np.mean([zt[c][s] for c in dcells])); gben = float(np.mean([ftc[kb][c] - neo_c[c] for c in dcells]))
    gent = float(np.mean([ftc['b6'][c] - neo_c[c] for c in dcells]))
    put('ts.sel.drifttok.dom.gain', gdom, '+.2f'); put('ts.sel.drifttok.bench.gain', gben, '+.2f'); put('ts.sel.drifttok.bench.k', kb[1:], 's')
    assert abs(gent - float(N['ts.d.gain.twosite'])) < 0.005 and max(gdom, gben) < gent, ('C.2: the drift after TokAlign picks a worse block than the entropy', gdom, gben, gent)
    # ---- test set: the main path with block 6 inside ETA with NEO (ViT-B/16 and ViT-S/16), and ViT-S/16 with TokAlign (Table 3)
    for b, blk in (('hb', 'held4_vitb'), ('hs', 'held4_vits')):
        ep = T[blk]['episodic']
        put(f'ts.{b}.gain.etatwosite.over.etaneo', dP(ep['tok+eta+place_b6+neo'], ep['eta+neo']), '+.2f')
    put('ts.hs.ep.tok', T['held4_vits']['episodic']['tok'])


def early_exit():
    """NEO, TokAlign and the main path with block 6 on both test sets (ViT-B/16, Table 1), and the entropy-accuracy correlations
    of the ImageNet-C calibration. Prefixes ex. and sc."""
    E = v('exit')
    A = {'neo': 'neo', 'tok': 'tok', 'pair': 'tok+place_b6'}
    for bench in ('inc', 'cb'):
        ep = E['held4']['inc' if bench == 'inc' else 'cbar']['episodic']
        for k, a in A.items():
            put(f'ex.h.{bench}.{k}', ep[a])
        put(f'ex.h.{bench}.gainneo.pair', dP(ep['tok+place_b6'], ep['neo']), '+.2f')
    for k, a in A.items():
        put(f'ex.h.clean.{k}', E['held4']['inc']['clean'][a])
    lf = E['site_choice']['inc']['label_free']
    put('sc.inc.lf.trunk.rho', lf['trunk_spearman_confidence_accuracy'], '+.2f')
    put('sc.inc.lf.so.rho', lf['second_opinion_spearman_confidence_gain'], '+.2f')
    put('sc.inc.lf.so.rho.disagree', lf['second_opinion_spearman_disagreement_gain'], '+.2f')


def rule():
    """The calibrated cascade: test-set results (gains over the main path and NEO), the random-image control, streams, timing and compute, the
    calibration's picks, the calibration size (Table 2) and the bootstrap and threshold checks. Prefixes rl., t2. and rc."""
    R = v('rule'); E = v('exit')
    base = {'inc': E['held4']['inc'], 'cbar': E['held4']['cbar']}
    names = {'rule_t6_b4b11': 'b4b11', 'rule_t6_b4': 'b4', 'rule_t6_b11': 'b11', 'rule_t7_b5b11': 'own', 'tok+place_b7': 'pair7'}
    for key, f in R['held4'].items():
        bench = key.split('_')[0]; b = base[bench]
        pair, neo = b['episodic']['tok+place_b6'], b['episodic']['neo']
        for arm, acc in f['episodic'].items():
            k = f'rl.h.{bench}.{names[arm]}'
            D = dP if arm in ('rule_t6_b4b11', 'rule_t6_b4', 'rule_t6_b11', 'rule_t7_b5b11', 'tok+place_b7') else (lambda a, b: a - b)   # Tables 1 and 2 print these accuracies
            put(k, acc); put(k + '.gain', D(acc, pair), '+.2f'); put(k + '.gainneo', D(acc, neo), '+.2f')
            put(k + '.clean', f['clean'][arm]); put(k + '.cleand', D(f['clean'][arm], b['clean']['neo']), '+.2f')
            if arm in f['routed']:
                put(k + '.routed', 100 * f['routed'][arm], '.1f')
    # E.1: what calibrating on other shifts costs on ImageNet-C-bar (the ImageNet-C blocks against C-bar's own calibration)
    put('rl.h.cbar.mismatch', dP(R['held4']['cbar_own']['episodic']['rule_t7_b5b11'], R['held4']['cbar']['episodic']['rule_t6_b4b11']), '.2f')
    assert float(N['rl.h.cbar.mismatch']) > 0, 'E.1: calibrating on other shifts costs accuracy on C-bar'
    # ViT-S/16 on ImageNet-C: NEO, the uncertain share of the cascade, the most accurate candidate and theta (Tables 3 and S2)
    put('rl.vs.neo', v('two_site')['held4_vits']['episodic']['neo'])
    put('rl.vs.both.routed', 100 * R['vits']['held4']['routed']['rule_t6_b4b11'], '.1f')
    put('rl.vs.pick.best', R['vits']['pick_t6']['trunk_best_by_accuracy'][4:], 's')
    put('rl.vs.theta65', R['vits']['pick']['trunk_entropy_quantile']['0.65'])
    # the cascade on the calibration set itself (C.4), against the main path on the same images
    ref = v('two_site')['design_vitb']['episodic']
    put('rl.sl.design.gain', dP(R['slices']['design']['episodic']['rule_t6_b4b11'], ref['tok+place_b6']), '+.2f')
    # the random-image control of Table 1: the branches on a random share of the images
    for bench, f in R['random'].items():
        mp = base[bench]['episodic']['tok+place_b6']; acc = f['episodic']['rule_t6_b4b11_random']
        put(f'rl.ctl.{bench}.random', acc); put(f'rl.ctl.{bench}.random.gain', dP(acc, mp), '+.2f'); put(f'rl.ctl.{bench}.random.routed', 100 * f['routed']['rule_t6_b4b11_random'], '.1f')
    put('rl.ctl.inc.random.cleanabs', R['random']['inc']['clean']['rule_t6_b4b11_random'])
    # the two streams (Section F): ours, and ETA and SAR with NEO applied to the recorded head input and ETA with the main path inside
    t, te = R['streams']['table'], R['streams_eta']['table']
    for a, key in (('neo', 'neo'), ('tok+place_b6', 'pair'), ('rule_t6_b4b11', 'b4b11')):
        put(f'rl.st.cont.{key}', t[a]['cont'])
    for a, key in (('neo', 'neo'), ('rule_t6_b4b11', 'b4b11')):
        put(f'rl.st.cr.{key}', t[a]['cleanret_clean'])
    for a, key in (('eta+neo', 'etaneo'), ('sar+neo', 'sarneo'), ('tok+eta+place_b6+neo', 'etamainneo')):
        put(f'rl.st.cont.{key}', te[a]['cont'])
    put('rl.st.cont.etamainneo.vscascade', dP(te['tok+eta+place_b6+neo']['cont'], t['rule_t6_b4b11']['cont']), '+.2f')
    assert t['rule_t6_b4b11']['cont'] > max(t['tok+place_b6']['cont'], t['neo']['cont']), 'D.4: on the continual stream the cascade is above its main path and NEO'
    for a, key in (('eta+neo', 'etaneo'), ('sar+neo', 'sarneo')):
        put(f'rl.st.cont.cascade.vs.{key}', dP(t['rule_t6_b4b11']['cont'], te[a]['cont']), '+.2f')
    # wall-clock per batch relative to NEO, every arm in the setting of its accuracy runs: our rows, ETA and SAR with NEO from one run
    # (time_batches.py), PEA and FOA from a second run with its own NEO reference (time_others.py). 'pair' is the main path
    T, TO = R['timing'], R['timing_others']
    put('rl.cost.neo.ms', T['neo']['ms_per_batch'], '.0f'); put('rl.cost.others.neo.ms', TO['neo']['ms_per_batch'], '.0f')
    for a, key in (('neo', 'neo'), ('tok+place_b6', 'pair'), ('rule_t6_b4b11', 'b4b11'), ('eta+neo', 'eta'), ('sar+neo', 'sar')):
        put(f'rl.cost.{key}.x', T[a]['x_neo'])
    for a, key in (('pea', 'pea'), ('pea_aug', 'peaviews'), ('foa', 'foa')):
        put(f'rl.cost.{key}.x', TO[a]['x_neo'])
    # the orderings the text states (the Results, D.3 and E.2): per batch the cascade takes longer than ETA with NEO and
    # PEA without views, shorter than SAR with NEO, PEA with views and FOA (PEA and FOA from the second run, against its own NEO)
    assert T['eta+neo']['x_neo'] < T['rule_t6_b4b11']['x_neo'] < T['sar+neo']['x_neo']
    assert TO['pea']['x_neo'] < T['rule_t6_b4b11']['x_neo'] < min(TO['pea_aug']['x_neo'], TO['foa']['x_neo'])
    # analytic compute per batch in forward passes (paper/compute_cost.py), with the uncertain shares of the test runs
    from compute_cost import VITB_GMACS as GM, forward_passes
    u = R['held4']['inc']['routed']['rule_t6_b4b11']; ua = R['held4']['inc_abl']['routed']
    for key, fp in forward_passes(u, ua['rule_t6_b4'], ua['rule_t6_b11'], R['random']['inc']['routed']['rule_t6_b4b11_random']).items():
        put(f'rl.macs.{key}', fp * GM, '.1f')
    # per corruption on the test set for the cascade (mean of severities 3 and 5): ImageNet-C (rl.h.fam.*) and ImageNet-C-bar (rl.h.cfam.*)
    CBARC = ('blue_noise_sample', 'brownish_noise', 'caustic_refraction', 'checkerboard_cutout', 'cocentric_sine_waves', 'inverse_sparkles', 'perlin_noise', 'plasma_noise', 'single_frequency_greyscale', 'sparkles')
    for bench, corrs, pre in (('inc', CORR, 'rl.h.fam'), ('cbar', CBARC, 'rl.h.cfam')):
        f = R['held4'][bench]
        pc, bpc = f['per_cell']['rule_t6_b4b11'], base[bench]['per_cell']; mp = bpc['tok+place_b6']
        g3 = lambda d, co: np.mean([d[f'{co}-{s}'] for s in (3, 5)])
        gr = {}
        for co in corrs:
            put(f'{pre}.{co}.neo', g3(bpc['neo'], co), '.1f'); put(f'{pre}.{co}.pair', g3(mp, co), '.1f'); put(f'{pre}.{co}.stack', g3(pc, co), '.1f')
            gr[co] = (dP(g3(pc, co), g3(mp, co), 1), 100 * np.mean([f['routed_per_cell']['rule_t6_b4b11'][f'{co}-{s}'] for s in (3, 5)]))
            put(f'{pre}.{co}.gain', gr[co][0], '+.1f'); put(f'{pre}.{co}.routed', gr[co][1], '.1f')
        if bench == 'inc':
            rest = [c for c in corrs if c != 'glass_blur']
            assert max(gr, key=lambda c: gr[c][1]) == 'glass_blur' and spearmanr([gr[c][0] for c in rest], [gr[c][1] for c in rest])[0] > 0.6, \
                ('D.2: the branches tend to add more on the corruptions with more unsure images, glass blur (the most unsure) excepted', gr)
            assert [c for c in corrs if gr[c][0] <= 0] == ['elastic_transform'], ('Results: a gain on every ImageNet-C corruption but elastic transform', gr)
    put('rl.pick.cbar_t7.theta65', R['picks']['cbar_t7']['trunk_entropy_quantile']['0.65'])   # the C-bar quantile with block 7 as the main block
    put('rl.pick.cbar_t7.so.rho', R['picks']['cbar_t7']['second_opinion_spearman_confidence_gain'], '+.2f'); put('rl.pick.cbar_t7.so.rho.disagree', R['picks']['cbar_t7']['second_opinion_spearman_disagreement_gain'], '+.2f')
    put('rl.ss.inc.theta65', R['picks']['inc']['trunk_entropy_quantile']['0.65'])
    # the picks on the calibration set
    for key, pk in R['picks'].items():
        put(f'rl.pick.{key}.trunk', pk['trunk_pick_by_entropy'][4:], 's'); put(f'rl.pick.{key}.lo', pk['second_opinion_pick_shallower'][4:], 's'); put(f'rl.pick.{key}.hi', pk['second_opinion_pick_deeper'][4:], 's')
        put(f'rl.pick.{key}.gain', pk['second_opinion_pick_pair_gain'], '+.2f'); put(f'rl.pick.{key}.best.gain', pk['second_opinion_best_gain'], '+.2f')
        put(f'rl.pick.{key}.best', pk['second_opinion_best'].replace('px+b', '').replace('|', ' and '), 's')
    # how many unlabeled images the calibration needs (the saved calibration-set predictions)
    for bench, ss in R['sample_size'].items():
        first = [n for n, d in ss['pooled_first_n_per_cell'].items() if d['same_as_full']]
        assert first and all(d['same_as_full'] for m, d in ss['pooled_first_n_per_cell'].items() if int(m) >= int(first[0])), 'C.6: the full-sample picks from n images per cell up'
        put(f'rl.ss.{bench}.n.same', int(first[0]), ',d')
    # C.6: one calibration per domain from its first 3 batches (192 images), on the test set, against the full-sample cascade
    full = {'inc': R['held4']['inc']['episodic']['rule_t6_b4b11'], 'cbar': R['held4']['cbar_own']['episodic']['rule_t7_b5b11']}
    for bench in ('inc', 'cbar'):
        put(f'rl.fs.{bench}.k3.vsfull', dP(R['fewshot'][bench]['k3']['stack'], full[bench]), '+.2f')
    assert abs(float(N['rl.fs.inc.k3.vsfull'])) < 0.1 < float(N['rl.fs.cbar.k3.vsfull']), 'C.6: within 0.1 points of the full-sample cascade on C, above it on C-bar'
    # Table 2: test-set top-1 of the main path and of the cascade that the calibration picks from the first n calibration images per
    # domain, one calibration per benchmark (n = 16, 32, 64, 640 and all 2,000) or one per domain (its first 1, 3 or 10 batches). Each
    # pick is looked up in the test run of exactly that configuration.
    EX = E['held4']
    PN = R['pooled_n']
    cfg = lambda d: '{}/{},{}'.format(*(x[4:] for x in (d['trunk'], d['shallower'], d['deeper'])))
    t2 = {}
    for bench in ('inc', 'cbar'):
        put(f't2.{bench}.neo', EX[bench]['episodic']['neo'])
        pooled = R['sample_size'][bench]['pooled_first_n_per_cell']
        full_run, full_arm, full_main = ((R['held4']['inc'], 'rule_t6_b4b11', EX['inc']['episodic']['tok+place_b6']) if bench == 'inc' else
                                         (R['held4']['cbar_own'], 'rule_t7_b5b11', R['held4']['cbar_own']['episodic']['tok+place_b7']))
        for n in ('16', '32', '64', '640', '2000'):
            d = pooled[n]; c = cfg(d); T = d['trunk'][4:]
            if n == '2000':
                assert c == {'inc': '6/4,11', 'cbar': '7/5,11'}[bench]; t2[bench, n] = (full_main, full_run['episodic'][full_arm])
            else:
                f = PN[bench][n]; arm = 'rule_t{}_b{}b{}'.format(*c.replace('/', ',').split(','))
                t2[bench, n] = (f['episodic'][f'tok+place_b{T}'], f['episodic'][arm])
            put(f't2.{bench}.n{n}.cfg', c, 's'); put(f't2.{bench}.n{n}.main', t2[bench, n][0]); put(f't2.{bench}.n{n}.casc', t2[bench, n][1])
        for K in ('1', '3', '10'):
            f = R['fewshot'][bench][f'k{K}']; t2[bench, f'k{K}'] = (f['base'], f['stack'])
            put(f't2.{bench}.k{K}.main', f['base']); put(f't2.{bench}.k{K}.casc', f['stack'])
        full_main, full_casc = t2[bench, '2000']
        # the differences the text reads off the table
        small = [t2[bench, n] for n in ('64', '640')]     # the rows whose ImageNet-C main block is 5
        put(f't2.{bench}.full.gainneo', dP(full_casc, EX[bench]['episodic']['neo']), '+.2f')
        put(f't2.{bench}.n16.casc.gainneo', dP(t2[bench, '16'][1], EX[bench]['episodic']['neo']), '+.2f')
        put(f't2.{bench}.small.main.lo.abs', abs(dP(min(m for m, _ in small), full_main)), '.2f'); put(f't2.{bench}.small.casc.lo.abs', abs(dP(min(c for _, c in small), full_casc)), '.2f')
        assert (t2[bench, '16'][1] - EX[bench]['episodic']['neo']) / (full_casc - EX[bench]['episodic']['neo']) > 0.85, ('Results: 16 images per cell keep most of the gain', bench)
    # C.6: on ImageNet-C, calibrations from 64 to 640 images per domain pick main block 5
    PI = R['sample_size']['inc']['pooled_first_n_per_cell']
    assert {PI[n]['trunk'] for n in PI if 64 <= int(n) < 1280} == {'px+b5'} and int(N['rl.ss.inc.n.same'].replace(',', '')) == 1280, 'C.6: main block 5 from 64 to 640 images on C'
    # checks from the saved logits (scripts/analysis/review_checks.py): bootstrap intervals of the test-set branch gains, the entropy-accuracy
    # correlations and gaps on the calibration set (Table S2), and the share of images that run the branches. Prefix rc.
    rc = R['review']
    put('rc.bootstrap', rc['bootstrap_draws'], ',d')
    for key, r in rc['pairs'].items():
        put(f'rc.{key}.ci.lo', r['ci_images'][0], '+.2f'); put(f'rc.{key}.ci.hi', r['ci_images'][1], '+.2f')
        put(f'rc.{key}.cic.lo', r['ci_cells'][0], '+.2f'); put(f'rc.{key}.cic.hi', r['ci_cells'][1], '+.2f')
        put(f'rc.{key}.rho', r['rho_all'], '+.2f'); put(f'rc.{key}.rho4', r['rho_from_b4'], '+.2f'); put(f'rc.{key}.saved', r['entropy_saved_vs_px'], '.2f')
        put(f'rc.{key}.gap', r['gap'], '+.2f')
    corr = [k for k in rc['pairs'] if k.endswith('_inc') or k.endswith('_cbar')]
    put('rc.corr.n', len(corr), 'd')
    gap = {k: rc['pairs'][k]['gap'] for k in rc['pairs']}; aug = ('vitb_r', 'vitb_sketch', 'vits_r', 'vits_sketch')
    assert len(corr) == 8 and all(gap[k] > -0.5 for k in corr), ('Intro: the entropy pick within 0.5 points of the best candidate on all 8 corruption pairs', gap)
    assert sum(gap[k] == 0 for k in corr) == 4, ('Introduction: on the calibration set the entropy pick is the most accurate candidate on half of the 8 model-corruption pairs', gap)
    assert sum(gap[k] == 0 for k in aug) == 1 and sum(gap[k] < -0.5 for k in aug) == 3, ('abstract, C.3 and E.1: the pick is the most accurate in one of four AugReg pairs, more than half a point below in three', gap)
    assert gap['deits_sketch'] < -0.5 and -0.5 < gap['deitb_sketch'] < 0 and gap['deitb_r'] == 0, ('C.3: DeiT-S/16 misses on Sketch, DeiT-B/16 within half a point', gap)
    # Results and D.1: over domains, too, the interval excludes zero on every corruption pair
    assert all(rc['pairs'][k]['ci_cells'][0] > 0 for k in corr), {k: rc['pairs'][k]['ci_cells'] for k in corr}
    # Results and D.1: over images every corruption pair is above zero
    assert all(rc['pairs'][k]['ci_images'][0] > 0 for k in corr), {k: rc['pairs'][k]['ci_images'] for k in corr}
    for q, r in rc['theta'].items():
        tag = q.replace('.', '').replace('nat', '')
        put(f'rc.theta.q{tag}.gain', r['gain'], '+.2f'); put(f'rc.theta.q{tag}.unsure', r['unsure'], '.0f')
    # Section 3.3 and C.5: the share of images that run the branches (35% at the 0.65 quantile) against more and fewer
    more = [dP(rc['theta'][q]['gain'], rc['theta']['0.65']['gain']) for q in ('0.0', '0.3', '0.4', '0.5', '0.6')]
    assert min(more) >= 0, 'routing more images no longer adds: rewrite Section 3.3 and C.5'
    put('rc.theta.more.maxadd', max(more), '.2f')
    assert rc['theta']['0.8']['gain'] < rc['theta']['0.65']['gain'], 'routing 20% no longer loses: rewrite Section 3.4'


def models_datasets():
    """The other model-shift pairs: per pair the threshold, the most accurate candidate on the calibration set, the test-set
    top-1 of NEO and TokAlign with NEO and the uncertain share (Table S2), and where the most accurate block lies. Prefix ca. and sig."""
    CA = v('ca')
    for key, p in CA.items():
        if key.startswith('_') or not isinstance(p, dict) or 'calib' not in p:
            continue
        c = p['calib']; k = f'ca.{key}'
        put(k + '.theta', c['theta'])
        sig = p['signal']; best = sig['trunk_best_by_accuracy']; acc = sig['trunk_accuracy']
        put(k + '.best', best[4:] if best.startswith('px+b') else 'none', 's')
        sw = p['sweep']['episodic']; put(k + '.d.neo', sw['neo']); put(k + '.best.gainneo', acc[best] - sw['neo'], '+.2f')   # calibration-set accuracies are not printed
        h = p['held']
        put(k + '.h.neo', h['episodic']['neo']); put(k + '.h.px', h['episodic']['tok']); put(k + '.h.stack.routed', 100 * h['routed'][c['arm']], '.1f')
    # where the 12 candidates gain most over the 16 model-shift pairs (the calibration-set runs behind fig:signalgrid): the most accurate
    # candidate puts LayerAlign after one of blocks 4 to 8 on most pairs, and is TokAlign without LayerAlign or a later block on the rest
    lfe, lfv = v('exit/site_choice'), v('rule/vits')
    sig = {'vitb_inc': lfe['inc']['label_free'], 'vitb_cbar': lfe['cbar']['label_free'], 'vits_inc': lfv['pick_t6'],
           **{k: p['signal'] for k, p in CA.items() if isinstance(p, dict) and 'signal' in p}}
    best = {k: x['trunk_best_by_accuracy'] for k, x in sig.items()}
    mid = [k for k, b in best.items() if b.startswith('px+b') and 4 <= int(b[4:]) <= 8]
    assert len(best) == 16 and sorted(set(best) - set(mid)) == ['deits_sketch', 'vitb_r', 'vitb_sketch', 'vits_r', 'vits_sketch'], best
    put('sig.pairs.n', len(best), 'd'); put('sig.mid.n', len(mid), 'd')
    corr8 = [k for k in best if k.endswith(('_inc', '_cbar'))]                     # the 8 model-corruption pairs (main text)
    put('sig.corr.n', len(corr8), 'd'); put('sig.mid.corr.n', sum(k in mid for k in corr8), 'd')
    assert len(corr8) == 8 and all(k in mid for k in corr8), ('contribution 1: the most accurate block lies in 4 to 8 on all 8 model-corruption pairs', best)
    assert best['vitb_r'] == best['vits_r'] == 'px' and best['vitb_sketch'] == best['vits_sketch'] == 'px+b11' and best['deits_sketch'] == 'px+b9'   # the exceptions C.3 names


def splits():
    """The images of every benchmark (scripts/analysis/check_splits.py, Table tab:data): distinct originals per split, the versions
    scored, the overlaps of source, calibration and test images (all zero), the IDs every run used, the pairing check of the ImageNet-C and
    ImageNet-C-bar files with their validation originals, and the source statistics recomputed from their IDs."""
    S = v('splits'); n, ov = S['imagenet']['n'], S['imagenet']['overlap']
    assert all(ov[k] == 0 for k in ('design&heldout4', 'design&source', 'source&heldout4', 'design&pea_source', 'heldout4&pea_source'))
    assert not S['runs']['mismatches'] and S['runs']['missing_files'] == 0
    put('sp.src', n['source'], ',d'); put('sp.dev', n['design'], ',d'); put('sp.test', n['heldout4'], ',d')
    # the other image sets of tokalign/data.py (heldout, heldout2, heldout3, not used by the report) and PEA's source images: disjoint from the three
    for x in ('heldout', 'heldout2', 'heldout3', 'pea_source'):
        assert all(ov.get(f'{a}&{b}', ov.get(f'{b}&{a}')) == 0 for a, b in ((x, 'design'), (x, 'source'), (x, 'heldout4')))
    assert n['heldout'] == n['heldout2'] == n['heldout3']
    put('sp.pea.src', n['pea_source'], ',d')
    for b, cells in (('inc', 15), ('cbar', 10)):
        f = S['files']
        assert f[f'{b}|design']['absent'] == f[f'{b}|heldout4']['absent'] == 0
        assert f[f'{b}|heldout4']['versions'] == n['heldout4'] * cells * 2 and f[f'{b}|design']['versions'] == n['design'] * cells * 2
        put(f'sp.{b}.corr', cells, 'd'); put(f'sp.{b}.test.ver', f[f'{b}|heldout4']['versions'], ',d'); put(f'sp.{b}.dev.ver', f[f'{b}|design']['versions'], ',d')
    for d in ('r', 'sketch'):
        x = S[d]; assert x['dev&test'] == 0
        put(f'sp.{d}.total', x['total_images'], ',d'); put(f'sp.{d}.dev', x['dev'], ',d'); put(f'sp.{d}.test', x['test'], ',d'); put(f'sp.{d}.classes', x['classes'], ',d')
    pr = S['pairing'].values()
    assert all(x['top1_same_id'] == 1.0 for x in pr)
    st = S['source_stats']
    assert max(st['source'].values()) < 1e-6 < 1e-3 < min(st['design'].values())   # the source IDs reproduce the saved statistics, the calibration IDs do not


def across():
    """One row per model-shift pair for Tables 3 and S2, on the test set: the calibration picks, the entropy's rank correlation on the
    calibration set, and the gains over NEO of the main path, the cascade, ETA with NEO and ETA with the main path or the cascade inside.
    Prefixes ax. and tok."""
    R, E, CA, TS = v('rule'), v('exit'), v('ca'), v('two_site')
    ES = CA['etastack']
    gains, ets_margin, vs_eta, ets_vseta, etm_vseta = {}, {}, {}, {}, {}   # per row: branch gain, ETA+cascade over ETA+main path, cascade over ETA, ETA+cascade and ETA+main path over ETA
    def row(key, trunk, lo, hi, rho, neo, base, stack, eta, etaours):
        nat = key.endswith(('_r', '_sketch'))
        shown = lambda col: nat or (key in ('vitb_inc', 'vitb_cbar') and col in ('base', 'stack')) or (key == 'vitb_inc' and col == 'eta')
        D = lambda a, col: dP(a, neo) if shown(col) else a - neo        # a gain over NEO, from printed accuracies where they are printed
        M = dP if nat or key in EIGHT else (lambda a, b: a - b)   # margins of printed cells (Tables 3 and S2)
        put(f'ax.{key}.pick', f'{trunk}/{lo},{hi}', 's'); put(f'ax.{key}.rho', rho, '+.2f')
        gb, gs, ge, go = D(base, 'base'), D(stack, 'stack'), D(eta, 'eta'), D(etaours, 'etaours')
        put(f'ax.{key}.base', gb, '+.2f'); put(f'ax.{key}.stack', gs, '+.2f'); put(f'ax.{key}.eta', ge, '+.2f'); put(f'ax.{key}.etaours', go, '+.2f')
        gains[key], vs_eta[key] = M(gs, gb), M(gs, ge)                     # margins between printed cells of the row
        gt = D(ES[key]['episodic'][f'tok+eta+rule_t{trunk}_b{lo}b{hi}+neo'], 'etastack')   # ETA with the cascade inside, same cells
        put(f'ax.{key}.etastack', gt, '+.2f'); ets_margin[key], ets_vseta[key], etm_vseta[key] = M(gt, go), M(gt, ge), M(go, ge)
    # ViT-B/16 and ViT-S/16 on ImageNet-C, calibrated on the ImageNet-C calibration set
    b = TS['held4_vitb']['episodic']; lfb = E['site_choice']['inc']['label_free']
    row('vitb_inc', 6, 4, 11, lfb['trunk_spearman_confidence_accuracy'], b['neo'], b['tok+place_b6'], R['held4']['inc']['episodic']['rule_t6_b4b11'], b['eta+neo'], b['tok+eta+place_b6+neo'])
    s = TS['held4_vits']['episodic']; lfs = R['vits']['pick_t6']
    row('vits_inc', 6, 4, 11, lfs['trunk_spearman_confidence_accuracy'], s['neo'], s['tok+place_b6'], R['vits']['held4']['episodic']['rule_t6_b4b11'], s['eta+neo'], s['tok+eta+place_b6+neo'])
    # ViT-B/16 on ImageNet-C-bar: its own calibration (main block 7)
    c = R['held4']['cbar_own']['episodic']; cb = E['held4']['cbar']['episodic']; lfc = E['site_choice']['cbar']['label_free']
    ec = CA['eta_vitb_cbar']['episodic']
    row('vitb_cbar', 7, 5, 11, lfc['trunk_spearman_confidence_accuracy'], cb['neo'], c['tok+place_b7'], c['rule_t7_b5b11'], ec['eta+neo'], ec['tok+eta+place_b7+neo'])
    # the other model-shift pairs
    for key, p in CA.items():
        if key.startswith('_') or not isinstance(p, dict) or 'held' not in p:
            continue
        cfg, h, sig, eta = p['calib'], p['held']['episodic'], p['signal'], p['eta']['episodic']; T = cfg['trunk']
        row(key, T, cfg['shallower'], cfg['deeper'], sig['trunk_spearman_confidence_accuracy'], h['neo'], h[f'tok+place_b{T}'], h[cfg['arm']],
            eta['eta+neo'], eta[f'tok+eta+place_b{T}+neo'])
    P16 = ['vitb_inc', 'vits_inc', 'vitb_cbar', 'vits_cbar', 'deitb_inc', 'deitb_cbar', 'vitb_sketch', 'vits_sketch', 'deitb_sketch', 'vitb_r', 'vits_r', 'deitb_r', 'deits_r', 'deits_sketch',
           'deits_inc', 'deits_cbar']
    assert len(set(P16)) == 16 and all(k in ets_margin for k in P16), 'D.1: every pair has its ETA runs'
    # contribution 3: without a gradient the cascade is above ETA with NEO on every corruption pair of Table 3
    assert all(vs_eta[k] > 0 for k in EIGHT), ('contribution 3', vs_eta)
    eight = [vs_eta[k] for k in EIGHT]
    assert all(float(N[f'ax.deits_{b}.stack']) > float(N[f'ax.deits_{b}.eta']) for b in ('inc', 'cbar')), 'contribution 3: the cascade is above ETA with NEO on all eight corruption pairs, DeiT-S/16 included'
    put('ax.vseta.lo', min(eight), '+.2f'); put('ax.vseta.hi', max(eight), '+.2f')              # Results: the margin over ETA with NEO on the 8 model-corruption pairs of Table 3
    # contributions 1 and 2: on the test sets of the 8 model-corruption pairs (Table 3), the main path gains over NEO and the branches add to it on every pair
    main8 = {k: float(N[f'ax.{k}.base']) for k in EIGHT}; br8 = {k: gains[k] for k in EIGHT}
    assert min(main8.values()) > 0 and min(br8.values()) > 0, ('contributions 1 and 2: main path above NEO, cascade above the main path on all 8 pairs', main8, br8)
    put('ax.main8.lo', min(main8.values()), '+.2f'); put('ax.main8.hi', max(main8.values()), '+.2f')
    put('ax.br8.lo', min(br8.values()), '+.2f'); put('ax.br8.hi', max(br8.values()), '+.2f')
    rho8 = {k: float(N[f'ax.{k}.rho']) for k in EIGHT}
    put('ax.rho8.min', min(rho8.values()), '+.2f'); put('ax.rho8.max', max(rho8.values()), '+.2f')   # Results: the rho range of the 8 rows of Table 3
    assert min(rho8.values()) > 0, ('Results: the entropy tracks accuracy on all 8 model-corruption pairs', rho8)
    # D.1: inside ETA the cascade beats the main path on all 16 pairs, and ETA with NEO on all but ViT-S/16 on ImageNet-R and Sketch
    assert all(ets_margin[k] > 0 for k in P16), ('D.1: the cascade inside ETA beats ETA with the main path inside on all sixteen pairs', ets_margin)
    assert all(etm_vseta[k] > 0 for k in EIGHT), ('D.1: ETA with the main path inside beats ETA with NEO on every model-corruption pair', etm_vseta)
    assert sorted(k for k in P16 if ets_vseta[k] <= 0) == ['vits_r', 'vits_sketch'], ('D.1: ETA with the cascade inside is above ETA with NEO on all pairs but ViT-S/16 on ImageNet-R and Sketch', ets_vseta)
    f = lambda k: float(N[k])
    # C.1: TokAlign added to LayerAlign after block 6 (calibration set) gains on all corruption pairs but DeiT-B/16 on C-bar, on every ImageNet-R pair
    # and on no Sketch pair
    to6 = v('tok_over_b6'); corr8 = [k for k in to6 if k.endswith(('_inc', '_cbar'))]; pos = [k for k in corr8 if to6[k] > 0]
    assert len(to6) == 16 and len(corr8) == 8 and [k for k in corr8 if k not in pos] == ['deitb_cbar'], ('C.1: TokAlign on top of LayerAlign', to6)
    assert all(to6[k] > 0 for k in to6 if k.endswith('_r')) and all(to6[k] < 0 for k in to6 if k.endswith('_sketch')), ('C.1: R and Sketch', to6)
    put('tok.b6.corr.pos.n', len(pos), 'd'); put('tok.b6.corr.lo', min(to6[k] for k in pos), '+.2f'); put('tok.b6.corr.hi', max(to6[k] for k in pos), '+.2f')
    put('tok.b6.deitb_cbar', to6['deitb_cbar'], '+.2f'); put('tok.b6.sketch.lo', min(to6[k] for k in to6 if k.endswith('_sketch')), '+.2f')
    put('tok.b6.sketch.hi', max(to6[k] for k in to6 if k.endswith('_sketch')), '+.2f')
    # Results: the most accurate block of the corruption pairs is 4 to 8
    bests = [E['site_choice'][b]['label_free']['trunk_best_by_accuracy'] for b in ('inc', 'cbar')] + [R['vits']['pick']['trunk_best_by_accuracy']] + \
            [CA[k]['signal']['trunk_best_by_accuracy'] for k in ('vits_cbar', 'deitb_inc', 'deitb_cbar', 'deits_inc', 'deits_cbar')]
    assert [min(int(b[4:]) for b in bests), max(int(b[4:]) for b in bests)] == [4, 8], ('Results: the most accurate block of the corruption pairs is 4 to 8', bests)
    # E.2: no pair selects TokAlign without LayerAlign as its main path, not even ImageNet-R for the AugReg ViTs
    picks16 = [E['site_choice'][b]['label_free']['trunk_pick_by_entropy'] for b in ('inc', 'cbar')] + [R['vits']['pick']['trunk_pick_by_entropy']] + [CA[k]['signal']['trunk_pick_by_entropy'] for k in P16 if k not in ('vitb_inc', 'vitb_cbar', 'vits_inc')]
    assert len(picks16) == 16 and 'px' not in picks16 and [CA[k]['signal']['trunk_pick_by_entropy'] for k in ('vitb_r', 'vits_r')] == ['px+b8', 'px+b8'], ('E.2: no pair picks TokAlign without LayerAlign', picks16)
    # E.2: TokAlign with NEO against NEO alone on the test images of the 16 pairs
    tokd = {k: ep['tok'] - ep['neo'] for k, ep in (('vitb_inc', E['held4']['inc']['episodic']), ('vitb_cbar', E['held4']['cbar']['episodic']), ('vits_inc', TS['held4_vits']['episodic']))}
    tokd.update({k: CA[k]['held']['episodic']['tok'] - CA[k]['held']['episodic']['neo'] for k in P16 if k not in tokd})
    tok_lose = sorted(k for k in P16 if tokd[k] < 0); put('tok.h.lose.n', len(tok_lose), 'd')
    assert tok_lose == sorted(['deitb_inc', 'deitb_cbar', 'deits_cbar', 'vitb_sketch', 'deitb_sketch', 'deits_sketch']), ('E.2: TokAlign with NEO below NEO', tokd)
    # contribution 1 and C.1: on the calibration set (Figure S2b), adding TokAlign to NEO gains on seven of the 8 model-corruption pairs
    SCx, RVx = v('exit/site_choice'), v('rule/vits')
    tokc = {'vitb_inc': SCx['inc']['label_free']['trunk_accuracy']['px'] - SCx['inc']['fixed_mean']['neo'],
            'vitb_cbar': SCx['cbar']['label_free']['trunk_accuracy']['px'] - SCx['cbar']['fixed_mean']['neo'],
            'vits_inc': RVx['pick_t6']['trunk_accuracy']['px'] - RVx['sweep']['episodic']['neo']}
    tokc.update({k: CA[k]['signal']['trunk_accuracy']['px'] - CA[k]['sweep']['episodic']['neo'] for k in EIGHT if k not in tokc})
    put('tok.d.win.corr.n', sum(tokc[k] > 0 for k in EIGHT), 'd')
    assert sorted(k for k in EIGHT if tokc[k] <= 0) == ['deitb_cbar'], ('contribution 1: TokAlign with NEO above NEO alone on 7 of 8 on the calibration set', tokc)
    # C.3: on the four pairs the entropy misses, the lowest-entropy candidate is a mid-depth block and every mid-depth block stays below NEO on the calibration set
    aug_nat = ('vitb_r', 'vits_r', 'vitb_sketch', 'vits_sketch')
    for k in ('vitb_r', 'vits_r', 'vits_sketch', 'deits_sketch'):
        sg = CA[k]['signal']; mid = [f'px+b{b}' for b in range(4, 9)]
        assert min(sg['trunk_mean_entropy'], key=sg['trunk_mean_entropy'].get) in mid and max(sg['trunk_accuracy'][a] for a in mid) < f(f'ca.{k}.d.neo'), ('C.3: mid-depth LayerAlign below NEO', k)
    assert max(aug_nat, key=lambda k: f(f'ca.{k}.best.gainneo')) == 'vits_sketch', 'Results: no AugReg block gains more than ViT-S/16 on Sketch'
    # abstract and Results on the natural shifts: little or a loss on the AugReg ViTs, where ETA wins, and DeiT-B/16's cascade above ETA on both shifts
    assert all(vs_eta[k] < 0 and f(f'ax.{k}.stack') < 1 for k in aug_nat), ('abstract and Results: little or a loss on the AugReg ViTs, ETA wins', vs_eta)
    assert f('ax.vits_sketch.stack') < 0 and all(vs_eta[k] > 0 for k in ('deitb_r', 'deitb_sketch')), 'Results: ViT-S/16 below NEO on Sketch, DeiT-B/16 above ETA'
    assert sorted(k for k in P16 if f(f'ax.{k}.base') < 0) == sorted(['vitb_r', 'vits_r', 'vits_sketch', 'deits_sketch']), 'D.1 and E.1: the main path falls below NEO on exactly the four natural-shift pairs the calibration misses'
    assert sorted(k for k in EIGHT if f(f'ax.{k}.eta') < 0) == ['deitb_cbar', 'deits_cbar', 'deits_inc'], 'E.2: ETA with NEO below NEO for DeiT-B/16 on ImageNet-C-bar and DeiT-S/16 on both corruption benchmarks'


def render(numbers):
    lines = ['% Generated by paper/make_numbers.py from results/paper_numbers.json; do not edit.',
             '\\providecommand{\\pn}[1]{\\ifcsname pn@#1\\endcsname\\csname pn@#1\\endcsname\\else\\errmessage{paper number #1 is not defined}\\fi}']
    minus = lambda t: ('\\ensuremath{-}' + t[1:]) if re.match(r'^-\d', t) else t   # a real minus sign in text and math mode
    lines += [f'\\expandafter\\def\\csname pn@{k}\\endcsname{{{minus(t)}}}' for k, t in numbers.items()]
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    build()
    OUT.write_text(render(N))
    print(f'{len(N)} numbers written to {OUT}')
