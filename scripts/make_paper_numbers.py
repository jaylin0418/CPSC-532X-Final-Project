"""Builds results/paper_numbers.json, the single source of every number in the report, from the scored run outputs
in results/scores/ (written by the score_* scripts and the analysis scripts), including the
where-to-align study (main-path dev run, depth sweeps, drift by depth, site selection). Nothing is computed
here except means of scored values and the selection of the reported arms. paper/make_numbers.py turns the result into
paper/numbers.tex and paper/make_figures.py into the figures.

    python scripts/make_paper_numbers.py            # -> results/paper_numbers.json
    python scripts/make_paper_numbers.py --check    # compare with the existing file instead of writing it
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / 'results' / 'scores'
OUT = ROOT / 'results' / 'paper_numbers.json'


def load(name):
    return json.loads((SCORES / f'{name}.json').read_text())


def pick(d, keys):
    return {k: d[k] for k in keys}


def build():
    """All numbers, read from results/scores/."""
    pea3k, pea20k = load('pea_design_vitb'), load('pea_design_vitb_src20k')     # PEA on the calibration set with 3,000 and 20,000 source images (Section F)
    D = {}
    D['design_vitb'] = {'pea_3k': pea3k['mean_cells'], 'pea_20k': pea20k['mean_cells']}
    D['two_site'] = two_site()
    D['exit'] = early_exit()
    D['extra'] = extra()
    D['rule'] = rule()
    D['ca'] = models_datasets()
    # what TokAlign adds to LayerAlign after block 6 on the calibration sets of the 16 model-shift pairs (C.1)
    tf = {'vitb_inc': 'forward_only_design_vitb_two_site', 'vitb_cbar': 'forward_only_design_vitb_cbar', 'vits_inc': 'forward_only_design_vits_rule_sweep',
          **{f'{m}_cbar': f'forward_only_design_{m}_cbar_ca' for m in ('vits', 'deitb', 'deits')}, **{f'{m}_inc': f'forward_only_design_{m}_ca_inc' for m in ('deitb', 'deits')},
          **{f'{m}_{ds}': f'forward_only_design_{m}_ca_{ds}' for m in ('vitb', 'vits', 'deitb', 'deits') for ds in ('r', 'sketch')}}
    D['tok_over_b6'] = {k: (lambda m: m['tok+place_b6'] - m['place_b6'])(load(f)['mean_30_cells']) for k, f in tf.items()}
    # the images of every benchmark, checked against the run records (scripts/analysis/check_splits.py)
    sc = load('split_check')
    D['splits'] = {**pick(sc, ('imagenet', 'r', 'sketch', 'files', 'pairing', 'source_stats')),
                   'runs': {k: sc['runs'][k] for k in ('manifests', 'logits_files', 'mismatches', 'missing_files')}}
    return D


TS_SITES = ('pixel',) + tuple(f'b{k}' for k in range(1, 13))


def two_site():
    """Where to align: the 12 candidates and the drift on the calibration set, and the test-set runs of both backbones."""
    d = load('forward_only_design_vitb_two_site')
    # the test set (heldout4) of both backbones: the forward-only arms and ETA with the main path's maps inside
    h4, e4 = load('forward_only_heldout4_vitb_exit'), load('eta_heldout4_vitb')
    h4s, e4s = load('forward_only_heldout4_vits_two_site'), load('eta_heldout4_vits')
    dr = load('drift_by_depth_design_vitb')
    cells = [c for c in d['per_cell']['neo'] if c != 'clean']
    # the candidates, TokAlign in every one (Figure 1a): TokAlign without LayerAlign at 'pixel', TokAlign plus LayerAlign after block k
    cand = load('forward_only_design_vitb_select')
    frozen_tok_cell = {s: d['per_cell']['tok'] if s == 'pixel' else (d if s == 'b6' else cand)['per_cell'][f'tok+place_{s}'] for s in TS_SITES}
    gain = lambda a, base: float(np.mean([a[c] - base[c] for c in cells]))
    held = lambda fo, et: {'episodic': {**fo['mean_30_cells'], **et['mean_30_cells']}, 'clean': {**fo['clean'], **et['clean']},
                           'per_cell_episodic': fo['per_cell'], 'per_cell_eta': et['per_cell']}
    T = {'design_vitb': {'episodic': d['mean_30_cells'], 'clean': d['clean'], 'per_cell': d['per_cell']},
         'sweep_vitb': {'frozen_tok_gain': {s: gain(frozen_tok_cell[s], d['per_cell']['neo']) for s in TS_SITES},
                        'frozen_tok_per_cell': frozen_tok_cell, 'neo_per_cell': d['per_cell']['neo']},
         'held4_vitb': held(h4, e4), 'held4_vits': held(h4s, e4s),
         'drift_vitb': {'k_batches': dr['k'], 'sites': dr['sites'],
                        'z_spec_first_k': {c: {s: dr['cells'][c]['frozen'][s]['spec']['z_first_k'] for s in dr['sites']} for c in dr['cells']},
                        'z_spec_first_k_after_tok': {c: {s: dr['cells'][c]['tok'][s]['spec']['z_first_k'] for s in dr['sites']} for c in dr['cells']}}}
    return T


def early_exit():
    """The heldout4 runs of NEO, TokAlign and the main path (both benchmarks, one clean cell) and the label-free block choice on the
    saved dev predictions (site_choice.py)."""
    def fo(name):
        f = load(name)
        return {'episodic': f['mean_30_cells'], 'clean': f['clean'], 'per_cell': f['per_cell'], 'cells': f['cells'], 'n_cells': f['n_cells'],
                **({'routed': f['routed_fraction'], 'routed_mean': f['routed_fraction_mean']} if 'routed_fraction' in f else {})}
    return {'held4': {'inc': fo('forward_only_heldout4_vitb_exit'), 'cbar': fo('forward_only_heldout4_vitb_cbar_exit')},
            'site_choice': {k: pick(load(f'site_choice_design_vitb{sfx}'), ('pair', 'oracle_per_cell', 'oracle_gain', 'per_cell_entropy_choice', 'per_cell_entropy_choice_gain', 'chosen_arm_counts', 'per_image_mixtures', 'fixed_mean', 'controls', 'second_opinions', 'label_free', 'k_warmup')) for k, sfx in (('inc', ''), ('cbar', '_cbar'))}}


def rule():
    """The calibrated cascade: its test-set runs, controls, streams and timing, and the calibration's picks and sample-size
    analyses on the calibration set."""
    def fo(name):
        f = load(name)
        return {'episodic': f['mean_30_cells'], 'clean': f['clean'], 'per_cell': f['per_cell'], 'cells': f['cells'], 'n_cells': f['n_cells'],
                'routed': f.get('routed_fraction_mean', {}), 'routed_per_cell': f.get('routed_fraction', {})}
    lf = lambda name: (lambda d: {k: d[k] for k in ('trunk_pick_by_entropy', 'trunk_best_by_accuracy', 'second_opinion_pick_shallower', 'second_opinion_pick_deeper',
                                                      'second_opinion_pick_pair', 'second_opinion_pick_pair_gain', 'second_opinion_best', 'second_opinion_best_gain',
                                                      'trunk_mean_entropy', 'trunk_accuracy', 'trunk_spearman_confidence_accuracy', 'trunk_entropy_quantile', 'routed_share_at_theta',
                                                      'second_opinion_spearman_confidence_gain', 'second_opinion_spearman_disagreement_gain') if k in d})(load(name)['label_free'])
    ss = lambda name: pick(load(name), ('pair', 'full_rule', 'pooled_first_n_per_cell', 'per_cell_first_k_batches'))
    held = {k: fo(n) for k, n in (('inc', 'forward_only_heldout4_vitb_rule'), ('cbar', 'forward_only_heldout4_vitb_cbar_rule'),
                                 ('inc_abl', 'forward_only_heldout4_vitb_rule_abl'), ('cbar_abl', 'forward_only_heldout4_vitb_cbar_rule_abl'),
                                 ('cbar_own', 'forward_only_heldout4_vitb_cbar_rule_own'))}   # ImageNet-C-bar with its own calibration (7 / 5, 11)
    vits = {k: fo(n) for k, n in (('sweep', 'forward_only_design_vits_rule_sweep'), ('held4', 'forward_only_heldout4_vits_rule'))}
    vits['pick_t6'], vits['pick'] = lf('site_choice_design_vits_rule_t6'), lf('site_choice_design_vits_rule')
    slices = {'design': fo('forward_only_design_vitb_rule')}   # the cascade on the calibration set itself (Section C.4)
    random = {k: fo(n) for k, n in (('inc', 'forward_only_heldout4_vitb_rule_random'), ('cbar', 'forward_only_heldout4_vitb_cbar_rule_random'))}
    streams = pick(load('streams_heldout4_vitb_rule'), ('table',))
    streams_eta = pick(load('streams_heldout4_vitb_eta'), ('table',))   # ETA and SAR on the same streams
    # the timing run of every row with a time in Table 1 and Table S4, each in the setting of its accuracy runs (NEO, TokAlign,
    # the main path, the calibrated cascade, each branch alone, random images, ETA with NEO, SAR with NEO)
    timing = load('timing_heldout4_vitb_tables')       # six cells of the test set (scripts/cost/time_batches.py --split heldout4)
    others = load('timing_heldout4_vitb_others')       # the same cells (scripts/cost/time_others.py --split heldout4)
    # one calibration per domain from its first K calibration batches (K = 1, 3, 10): one scored file per cell, the picks of that cell's
    # first K batches run on its test images; NEO per cell from the test file of the main path
    fewshot = {}
    for bench, ssname, neoname in (('inc', 'rule_sample_size_design_vitb', 'forward_only_heldout4_vitb_exit'), ('cbar', 'rule_sample_size_design_vitb_cbar', 'forward_only_heldout4_vitb_cbar_exit')):
        first_k = load(ssname)['per_cell_first_k_batches']; neo = load(neoname)['per_cell']['neo']
        for K in ('1', '3', '10'):
            picks = first_k[K]['picks']; rows = {}
            for cell, (t, e, l) in picks.items():
                name = f'forward_only_heldout4_vitb_fewshot_{cell}' if K == '3' else f'forward_only_heldout4_vitb_fewshot_k{K}_{cell}'
                f = load(name); T, E, L = (x[4:] for x in (t, e, l))
                rows[cell] = {'picks': f'{T}/{E},{L}', 'neo': neo[cell], 'base': f['per_cell'][f'tok+place_b{T}'][cell], 'stack': f['per_cell'][f'rule_t{T}_b{E}b{L}'][cell],
                              'routed': f.get('routed_fraction', {}).get(f'rule_t{T}_b{E}b{L}', {}).get(cell)}
            fewshot.setdefault(bench, {})[f'k{K}'] = {'per_cell': rows, 'n_cells': len(rows), 'images_per_cell': first_k[K]['images_per_cell'],
                                                      'neo': sum(r['neo'] for r in rows.values()) / len(rows), 'base': sum(r['base'] for r in rows.values()) / len(rows),
                                                      'stack': sum(r['stack'] for r in rows.values()) / len(rows)}
    # Table 2: one test run per benchmark and n, with the blocks and threshold of the calibration from the first n images per cell
    pooled_n = {b: {n: fo(f'forward_only_heldout4_vitb{pre}_rule_n{n}') for n in ('16', '32', '64', '640')} for b, pre in (('inc', ''), ('cbar', '_cbar'))}
    return {'picks': {'inc': lf('site_choice_design_vitb'), 'cbar_t6': lf('site_choice_design_vitb_cbar'), 'cbar_t7': lf('site_choice_design_vitb_cbar_t7')},
            'sample_size': {'inc': ss('rule_sample_size_design_vitb'), 'cbar': ss('rule_sample_size_design_vitb_cbar')},
            'fewshot': fewshot, 'pooled_n': pooled_n,
            'review': load('review_checks'),   # scripts/analysis/review_checks.py
            'held4': held, 'vits': vits, 'slices': slices, 'random': random, 'streams': streams, 'streams_eta': streams_eta,
            'timing': {a: {'ms_per_batch': t['ms_per_batch'], 'x_neo': t['x_neo'], 'acc_6cells': t['acc_cells']} for a, t in timing.items() if isinstance(t, dict) and 'x_neo' in t},
            'timing_others': {a: {'ms_per_batch': t['ms_per_batch'], 'x_neo': t['x_neo'], 'acc_6cells': t['acc_cells']} for a, t in others.items() if isinstance(t, dict) and 'x_neo' in t}}


def models_datasets():
    """The calibrated cascade on the other model-shift pairs: per pair the calibration-set run of the 12 candidates (accuracy and
    mean entropy of each), the calibration file, the test run and the ETA run."""
    out = {}
    for model in ('vitb', 'vits', 'deitb', 'deits'):
        for ds in ('inc', 'cbar', 'r', 'sketch'):
            split = 'heldout4' if ds in ('inc', 'cbar') else 'heldout'
            tag = f'{model}_cbar_ca' if ds == 'cbar' else f'{model}_ca_{ds}'      # ImageNet-C-bar runs are tagged _cbar_ca
            names = {'sweep': f'forward_only_design_{tag}', 'pick_t6': f'site_choice_design_{tag}_t6', 'pick': f'site_choice_design_{tag}',
                     'calib': f'calib_{model}_{ds}', 'held': f'forward_only_{split}_{tag}', 'eta': f'eta_{split}_{tag}'}
            if not (SCORES / f"{names['calib']}.json").exists():   # ViT-B/16 on C and C-bar and ViT-S/16 on C have their own files (rule())
                continue
            pair = {'calib': load(names['calib'])}
            sw = load(names['sweep']); pair['sweep'] = {'episodic': sw['mean_30_cells'], 'clean': sw['clean'], 'n_cells': sw['n_cells']}
            t6 = load(names['pick_t6'])['label_free']
            pair['signal'] = pick(t6, ('trunk_mean_entropy', 'trunk_accuracy', 'trunk_pick_by_entropy', 'trunk_best_by_accuracy', 'trunk_spearman_confidence_accuracy'))
            for k in ('held', 'eta'):
                f = load(names[k]); pair[k] = {'episodic': f['mean_30_cells'], 'clean': f['clean'], 'per_cell': f['per_cell'], 'routed': f.get('routed_fraction_mean', {}), 'routed_per_cell': f.get('routed_fraction', {}), 'n_cells': f['n_cells']}
            if ds in ('r', 'sketch'):                              # the clean cell of ETA from the test originals of ImageNet-C
                pair['eta']['clean'] = load(names['eta'] + '_clean4')['clean']
            out[f'{model}_{ds}'] = pair
    # ETA with the cascade inside, and ETA on ImageNet-C-bar for ViT-B/16, on the test cells of each pair (Tables 3 and S2)
    stack_files = {'vitb_inc': 'eta_heldout4_vitb_stack', 'vits_inc': 'eta_heldout4_vits_stack', 'vitb_cbar': 'eta_heldout4_vitb_cbar_ca_stack'}
    for model in ('vits', 'deitb', 'deits'):
        stack_files[f'{model}_cbar'] = f'eta_heldout4_{model}_cbar_ca_stack'
    for model in ('deitb', 'deits'):
        stack_files[f'{model}_inc'] = f'eta_heldout4_{model}_ca_inc_stack'
    for model in ('vitb', 'vits', 'deitb', 'deits'):
        for ds in ('r', 'sketch'):
            stack_files[f'{model}_{ds}'] = f'eta_heldout_{model}_ca_{ds}_stack'
    out['etastack'] = {}
    for key, name in stack_files.items():
        f = load(name); out['etastack'][key] = {'episodic': f['mean_30_cells'], 'clean': f['clean'], 'routed': f.get('routed_fraction_mean', {}), 'n_cells': f['n_cells'], 'file': name}
        if key.endswith(('_r', '_sketch')):                       # as above, the clean cell from the test originals of ImageNet-C
            out['etastack'][key]['clean'] = load(name + '_clean4')['clean']
    f = load('eta_heldout4_vitb_cbar_ca'); out['eta_vitb_cbar'] = {'episodic': f['mean_30_cells'], 'clean': f['clean'], 'n_cells': f['n_cells']}
    return out


def extra():
    """SAR, PEA and FOA on the test set (scored once)."""
    h = load('sar_heldout4_vitb')
    pea4, foa4 = load('pea_heldout4_vitb_src20k'), load('foa_heldout4_vitb')
    assert h['n_cells'] == pea4['n_cells'] == foa4['n_cells'] == 30 and None not in pea4['clean'].values() and None not in foa4['clean'].values(),         'SAR, PEA and FOA on the 30 cells and the clean cell of the test set'
    return {'pea_held4': {'episodic': pea4['mean_cells'], 'clean': pea4['clean']},
            'foa_held4': {'episodic': foa4['mean_cells'], 'clean': foa4['clean']},
            'sar_held4': {'episodic': h['mean_30_cells'], 'clean': h['clean'], 'per_cell': h['per_cell'], 'n_cells': h['n_cells']}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', nargs='?', const=str(OUT), default=None, metavar='JSON',
                    help='compare with this file (default results/paper_numbers.json) instead of writing it')
    args = ap.parse_args()
    D = build()
    if args.check:
        old = json.loads(Path(args.check).read_text())
        diffs = compare(old, D)
        print('\n'.join(diffs) if diffs else 'identical')
        return 1 if any(not d.startswith('added') for d in diffs) else 0
    OUT.write_text(json.dumps(D, indent=1) + '\n')
    print(f'wrote {OUT}')


def compare(old, new, path=''):
    """Exact comparison: every key of ``old`` must exist in ``new`` with the identical value; keys only in ``new`` are
    reported as additions."""
    out = []
    if isinstance(old, dict) and isinstance(new, dict):
        for k in old:
            out += compare(old[k], new[k], f'{path}/{k}') if k in new else [f'missing {path}/{k}']
        out += [f'added {path}/{k}' for k in new if k not in old]
    elif old != new and not (isinstance(old, float) and isinstance(new, float) and np.isnan(old) and np.isnan(new)):
        out.append(f'differs {path}: {old!r} -> {new!r}')
    return out


if __name__ == '__main__':
    sys.exit(main())
