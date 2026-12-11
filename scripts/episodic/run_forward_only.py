"""Forward-only runs (GPU; no labels), one stream per domain (statistics restart at every domain): NEO, TokAlign, the 12
main-path candidates (TokAlign + LayerAlign after block k), the calibrated cascade (rule_* arms) and its controls. Saves the
logits of every (arm, domain) under <out-dir>/logits/ and a manifest <out-dir>/forward_only_<split>_<model><tag>.json, which
scripts/episodic/score_forward_only.py scores.

    python scripts/episodic/run_forward_only.py --split design --arms neo tok tok+place_b6 \\
        --stats stats/vitb_blocks.pt --imagenet-val $IMAGENET_VAL --imagenet-c $IMAGENET_C --out-dir runs
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tokalign import data, models  # noqa: E402
from tokalign.aligner import BATCH, N_EVAL, Aligner, load_source, set_fp32  # noqa: E402

CELLS = data.CELLS
ARMS = {
    'neo': dict(tok=False, headcov=False),
    'tok': dict(tok=True, headcov=False),
    'headcov': dict(tok=False, headcov=True),
    'tok+headcov': dict(tok=True, headcov=True),
    # the main path: TokAlign's map also on the patch tokens after block 6 (0-based 5); block 6 alone for reference
    'place_b6': dict(tok=False, headcov=False, place=(5,)),
    'tok+place_b6': dict(tok=True, headcov=False, place=(5,)),
    'tok+place_b6+headcov': dict(tok=True, headcov=True, place=(5,)),
    # LayerAlign after block k without TokAlign (place_b1 .. place_b12; place_b6 is listed above)
    **{f'place_b{k}': dict(tok=False, headcov=False, place=(k - 1,)) for k in range(1, 13) if k != 6},
    # the candidates: TokAlign + LayerAlign after block k (tok+place_b1 .. tok+place_b12; tok+place_b6 is listed above)
    **{f'tok+place_b{k}': dict(tok=True, headcov=False, place=(k - 1,)) for k in range(1, 13) if k != 6},
}


RULE_ARM = re.compile(r'^rule_t(\d+)_b(\d+)(?:b(\d+))?(_random)?$')


def rule_arm(name):
    """Arm of the rule-chosen cascade, named by its blocks (1-based): rule_t<T>_b<A>[b<B>] is the pixel map,
    the map after block T (the trunk), NEO, and extra branches after blocks A and B for images whose trunk entropy exceeds
    the calibrated threshold (--exit-theta); '_random' routes 35 % of the images, the design share, at random instead (control)."""
    m = RULE_ARM.match(name)
    if not m:
        raise KeyError(f'unknown arm {name}')
    t, a, b, rnd = m.groups()
    arm = dict(tok=True, headcov=False, place=(int(t) - 1,), exit_sites=tuple(sorted(int(x) - 1 for x in (a, b) if x)), exit_theta=None)
    if rnd:                                                        # control: the method's design share of images routed at random
        arm['exit_random'] = 0.35
    return arm


@torch.no_grad()
def forward_batch(al, model, x, arm):
    """One batch of an arm as the accuracy runs compute it, and the step scripts/cost/time_batches.py times: the cascade through the
    aligner's forward_exit (the extra branches only on the unsure images), every other arm through the
    pixel map (if the arm has it) and the hooked model. The arm's own settings apply: statistics in float64, the maps'
    eigendecomposition refreshed on every batch."""
    if arm.get('exit_sites'):                                       # early-exit branches: the aligner runs the model itself
        return al.forward_exit(model, x)
    if arm['tok']:
        x = al.tokenizer(x)
    return model(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true', help='CPU, clean + gaussian_noise-5, 128 images (a quick check of the pipeline)')
    ap.add_argument('--model', choices=list(models.CONFIG), default='vitb')
    ap.add_argument('--split', choices=['design', 'heldout', 'heldout2', 'heldout3', 'heldout4'], default='design')
    ap.add_argument('--dataset', choices=['inc'] + list(data.NATURAL), default='inc',
                    help="'inc': ImageNet-C cells from --imagenet-c (or ImageNet-C-bar cells with --cells); 'r' / 'sketch' / 'a': the natural dataset whose class folders are at --imagenet-c, cells <name>-d1.. (design) or <name>-h1.. (heldout)")
    ap.add_argument('--stats', required=True, help='source statistics (scripts/compute_source_stats.py)')
    ap.add_argument('--tag', default='', help='manifest/logits suffix, e.g. _rule')
    ap.add_argument('--exit-theta', type=float, default=None, help='the entropy threshold of every rule_* arm, from the calibration (required with rule_* arms)')
    ap.add_argument('--arms', nargs='*', default=list(ARMS))
    ap.add_argument('--cells', nargs='*', default=None, help="subset of cells for a spot check (default 'clean' and the 30 cells)")
    ap.add_argument('--imagenet-val', required=True)
    ap.add_argument('--imagenet-c', required=True)
    ap.add_argument('--cache-dir', default=None)
    ap.add_argument('--out-dir', default='runs')
    ap.add_argument('--n-eval', type=int, default=N_EVAL, help='images per cell, the first n of the split (Table 2 calibrates from 16 and 32)')
    ap.add_argument('--batch', type=int, default=BATCH, help='images per batch (the map priors do not depend on it)')
    args = ap.parse_args()
    for a in args.arms:
        if a not in ARMS:
            ARMS[a] = rule_arm(a)
        if a.startswith('rule_'):
            if args.exit_theta is None:
                ap.error(f'{a} needs --exit-theta (the calibrated threshold)')
            ARMS[a] = dict(ARMS[a], exit_theta=float(args.exit_theta))
    set_fp32()
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    dev = torch.device('cpu' if args.smoke else 'cuda')
    natural = None
    cells = args.cells or ['clean'] + CELLS
    n_eval, batch = args.n_eval, args.batch
    if args.smoke:
        cells, n_eval = ['clean', 'gaussian_noise-5'], 128
    t0 = time.time()
    model = models.build(args.model).to(dev)
    src = load_source(args.stats, dev)
    index = data.ImageNetIndex(args.imagenet_val)
    idx = data.split_indices(args.split)[:n_eval]
    if args.dataset != 'inc':                                      # a natural dataset: its own cells and labels, the clean cell from ImageNet val
        natural = data.NaturalIndex(args.imagenet_c, index, args.dataset)
        cells = args.cells or ['clean'] + natural.cells(args.split)
    resize = models.clean_resize(args.model)
    out_dir, store = Path(args.out_dir), Path(args.out_dir) / 'logits'
    store.mkdir(parents=True, exist_ok=True)
    rec = {'model': args.model, 'dataset': args.dataset, 'batch': batch, 'n_eval': n_eval, 'split': args.split, 'stats': args.stats, 'clean_resize': resize,
           'exit_theta': args.exit_theta, 'arms': {a: ARMS[a] for a in args.arms}, 'runs': {}}
    name = f'forward_only_{args.split}_{args.model}{args.tag}{"_smoke" if args.smoke else ""}'
    for cell in cells:
        if data.is_natural_cell(cell):
            imgs, labels = data.load_natural(natural, cell, args.cache_dir, resize), natural.labels_of(cell)
            mask = models.restrict_classes(model, natural.class_labels) if len(natural.class_labels) < 1000 else None
        else:
            imgs, labels, mask = data.load_images(index, cell, idx, args.imagenet_c, args.cache_dir, clean_resize=resize), None, None
        for arm in args.arms:
            al = Aligner(model, src, ARMS[arm], dev)
            logits = np.zeros((n_eval, 1000), np.float16)
            with torch.no_grad():
                for s in range(0, n_eval, batch):
                    out = forward_batch(al, model, models.to_input(imgs[s:s + batch], dev), ARMS[arm])
                    if not torch.isfinite(out).all():
                        raise FloatingPointError(f'non-finite logits: {arm} {cell}')
                    logits[s:s + batch] = out.half().cpu().numpy()
            al.remove()
            path = store / f'{name}_{arm}_{cell}.npz'
            extra = {'labels': labels, 'class_labels': np.asarray(natural.class_labels)} if labels is not None else {}
            np.savez(path, index=idx, logits=logits, **extra)
            rec['runs'].setdefault(arm, {})[cell] = {'path': str(path.resolve())}
            if ARMS[arm].get('exit_sites'):
                rec['runs'][arm][cell]['routed_fraction'] = float(np.mean(al.exit_log))
        if mask is not None:
            mask.remove()
        print(f'{cell}: {time.time() - t0:.0f}s', flush=True)
        (out_dir / f'{name}.json').write_text(json.dumps(rec, indent=1) + '\n')
    rec['wall_s'] = round(time.time() - t0, 1)
    (out_dir / f'{name}.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(f'done in {rec["wall_s"]}s', flush=True)


if __name__ == '__main__':
    main()
