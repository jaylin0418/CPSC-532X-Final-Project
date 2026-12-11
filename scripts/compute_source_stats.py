"""Compute the source statistics once (no labels): mean and covariance of the 16x16x3 patches and of the head input,
from 3,000 clean ImageNet validation images (split 'source'). With --blocks also the mean and covariance of the patch tokens
after every block (``patch_mu`` / ``patch_cov``), which LayerAlign maps toward.

    python scripts/compute_source_stats.py --model vitb --blocks --imagenet-val /data/imagenet/val --out stats/vitb_blocks.pt
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokalign import data, models  # noqa: E402
from tokalign.runner import BATCH, seed_everything  # noqa: E402
from tokalign.stages import Running, unfold  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=list(models.CONFIG), default='vitb')
    ap.add_argument('--imagenet-val', required=True)
    ap.add_argument('--n-src', type=int, default=3000)
    ap.add_argument('--blocks', action='store_true', help="also the patch-token statistics after every block (LayerAlign's source)")
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    seed_everything()
    dev = torch.device(args.device)
    model = models.build(args.model).to(dev)
    hook = models.HeadInput(model)
    index = data.ImageNetIndex(args.imagenet_val)
    idx = data.split_indices('source')[:args.n_src]
    imgs = data.load_cell(index, 'clean', idx, clean_resize=models.clean_resize(args.model))
    tok, head = Running(768, dev), Running(model.embed_dim, dev)
    d = model.embed_dim
    patch = [Running(d, dev) for _ in model.blocks] if args.blocks else []
    skip = getattr(model, 'num_prefix_tokens', 1)                     # CLS (timm 0.4.12 has no attribute; one prefix token)
    def record(rp):
        def hook(m, i, o):                                           # returns None: the block output is left unchanged
            rp.update(o[:, skip:].reshape(-1, d))
        return hook
    for l, rp in enumerate(patch):
        model.blocks[l].register_forward_hook(record(rp))
    with torch.no_grad():
        for s in range(0, len(imgs), BATCH):
            x = models.to_input(imgs[s:s + BATCH], dev)
            u = unfold(x)
            tok.update(u)
            model(x)
            head.update(hook.h)
    out = {'tok_mu': tok.mean().cpu(), 'tok_cov': tok.cov().cpu(), 'head_mu': head.mean().cpu(), 'head_cov': head.cov().cpu(),
           'model': args.model, 'n_images': len(imgs)}
    if patch:
        out['patch_mu'], out['patch_cov'] = [r.mean().cpu() for r in patch], [r.cov().cpu() for r in patch]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f'saved {args.out}: {len(imgs)} images')


if __name__ == '__main__':
    main()
