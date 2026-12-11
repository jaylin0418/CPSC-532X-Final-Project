"""The alignment code behind every number of the report (hook-based, one object per stream of batches).

``stages.py`` is the same map as a small library API (the tests check that both agree). This module is what the run scripts
under ``scripts/`` call, so that they reproduce the reported numbers exactly.

An arm is a dict:
  ``tok``      TokAlign: the whitening-and-recoloring map on the 16 x 16 pixel patches, in front of the model.
  ``place``    0-based blocks whose output patch tokens get the same map (LayerAlign; the class token is untouched).
               The main path of the report is ``tok`` with ``place=(5,)``, LayerAlign after block 6.
  ``head``     'neo' (default) re-centers the head input by its running mean (NEO), 'none' leaves it to a gradient host.
  ``headcov``  a covariance map at the head input instead of NEO's mean (in some run records, not in the report).
  ``ema_tok``, ``ema_head``, ``ema_headcov``  EMA rates of the running statistics (absent: cumulative), used by the streams.
  ``lam_tok``, ``n0_tok_images``, ``n0_head_batches``  shrinkage toward the source covariance (defaults below).

The cascade (``exit_sites``: 0-based branch blocks, with ``tok`` and ``place``; ``exit_theta``: the calibrated threshold).
Every image runs the main path (TokAlign, LayerAlign after the main block, NEO). Images whose main-path prediction entropy
exceeds ``exit_theta`` also run one extra branch per block in ``exit_sites``: for a branch block below the main block, its
saved tokens are mapped and the later blocks run without the main block's map; for a branch block above it, the unmapped
tokens of the main block run on and are mapped at the branch block. Each branch has its own NEO mean, and the predictions
of the uncertain images are averaged with confidence weights (``branch_mixture``). ``forward_exit`` runs this cascade
without hooks. One control: ``exit_random`` sends that share of the images to the branches at random.

In the code, ``trunk`` is the main path or its block, ``routed`` the uncertain images and ``second opinions`` the branches.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

BATCH, N_EVAL, P, EPS, LAM_TOK, N0_TOK_IMAGES, N0_HEAD_BATCHES = 64, 2000, 16, 1e-5, 0.1, 4, 4


def set_fp32():
    """FP32 semantics: no TF32 in cuDNN convolutions or matmuls (the default TF32 changes results on recent GPUs)."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


BRANCH_TAU = 1.0


def branch_mixture(logits, tau=BRANCH_TAU, n_branches=2):
    """logits (n_branches * B, C) of the branches stacked along the batch (the same B images in each block of rows) -> log of
    the per-image entropy-weighted average of their softmax outputs, (B, C). argmax = the mixture's prediction."""
    B = logits.shape[0] // n_branches
    logp = torch.log_softmax(logits.double(), 1)
    p = logp.exp().reshape(n_branches, B, -1); H = -(p * logp.reshape(n_branches, B, -1)).sum(2)   # (n, B, C), (n, B)
    w = torch.softmax(-H / tau, 0)                                                                   # (n, B), sum to one per image
    mix = (w[:, :, None] * p).sum(0)
    return mix.clamp_min(1e-30).log().float()


def sqrt_psd(S, inv=False, dtype=None):
    if dtype is not None:
        S = S.to(dtype)
    w, V = torch.linalg.eigh(S)
    w = w.clamp_min(EPS)
    return (V / w.sqrt()) @ V.T if inv else (V * w.sqrt()) @ V.T


class Running:
    """Mean and covariance of d-dim vectors, cumulative (current batch included) or EMA with rate ``ema`` per batch;
    ``n`` is the sample count (cumulative) or the effective window (EMA: batch size / ema, capped by the total seen)."""

    def __init__(self, d, dev, ema=None, dtype=torch.float64):
        self.ema, self.total, self.dtype = ema, 0, dtype
        self.s1, self.s2, self.n = torch.zeros(d, device=dev, dtype=dtype), torch.zeros(d, d, device=dev, dtype=dtype), 0

    def update(self, x):                      # x (m, d)
        x = x.to(self.dtype)
        if self.ema is None:
            self.s1 += x.sum(0); self.s2 += x.T @ x; self.n += len(x)
            return
        bm, bs2 = x.mean(0), x.T @ x / len(x)
        a = 1.0 if self.total == 0 else self.ema
        self.s1 = (1 - a) * self.s1 + a * bm; self.s2 = (1 - a) * self.s2 + a * bs2
        self.total += len(x); self.n = int(min(self.total, len(x) / self.ema))

    def mean(self):
        return self.s1 / self.n if self.ema is None else self.s1

    def cov(self):
        mu = self.mean()
        return (self.s2 / self.n if self.ema is None else self.s2) - torch.outer(mu, mu)


class Aligner:
    """Holds the source statistics and the per-stream running statistics; installs hooks for one arm."""

    def __init__(self, model, src, arm, dev):
        self.model, self.src, self.arm, self.dev, self.handles = model, src, arm, dev, []
        d = model.embed_dim
        self.run_head = Running(d, dev, ema=arm.get('ema_head'))              # NEO mean (cumulative or NEO-EMA)
        self.run_headcov = Running(d, dev, ema=arm.get('ema_headcov'))        # head covariance stage
        self.stats_dtype = torch.float64                                       # statistics and maps in float64
        self.run_tok = Running(3 * P * P, dev, ema=arm.get('ema_tok'), dtype=self.stats_dtype)
        self.k, self.eig_dtype = 1, None                                       # every map recomputed on every batch, eigendecomposition in float64
        self.n_batches, self.tok_map, self.head_map = 0, None, None
        self.src_tok_half = sqrt_psd(src['tok_cov'])
        self.src_head_half = sqrt_psd(src['head_cov']) if arm.get('headcov') else None
        self.place = tuple(arm.get('place', ()))
        self.run_place = {l: Running(d, dev, ema=arm.get('ema_tok'), dtype=self.stats_dtype) for l in self.place}
        self.src_place_half = {l: sqrt_psd(src['patch_cov'][l]) for l in self.place}
        self.place_map, self.place_calls = {}, {l: 0 for l in self.place}
        self.exit_sites = tuple(arm.get('exit_sites', ()))
        self.exit_theta = None if arm.get('exit_theta') is None else float(arm['exit_theta'])   # the calibrated threshold
        self.exit_random = arm.get('exit_random')                      # control: this share of the images routed at random
        self.exit_rng = torch.Generator(device='cpu').manual_seed(int(arm.get('exit_seed', 0)))
        self.exit = bool(self.exit_sites)
        if self.exit and self.exit_random is None and self.exit_theta is None:
            raise ValueError('a cascade needs exit_theta, the threshold from its calibration')
        if self.exit:                                                  # early-exit branches: manual forward, no hooks
            for l in self.exit_sites:
                self.run_place[l] = Running(d, dev, ema=arm.get('ema_tok'), dtype=self.stats_dtype)
                self.src_place_half[l] = sqrt_psd(src['patch_cov'][l]); self.place_calls[l] = 0
            self.run_head_x = {l: Running(d, dev, ema=arm.get('ema_head')) for l in self.exit_sites}
            self.exit_log = []                                         # routed fraction per batch
            return
        for l in self.place:
            self.handles.append(model.blocks[l].register_forward_hook(self._place_hook(l)))
        if arm.get('head', 'neo') != 'none':
            self.handles.append(model.norm.register_forward_hook(self._head_hook))

    def _place_hook(self, l):
        """TokAlign's map on the patch tokens after block l (statistics detached; a host's gradients flow through the map)."""
        def hook(module, inputs, out):
            return self._place_aligned(l, out)
        return hook

    def _place_aligned(self, l, out):
        """out (B, T+1, d) block output -> the same with the patch tokens sent through the running map of site l."""
        t = out[:, 1:]
        B, T, d = t.shape
        v = t.reshape(B * T, d)
        run = self.run_place[l]
        run.update(v.detach())
        self.place_calls[l] += 1
        if l not in self.place_map or ((self.place_calls[l] - 1) % self.k) == 0:
            n0 = self.arm.get('n0_tok_images', N0_TOK_IMAGES) * T; lam = self.arm.get('lam_tok', LAM_TOK)
            S = (run.n * run.cov().double() + n0 * self.src['patch_cov'][l]) / (run.n + n0)
            S = (1 - lam) * S + lam * self.src['patch_cov'][l]
            M = sqrt_psd(S, inv=True, dtype=self.eig_dtype).double() @ self.src_place_half[l]
            self.place_map[l] = (M.to(self.stats_dtype), run.mean().clone().to(self.stats_dtype), self.src['patch_mu'][l].to(self.stats_dtype))
        return self._place_apply(l, out)

    def _place_apply(self, l, out):
        """The current map of site l applied to the patch tokens of out (B, T+1, d) without touching the running statistics."""
        t = out[:, 1:]
        B, T, d = t.shape
        M, mu, mu_s = self.place_map[l]
        y = ((t.reshape(B * T, d).to(self.stats_dtype) - mu) @ M + mu_s).to(out.dtype).reshape(B, T, d)
        return torch.cat([out[:, :1], y], 1)

    def _head_hook(self, module, inputs, out):
        cls = out[:, 0]
        self.run_head.update(cls)
        if self.arm.get('headcov'):
            run = self.run_headcov
            run.update(cls)
            if self.head_map is None or (self.n_batches % self.k) == 0:
                n0h = self.arm.get('n0_head_batches', N0_HEAD_BATCHES) * BATCH
                S = (run.n * run.cov() + n0h * self.src['head_cov']) / (run.n + n0h)
                self.head_map = (sqrt_psd(S, inv=True, dtype=self.eig_dtype).double() @ self.src_head_half, run.mean().clone())
            M, mu = self.head_map
            y = ((cls.double() - mu) @ M).float()
        else:                                                         # NEO: subtract the running mean, no source mean
            y = (cls.double() - self.run_head.mean()).float()
        out = out.clone(); out[:, 0] = y
        return out

    def tokenizer(self, x):
        """x (B, 3, 224, 224) normalised -> patch-space CORAL with running target stats and source prior."""
        u = F.unfold(x, P, stride=P).transpose(1, 2)                  # (B, 196, 768)
        B, T, d = u.shape
        flat = u.reshape(B * T, d)
        self.run_tok.update(flat)
        self.n_batches += 1
        if self.tok_map is None or ((self.n_batches - 1) % self.k) == 0:
            n = self.run_tok.n
            n0 = self.arm.get('n0_tok_images', N0_TOK_IMAGES) * T; lam = self.arm.get('lam_tok', LAM_TOK)
            S = (n * self.run_tok.cov().double() + n0 * self.src['tok_cov']) / (n + n0)
            S = (1 - lam) * S + lam * self.src['tok_cov']          # constant shrinkage toward the source (lam_tok)
            M = sqrt_psd(S, inv=True, dtype=self.eig_dtype).double() @ self.src_tok_half
            self.tok_map = (M.to(self.stats_dtype), self.run_tok.mean().clone().to(self.stats_dtype), self.src['tok_mu'].to(self.stats_dtype))
        return self._tok_apply(x)

    def _tok_apply(self, x):
        """The current pixel map applied to x (B, 3, 224, 224) without touching the running statistics."""
        u = F.unfold(x, P, stride=P).transpose(1, 2)
        B, T, d = u.shape
        M, mu, mu_s = self.tok_map
        y = (u.reshape(B * T, d).to(self.stats_dtype) - mu) @ M + mu_s
        return F.fold(y.float().reshape(B, T, d).transpose(1, 2), x.shape[-2:], P, stride=P)

    def _tokens(self, model, x):
        """Patch embedding, class token and position embedding of timm's ViT (the part of forward_features before the blocks)."""
        t = model.patch_embed(x)
        cls = model.cls_token.expand(t.shape[0], -1, -1)
        return model.pos_drop(torch.cat((cls, t), 1) + model.pos_embed)

    def _head(self, model, t, run):
        """norm, CLS, NEO with the running mean ``run`` (updated first), classifier -> logits."""
        h = model.norm(t)[:, 0]
        if run is self.run_head:
            self._last_trunk_h = h.detach()
        run.update(h)
        return model.head(model.pre_logits((h.double() - run.mean()).float()))

    @torch.no_grad()
    def forward_exit(self, model, x):
        """One batch through the trunk (pixel map, blocks 1 to 6, block-6 map, blocks 7 to 12, NEO) and, for the images whose
        trunk entropy exceeds exit_theta, the extra branches of exit_sites; returns log-probabilities (B, C) whose argmax is
        the prediction (trunk rows are its log-softmax, routed rows the mixture)."""
        x = self.tokenizer(x)                                          # pixel map
        t = self._tokens(model, x)
        main = self.place[0]                                           # the trunk's block (0-based); 5 for the pair of the report
        lo, hi = [l for l in self.exit_sites if l < main], [l for l in self.exit_sites if l > main]
        saved = {}
        for i, blk in enumerate(model.blocks):
            t = blk(t)
            if i in lo:
                saved[i] = t
            if i == main:
                saved[main] = t
                t = self._place_aligned(main, t)
        logits = self._head(model, t, self.run_head)
        self.last_h = self._last_trunk_h                                # head input of the trunk (stream records)
        out = torch.log_softmax(logits.double(), 1).float()
        p = out.double().exp(); H = -(p * out.double()).sum(1)
        if self.exit_random is not None:                               # control: the same fraction of images, chosen at random
            S = (torch.rand(H.shape[0], generator=self.exit_rng) < float(self.exit_random)).to(H.device)
        else:
            S = H > self.exit_theta                                    # theta <= 0 routes every image (the full mixture)
        self.exit_log.append(float(S.float().mean()))
        if not bool(S.any()):
            return out
        branches = [logits[S]]
        for l in lo:                                                   # site below block 6: map the saved tokens, run on without the block-6 map
            u = self._place_aligned_all_then_subset(l, saved[l], S)
            for blk in model.blocks[l + 1:]:
                u = blk(u)
            branches.append(self._head(model, u, self.run_head_x[l]))
        for l in hi:                                                   # site above block 6: unmapped tokens run on, mapped at the site
            u = saved[main][S]
            for blk in model.blocks[main + 1:l + 1]:
                u = blk(u)
            u = self._place_aligned(l, u)
            for blk in model.blocks[l + 1:]:
                u = blk(u)
            branches.append(self._head(model, u, self.run_head_x[l]))
        mix = branch_mixture(torch.cat(branches, 0), n_branches=len(branches))
        out = out.clone(); out[S] = mix
        return out

    def _place_aligned_all_then_subset(self, l, t_all, S):
        """Statistics and map of site l on the whole batch (the saved tokens cost nothing more), then the subset S."""
        y = self._place_aligned(l, t_all)
        return y[S]

    def remove(self):
        for h in self.handles:
            h.remove()


class HostStack(torch.nn.Module):
    """The cascade as the forward of a gradient host (ETA, SAR). The host's forward runs the main path with
    gradients (the pixel map is applied by the runner; the map after the base block here), so the host adapts its LayerNorm
    parameters on the main path's logits exactly as it does with the pair inside it. Alongside, without gradients and with the
    same current weights, the images whose NEO-corrected main-path entropy exceeds ``exit_theta`` run the extra branches of
    ``exit_sites`` and the three predictions are averaged by confidence (``branch_mixture``), as ``forward_exit`` does.
    After each batch: ``h`` the main path's head input (B, d), ``mix`` the log of the averaged probabilities for the routed
    rows (B, C; NaN elsewhere) and ``routed`` (B,) bool; the scorer uses ``mix`` for the routed rows and NEO for the rest."""

    def __init__(self, model, al):
        super().__init__()
        self.model, self.al = model, al
        self.h = self.mix = self.routed = None

    def forward(self, x):
        al, model = self.al, self.model
        main = al.place[0]
        lo, hi = [l for l in al.exit_sites if l < main], [l for l in al.exit_sites if l > main]
        t, saved = al._tokens(model, x), {}
        for i, blk in enumerate(model.blocks):
            t = blk(t)
            if i in lo:
                saved[i] = t.detach()
            if i == main:
                saved[main] = t.detach()
                t = al._place_aligned(main, t)
        h = model.norm(t)[:, 0]
        logits = model.head(model.pre_logits(h))
        self.h = h.detach()
        self._second_opinions(logits.detach(), h.detach(), saved, main, lo, hi)
        return logits

    @torch.no_grad()
    def _second_opinions(self, logits, h, saved, main, lo, hi):
        al, model = self.al, self.model
        al.run_head.update(h)                                          # NEO as the scorer applies it: cumulative mean, batch included
        base = model.head(model.pre_logits((h.double() - al.run_head.mean()).float()))
        out = torch.log_softmax(base.double(), 1); p = out.exp(); H = -(p * out).sum(1)
        S = H > al.exit_theta
        al.exit_log.append(float(S.float().mean()))
        self.routed, self.mix = S.cpu().numpy(), torch.full_like(logits, float('nan'))
        if not bool(S.any()):
            return
        branches = [base[S]]
        for l in lo:
            u = al._place_aligned_all_then_subset(l, saved[l], S)
            for blk in model.blocks[l + 1:]:
                u = blk(u)
            branches.append(al._head(model, u, al.run_head_x[l]))
        for l in hi:
            u = saved[main][S]
            for blk in model.blocks[main + 1:l + 1]:
                u = blk(u)
            u = al._place_aligned(l, u)
            for blk in model.blocks[l + 1:]:
                u = blk(u)
            branches.append(al._head(model, u, al.run_head_x[l]))
        self.mix[S] = branch_mixture(torch.cat(branches, 0), n_branches=len(branches))


def load_source(path, dev):
    """Source statistics written by scripts/compute_source_stats.py, as float64 tensors on ``dev``."""
    s = torch.load(path, map_location=dev)
    return {k: (v.to(dev).double() if torch.is_tensor(v) else [t.to(dev).double() for t in v]) for k, v in s.items()
            if torch.is_tensor(v) or isinstance(v, list)}
