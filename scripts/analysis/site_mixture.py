"""Shared helpers of the calibration and review scripts (site_choice.py, rule_sample_size.py, review_checks.py), evaluated
from the saved per-image logits of the forward-only runs (CPU, no model): every arm ran independently from batch 1 of a cell,
so any label-free combination of their outputs is what a parallel implementation outputs on the same images.

Per image, the branch mixture averages the softmax outputs of several arms with entropy weights w_a ∝ exp(-H_a / tau), where
H_a is the prediction entropy of arm a on that image (tau = 1).
"""
from __future__ import annotations

import numpy as np

BATCH, K_WARMUP, TAU = 64, 3, 1.0


def softmax(lg):
    p = np.exp(lg - lg.max(1, keepdims=True)); return p / p.sum(1, keepdims=True)


def entropy(p):
    return -(p * np.log(p + 1e-12)).sum(1)


def mixture(P, arms, tau=TAU):
    H = np.stack([entropy(P[a]) for a in arms]); w = np.exp(-H / tau); w /= w.sum(0, keepdims=True)
    return np.einsum('an,anc->nc', w, np.stack([P[a] for a in arms]))
