"""Analytic compute per batch of every timed method, in units of one ViT-B/16 forward pass (17.56 GMACs per image, 196 patch
tokens of d = 768), shared by paper/make_numbers.py (the compute column of Table S4) and paper/make_figures.py (Figure S6).
Convention: a d x d multiply per token costs 0.66 % of a forward pass (MAP). Each of our alignments costs two of them per
vector it sees, one to update its covariance and one to map, the extra branches run only on the uncertain share u of the
images (the branch after a block a1 below the main block b aligns every image and re-runs blocks a1+1..12 for the uncertain
ones, the branch after a block a2 above it re-runs blocks b+1..12, aligning only the uncertain images), a backward pass counts
as two forward passes (ETA: one forward and one backward, SAR: two of each), PEA makes a first pass that only collects
per-channel means and variances and a second pass that updates a covariance and maps after every block (times three views
with augmentation), and FOA runs its population of 27 sampled prompts plus the best one, 28 forward passes per batch. The
per-batch eigendecomposition of each covariance is not counted (for any method)."""
VITB_GMACS = 17.56                          # one ViT-B/16 forward pass at 224 px, in G (counted once with fvcore)
MAP = 196 * 768 ** 2 / (VITB_GMACS * 1e9)   # one map, in forward passes


ALIGN = 2 * MAP                             # one alignment per vector: the covariance update and the map


def branch(a1, a2, b=6, blocks=12):
    """Forward passes of the two extra branches of one uncertain image (blocks a1 < b < a2, as every timed cascade has),
    without the alignment of the branch below the main block, which runs on every image of the batch (see forward_passes)."""
    return (blocks - a1) / blocks + (blocks - b) / blocks + ALIGN


def forward_passes(u_cascade, u_b4, u_b11, u_random):
    """Compute per batch in forward passes for every row of Table 1 and Table S4. The u's are the uncertain shares of the runs."""
    main = 1 + 2 * ALIGN
    pea = 1 + (1 + 12 * 2 * MAP)              # pass 1 (means and variances only), pass 2 (a covariance and a map after every block)
    return {'neo': 1.0, 'tok': 1 + ALIGN, 'pair': main,
            'b4b11': main + ALIGN + u_cascade * branch(4, 11), 'b4': main + ALIGN + u_b4 * (12 - 4) / 12, 'b11': main + u_b11 * ((12 - 6) / 12 + ALIGN),
            'random': main + ALIGN + u_random * branch(4, 11),
            'eta': 3.0, 'sar': 6.0, 'pea': pea, 'peaviews': 3 * pea, 'foa': 28.0}
