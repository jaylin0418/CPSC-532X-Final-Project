# Entropy Decides Where to Align: Gradient-Free Test-Time Adaptation of Frozen Vision Transformers

- **Course:** CPSC 532X: Adaptation & Adaptive Computation, University of British Columbia
- **Term:** 2026W1 (2026 Winter Session, Term 1)
- **Instructor:** Prof. Evan Shelhamer
- **Author:** Jie Lin

Code, scored results and report for [Entropy Decides Where to Align](paper/report/report.pdf), the course project. Every
number, table and figure of the report is regenerated from the committed score files, and every score file from the
commands in `reproduce_paper.sh`.

<p align="center"><img src="paper/figures/framework.png" width="720"></p>

**The method.** A frozen vision transformer is adapted to a shifted test stream without labels or gradients, in two steps:

1. **TokAlign** applies one closed-form whitening-and-recoloring map (CORAL with a source prior) to the 16×16 pixel patches.
   Added to NEO, which re-centers the head input, it gains on 7 of the 8 model-corruption pairs of the calibration set, so
   every path starts with it.
2. **LayerAlign** applies the same map to the patch tokens after one block, on top of TokAlign. Whether it helps depends
   on the block, and the model's own prediction entropy picks it.

A label-free calibration on unlabeled calibration images picks the **main block** (the candidate with the lowest mean
entropy) and two **branch blocks**. At test time every image runs the **main path** (TokAlign + LayerAlign after the main
block + NEO), and an uncertain image (entropy above θ, set so that 35% of the calibration images exceed it) also runs two
branches, each with LayerAlign after a branch block. Its three predictions are averaged, weighted by confidence. **Ours**
is this **cascade**: TokAlign + LayerAlign + NEO + branches.

For ViT-B/16 on the ImageNet-C test set, the main path gains +4.91 points over NEO and the branches add +1.36, so the
cascade gains +6.27 at 25.5 GMACs per image against 17.6 for NEO. On ImageNet-C-bar, with blocks calibrated on
ImageNet-C, the main path gains +1.88 and the branches add +1.49. Clean accuracy is kept (+0.30 over NEO). On
ImageNet-R and ImageNet-Sketch the cascade helps DeiT-B/16 but gains little or loses on the AugReg ViTs.

## Requirements

```
pip install -r requirements.txt
```

Python 3.12 and PyTorch 2.9 (the tested versions are listed in `requirements.txt`). `timm==0.4.12` is pinned because its
default `vit_base_patch16_224` and `vit_small_patch16_224` weights are the AugReg checkpoints of the report. FOA needs a
second environment with `timm==1.0.15` and `cma`, passed to `reproduce_paper.sh` as `PY_TIMM1`. The official FOA and PEA
code is not redistributed: fetch it at the commits pinned in `third_party/foa/SOURCE.md` and `third_party/pea/SOURCE.md`.
The official EATA/SAR code is in `third_party/sar` (BSD 3-Clause, unchanged). All runs are FP32 with TF32 disabled.

## Data preparation

| variable | dataset | layout |
|---|---|---|
| `IMAGENET_VAL` | ImageNet-1k validation | `<wnid>/ILSVRC2012_val_*.JPEG` |
| `IMAGENET_C` | [ImageNet-C](https://github.com/hendrycks/robustness) | `<corruption>/<severity>/<wnid>/*.JPEG` |
| `IMAGENET_C_BAR` | [ImageNet-C-bar](https://github.com/facebookresearch/augmentation-corruption), the authors' archive extracted | the `cbar_download` directory, same layout |
| `IMAGENET_R`, `IMAGENET_SKETCH` | [ImageNet-R](https://github.com/hendrycks/imagenet-r), [ImageNet-Sketch](https://github.com/HaohanWang/ImageNet-Sketch) | class folders |

The splits are fixed permutations (seed 20261019, `tokalign/data.py`), and `data/splits/*.csv` lists the image IDs of
every split. ImageNet-C and ImageNet-C-bar corrupt the same validation originals, so they share the calibration and test
images (report Table S1). A *domain* (a *cell* in the code) is one corruption at one severity.

| split (name in the code) | images | used for |
|---|---|---|
| source (`source`) | 3,000 clean validation images | the source statistics of every map |
| calibration set (`design`) | 2,000 originals per domain: 15 ImageNet-C and 10 ImageNet-C-bar corruptions at severities 3 and 5, and the clean domain | every calibration, read without labels |
| test set (`heldout4`) | 2,000 further originals per domain, the same domains | every main comparison, labels only to score |
| ImageNet-R, ImageNet-Sketch | three calibration cells (`r-d1..3`, `sketch-d1..3`) and three test cells (`r-h1..3`, `sketch-h1..3`) of 2,000 images each | the natural shifts |
| PEA source (`pea_source`) | 20,000 clean validation images | PEA's own source statistics |

No image is in two of source, calibration and test, which `tests/test_splits.py` and `scripts/analysis/check_splits.py`
check by ID. `--cache-dir cache` stores each decoded domain once as `.npy`.

## Training

Nothing is trained: the backbones are frozen timm checkpoints, and the method has no learned parameters. The only fitting
step is the label-free calibration (steps A6 to A14 of `reproduce_paper.sh`, `scripts/analysis/site_choice.py`), which
reads the unlabeled predictions of the 12 main-path candidates on the calibration set and returns the main block, the two
branch blocks and θ. Its outputs for every model-shift pair are committed in `results/scores/site_choice_*.json` and
`results/scores/calib_*.json`. The hyperparameters (prior strength n0 = 4 images, shrinkage λ = 0.1, batch 64, 35%
uncertain share) are the defaults in `tokalign/aligner.py` and `scripts/analysis/site_choice.py`.

## Evaluation

**From the committed scores (CPU, about a minute).** Every number, table and figure, then the PDF:

```
python scripts/make_paper_numbers.py      # results/scores/*.json -> results/paper_numbers.json
python paper/make_numbers.py              # -> paper/numbers.tex (the \pn{} macros of the report)
python paper/make_figures.py              # -> paper/figures/*.pdf (Figure S1 needs the cached calibration images, step P5)
python scripts/analysis/number_inventory.py
cd paper/report && pdflatex report && bibtex report && pdflatex report && pdflatex report
```

`paper/make_numbers.py` also asserts every claim the text makes about the numbers (which method is above which, on how
many pairs), so a changed score that breaks a sentence stops the build. `results/number_inventory.csv` lists every number
printed in the report with its macro, score file and the steps of `reproduce_paper.sh` behind it, and
[`docs/results_provenance.md`](docs/results_provenance.md) does the same per table and figure.

**Every run (GPU, about 100 GPU-hours).** Set the data paths and run the whole pipeline in order: source statistics S,
runs E/T/F/C on the GPU, calibration and analyses A and scoring R on the CPU, the report P.

```
export IMAGENET_VAL=... IMAGENET_C=... IMAGENET_C_BAR=... IMAGENET_R=... IMAGENET_SKETCH=... PY_TIMM1=/path/to/timm1-env/bin/python
bash reproduce_paper.sh
```

**One result by hand: Table 1's cascade on ImageNet-C (ViT-B/16).** The calibration reads only the unlabeled calibration
predictions, and labels are read only to score.

```
D="--imagenet-val $IMAGENET_VAL --imagenet-c $IMAGENET_C --cache-dir cache --out-dir runs"
python scripts/compute_source_stats.py --model vitb --blocks --imagenet-val $IMAGENET_VAL --out stats/vitb_blocks.pt
# the 12 main-path candidates on the calibration set: TokAlign without LayerAlign, and TokAlign + LayerAlign after blocks 1 to 11,
# all with NEO (the second run also holds block 12, which equals TokAlign without LayerAlign)
python scripts/episodic/run_forward_only.py --split design --arms neo tok place_b6 tok+place_b6 --stats stats/vitb_blocks.pt --tag _two_site $D
python scripts/episodic/run_forward_only.py --split design --arms $(for k in 1 2 3 4 5 7 8 9 10 11 12; do printf 'tok+place_b%s ' $k; done) --stats stats/vitb_blocks.pt --tag _select $D
# the calibration (CPU): label_free.trunk_pick_by_entropy is the main block, label_free.second_opinion_pick_pair the branch blocks
python scripts/analysis/site_choice.py --logits runs/logits --base forward_only_design_vitb_two_site --blocks forward_only_design_vitb_select --imagenet-val $IMAGENET_VAL --cells inc --theta q0.65 --out calib_vitb_inc.json
# the test set: NEO, TokAlign, the main path and the cascade (main block 6, branches 4 and 11, theta from the calibration)
python scripts/episodic/run_forward_only.py --split heldout4 --arms neo tok tok+place_b6 rule_t6_b4b11 \
    --exit-theta $(python -c "import json; print(json.load(open('calib_vitb_inc.json'))['theta'])") --stats stats/vitb_blocks.pt --tag _table1 $D
python scripts/episodic/score_forward_only.py --runs runs/forward_only_heldout4_vitb_table1.json --imagenet-val $IMAGENET_VAL --out table1_inc.json
```

Arm names: `neo`, `tok` (TokAlign), `tok+place_b<k>` (the main path with main block k), `rule_t<b>_b<a1>b<a2>` (the
cascade with main block b and branch blocks a1 < a2), and, in `run_gradient_host.py`, `eta`, `sar`,
`tok+eta+place_b<k>` and `tok+eta+rule_t<b>_b<a1>b<a2>` (ETA with the main path or the cascade inside). `--model
vits|deitb|deits`, `--dataset r|sketch` and `--cells clean <cells> --imagenet-c $IMAGENET_C_BAR` select the other models
and shifts.

## Pre-trained models

No new weights. The four backbones are timm checkpoints, downloaded by timm on first use: `vit_base_patch16_224` and
`vit_small_patch16_224` (AugReg, the defaults of `timm==0.4.12`), `deit_base_patch16_224` and `deit_small_patch16_224`
(`tokalign/models.py`). The source statistics of each backbone (`stats/<model>_blocks.pt`, about a minute on a GPU) are
computed by `scripts/compute_source_stats.py` from the 3,000 source images.

## Results

The calibrated cascade on the test set (report Table 1; ViT-B/16, top-1 %; uncertain: the share of images that run the
branches; GMACs per image):

<!-- tab:exit -->
| ViT-B/16, top-1 % | ImageNet-C | ImageNet-C-bar | clean | uncertain | GMACs |
|---|---|---|---|---|---|
| NEO | 62.09 | 67.11 | 84.10 | 0% | 17.6 |
| + TokAlign | 64.11 | 67.95 | 84.10 | 0% | 17.8 |
| + LayerAlign after block 6 (the main path) | 67.00 | 68.99 | 84.30 | 0% | 18.0 |
| **+ branches after blocks 4 and 11 (the calibrated cascade)** | **68.36** | **70.48** | 84.40 | 35.2% | 25.5 |
| &emsp;branch 4 only | 67.70 | 69.75 | 84.30 | 35.2% | 22.4 |
| &emsp;branch 11 only | 67.81 | 70.21 | 84.35 | 35.2% | 21.2 |
| &emsp;branches on random images instead | 67.50 | 69.63 | 84.35 | 35.7% | 25.6 |

The 8 model-corruption pairs, each calibrated on its own unlabeled calibration set (report Table 3). Calibration set, labels
only as a check: ρ and gap check only main-block selection, over the 12 main-path candidates without branches. ρ is the
Spearman correlation of their accuracy and negative mean entropy, and gap is the accuracy of the picked main path minus
that of the most accurate candidate. Test set: top-1 % of NEO and the gains in points over it.
Ours: the cascade (TokAlign + LayerAlign + NEO + branches); the main path is the same without branches. ETA with NEO restarts
at every domain, alone or with our main path or cascade inside.

<!-- tab:across -->
| model | shift | blocks (main / branches) | ρ (calibration) | gap (calibration) | NEO top-1 (test) | main path | cascade (ours) | ETA with NEO | + main path inside | + cascade inside |
|---|---|---|---|---|---|---|---|---|---|---|
| ViT-B/16 | ImageNet-C | 6 / 4, 11 | +0.91 | 0.00 | 62.09 | +4.91 | +6.27 | +2.27 | +5.86 | +6.92 |
| ViT-S/16 | ImageNet-C | 6 / 4, 11 | +0.94 | −0.19 | 52.50 | +7.34 | +8.90 | +5.84 | +9.68 | +10.84 |
| DeiT-B/16 | ImageNet-C | 6 / 7, 8 | +0.97 | 0.00 | 56.84 | +8.25 | +8.52 | +1.88 | +9.24 | +9.31 |
| DeiT-S/16 | ImageNet-C | 4 / 5, 6 | +0.96 | 0.00 | 51.44 | +9.63 | +10.00 | −2.51 | +9.83 | +10.20 |
| ViT-B/16 | ImageNet-C-bar | 7 / 5, 11 | +0.92 | 0.00 | 67.11 | +2.50 | +3.61 | +1.79 | +3.52 | +4.51 |
| ViT-S/16 | ImageNet-C-bar | 7 / 6, 11 | +0.95 | −0.03 | 58.76 | +4.65 | +5.40 | +3.92 | +6.44 | +7.11 |
| DeiT-B/16 | ImageNet-C-bar | 6 / 7, 8 | +0.85 | −0.49 | 66.57 | +2.27 | +3.51 | −0.90 | +2.58 | +3.26 |
| DeiT-S/16 | ImageNet-C-bar | 4 / 6, 9 | +0.82 | −0.36 | 61.10 | +2.69 | +4.65 | −1.21 | +2.65 | +4.17 |

ImageNet-R and ImageNet-Sketch, DeiT-S/16, the per-corruption results, the streams, the other methods (PEA,
FOA, SAR) and the bootstrap intervals are in the supplement of the report. `tests/test_report_tables.py` checks that these
two tables equal the report's.

## Repository layout

```
tokalign/          the method: aligner.py (TokAlign, LayerAlign, NEO and the cascade, as the runs call them), stages.py (the
                   same map as a small library), runner.py, models.py, data.py (datasets and splits), hosts.py (ETA and SAR)
scripts/           compute_source_stats.py; episodic/ (run_*.py and score_*.py: forward-only, ETA, SAR, FOA and PEA, one stream
                   per domain); streams/ (continual streams); cost/ (timing); analysis/ (site_choice.py is the calibration,
                   review_checks.py the bootstrap intervals, check_splits.py the image IDs); make_paper_numbers.py
results/           scores/ (one JSON per scored run), paper_numbers.json, number_inventory.csv
paper/             make_numbers.py, make_figures.py, make_example_figures.py, compute_cost.py, numbers.tex, figures/, report/
data/splits/       the image IDs of every split
docs/              results_provenance.md (score files and steps per table and figure), file_names.md (code names and report names)
tests/             CPU tests
reproduce_paper.sh every run, score, number and figure of the report, in run order
```

The code keeps the names it had when the runs were made: `design` is the calibration set and `heldout4` the test set,
`trunk` the main path or main block, `second opinion` the branches, `routed` the uncertain images, `rule_` arms the
calibrated cascade. [`docs/file_names.md`](docs/file_names.md) has the full list.

## Tests

```
python -m pytest -q tests
```

CPU only, under a minute: the maps against reference implementations (TokAlign, LayerAlign and NEO in `aligner.py` and
`stages.py`), the calibration rule, the confidence-weighted average, the splits' disjointness, and that the committed score
files rebuild `results/paper_numbers.json`, `paper/numbers.tex`, the number inventory and the report's tables exactly.

## Citation

```bibtex
@misc{lin2026entropy,
  title  = {Entropy Decides Where to Align: Gradient-Free Test-Time Adaptation of Frozen Vision Transformers},
  author = {Lin, Jie},
  year   = {2026},
  note   = {Course project, CPSC 532X, University of British Columbia}
}
```

MIT license (`LICENSE`). `third_party/sar` keeps its BSD 3-Clause license. Built on NEO (Murphy et al.), ETA and SAR (Niu
et al.), CORAL (Sun et al.) and the timm checkpoints.
