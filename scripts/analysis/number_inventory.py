"""Rebuilds results/number_inventory.csv: one row per number printed in the report (paper/report/report.tex), with its macro key, the results/paper_numbers.json path or formula behind it, the file and command that
produced it, the steps of reproduce_paper.sh that regenerate it, and its verification status. Macro occurrences are read
from the .tex files and valued from paper/numbers.tex; literal numbers (settings, cost accounting, quotations, bounds
stated in words) are classified by the tables below. Provenance per macro key comes from TS (prefix rules).

    python scripts/analysis/number_inventory.py            # rewrites results/number_inventory.csv
    python scripts/analysis/number_inventory.py --check    # exit 1 if the committed file differs
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / 'results' / 'number_inventory.csv'
TEX = {'report': ROOT / 'paper' / 'report' / 'report.tex'}
FIELDS = ['paper', 'line', 'section', 'table_or_figure', 'printed', 'macro_key', 'value (results/paper_numbers.json path or formula)',
          'research result file', 'research commands', 'steps here (reproduce_paper.sh)', 'status']
# ---- provenance of the where-to-align study (runs made with this repository's scripts; prefix -> columns)
RUN = 'run with this repository\'s scripts on the course checkpoint (GPU, data/derived/course_two_site); scored file committed'
CPU = 'computed by this repository\'s analysis script from the committed scores (CPU, model-free)'
R4 = "run with this repository's scripts on the course checkpoint (GPU, data/derived/course_two_site; the test set, scored once); scored file committed"
TS = [  # (key prefix, value path or formula, scored files, run commands, steps, status)
    ('pea.', 'design_vitb/pea_{3k,20k}/pea: PEA on the 30 ImageNet-C calibration cells with 3,000 and 20,000 source images (F)', 'pea_design_vitb; pea_design_vitb_src20k',
     'run_pea.py; run_pea.py --src-split pea_source --n-src 20000 --tag _src20k; score_pea.py', 'S1 E17 E18 R7 R8 P1 P2', RUN),
    ('ex.h.', 'exit/held4/{inc,cbar}/{episodic, clean, per_cell, routed}: NEO, TokAlign and the main path on the test images (both benchmarks, scored once)',
     'forward_only_heldout4_vitb_exit, forward_only_heldout4_vitb_cbar_exit',
     'run_forward_only.py --split heldout4 --arms neo tok place_b6 tok+place_b6 tok+place_b6+headcov --tag _exit | --cells clean <ImageNet-C-bar cells> --tag _cbar_exit; score_forward_only.py', 'S5 E38 E39 R39 P1 P2',
     "run with this repository's scripts on the course checkpoint (GPU, data/derived/course_two_site, tag _exit; heldout4 scored once); scored file committed"),
    ('rl.h.', 'rule/held4/{inc,cbar,cbar_own,inc_abl,cbar_abl}: the calibrated cascade and its single-branch ablations on heldout4, each file scored once',
     'forward_only_heldout4_vitb_{rule,cbar_rule,cbar_rule_own,rule_abl,cbar_rule_abl}',
     'run_forward_only.py --split heldout4 --arms rule_t6_b4b11 | rule_t6_b4b11 rule_t7_b5b11 tok+place_b7 | rule_t6_b4 rule_t6_b11 (--cells clean <ImageNet-C-bar cells>); score_forward_only.py --neo-from', 'S5 E52 E53 E54 E55 E56 E57 R45 R46 P1 P2',
     "run with this repository's scripts on the course checkpoint (GPU, data/derived/course_two_site, tags _rule _cbar_rule _cbar_rule_own _rule_abl _cbar_rule_abl; heldout4 scored once); scored file committed"),
    ('rl.vs.', 'rule/vits: ViT-S/16 calibrated on its own dev sweep (A11, A12) and run once on the test set', 'forward_only_design_vits_rule_sweep, site_choice_design_vits_rule_t6, site_choice_design_vits_rule, forward_only_heldout4_vits_two_site, forward_only_heldout4_vits_rule',
     'run_forward_only.py --model vits --split design --arms neo tok place_b6 tok+place_b1..b12 --tag _rule_sweep; site_choice.py --trunk 6 | --trunk <pick>; run_forward_only.py --model vits --split heldout4 --arms rule_t6_b4b11 rule_t6_b4 rule_t6_b11 --exit-theta <ViT-S/16 theta> --tag _rule', 'S6 E58 A11 A12 E83 E84 R47 R73 R74 P1 P2', R4),
    ('rl.sl.', 'rule/slices/design: the calibrated cascade (trunk 6, blocks 4 and 11) on the dev split (Appendix C.4)',
     'forward_only_design_vitb_rule',
     'run_forward_only.py --split design --arms rule_t6_b4b11 --exit-theta <theta> --tag _rule; score_forward_only.py --neo-from', 'S5 E81 R71 P1 P2',
     "run with this repository's scripts on the course checkpoint (GPU, data/derived/course_two_site, tag _rule); scored file committed"),
    ('rl.ctl.', 'rule/random/{inc,cbar}: the calibrated cascade with 35 % of the images routed at random (heldout4, scored once)', 'forward_only_heldout4_vitb_rule_random, forward_only_heldout4_vitb_cbar_rule_random',
     'run_forward_only.py --split heldout4 --arms rule_t6_b4b11_random --tag _rule_random | _cbar_rule_random; score_forward_only.py --neo-from', 'S5 E64 E65 R45 R46 P1 P2',
     "run with this repository's scripts on the course checkpoint (GPU, data/derived/course_two_site; scored once); scored files committed"),
    ('rl.st.', 'rule/streams/table: the calibrated cascade, and ETA, SAR and the main path inside ETA (weights carried across the cells, scored alone and with NEO on the recorded head input), on the continual and clean-return streams of heldout4 (scored once)', 'streams_heldout4_vitb_rule, streams_heldout4_vitb_eta',
     'run_streams.py --split heldout4 --arms neo tok+place_b6 rule_t6_b4b11 --streams cont5 cleanret --tag _rule | --arms neo eta sar tok+eta+place_b6 --tag _eta; score_streams.py', 'S5 T6 T8 R51 R68 P1 P2',
     "run with this repository's scripts on the course checkpoint (GPU, data/derived/course_two_site, tags _rule _eta; streams, scored once); scored files committed"),
    ('rl.macs.', 'analytic compute in GMACs per image (paper/compute_cost.py, one forward pass = 17.56 GMACs: one d x d multiply per token per map, the branches on the unsure share of the held-out run, a backward pass as two forward passes, PEA two passes with a map after every block, FOA 28 forward passes), for the rows of Table 1 and Table S4', 'forward_only_heldout4_vitb_{rule,rule_abl,rule_random}, forward_only_heldout4_vitb_exit (unsure shares)', 'forward_only_heldout4_vitb_rule; forward_only_heldout4_vitb_rule_abl; forward_only_heldout4_vitb_rule_random; forward_only_heldout4_vitb_exit', 'E38 E52 E54 E64 R39 R45 P1 P2', 'analytic'),
    ('rl.cost.', 'rule/timing and rule/timing_others: wall-clock per batch of every row with a time in Table 1 and the comparison with other methods (NEO, TokAlign, the main path, the calibrated cascade, each extra branch alone, random routing, ETA and SAR with NEO), each through the step its accuracy runs call, and of PEA and FOA, on six test cells of heldout4 (one run each, the GPU idle at the start)', 'timing_heldout4_vitb_tables, timing_heldout4_vitb_others',
     'time_batches.py --repeats 3 --tag _tables (TABLE_ARMS); time_others.py --repeats 2; score_timing.py', 'S5 C6 R64 C7 R65 P1 P2',
     "run with this repository's scripts on the course checkpoint (GPU, data/derived/course_two_site, split heldout4, tags _tables _others, the GPU idle at the start); scored files committed"),
    ('ca.', 'ca/<model>_<dataset>: the calibrated cascade on ViT-S/16, DeiT-B/16 and DeiT-S/16 and on ImageNet-C-bar, ImageNet-R and ImageNet-Sketch (dev sweep, label-free calibration, held-out run, ETA on the same cells)',
     'forward_only_design_<model>_ca_<dataset>, site_choice_design_<model>_ca_<dataset>{,_t6}, calib_<model>_<dataset>, forward_only_<split>_<model>_ca_<dataset>, eta_<split>_<model>_ca_<dataset>',
     'scripts/cvpr/course_ca.sh (research repository): compute_source_stats.py --blocks; run_forward_only.py --split design --dataset r|sketch --arms neo tok place_b6 tok+place_b1..b12; site_choice.py; run_forward_only.py --split heldout|heldout4 --exit-theta; run_gradient_host.py --method eta', 'S5 E66 R53 E76 R63 P1 P2',
     "run with this repository's scripts on the course checkpoint (GPU, data/derived/course_two_site, tags _ca_inc _ca_r _ca_sketch; held-out cells scored once); scored file committed"),
    ('sp.', 'splits/*: distinct originals per split and benchmark, the versions of the test originals, the IDs every recorded run used (all its split), the pairing check of ImageNet-C and ImageNet-C-bar files with their validation originals, the source statistics recomputed from their IDs (Table tab:data, Appendix B.1)', 'split_check', 'check_splits.py (CPU; reads the run records, the dataset folders and the source statistics) -> results/scores/split_check.json, data/splits/*.csv', 'A17 P1 P2', "computed by this repository's analysis script from the run records and the dataset folders (CPU, model-free)"),
    ('sig.', 'the 16 model-shift pairs of fig:signalgrid: sig.pairs.n pairs, sig.mid.n whose most accurate candidate on the dev images is LayerAlign after one of blocks 4 to 8 (trunk_best_by_accuracy of exit/site_choice/{inc,cbar}/label_free, rule/vits/pick_t6, ca/<pair>/signal)', 'site_choice_design_vitb, site_choice_design_vitb_cbar, site_choice_design_vits_rule_t6, site_choice_design_<model>_ca_<dataset>_t6', 'paper/make_numbers.py (models_datasets)', 'E19 E34 E35 E58 E66 A6 A7 A11 A13 P1 P2', "computed by paper/make_numbers.py from the committed scores (CPU)"),
    ('ax.', 'the cross-model table: per pair the gains over NEO of the main path, the calibrated cascade and ETA on the same test cells (from two_site/held4_*, rule/*, ca/*)', 'forward_only_heldout4_vitb_{exit,cbar_exit,rule,cbar_rule,cbar_rule_own}, forward_only_heldout4_vits_{two_site,rule}, eta_heldout4_{vitb,vits}{,_stack}, eta_heldout4_vitb_cbar_ca{,_stack}, forward_only_heldout{,4}_<model>_ca_<dataset>, forward_only_heldout4_<model>_cbar_ca, eta_heldout{,4}_<model>_ca_<dataset>{,_stack}, eta_heldout4_<model>_cbar_ca{,_stack}, eta_heldout_<model>_ca_{r,sketch}{,_stack}_clean4, site_choice_design_*, calib_*',
     'paper/make_numbers.py (across)', 'E38 E39 E52 E53 E57 E67 E68 E71 E72 E73 E74 E76 E83 E84 E85 E86 E87 E88 E92 A6 A7 A8 A11 A12 A13 A14 R39 R45 R46 R54 R55 R59 R60 R61 R63 R58 R73 R74 R75 R76 R77 R78 R82 P1 P2', "computed by paper/make_numbers.py from the committed scores (CPU)"),
    ('cost.gmacs', 'VITB_GMACS = 17.56 in paper/compute_cost.py (one ViT-B/16 forward pass at 224 px, counted once with fvcore)', '',
     'constant of the architecture', 'P1 P2', 'constant'),
    ('cost.mainpath.', 'paper/compute_cost.py MAP: two maps of 196 x 768 x 768 multiply-accumulates per image against 17.56 GMACs, in percent', '',
     'paper/compute_cost.py', 'P1 P2', 'analytic'),
    ('rl.pick.', 'rule/picks/{inc,cbar_t6,cbar_t7}: the main block and the pair of branch blocks the entropy rule picks on the design logits, and the gain of the pick against the best labeled pair', 'site_choice_design_vitb, site_choice_design_vitb_cbar, site_choice_design_vitb_cbar_t7',
     'site_choice.py (label_free, --trunk 6 | 7)', 'S5 E19 E28 E34 E35 A6 A7 A8 P1 P2', "computed by this repository's analysis script from the saved logits of the dev runs (CPU, model-free)"),
    ('rl.ss.', 'rule/sample_size/{inc,cbar}: the rule applied to the first n images of every cell (pooled) and to the first K batches of each cell (one choice per shift), from the saved design logits', 'rule_sample_size_design_vitb, rule_sample_size_design_vitb_cbar',
     'rule_sample_size.py', 'S5 E19 E28 E34 E35 A9 A10 P1 P2', "computed by this repository's analysis script from the saved logits of the dev runs (CPU, model-free)"),
    ('rl.fs.', 'rule/fewshot/{inc,cbar}/k{3,10,1}: one calibration per shift from the first K dev batches of each cell (192, 640 or 64 images), its stack and main path run on the heldout4 images of that cell, one scored file per cell and K, means over the cells against the full-sample calibration', 'forward_only_heldout4_vitb_fewshot{,_k10,_k1}_<cell>, rule_sample_size_design_vitb{,_cbar}, forward_only_heldout4_vitb{,_cbar}_exit',
     'run_forward_only.py --split heldout4 --cells <cell> --arms tok+place_bT rule_tT_bEbL --exit-theta <theta of those batches> per cell and K; score_forward_only.py --neo-from', 'S5 E69 R56 P1 P2', 'run with this repository\'s scripts (GPU, data/derived/course_two_site, tags _fewshot_<cell> _fewshot_k10_<cell> _fewshot_k1_<cell>); scored files committed'),
    ('t2.', 'Table 2: rule/sample_size/{inc,cbar} pooled picks and thresholds for n = 16, 32, 64, 640 and 2,000 per cell (16 and 32 from the candidates run on those images alone, at batch n), each run held out with its own threshold (rule/pooled_n/{inc,cbar}/<n>; 2,000: rule/held4/inc and cbar_own), and rule/fewshot/{inc,cbar}/k{1,3,10} for one calibration per cell with its own threshold; NEO from exit/held4', 'rule_sample_size_design_vitb{,_cbar}, forward_only_heldout4_vitb_{rule,cbar_rule_own,rule_n<n>,cbar_rule_n<n>,exit,cbar_exit}, forward_only_heldout4_vitb_fewshot{,_k10,_k1}_<cell>',
     'run_forward_only.py --split design --arms tok+place_b1..12 --n-eval n --batch n (n = 16, 32); rule_sample_size.py; run_forward_only.py --split heldout4 --arms tok+place_b<T> rule_t<T>_b<E>b<L> --exit-theta <theta of that calibration> --tag _rule_n<n> | _cbar_rule_n<n>; the other runs as for rl.h. and rl.fs.', 'S5 E94 E95 A9 A10 E38 E39 E52 E56 E57 E69 R39 R45 R46 R56 P1 P2', 'run with this repository\'s scripts (GPU, data/derived/course_two_site, tags _rule_n<n> _cbar_rule_n<n> _select_n16 _select_n32 _cbar_select_n16 _cbar_select_n32); scored files committed'),
    ('rc.', 'rule/review: paired bootstrap of the held-out gains over original images (each with its rows in every cell) and over cells, the Spearman correlation without blocks 1 to 3, the entropy the pick saves against the candidate without LayerAlign, the threshold sweep and the cascade gain of every pair of branch blocks on the ViT-B/16 dev predictions, all from the saved logits of the runs above (scripts/analysis/review_checks.py, CPU, labels only to score)',
     'review_checks',
     'scripts/analysis/review_checks.py --logits runs/logits (the held-out and design logits of the runs above)', 'A15 P1 P2', 'run with this repository\'s scripts (CPU, from the saved logits in data/derived/course_two_site/runs/logits); scored file committed'),
    ('fig.s1.', 'Figure S1: the uncertain share of the domain the figure follows (Gaussian noise 5), the routed share of the dev run, and the source share of the shrunk covariance at the batch it shows (eq. 1), read from paper/figures/example_numbers.json',
     'paper/figures/example_numbers.json (forward_only_design_vitb_rule)',
     'paper/make_example_figures.py (P5), from the saved dev logits and forward_only_design_vitb_rule', 'S1 E19 E81 R22 R71 P5', 'recomputed model-free on the CPU (paper/make_example_figures.py)'),
    ('sc.', 'site_choice/{inc,cbar}: per-cell and per-image choices of the block from the saved design logits (CPU, model-free given the logits)',
     'site_choice_design_vitb, site_choice_design_vitb_cbar', 'site_choice.py --base forward_only_design_vitb_two_site --blocks forward_only_design_vitb_select | the _cbar runs', 'S5 E19 E28 E34 E35 A6 A7 P1 P2',
     "computed by this repository's analysis script from the saved logits of the dev runs (CPU, model-free)"),
    ('ts.cand.', 'two_site/sweep_vitb/frozen_tok_gain (mean over 30 cells of tok+place_bk - neo; pixel = tok): the 13 candidates of Figure 1a and what LayerAlign after block k adds to TokAlign with NEO', 'forward_only_design_vitb_select; forward_only_design_vitb_two_site',
     'run_forward_only.py --split design --arms tok+place_b1..b12 --tag _select; run_forward_only.py --split design --arms neo tok ... --tag _two_site', 'S5 E19 E34 R22 R39 P1 P2', RUN),
    ('cf.', 'two_site/sweep_vitb/frozen_tok_per_cell (dev, tok+place_bk - neo per corruption family and per corruption): the 13 candidates by family (Figure S2) and the most accurate candidate per corruption (Figure S3)', 'forward_only_design_vitb_select; forward_only_design_vitb_two_site',
     'run_forward_only.py --split design --arms tok+place_b1..b12 --tag _select; run_forward_only.py --split design --arms neo tok ... --tag _two_site', 'S5 E19 E34 R22 R39 P1 P2', RUN),
    ('tok.', 'tok_over_b6 (dev, tok+place_b6 - place_b6 per model-shift pair, Section C.1), TokAlign with NEO against NEO alone on the calibration images of the 8 model-corruption pairs (Figure S4) and on the test images of the 16 pairs (Section E.2)',
     'forward_only_design_vitb_two_site; forward_only_design_vitb_cbar; forward_only_design_vits_rule_sweep; forward_only_design_<model>_ca_<dataset>; forward_only_heldout4_vitb_exit; forward_only_heldout4_vitb_cbar_exit; forward_only_heldout4_vits_two_site; forward_only_heldout4_<model>_ca_<dataset>',
     'run_forward_only.py --split design|heldout4 --arms neo tok place_b6 tok+place_b6 ...', 'S5 E19 E28 E58 E66 E76 E83 R22 R39 R53 R63 R73 P1 P2', RUN),
    ('ts.dr.', 'two_site/drift_vitb/z_spec_first_k (z of the spectral drift, frozen pass, first 5 batches)', 'drift_by_depth_design_vitb',
     'drift_by_depth.py --split design; score_drift_by_depth.py', 'S5 F9 R26 P1 P2', RUN),
    ('ts.d.', 'two_site/design_vitb/episodic', 'forward_only_design_vitb_two_site', 'run_forward_only.py --split design --arms neo tok headcov tok+headcov place_b6 tok+place_b6 tok+place_b6+headcov --tag _two_site', 'S5 E19 R22 P1 P2', RUN),
    ('ts.sel.', 'two_site/drift_vitb/z_spec_first_k_after_tok and two_site/sweep_vitb/frozen_tok_per_cell: the LayerAlign block of the largest drift after TokAlign, per domain and per benchmark, and its calibration-set gain over NEO (C.2)',
     'drift_by_depth_design_vitb; forward_only_design_vitb_select; forward_only_design_vitb_two_site', 'paper/make_numbers.py (two_site)', 'S5 F9 E19 E34 R22 R26 R39 P1 P2', "computed by paper/make_numbers.py from the committed scores (CPU)"),
    ('u.', 'Table S4: NEO, TokAlign and ETA with NEO from two_site/held4_vitb, the main path (tok+place_b6), SAR with NEO from extra/sar_held4, PEA (20,000 source images, without and with views) from extra/pea_held4 and FOA from extra/foa_held4, alone and with TokAlign, on the 30 cells and the clean cell of the test set', 'forward_only_heldout4_vitb_exit; eta_heldout4_vitb; sar_heldout4_vitb; pea_heldout4_vitb_src20k; foa_heldout4_vitb',
     'run_forward_only.py --split heldout4 ... --tag _exit; run_gradient_host.py --method eta|sar --split heldout4; run_pea.py --split heldout4 --src-split pea_source --n-src 20000 --tag _src20k; run_foa.py --split heldout4 --cells all --n-eval 2000', 'S5 E38 E85 E89 E90 E91 R39 R75 R79 R80 R81 P1 P2', R4),
    ('ts.hb.', 'two_site/held4_vitb/{episodic, clean, per_cell_episodic} (ETA arms: per_cell_eta), the test set', 'forward_only_heldout4_vitb_exit; eta_heldout4_vitb',
     'run_forward_only.py --split heldout4 --arms neo tok place_b6 tok+place_b6 ... --tag _exit; run_gradient_host.py --method eta --split heldout4 --arms eta tok+eta eta+place_b6 tok+eta+place_b6', 'S5 E38 E85 R39 R75 P1 P2', R4),
    ('ts.hs.', 'two_site/held4_vits/{episodic, clean, per_cell_episodic} (ETA arms: per_cell_eta), the test set', 'forward_only_heldout4_vits_two_site; eta_heldout4_vits',
     'run_forward_only.py --model vits --split heldout4 --arms neo tok place_b6 tok+place_b6 --tag _two_site; run_gradient_host.py --method eta --model vits --split heldout4 --arms eta tok+eta eta+place_b6 tok+eta+place_b6', 'S6 E83 E87 R73 R77 P1 P2', R4),
]
# ---- literal numbers: category by printed text (the context of each is a setting unless listed here)
SETTING = ('hyper-parameter, data size or protocol constant of the runs (tokalign/aligner.py, tokalign/data.py, scripts/*; README Data preparation)')
LITERAL = {'66.3': ('quoted from another paper', 'FOA paper (66.3 % on 50,000-image domains)', 'citation'),
           '64.5': ('quoted from another paper', 'PEA paper, Table 1 (ViT-Base, ImageNet-C severity 5, continual, without augmentation)', 'citation'),
           '66.5': ('quoted from another paper', 'PEA paper, Table 1 (ViT-Base, ImageNet-C severity 5, continual, with augmentation)', 'citation'),
           '0.65': ('setting', 'the quantile of the main path entropy on the calibration images that sets theta, so that the 35% least confident images run the branches (site_choice.py --theta q0.65, rule_sample_size.py QUANTILE)', 'setting'),
           '35': ('setting', 'the share of the images that run the branches, the 35% least confident (1 - the 0.65 quantile that sets theta)', 'setting'),
           '28': ('cost accounting', 'FOA 27+1 forwards per batch', 'setting'), '25': ('bound stated in words', '50,000 / 2,000 = 25 times more batches', 'setting')}
COST_WORDS = ('forward-pass equivalents', 'forward passes', 'charged', 'MACs', 'multiply', 'multiplies')
SIGNAL_FILES = '; '.join(['site_choice_design_vitb', 'site_choice_design_vitb_cbar', 'site_choice_design_vits_rule_t6']
                         + sorted(p.stem for p in (ROOT / 'results' / 'scores').glob('site_choice_design_*_ca_*_t6.json')))
FIG_DATA = [  # figures: what paper/make_figures.py draws (rows with line 0)
    ('fig:framework (Figure S1)', 'one dev batch through the calibrated cascade: images, patches, covariances, n (paper/figures/example_numbers.json); network rows schematic; inset = trunk entropy of the 2,000 dev images of the cell from the saved logits, routed share from forward_only_design_vitb_rule', 'paper/figures/example_numbers.json (dev images, source statistics, saved logits)', 'forward_only_design_vitb_two_site; forward_only_design_vitb_rule', 'S1 E19 E81 R22 R71 P5',
     'recomputed model-free on the CPU from the cached dev images with tokalign/stages.py (the same map the episodic run applied)'),
    ('fig:depth (Figure 1)', 'lines: top-1 gain over the same model without alignment and mean entropy of the 13 candidates, frozen ViT-B/16 with NEO on the ImageNet-C and ImageNet-C-bar dev cells', 'two_site/sweep_vitb; exit/site_choice', 'forward_only_design_vitb_select; forward_only_design_vitb_two_site; forward_only_design_vitb_cbar_select; site_choice_design_vitb; site_choice_design_vitb_cbar', 'S5 E19 E34 E35 R22 R39 A6 A7 P1 P2', RUN),
    ('fig:drift (Figure S3)', 'heat map: z of the spectral drift per corruption and placement; markers: most accurate candidate per corruption', 'two_site/drift_vitb; two_site/sweep_vitb', 'drift_by_depth_design_vitb; forward_only_design_vitb_select; forward_only_design_vitb_two_site', 'S5 F9 E19 E34 R22 R26 R39 P1 P2', RUN),
    ('fig:depthfam (Figure S2)', 'bars (a, b): TokAlign with NEO against NEO alone per corruption family (ViT-B/16) and per model-corruption pair, dev; lines (c): change in top-1 from TokAlign with NEO (no LayerAlign) of the 13 candidates per corruption family, frozen ViT', 'two_site/sweep_vitb; exit/site_choice; rule/vits; ca', 'forward_only_design_vitb_select; forward_only_design_vitb_two_site; forward_only_design_vitb_cbar; forward_only_design_vits_rule_sweep; forward_only_design_<model>_{ca_<dataset>,cbar_ca}', 'S5 E19 E28 E34 E38 E58 E66 R22 R33 R39 R53 P1 P2', RUN),
    ('fig:overview (Figure 2)', '(a) the calibration from the ImageNet-C design logits: mean entropy of the 13 placements, the entropy of the average with the main path per candidate block (exit/site_choice/inc/label_free); (b) one batch of the stack, schematic', 'exit/site_choice/inc/label_free', 'site_choice_design_vitb', 'S5 E19 E34 A6 P1 P2',
     "computed by this repository's analysis script from the saved logits of the dev runs (CPU, model-free)"),
    ('fig:frontier (Figure S6)', 'two scatters: top-1 on the 30 test cells (Table S4) against compute in GMACs per image (paper/compute_cost.py) and against time per batch relative to NEO on six of the cells for NEO, TokAlign, the main path, the cascade, the random-image control, ETA and SAR with NEO, PEA, PEA with views and FOA (rule/timing, rule/timing_others)', 'timing_heldout4_vitb_tables, timing_heldout4_vitb_others, Table S4 accuracies', 'timing_heldout4_vitb_tables; timing_heldout4_vitb_others; forward_only_heldout4_vitb_exit; forward_only_heldout4_vitb_rule; forward_only_heldout4_vitb_rule_random; eta_heldout4_vitb; sar_heldout4_vitb; pea_heldout4_vitb_src20k; foa_heldout4_vitb', 'S5 C6 R64 C7 R65 E38 E52 E64 E85 E89 E90 E91 R39 R45 R75 R79 R80 R81 P1 P2', R4),
    ('fig:signalgrid (Figure S4)', 'per model-dataset pair: accuracy and mean entropy of the 13 placements on the dev images, the pick and the most accurate (exit/site_choice/*, rule/vits/pick_t6, ca/*/signal)', 'exit/site_choice/{inc,cbar}/label_free, rule/vits/pick_t6, ca/<pair>/signal', SIGNAL_FILES, 'E19 E34 E35 E58 E66 A6 A7 A11 A13 P1 P2',
     "computed by this repository's analysis script from the saved logits of the dev runs (CPU, model-free)"),
    ('fig:calib (Figure S5)', 'gain of the calibrated cascade over the pair against the number of calibration images, pooled per benchmark and per shift (rule/sample_size/{inc,cbar})', 'rule/sample_size/{inc,cbar}', 'rule_sample_size_design_vitb; rule_sample_size_design_vitb_cbar', 'E19 E28 E34 E35 A9 A10 P1 P2',
     "computed by this repository's analysis script from the saved logits of the dev runs (CPU, model-free)"),
]
STRIP = [r'(?<!\\)%.*', r'\\(?:cite[pt]?|label|[cC]ref|ref|bibliography|bibliographystyle|input|includegraphics(?:\[[^\]]*\])?|setlength\{[^}]*\}|icml\w+|usepackage(?:\[[^\]]*\])?|documentclass|newcommand|renewcommand|setcounter|multicolumn|cmidrule(?:\([^)]*\))?|begin|end|providecommand)\{[^}]*\}',
         r'\\(?:vskip|hskip|vspace)\s*[-\d.]+\s*(?:in|pt|em)', r'\\(?:tabcolsep|itemsep)\}?\{?[^}]*\}', r'\\[A-Za-z]+\*?', r'\$\\\w+\$']
NUM = re.compile(r'(?<![A-Za-z0-9/\-@._^])(\d+(?:(?:\{,\}|,)\d{3})*(?:\.\d+)?)(?![A-Za-z0-9/])')


def macros():
    """key -> printed text, from paper/numbers.tex."""
    out = {}
    for m in re.finditer(r'\\expandafter\\def\\csname pn@([^\\]+?)\\endcsname\{(.*)\}$', (ROOT / 'paper' / 'numbers.tex').read_text(), re.M):
        out[m.group(1)] = m.group(2)
    return out


def ts_provenance(key):
    for prefix, value, files, cmd, steps, status in TS:
        if key.startswith(prefix):
            return {'value (results/paper_numbers.json path or formula)': value, 'research result file': result_files(files),
                    'research commands': cmd, 'steps here (reproduce_paper.sh)': steps, 'status': status}
    raise KeyError(key)


def rows_of(paper, path, M):
    rows, section, flt = [], 'preamble', ''
    for n, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw
        m = re.match(r'\\(?:section|subsection)\*?\{([^}]*)\}', line) or re.match(r'\\paragraph\{([^}]*)\}', line)
        if m:
            section = m.group(1).replace('\\tok{}', 'TokAlign').replace('\\neo{}', 'NEO')
        if '\\begin{abstract}' in line:
            section = 'abstract'
        if re.match(r'\\begin\{(table|figure)', line):
            flt = 'float'
        lm = re.search(r'\\label\{((?:tab|fig|alg):[^}]*)\}', line)
        if lm and flt:
            flt = lm.group(1)
        if re.match(r'\\end\{(table|figure)\}', line):
            flt = ''
        tf = '' if not flt or flt == 'float' else flt
        if '\\caption' in line and tf == '':
            tf = 'caption'
        for key in re.findall(r'\\pn\{([^}]*)\}', line):
            p = ts_provenance(key)
            rows.append({'paper': paper, 'line': n, 'section': section, 'table_or_figure': tf, 'printed': M[key], 'macro_key': key,
                         **{f: p[f] for f in FIELDS[6:]}})
        text = re.sub(r'\\pn\{[^}]*\}', ' ', line)
        for pat in STRIP:
            text = re.sub(pat, ' ', text)
        if re.match(r'\s*\\?(begin|end|documentclass|usepackage|newcommand|setcounter|renewcommand|input|icml)', raw) or raw.lstrip().startswith('%'):
            continue
        if any(s in raw for s in ('\\begin{tabular}', '\\cmidrule', '\\multicolumn', '\\setlength', '\\includegraphics', '\\vskip', '\\icml', '\\printAffiliations')):
            continue
        for m in NUM.finditer(text):
            printed = m.group(1)
            cat = LITERAL.get(printed.replace('{,}', ''))
            # a pass count only when the words right after it say so ('3 forward passes'), not a block or batch number on a line about cost
            if cat is None and printed in ('3', '6') and any(w in raw for w in COST_WORDS) and 'forward' in text[m.end():m.end() + 25]:
                cat = ('cost accounting', 'ETA charged a forward + a backward counted as two forwards (3); SAR two of each (6)', 'setting')
            value, src, status = cat if cat else ('setting', SETTING, 'setting')
            rows.append({'paper': paper, 'line': n, 'section': section, 'table_or_figure': tf, 'printed': printed, 'macro_key': '',
                         'value (results/paper_numbers.json path or formula)': value, 'research result file': src, 'research commands': '',
                         'steps here (reproduce_paper.sh)': '', 'status': status})
    return rows


def result_files(files):
    """The scored files behind a row as results/scores/<name>.json paths: names separated by '; ' or ', ' (a comma inside braces
    is a pattern, kept), parenthetical remarks dropped, no path when the row names no file."""
    names = [n.strip() for n in re.split(r';\s*|,\s+', re.sub(r'\s*\([^)]*\)', '', files)) if n.strip()]
    return '; '.join(f'results/scores/{n}.json' for n in names)


def build():
    rows = rows_of('report', TEX['report'], macros())
    for paper, figs in (('report', FIG_DATA),):
        for tf, printed, value, files, steps, status in figs:
            rows.append({'paper': paper, 'line': 0, 'section': 'figure data (paper/make_figures.py)', 'table_or_figure': tf, 'printed': printed, 'macro_key': '',
                         'value (results/paper_numbers.json path or formula)': value, 'research result file': result_files(files),
                         'research commands': 'paper/make_example_figures.py' if 'framework' in tf else 'paper/make_figures.py', 'steps here (reproduce_paper.sh)': steps, 'status': status})
    return rows


def render(rows):
    buf = io.StringIO(); w = csv.DictWriter(buf, FIELDS, lineterminator='\n'); w.writeheader(); w.writerows(rows)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--check', action='store_true'); args = ap.parse_args()
    text = render(build())
    if args.check:
        same = CSV.exists() and CSV.read_text() == text
        print('identical' if same else 'differs'); return 0 if same else 1
    CSV.write_text(text); n = text.count('\n') - 1
    print(f'{n} rows written to {CSV}')


if __name__ == '__main__':
    sys.exit(main())
