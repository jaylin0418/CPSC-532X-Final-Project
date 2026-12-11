# Results provenance

Which score files and which steps of `reproduce_paper.sh` stand behind every table and figure of the report. All score files
are in `results/scores/`. `scripts/make_paper_numbers.py` collects them into `results/paper_numbers.json`, `paper/make_numbers.py`
turns that into the macros of `paper/numbers.tex` and `paper/make_figures.py` into the figures. `results/number_inventory.csv`
goes one level further: one row per number printed in the report, with its macro, its path in `paper_numbers.json`, its score
file and its steps.

Split names in the file names: `design` is the calibration set and `heldout4` the test set. For ImageNet-R and ImageNet-Sketch,
`heldout` names their three test cells.

| table or figure | score files | steps |
|---|---|---|
| Table 1, the calibrated cascade on the test images | `forward_only_heldout4_vitb_{exit,cbar_exit,rule,cbar_rule,rule_abl,cbar_rule_abl,rule_random,cbar_rule_random}`, `timing_heldout4_vitb_{tables,others}` | S5 E38 E39 E52–E55 E64 E65 C6 C7 → R39 R45 R46 R64 R65 |
| Table 2, held-out top-1 of the main path and the cascade picked from n calibration images per cell | `rule_sample_size_design_vitb{,_cbar}` (the picks; 16 and 32 from the calibration runs `forward_only_design_vitb{,_cbar}_select_n{16,32}`), `forward_only_heldout4_vitb_{exit,cbar_exit,rule,cbar_rule_own}`, `forward_only_heldout4_vitb{,_cbar}_rule_n{16,32,64,640}`, `forward_only_heldout4_vitb_fewshot{,_k10,_k1}_<cell>` | E94 E95 A9 A10 E38 E39 E52 E57 E56 E69 → R39 R45 R46 R56 |
| Table 3, across models and shifts | `forward_only_heldout4_vitb_{exit,cbar_exit,rule,cbar_rule,cbar_rule_own}`, `forward_only_heldout4_vits_{two_site,rule}`, `eta_heldout4_{vitb,vits}{,_stack}`, `forward_only_heldout4_<model>_{ca_inc,cbar_ca}`, `eta_heldout4_<model>_{ca_inc,cbar_ca}{,_stack}`, `forward_only_heldout_<model>_ca_sketch`, `eta_heldout_<model>_ca_sketch{,_stack}`, the calibrations below | E38 E39 E52 E53 E57 E67 E68 E72–E74 E76 E83–E88 → R39 R45 R46 R54 R55 R59–R61 R63 R73–R78 |
| Figure 1, the 12 candidates (TokAlign without LayerAlign or with it after block k = 1..11), frozen ViT with NEO on ImageNet-C and ImageNet-C-bar: gain over no alignment and entropy | `forward_only_design_vitb_{two_site,select}`, `site_choice_design_vitb{,_cbar}` | S5 E19 E34 E35 → R22 R39 A6 A7 |
| Figure 2, the method (its calibration panel) | `site_choice_design_vitb` | A6 |
| Table S1, the images of every split | `split_check` (also writes `data/splits/*.csv`) | A17 |
| Figure S1 and Algorithms S1 and S2, the calibration (`scripts/analysis/site_choice.py`) and one batch through the cascade | the cached calibration images, `forward_only_design_vitb_two_site` and `forward_only_design_vitb_rule` | E19 E81 → R22 R71 → P5 |
| Figure S2, what TokAlign and LayerAlign add: (a, b) TokAlign with NEO against NEO alone per corruption family and per model-corruption pair, (c) the 12 candidates by corruption family; C.1 (with what TokAlign adds to LayerAlign after block 6 on every pair) | `forward_only_design_vitb_{two_site,select,cbar}`, `forward_only_design_vits_rule_sweep`, `forward_only_design_<model>_{ca_<dataset>,cbar_ca}`, `forward_only_heldout4_vitb_exit` | E19 E28 E34 E38 E58 E66 → R22 R33 R39 R53 |
| Figure S3, the drift by depth and the most accurate candidate per corruption; C.2 | `drift_by_depth_design_vitb`, `forward_only_design_vitb_{two_site,select}` | F9 E19 E34 → R22 R26 R39 |
| Figure S4 and Table S2, entropy against accuracy across models and shifts (with the NEO line); every model-shift pair in full (with the runs of Table 3 and the intervals of `review_checks`) | `site_choice_design_<pair>{,_t6}`, `calib_<model>_<dataset>`, `forward_only_design_<model>_ca_<dataset>`, `forward_only_design_vits_rule_sweep` (NEO line of ViT-S/16 on ImageNet-C), `forward_only_heldout_<model>_ca_{r,sketch}`, `eta_heldout_<model>_ca_{r,sketch}{,_stack}{,_clean4}` | S5 S6 S8 S9 E58 E66 E67 E68 E76 E92 → A11–A14 R47 R53 R54 R55 R63 R82 |
| C.4 and C.5, what the calibration picks and the share of images that run the branches | `site_choice_design_vitb{,_cbar,_cbar_t7}`, `forward_only_design_vitb_select` | E34 E35 → A6 A7 A8 |
| Figure S5 and C.6, the calibration from fewer images | `rule_sample_size_design_vitb{,_cbar}` and the Table 2 runs | A9 A10 |
| Table S3, the cascade per corruption | `forward_only_heldout4_vitb_{exit,cbar_exit,rule,cbar_rule}` | E38 E39 E52 E53 → R39 R45 R46 |
| C.4 and D.4, the cascade on the calibration set and on streams | `forward_only_design_vitb_rule`, its reference `forward_only_design_vitb_two_site`, and `streams_heldout4_vitb_{rule,eta}` | E19 E81 T6 T8 → R22 R51 R68 R71 |
| D.1, the main path and the cascade inside ETA | `eta_heldout4_{vitb,vits}{,_stack}` and the stack-inside-ETA files of Table 3 | E85–E88 → R75–R78 |
| Table S2 and D.1, intervals of the test gains | `review_checks` (from the saved per-image predictions) | A15 |
| Table S4 and Figure S6, other TTA methods, compute and time | `forward_only_heldout4_vitb_{exit,rule,rule_random}`, `eta_heldout4_vitb`, `sar_heldout4_vitb`, `pea_heldout4_vitb_src20k`, `foa_heldout4_vitb`, `timing_heldout4_vitb_{tables,others}`, `paper/compute_cost.py` | E38 E52 E64 E85 E89 E90 E91 C6 C7 → R39 R45 R64 R65 R75 R79 R80 R81 |
| Section F, PEA on the calibration cells | `pea_design_vitb{,_src20k}` | S1 E17 E18 → R7 R8 |

Every row ends with steps P1 (`make_paper_numbers.py`) and P2 (`make_numbers.py`, `make_figures.py`).
