# Names in the code and in the run records

The code keeps the names it had when the runs were made, so that the run records (`runs/*.json`) and the score files
(`results/scores/*.json`) can still be read. This page maps them to the report's terms and to the earlier file names.

## The code's terms against the report's

| in the code and the score files | in the report |
|---|---|
| `design`, `dev`, `d` | the calibration set |
| `heldout4`, `held4`, `h` | the test set of ImageNet-C, ImageNet-C-bar and the clean domain |
| `heldout` (with `--dataset r` or `sketch`) | the test cells of ImageNet-R and ImageNet-Sketch (`r-h1..3`, `sketch-h1..3`) |
| cell | a domain: one corruption at one severity, or one ImageNet-R / Sketch cell |
| `tok`, `px`, `pixel` | TokAlign (with NEO), the candidate without LayerAlign |
| `place_b<k>` | LayerAlign after block k |
| `tok+place_b<k>`, `two_site`, `pair`, `base`, `main` | the main path with main block k (TokAlign, LayerAlign after block k, NEO) |
| `trunk`, `t<b>` | the main path, or its main block b |
| `second opinion`, `so`, `b<e>b<l>`, `shallower` / `deeper` | the two extra branches after blocks e < l (a1 < a2 in the report) |
| `rule_t<b>_b<e>b<l>` | the calibrated cascade: main block b, branch blocks e and l (`_random`: random images) |
| `stack`, `casc` | the cascade (in macro keys and score files) |
| `exit_sites`, `exit_theta`, `forward_exit` | the branch blocks, the threshold theta and the forward pass of the cascade (tokalign/aligner.py) |
| `routed`, `routed_fraction` | the uncertain images and their share |
| `tok+eta+...`, `tok+sar+...` | ETA or SAR with TokAlign and the main path or the cascade inside |
| `+neo` in a host arm (`eta+neo`) | the host with NEO applied to its recorded head input |
| `headcov` | a covariance map at the head input, in some run records, not in the report |
| `mean_30_cells` | the mean over the cells of the file, whatever their number (20 on ImageNet-C-bar, 3 on the natural shifts) |
| `_exit`, `_two_site`, `_select`, `_rule`, `_ca_<dataset>` in file names | run tags: the test runs of NEO, TokAlign and the main path, the calibration-set runs, the cascade runs, the other model-shift pairs |

## File names at the time of the runs

The run and score scripts were ported from the research codebase with their computation unchanged. The run records name
the scripts on the right; the runs themselves were made with this repository's scripts (job scripts
`scripts/cvpr/course*.sh` of the research repository, outputs under `data/derived/course_two_site/`, machine GB10).

| now | at the time of the runs |
|---|---|
| `tokalign/aligner.py` | `scripts/spa/probe_online.py` (`Aligner`, `Running`, `sqrt_psd`, `load_source`) |
| `scripts/episodic/run_forward_only.py`, `score_forward_only.py` | `scripts/spa/probe_online.py`, `score_probe.py` |
| `scripts/episodic/run_gradient_host.py`, `score_gradient_host.py` | `scripts/spa/probe_eta.py`, `score_eta.py` |
| `scripts/episodic/run_foa.py`, `score_foa.py`, `run_pea.py`, `score_pea.py` | `scripts/spa/probe_foa.py`, `score_foa.py`, `probe_pea.py`, `score_pea.py` |
| `scripts/streams/run_streams.py`, `score_streams.py` | `scripts/spa/probe_streams.py`, `score_streams.py` |
| `scripts/cost/time_batches.py`, `score_timing.py` | `scripts/spa/bench_wallclock.py`, `score_bench.py` |
| `scripts/analysis/drift_by_depth.py` | `DriftLog` of `scripts/cvpr/run_ext.py` |
| `scripts/compute_source_stats.py` (`--blocks`) | `scripts/spa/source_stats.py` |
| `results/scores/pea_design_vitb{,_src20k}` | `results/spa/spa2_pea{,_src20k}.json` |
