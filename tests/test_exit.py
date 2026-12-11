"""The heldout4 files of NEO, TokAlign and the main path hold their arms on 30 / 20 cells plus the shared clean cell, and the
label-free block choice on the saved dev predictions matches the scored main path."""
import json
from pathlib import Path

S = Path(__file__).resolve().parents[1] / 'results' / 'scores'
load = lambda n: json.loads((S / f'{n}.json').read_text())
FROZEN = ['neo', 'tok', 'place_b6', 'tok+place_b6', 'tok+place_b6+headcov']


def test_heldout4_runs_hold_the_frozen_arms_and_share_the_clean_cell():
    inc, cb = load('forward_only_heldout4_vitb_exit'), load('forward_only_heldout4_vitb_cbar_exit')
    assert list(inc['per_cell']) == FROZEN and list(cb['per_cell']) == FROZEN
    assert inc['n_cells'] == 30 and cb['n_cells'] == 20
    for a in FROZEN:
        assert inc['clean'][a] == cb['clean'][a], a          # the same 2,000 clean images of heldout4


def test_design_block_runs_hold_their_arms():
    for n in ('forward_only_design_vitb_select', 'forward_only_design_vitb_cbar_select'):
        arms = set(load(n)['per_cell'])
        assert {f'tok+place_b{k}' for k in range(1, 13) if k != 6} <= arms


def test_site_choice_files_match_the_scored_pair():
    for n, ref in (('site_choice_design_vitb', 'forward_only_design_vitb_two_site'), ('site_choice_design_vitb_cbar', 'forward_only_design_vitb_cbar')):
        sc, r = load(n), load(ref)
        assert abs(sc['pair'] - r['mean_30_cells']['tok+place_b6']) < 1e-6
        assert sc['oracle_per_cell'] >= sc['pair']
        # the threshold is the 0.65 quantile of the main path's entropy on the calibration images, so 35% of them run the branches
        assert sc['theta_rule'] == 'q0.65' and sc['theta'] == sc['label_free']['trunk_entropy_quantile']['0.65']
        assert abs(sc['label_free']['routed_share_at_theta'] - 0.35) < 0.03


def test_label_free_choice_is_recorded_and_picks_the_most_accurate_trunk():
    for n in ('site_choice_design_vitb', 'site_choice_design_vitb_cbar'):
        lf = load(n)['label_free']
        assert lf['trunk_pick_by_entropy'] == lf['trunk_best_by_accuracy']
        assert lf['second_opinion_pick_gain'] <= lf['second_opinion_best_gain'] + 1e-9
