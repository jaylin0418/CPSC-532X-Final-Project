"""Arms of the rule-chosen second-opinion stack are built from their name (scripts/episodic/run_forward_only.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.episodic.run_forward_only import ARMS, rule_arm  # noqa: E402
from scripts.streams.run_streams import ARMS as SARMS, rule_arm as stream_rule_arm  # noqa: E402
from scripts.cost.time_batches import TABLE_ARMS, arm_config  # noqa: E402


def test_rule_arm_names_the_blocks_one_based_and_matches_the_method():
    a = rule_arm('rule_t7_b4b11')
    assert a['place'] == (6,) and a['exit_sites'] == (3, 10) and a['exit_theta'] is None   # the threshold comes from the calibration
    assert rule_arm('rule_t6_b9')['exit_sites'] == (8,)
    assert rule_arm('rule_t6_b11b4')['exit_sites'] == (3, 10)


def test_rule_arm_rejects_other_names():
    with pytest.raises(KeyError):
        rule_arm('tok+place_b6')


def test_random_control_and_the_stream_and_timing_arms():
    r = rule_arm('rule_t6_b4b11_random')
    assert r['exit_random'] == 0.35 and r['exit_sites'] == (3, 10)
    s = stream_rule_arm('rule_t6_b4b11', 1.51)                           # the stream cascade: the same blocks and threshold, EMA statistics
    assert s['place'] == (5,) and s['exit_sites'] == (3, 10) and s['exit_theta'] == 1.51 and s['ema_tok'] == SARMS['tok+place_b6']['ema_tok']
    # the timing run times the accuracy runs' own arms: the same configuration, the maps refreshed on every batch in float64
    assert arm_config('rule_t6_b4b11', 1.51) == dict(rule_arm('rule_t6_b4b11'), exit_theta=1.51) and arm_config('tok+place_b6') == ARMS['tok+place_b6']
    assert arm_config('eta+neo') is None and arm_config('sar+neo') is None
    for a in TABLE_ARMS:
        c = arm_config(a, 1.51)
        assert c is None or not ({'refresh_every', 'fp32_eig', 'stats32'} & set(c))
