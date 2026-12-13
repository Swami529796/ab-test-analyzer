"""Tests for ab_test.py. Run with: python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ab_test as ab  # noqa: E402

CONFIG = ab.load_config(ROOT / "config.yaml")


def run(name: str) -> ab.Analysis:
    frame, issues, rows = ab.load_tests(ROOT / "data" / name, CONFIG)
    return ab.analyze(frame, CONFIG, source=name, issues=issues, rows_read=rows)


def test_sample_size_matches_the_textbook_figure_and_reverses():
    # 10% -> 12%, alpha 0.05, power 80%: the standard answer is 3,841 per group
    assert ab.sample_size(0.10, 0.02, relative=False) == 3841
    assert ab.detectable_lift(0.10, 3841) == pytest.approx(0.20, abs=0.001)


def test_two_proportion_z_test_by_hand():
    # 10.0% vs 13.0% on 1,000 each: pooled 11.5%, z = 0.03 / 0.014267 = 2.103, p = 0.0355
    result = ab.two_proportion(1000, 100, 1000, 130)
    assert result["abs_lift"] == pytest.approx(0.03)
    assert result["rel_lift"] == pytest.approx(0.30)
    assert result["p_value"] == pytest.approx(0.0355, abs=0.0005)
    assert result["rel_low"] < 0.30 < result["rel_high"]


def test_holm_correction():
    # sorted 0.01, 0.03, 0.04 -> 0.03, 0.06, max(0.06, 0.04) = 0.06
    assert ab.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_sample_ratio_mismatch_check():
    assert ab.check_srm(pd.Series({"A": 5000, "B": 5000}), None, 0.001).status == "PASS"
    assert ab.check_srm(pd.Series({"A": 5200, "B": 4800}), None, 0.001).status == "FAIL"   # chi-square 16
    assert ab.check_srm(pd.Series({"A": 6000, "B": 3000}), {"A": 2, "B": 1}, 0.001).status == "PASS"


def test_short_tests_and_crossed_users_fail():
    dates = pd.to_datetime(["2026-01-01", "2026-01-05"])
    assert ab.check_duration(pd.DataFrame({"date": dates})).status == "FAIL"
    frame = pd.DataFrame({"user": ["u1", "u1", "u2", "u3"], "variant": ["A", "B", "A", "B"],
                          "converted": [1, 0, 0, 1]})
    check, cleaned = ab.check_duplicates(frame, max_share=0.01)
    assert check.status == "FAIL" and "u1" not in set(cleaned["user"])


def test_verdicts_from_counts_including_a_real_but_tiny_lift():
    config = dict(CONFIG)
    small = ab.analyze(ab.counts_to_frame(["A:400000:16000", "B:400000:16520"]), config, use_plan=False)
    assert small.conversion["p_holm"].iloc[0] < 0.05
    assert small.decision == "KEEP A"                                  # +3.2% is real but below the 5% bar
    noisy = ab.analyze(ab.counts_to_frame(["A:10000:380", "B:10000:410"]), config, use_plan=False)
    assert noisy.decision == "NO DETECTABLE DIFFERENCE"
    assert "more per variant" in noisy.reasons[1]


def test_peeking_inflates_false_positives():
    sim = ab.simulate_peeking(sims=4000, seed=1)
    assert 0.03 < sim["single_look"] < 0.07
    assert sim["daily_looks"] > 3 * sim["alpha"]
    assert np.all(np.diff(sim["stopped_by_day"]) >= 0)


def test_bad_rows_are_reported_not_dropped_silently():
    frame, issues, rows = ab.load_tests(ROOT / "data" / "test_no_effect.csv", CONFIG)
    assert rows == 7000 and len(frame) == 6996 and len(issues) == 4
    assert {issue["reason"] for issue in issues} == {"Missing variant", "Converted is not 0 or 1"}


def test_the_three_sample_tests_get_the_right_verdict(tmp_path):
    moderate = run("test_moderate_effect.csv")
    assert moderate.decision == "SHIP B"
    assert next(c for c in moderate.checks if c.name.startswith("Users in")).status == "WARN"

    assert run("test_no_effect.csv").decision == "NO DETECTABLE DIFFERENCE"

    broken = run("test_srm_novelty.csv")
    statuses = {c.name: c.status for c in broken.checks}
    assert broken.decision == "RESULT NOT TRUSTWORTHY"
    assert statuses["Sample ratio mismatch"] == "FAIL"
    assert statuses["Lift stable over time"] == "WARN"

    assert ab.main(["analyze", "--output", str(tmp_path)]) == 0
    assert (tmp_path / "test_moderate_effect_results.xlsx").exists()
    assert (tmp_path / "test_moderate_effect_report.html").exists()
