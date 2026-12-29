"""Tests for the A/B test module, including failure paths."""

import numpy as np
import pandas as pd
import pytest

from src.experiment import analyze, cookie_cats, design, simulate
from src.experiment.design import ExperimentError
from src.experiment.report import cookie_cats_decision


def customers(n=101):
    return pd.DataFrame({"customerID": [f"c{i:04d}" for i in range(n)], "p": np.linspace(0.2, 0.9, n)})


def test_sample_size_shrinks_as_the_lift_grows():
    small = design.sample_size_per_group(0.5, 0.03, 0.05, 0.8)
    large = design.sample_size_per_group(0.5, 0.10, 0.05, 0.8)
    assert small > 4000 > large > 300


@pytest.mark.parametrize(("baseline", "mde"), [(0.0, 0.05), (0.5, 0.0), (0.5, 0.6), (1.0, 0.05)])
def test_sample_size_rejects_bad_input(baseline, mde):
    with pytest.raises(ExperimentError):
        design.sample_size_per_group(baseline, mde, 0.05, 0.8)


def test_assignment_is_balanced_and_ignores_row_order():
    df = customers()
    first = design.assign_groups(df, "customerID", "p", 10, seed=1)
    again = design.assign_groups(df.sample(frac=1, random_state=3), "customerID", "p", 10, seed=1)
    pd.testing.assert_frame_equal(first, again)
    for _, stratum in first.groupby("stratum"):
        counts = stratum["group"].value_counts()
        assert abs(counts["control"] - counts["treatment"]) <= 1


def test_assignment_handles_tied_scores_and_rejects_duplicates():
    df = customers(40).assign(p=0.5)
    assert design.assign_groups(df, "customerID", "p", 10, seed=1)["stratum"].nunique() == 10
    with pytest.raises(ExperimentError):
        design.assign_groups(pd.concat([df, df]), "customerID", "p", 10, seed=1)


def test_srm():
    assert design.srm_p_value(500, 500) == 1.0
    assert design.srm_p_value(400, 600) < 0.001
    with pytest.raises(ExperimentError):
        design.srm_p_value(0, 0)


def test_compare_proportions_uses_fisher_for_small_or_zero_counts():
    assert analyze.compare_proportions(0, 8, 3, 8, 0.05)["test"] == "Fisher exact"
    big = analyze.compare_proportions(500, 1000, 600, 1000, 0.05)
    assert big["test"] == "two-proportion z-test"
    assert big["lift"] == pytest.approx(0.1)
    assert big["ci_low"] < big["lift"] < big["ci_high"]
    with pytest.raises(ExperimentError):
        analyze.compare_proportions(5, 0, 1, 10, 0.05)


def test_posterior_and_correction():
    result = analyze.posterior(400, 1000, 500, 1000, 1, 1, 20000, seed=1, threshold=0.05)
    assert result["p_treatment_better"] > 0.99 and 0.9 < result["p_lift_above_threshold"] < 1
    assert analyze.adjust_p_values([0.01, 0.04]) == pytest.approx([0.02, 0.04])


@pytest.mark.parametrize(("low", "high", "expected"),
                         [(0.06, 0.1, "ship"), (-0.02, 0.04, "don't ship"), (0.02, 0.09, "extend")])
def test_decision_rule(low, high, expected):
    assert analyze.decide(low, high, 0.05) == expected


def test_operating_characteristics_shares_sum_to_one_and_reject_bad_lift():
    rows = simulate.operating_characteristics(500, 500, 0.5, [0.0, 0.2], 0.05, 0.05, 50, seed=1)
    assert all(r["ship"] + r["don't ship"] + r["extend"] == pytest.approx(1) for r in rows)
    assert rows[1]["ship"] > rows[0]["ship"]
    with pytest.raises(ExperimentError):
        simulate.operating_characteristics(10, 10, 0.9, [0.5], 0.05, 0.05, 1, seed=1)


def cats_frame(n=400):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "userid": range(n), "version": np.resize(["gate_30", "gate_40"], n),
        "sum_gamerounds": rng.poisson(20, n), "retention_1": rng.random(n) < 0.4,
        "retention_7": rng.random(n) < 0.2,
    })


def test_cookie_cats_pipeline(tmp_path):
    path = tmp_path / "cats.csv"
    cats_frame().to_csv(path, index=False)
    result = cookie_cats.analyze(cookie_cats.load(path), 0.05, {"alpha": 1, "beta": 1}, 2000, 100, 1)
    assert result["n_control"] == result["n_treatment"] == 200
    assert set(result["metrics"]) == {"retention_1", "retention_7"}


@pytest.mark.parametrize("breaker", [
    lambda d: d.drop(columns="version"),
    lambda d: d.assign(userid=1),
    lambda d: d.assign(version="gate_30"),
    lambda d: d.assign(sum_gamerounds=-1),
    lambda d: d.assign(retention_1=2),
])
def test_cookie_cats_rejects_bad_files(tmp_path, breaker):
    path = tmp_path / "cats.csv"
    breaker(cats_frame()).to_csv(path, index=False)
    with pytest.raises(ExperimentError):
        cookie_cats.load(path)


def test_missing_file(tmp_path):
    with pytest.raises(ExperimentError):
        cookie_cats.load(tmp_path / "none.csv")


@pytest.mark.parametrize(("low", "high", "word"),
                         [(-0.02, -0.01, "don't ship"), (0.01, 0.02, "ship gate_40"), (-0.01, 0.01, "inconclusive")])
def test_cookie_cats_decision_text(low, high, word):
    day7 = {"ci_low": low, "ci_high": high, "lift": (low + high) / 2, "control_rate": 0.19}
    text = " ".join(cookie_cats_decision({"metrics": {"retention_7": day7}, "srm_p": 0.01}, 0.001))
    assert word in text and "SRM" in text
