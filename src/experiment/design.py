"""Part 1: sample size, stratified assignment and the sample ratio mismatch check."""

import math

import numpy as np
import pandas as pd
from scipy.stats import chisquare
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize


class ExperimentError(Exception):
    """Raised when an experiment input or setting is invalid."""


def sample_size_per_group(baseline: float, mde: float, alpha: float, power: float) -> int:
    """Customers needed in EACH group to detect an absolute lift of `mde` (two-sided test)."""
    if not 0 < baseline < 1 or not 0 < alpha < 1 or not 0 < power < 1:
        raise ExperimentError("baseline, alpha and power must be between 0 and 1 (exclusive)")
    if not 0 < mde < 1 - baseline:
        raise ExperimentError(f"mde must be above 0 and below {1 - baseline:.3f}, got {mde}")
    effect = proportion_effectsize(baseline + mde, baseline)
    n = NormalIndPower().solve_power(effect_size=effect, alpha=alpha, power=power, ratio=1.0)
    return math.ceil(n)


def sensitivity_table(baseline: float, mde_values: list[float], alpha: float, power: float,
                      available: int) -> pd.DataFrame:
    """Sample size for each lift, and whether `available` customers are enough."""
    rows = []
    for mde in mde_values:
        n = sample_size_per_group(baseline, mde, alpha, power)
        rows.append({"lift": mde, "per_group": n, "total": 2 * n, "feasible": 2 * n <= available})
    return pd.DataFrame(rows)


def assign_groups(customers: pd.DataFrame, id_column: str, score_column: str, n_strata: int,
                  seed: int) -> pd.DataFrame:
    """Random 50/50 assignment inside each risk stratum (ties are split by rank order)."""
    if customers.empty:
        raise ExperimentError("No customers to assign")
    if customers[id_column].isna().any() or customers[id_column].duplicated().any():
        raise ExperimentError(f"'{id_column}' must be unique and not blank")
    if customers[score_column].isna().any():
        raise ExperimentError(f"'{score_column}' has missing values")
    if n_strata < 1 or len(customers) < 2 * n_strata:
        raise ExperimentError("Need at least 2 customers per stratum")

    # Sort by id first so that the input row order cannot change the assignment.
    out = customers[[id_column, score_column]].sort_values(id_column).reset_index(drop=True)
    ranks = out[score_column].rank(method="first")
    out["stratum"] = pd.qcut(ranks, n_strata, labels=False)
    out["group"] = ""
    rng = np.random.default_rng(seed)
    for _, index in out.groupby("stratum").groups.items():
        labels = np.resize(np.array(["control", "treatment"]), len(index))
        if len(index) % 2:  # the odd customer goes to a random group
            labels[-1] = rng.choice(["control", "treatment"])
        out.loc[index, "group"] = rng.permutation(labels)
    return out


def srm_p_value(n_control: int, n_treatment: int, expected_treatment: float = 0.5) -> float:
    """Chi-square p-value for the observed split against the planned one."""
    total = n_control + n_treatment
    if n_control < 0 or n_treatment < 0 or total == 0 or not 0 < expected_treatment < 1:
        raise ExperimentError("Group sizes must be >= 0 with a positive total")
    expected = [total * (1 - expected_treatment), total * expected_treatment]
    return float(chisquare([n_control, n_treatment], expected).pvalue)
