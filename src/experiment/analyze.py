"""Frequentist and Bayesian analysis of a two-group experiment, and the ship decision."""

import numpy as np
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_effectsize, proportions_ztest

from src.experiment.design import ExperimentError

MIN_EXPECTED_CELL = 5


def compare_proportions(x_control: int, n_control: int, x_treatment: int, n_treatment: int,
                        alpha: float) -> dict[str, float | str]:
    """Lift (treatment - control), Newcombe confidence interval and p-value.

    Uses Fisher's exact test when any expected cell count is below 5.
    """
    for x, n in ((x_control, n_control), (x_treatment, n_treatment)):
        if n <= 0 or not 0 <= x <= n:
            raise ExperimentError(f"Need 0 <= successes <= group size with size > 0, got {x} of {n}")
    p_c, p_t = x_control / n_control, x_treatment / n_treatment
    pooled = (x_control + x_treatment) / (n_control + n_treatment)
    smallest = min(n_control, n_treatment) * min(pooled, 1 - pooled)
    if smallest < MIN_EXPECTED_CELL:
        table = [[x_treatment, n_treatment - x_treatment], [x_control, n_control - x_control]]
        test, p_value = "Fisher exact", fisher_exact(table).pvalue
    else:
        test = "two-proportion z-test"
        p_value = proportions_ztest([x_treatment, x_control], [n_treatment, n_control])[1]
    low, high = confint_proportions_2indep(x_treatment, n_treatment, x_control, n_control,
                                           method="newcomb", compare="diff", alpha=alpha)
    return {
        "control_rate": p_c, "treatment_rate": p_t, "lift": p_t - p_c,
        "ci_low": float(low), "ci_high": float(high), "p_value": float(p_value), "test": test,
        "cohens_h": float(proportion_effectsize(p_t, p_c)),
    }


def posterior(x_control: int, n_control: int, x_treatment: int, n_treatment: int,
              prior_alpha: float, prior_beta: float, draws: int, seed: int,
              threshold: float = 0.0) -> dict[str, float]:
    """Beta-Binomial: P(treatment > control) and P(lift > threshold)."""
    if prior_alpha <= 0 or prior_beta <= 0 or draws < 1:
        raise ExperimentError("Prior parameters must be > 0 and draws >= 1")
    rng = np.random.default_rng(seed)
    control = rng.beta(prior_alpha + x_control, prior_beta + n_control - x_control, draws)
    treatment = rng.beta(prior_alpha + x_treatment, prior_beta + n_treatment - x_treatment, draws)
    lift = treatment - control
    return {"p_treatment_better": float((lift > 0).mean()), "p_lift_above_threshold": float((lift > threshold).mean())}


def adjust_p_values(p_values: list[float], method: str = "fdr_bh") -> list[float]:
    """Multiple-testing correction (Benjamini-Hochberg by default, or 'bonferroni')."""
    if not p_values or any(not 0 <= p <= 1 for p in p_values):
        raise ExperimentError("p-values must be a non-empty list of numbers between 0 and 1")
    return [float(p) for p in multipletests(p_values, method=method)[1]]


def net_value_per_customer(lift: float, ltv: float, offer_cost: float) -> float:
    """Expected money per offered customer: retained value minus the cost of the offer."""
    return lift * ltv - offer_cost


def decide(ci_low: float, ci_high: float, breakeven_lift: float) -> str:
    """Ship only if the whole interval pays for the offer; reject only if none of it does."""
    if ci_low > ci_high:
        raise ExperimentError("ci_low is above ci_high")
    if ci_low > breakeven_lift:
        return "ship"
    if ci_high < breakeven_lift:
        return "don't ship"
    return "extend"
