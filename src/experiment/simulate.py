"""Part 2: SIMULATED outcomes. Nothing here is evidence about a real offer."""

import numpy as np

from src.experiment.analyze import compare_proportions, decide
from src.experiment.design import ExperimentError


def simulate_counts(n_control: int, n_treatment: int, baseline: float, true_lift: float,
                    rng: np.random.Generator) -> tuple[int, int]:
    """Number of retained customers in control and treatment."""
    if not 0 <= baseline <= 1 or not 0 <= baseline + true_lift <= 1:
        raise ExperimentError("baseline and baseline + true_lift must be between 0 and 1")
    return int(rng.binomial(n_control, baseline)), int(rng.binomial(n_treatment, baseline + true_lift))


def operating_characteristics(n_control: int, n_treatment: int, baseline: float, lifts: list[float],
                              breakeven_lift: float, alpha: float, runs: int, seed: int) -> list[dict]:
    """How often the decision rule says ship / don't ship / extend for each true lift."""
    if runs < 1:
        raise ExperimentError("runs must be >= 1")
    rng = np.random.default_rng(seed)
    rows = []
    for lift in lifts:
        tally = {"ship": 0, "don't ship": 0, "extend": 0}
        for _ in range(runs):
            x_c, x_t = simulate_counts(n_control, n_treatment, baseline, lift, rng)
            result = compare_proportions(x_c, n_control, x_t, n_treatment, alpha)
            tally[decide(result["ci_low"], result["ci_high"], breakeven_lift)] += 1
        rows.append({"true_lift": lift, **{name: count / runs for name, count in tally.items()}})
    return rows
