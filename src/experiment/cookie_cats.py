"""Part 3: analysis of the real Cookie Cats experiment (gate_30 vs gate_40).

The CSV is not committed. Read the dataset's license on Kaggle before using it.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import trim_mean

from src.experiment.analyze import adjust_p_values, compare_proportions, posterior
from src.experiment.design import ExperimentError, srm_p_value

COLUMNS = ["userid", "version", "sum_gamerounds", "retention_1", "retention_7"]
CONTROL, TREATMENT = "gate_30", "gate_40"


def load(path: str | Path) -> pd.DataFrame:
    """Read and validate the CSV."""
    try:
        df = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise ExperimentError(f"Cannot read {path}: {exc}") from exc
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ExperimentError(f"Missing columns: {missing}")
    if df.empty or df[COLUMNS].isna().any().any():
        raise ExperimentError("The file is empty or has missing values")
    if df["userid"].duplicated().any():
        raise ExperimentError("Duplicate userid: users are not independent observations")
    if set(df["version"]) != {CONTROL, TREATMENT}:
        raise ExperimentError(f"'version' must contain exactly {CONTROL} and {TREATMENT}")
    for col in ("retention_1", "retention_7"):
        if not df[col].isin([0, 1]).all():
            raise ExperimentError(f"'{col}' must be true/false or 0/1")
    if not pd.api.types.is_numeric_dtype(df["sum_gamerounds"]) or (df["sum_gamerounds"] < 0).any():
        raise ExperimentError("'sum_gamerounds' must be numbers >= 0")
    return df


def bootstrap_trimmed_diff(control: np.ndarray, treatment: np.ndarray, samples: int, alpha: float,
                           seed: int, trim: float = 0.01) -> dict[str, float]:
    """Difference in 1%-trimmed means with a percentile bootstrap interval.

    Game rounds have a very long tail, so one extreme player can move a plain mean.
    """
    if len(control) == 0 or len(treatment) == 0 or samples < 1:
        raise ExperimentError("Both groups need rows and samples must be >= 1")
    rng = np.random.default_rng(seed)
    diffs = [
        trim_mean(rng.choice(treatment, len(treatment)), trim) - trim_mean(rng.choice(control, len(control)), trim)
        for _ in range(samples)
    ]
    low, high = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(trim_mean(treatment, trim) - trim_mean(control, trim)),
            "ci_low": float(low), "ci_high": float(high)}


def analyze(df: pd.DataFrame, alpha: float, prior: dict[str, float], draws: int, samples: int,
            seed: int) -> dict:
    """SRM check, both retention metrics (BH corrected) and game rounds."""
    control, treatment = df[df["version"] == CONTROL], df[df["version"] == TREATMENT]
    metrics = {}
    for col in ("retention_1", "retention_7"):
        counts = (int(control[col].sum()), len(control), int(treatment[col].sum()), len(treatment))
        metrics[col] = {**compare_proportions(*counts, alpha),
                        **posterior(*counts, prior["alpha"], prior["beta"], draws, seed)}
    adjusted = adjust_p_values([m["p_value"] for m in metrics.values()])
    for metric, p_adjusted in zip(metrics.values(), adjusted, strict=True):
        metric["p_adjusted"] = p_adjusted
    return {
        "n_control": len(control), "n_treatment": len(treatment),
        "srm_p": srm_p_value(len(control), len(treatment)),
        "metrics": metrics,
        "rounds": bootstrap_trimmed_diff(control["sum_gamerounds"].to_numpy(),
                                         treatment["sum_gamerounds"].to_numpy(), samples, alpha, seed),
    }
