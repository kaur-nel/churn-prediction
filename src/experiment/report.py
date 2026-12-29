"""Run the design, the simulation and (if the CSV is there) Cookie Cats; write the report.

Usage: python -m src.experiment.report
"""

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import ConfigError, load_config
from src.data import DataValidationError, clean_data, load_raw
from src.evaluate import EvaluationError, load_model, load_threshold
from src.experiment import cookie_cats
from src.experiment.analyze import compare_proportions, decide, net_value_per_customer, posterior
from src.experiment.design import ExperimentError, assign_groups, sensitivity_table, srm_p_value
from src.experiment.simulate import operating_characteristics, simulate_counts
from src.logger import get_logger
from src.predict import PredictionError, score
from src.split import SplitError, split_data


def build_design(cfg: dict[str, Any]) -> dict[str, Any]:
    """Score customers, take the flagged ones, and estimate baseline retention on validation."""
    id_col, target = cfg["data"]["id_column"], cfg["data"]["target"]
    seed = cfg["project"]["random_seed"]
    clean, _ = clean_data(load_raw(cfg["paths"]["raw_data"]), id_col, target, cfg["data"]["positive_label"])
    model = load_model(Path(cfg["paths"]["models_dir"]) / "final_model.joblib")
    threshold = load_threshold(Path(cfg["paths"]["reports_dir"]) / "threshold_choice.json")["threshold"]

    # Validation rows only for the baseline: the model never trained on them.
    val = split_data(clean, target, id_col, **cfg["split"], seed=seed)["val"]
    val_flagged = val[score(model, val.drop(columns=[target, id_col])) >= threshold]
    if val_flagged.empty:
        raise ExperimentError("No validation customers are above the threshold")

    scores = score(model, clean.drop(columns=[target, id_col]))
    flagged = pd.DataFrame({id_col: clean[id_col], "churn_probability": scores})
    flagged = flagged[flagged["churn_probability"] >= threshold]
    return {
        "baseline": float(1 - val_flagged[target].mean()),
        "baseline_n": len(val_flagged),
        "assignment": assign_groups(flagged, id_col, "churn_probability",
                                    cfg["experiment"]["n_risk_strata"], seed),
    }


def pct(value: float) -> str:
    return f"{value:.1%}"


def cookie_cats_decision(cats: dict, srm_alpha: float) -> list[str]:
    """Ship decision for gate_40, judged on 7-day retention, with its caveats."""
    day7 = cats["metrics"]["retention_7"]
    if day7["ci_high"] < 0:
        verdict = "**Decision: don't ship. Keep the gate at level 30.**"
    elif day7["ci_low"] > 0:
        verdict = "**Decision: ship gate_40.**"
    else:
        verdict = "**Decision: inconclusive. Keep gate_30 and extend the test.**"
    relative = day7["lift"] / day7["control_rate"] if day7["control_rate"] else float("nan")
    lines = [
        verdict, "",
        f"- 7-day retention changed by {day7['lift'] * 100:.2f} points ({relative:.1%} relative), "
        f"95% CI {day7['ci_low'] * 100:.2f} to {day7['ci_high'] * 100:.2f} points.",
        "- 7-day retention is used as the deciding metric. No primary metric was registered with this "
        "public data, so treat that as an analyst's choice.",
        "- All assigned players are compared, including those who may never have reached a gate, "
        "which dilutes the effect on those who did.",
        "- No revenue data: the effect on purchases is unknown.",
    ]
    if srm_alpha <= cats["srm_p"] < 0.05:
        lines.append(
            f"- The split is uneven (SRM p = {cats['srm_p']:.4f}). It passes the strict {srm_alpha} "
            "threshold but would fail a 0.05 one, and the planned split is assumed to be 50/50. "
            "Ask how players were assigned before relying on the result.")
    return lines


def render(cfg: dict[str, Any], design: dict[str, Any], cats: dict | None) -> str:
    """Build the markdown report. Every number comes from the config, the data or the code."""
    exp, business = cfg["experiment"], cfg["business"]
    seed, alpha = cfg["project"]["random_seed"], exp["alpha"]
    ltv, cost = business["customer_ltv"], business["retention_offer_cost"]
    breakeven = cost / ltv
    base, groups = design["baseline"], design["assignment"]["group"].value_counts()
    n_c, n_t = int(groups["control"]), int(groups["treatment"])
    table = sensitivity_table(base, exp["mde_values"], alpha, exp["power"], n_c + n_t)

    rng = np.random.default_rng(seed)
    x_c, x_t = simulate_counts(n_c, n_t, base, exp["simulated_true_lift"], rng)
    sim = compare_proportions(x_c, n_c, x_t, n_t, alpha)
    bayes = posterior(x_c, n_c, x_t, n_t, exp["prior"]["alpha"], exp["prior"]["beta"],
                      exp["posterior_draws"], seed, threshold=breakeven)
    verdict = decide(sim["ci_low"], sim["ci_high"], breakeven)
    operating = operating_characteristics(n_c, n_t, base, exp["operating_lifts"], breakeven, alpha,
                                          exp["operating_runs"], seed)

    lines = [
        "# A/B test report: retention offer", "",
        "Generated by `python -m src.experiment.report`. Do not edit by hand.", "",
        "## Recommendation and audience", "",
        "- **Audience:** a retention manager.",
        f"- **Decision:** run a randomized test on the {n_c + n_t:,} flagged customers before any rollout.",
        f"- **Key numbers:** baseline 60-day retention is assumed to be {pct(base)}; the offer breaks even at a "
        f"{pct(breakeven)} lift; the business case assumes a {pct(business['offer_success_rate'] * (1 - base))} lift.",
        "- **Caveats:** no real experiment has been run on this offer. Telco churn has no 60-day window, "
        "so the baseline is a stand-in. Money values are assumptions.",
        "- **Next action:** confirm the real 60-day retention rate and offer cost, then fix the sample size.", "",
        "## 1. Design", "",
        "- H0: the offer does not change 60-day retention. H1: it does (two-sided).",
        "- Primary metric: retention at 60 days. Guardrail: net value per offered customer.",
        f"- alpha = {alpha}, power = {exp['power']}. Baseline from {design['baseline_n']} flagged validation customers.",
        f"- Assignment: 50/50 within {exp['n_risk_strata']} risk strata, seed {seed}: control {n_c}, treatment {n_t} "
        f"(SRM p = {srm_p_value(n_c, n_t):.3f}).", "",
        "| Lift to detect (vs zero) | Per group | Total | Enough customers? |", "|---|---|---|---|",
    ]
    lines += [f"| {pct(r.lift)} | {r.per_group:,} | {r.total:,} | {'yes' if r.feasible else 'no'} |"
              for r in table.itertuples()]
    lines += [
        "", "Detecting a lift against zero is not enough to ship: the lower end of the interval must clear "
        f"the {pct(breakeven)} break-even lift.", "",
        "## 2. SIMULATED (churn offer)", "",
        f"**These outcomes are made up** with a true lift of {pct(exp['simulated_true_lift'])}. They test the "
        "code and the decision rule, not the offer.", "",
        f"- Retention: control {pct(sim['control_rate'])}, treatment {pct(sim['treatment_rate'])}.",
        f"- Lift {pct(sim['lift'])} (95% CI {pct(sim['ci_low'])} to {pct(sim['ci_high'])}), "
        f"p = {sim['p_value']:.2g} ({sim['test']}), Cohen's h = {sim['cohens_h']:.3f}.",
        f"- Bayesian: P(treatment > control) = {bayes['p_treatment_better']:.3f}; "
        f"P(lift > break-even) = {bayes['p_lift_above_threshold']:.3f}.",
        f"- Net value per offered customer: {net_value_per_customer(sim['lift'], ltv, cost):.1f} "
        f"(interval {net_value_per_customer(sim['ci_low'], ltv, cost):.1f} to "
        f"{net_value_per_customer(sim['ci_high'], ltv, cost):.1f}).",
        f"- **Decision: {verdict}.**", "",
        f"How the rule behaves over {exp['operating_runs']} simulated tests of this size:", "",
        "| True lift | Ship | Don't ship | Extend |", "|---|---|---|---|",
    ]
    lines += [f"| {pct(r['true_lift'])} | {pct(r['ship'])} | {pct(r["don't ship"])} | "
              f"{pct(r['extend'])} |" for r in operating]
    lines += ["", "## 3. REAL DATA (Cookie Cats)", ""]
    if cats is None:
        lines += ["**Not run: the CSV is not present.** Check the license on the Kaggle page, then save the file as "
                  f"`{exp['cookie_cats_csv']}` and rerun. This is a different product from the churn offer."]
    else:
        lines += [f"gate_30 (control) n = {cats['n_control']:,}, gate_40 n = {cats['n_treatment']:,}; "
                  f"SRM p = {cats['srm_p']:.4f}"
                  + (" (**mismatch: investigate before trusting results**)." if cats["srm_p"] < exp["srm_alpha"]
                     else "."), "",
                  "| Metric | gate_30 | gate_40 | Lift | 95% CI | p (BH) | P(gate_40 better) |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {name} | {m['control_rate']:.2%} | {m['treatment_rate']:.2%} | {m['lift']:.2%} | "
                  f"{m['ci_low']:.2%} to {m['ci_high']:.2%} | {m['p_adjusted']:.4f} | "
                  f"{m['p_treatment_better']:.3f} |" for name, m in cats["metrics"].items()]
        rounds = cats["rounds"]
        lines += ["", f"Game rounds, 1%-trimmed mean difference: {rounds['diff']:.2f} "
                  f"(bootstrap CI {rounds['ci_low']:.2f} to {rounds['ci_high']:.2f}).", "",
                  *cookie_cats_decision(cats, exp["srm_alpha"]), "",
                  "Source: DataCamp's Cookie Cats project (game by Tactile Entertainment). Only summary "
                  "results are published here; the player-level file is not committed."]
    lines += [
        "", "## Limits", "",
        "- Do not stop early because p dipped below alpha: repeated peeking inflates false positives.",
        "- A new offer can have a novelty effect that fades.",
        "- Customers who share a household or account are not independent.",
        "- The churn model predicts who leaves, not who an offer keeps. That needs uplift modelling.", "",
        "## Interview questions", "",
        "**Why is a significant lift not enough to ship?** Each offer costs money. Here the lift must exceed "
        f"{pct(breakeven)} just to break even.", "",
        "**What is a sample ratio mismatch?** The group sizes differ from the planned split by more than chance "
        "allows. It points to a broken assignment or logging, so the results are not trusted until it is explained.", "",
        "**Why not check the p-value daily and stop when it is below 0.05?** Each look is another chance of a false "
        "positive. Fix the sample size first, or use a sequential method designed for repeated looks.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Command-line entry point."""
    try:
        cfg = load_config()
        log = get_logger("churn.experiment", log_file=cfg["paths"]["log_file"])
        exp = cfg["experiment"]
        design = build_design(cfg)
        cats = None
        if Path(exp["cookie_cats_csv"]).exists():
            cats = cookie_cats.analyze(cookie_cats.load(exp["cookie_cats_csv"]), exp["alpha"], exp["prior"],
                                       exp["posterior_draws"], exp["bootstrap_samples"],
                                       cfg["project"]["random_seed"])
        report = render(cfg, design, cats)
        out, assignment = Path(exp["report"]), Path(exp["assignment_file"])
        out.parent.mkdir(parents=True, exist_ok=True)
        assignment.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
        design["assignment"].to_csv(assignment, index=False)
        log.info("Wrote %s and %s", out, assignment)
    except (ConfigError, DataValidationError, EvaluationError, PredictionError, SplitError, ExperimentError,
            KeyError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
