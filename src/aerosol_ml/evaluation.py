"""Error metrics per experiment and paired statistical comparisons between models."""

import numpy as np
import pandas as pd
from scipy import stats


def to_N_ratio(predicted_ln, data):
    """Back-transform a ln[N(t)/N0] prediction to N(t)/N0."""
    return np.exp(predicted_ln)


def to_diameter(predicted_growth, data):
    """Back-transform a growth prediction to the mean diameter: D0 + growth."""
    return data["D0_nm"].to_numpy() + predicted_growth


def score_by_experiment(results):
    """MAE and RMSE within each experiment, then averaged over experiments.

    `results` needs the columns experiment_id, measured and predicted.
    Returns (per-experiment table, mean over experiments).
    """
    per_run = []
    for exp_id, run in results.groupby("experiment_id"):
        err = run["predicted"] - run["measured"]
        per_run.append({"experiment_id": exp_id,
                        "MAE": np.mean(np.abs(err)),
                        "RMSE": np.sqrt(np.mean(err ** 2))})
    per_run = pd.DataFrame(per_run)
    return per_run, per_run[["MAE", "RMSE"]].mean()


def paired_comparison(model_mae, reference_mae):
    """Wilcoxon signed-rank test on per-experiment MAEs (both Series indexed by experiment_id)."""
    model_mae = model_mae.reindex(reference_mae.index)
    difference = model_mae - reference_mae                  # negative = the model did better
    if np.allclose(difference, 0):                          # identical errors: nothing to test
        p_value = np.nan
    else:
        p_value = stats.wilcoxon(model_mae, reference_mae).pvalue
    return {"Mean MAE": model_mae.mean(),
            "Wins": f"{(difference < 0).sum()} of {len(difference)}",
            "p-value": p_value}


def compare_runs(new, reference, new_name, reference_name):
    """Mean MAE of each model in two settings, with a paired test on the experiments both share."""
    rows = []
    for model in reference.columns:
        common = new[model].dropna().index
        test = paired_comparison(new[model].loc[common], reference[model].loc[common])
        rows.append({"Model": model, reference_name: reference[model].loc[common].mean(),
                     new_name: new[model].loc[common].mean(),
                     f"{new_name} better in": test["Wins"], "p-value": test["p-value"]})
    return pd.DataFrame(rows).set_index("Model")


def coverage(result):
    """Share of scans whose measured value falls inside the predicted 95% interval."""
    inside = (result["measured"] >= result["lower"]) & (result["measured"] <= result["upper"])
    return inside.mean()
