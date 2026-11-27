"""SHAP explanations of the RF + physics models.

The forests of the hybrid models learn a correction to a physical law (-kt for ln[N(t)/N0] and a*sqrt(t)
for the growth of the mean diameter). SHAP values split each predicted correction among the inputs, so that

    forest prediction = average correction (the "base value") + sum of the SHAP values of all inputs.

We compute them out of fold: in each outer round of the cross-validation, the forest is refitted exactly as
in `models.forest_predict` (same data, settings and seed) and its predictions for the held-out scans are
explained. The explanations therefore describe the same models that were scored in the paper.
"""

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor

from .data import FEATURES
from .models import N_TREES, folds_of, split

POLYMER_COLUMNS = ["polymer_PET", "polymer_PS", "polymer_PVC"]


def shap_by_fold(df, target, physics, cv_result, to_original, features=FEATURES):
    """Out-of-fold SHAP values of an RF + physics model.

    `cv_result` is the output of `models.cross_validate_forest` for the same target and physics law; the
    forest settings chosen in each outer round are read from it. Returns one row per scored test scan with
    one column of SHAP values per input, plus the base value of that round's forest ("base").
    """
    out = []
    for test_fold in folds_of(df):
        train, test = split(df, test_fold)
        chosen = cv_result.loc[test.index].iloc[0]
        settings = {"min_samples_leaf": int(chosen["min_samples_leaf"]), "max_features": float(chosen["max_features"])}
        forest = RandomForestRegressor(n_estimators=N_TREES, random_state=0, n_jobs=-1, **settings)
        forest.fit(train[features], train[target] - physics(train, train))

        explainer = shap.TreeExplainer(forest)               # exact SHAP values for tree ensembles
        values = explainer.shap_values(test[features])
        base = float(np.ravel(explainer.expected_value)[0])

        # Check 1: the SHAP values add up to the forest's prediction for every scan.
        if not np.allclose(base + values.sum(axis=1), forest.predict(test[features]), atol=1e-6):
            raise RuntimeError(f"SHAP values do not add up to the forest prediction in fold {test_fold}")
        # Check 2: physics + forest reproduces the cross-validated prediction that was scored.
        rebuilt = to_original(physics(test, train) + base + values.sum(axis=1), test)
        if not np.allclose(rebuilt, cv_result.loc[test.index, "predicted"], atol=1e-6):
            raise RuntimeError(f"rebuilt prediction differs from the cross-validated one in fold {test_fold}")

        frame = pd.DataFrame(values, index=test.index, columns=features)
        frame["base"] = base
        out.append(frame)
    return pd.concat(out)


def group_polymer(shap_values, features=FEATURES):
    """Sum the three one-hot polymer columns into one 'polymer' contribution. SHAP values are additive, so
    this is the contribution of knowing the polymer as a whole."""
    grouped = shap_values[[f for f in features if f not in POLYMER_COLUMNS]].copy()
    grouped.insert(0, "polymer", shap_values[POLYMER_COLUMNS].sum(axis=1))
    return grouped


def shap_importance(shap_values, features=FEATURES):
    """Mean absolute SHAP value of each input (polymer grouped) and its share of the total."""
    mean_abs = group_polymer(shap_values, features).abs().mean().sort_values(ascending=False)
    return pd.DataFrame({"mean |SHAP|": mean_abs, "share": mean_abs / mean_abs.sum()})


def shap_direction(df, shap_values, features=FEATURES):
    """Spearman correlation between each continuous input and its SHAP value, overall and within each polymer:
    +1 means that larger values of the input always push the prediction up."""
    rows = {}
    for feature in [f for f in features if f not in POLYMER_COLUMNS]:
        x, s = df.loc[shap_values.index, feature], shap_values[feature]
        row = {"all runs": x.corr(s, method="spearman")}
        for polymer, idx in df.loc[shap_values.index].groupby("polymer").groups.items():
            row[polymer] = x.loc[idx].corr(s.loc[idx], method="spearman")
        rows[feature] = row
    return pd.DataFrame(rows).T
