"""Baselines, ridge regression, random forests and Gaussian processes, each evaluated by
grouped cross-validation (all scans of one experiment stay in the same fold).

Every `cross_validate_*` function returns one row per scored test scan (t > 0) with at least the columns
experiment_id, polymer, elapsed_min, D0_nm, measured and predicted, in the original units (the baseline returns
one such table per target; ridge, forest and GP results also record the chosen hyperparameters or the interval).
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import Ridge

from .baselines import fit_growth_curve, physics_growth, physics_ln_ratio, predict_growth
from .data import FEATURES, STATE
from .evaluation import score_by_experiment, to_diameter, to_N_ratio

ALPHAS = np.logspace(-3, 3, 13)                    # ridge penalties: 0.001 ... 1000
GRID = [{"min_samples_leaf": leaf, "max_features": share}   # random-forest settings
        for leaf in [1, 3, 5, 10, 20] for share in [0.5, 1.0]]
N_TREES = 200

# The GP optimiser often stops at a length-scale bound (an input it decided to ignore); that is expected.
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def folds_of(df):
    return sorted(df["fold"].unique())


def split(df, test_fold):
    """Training experiments (all scans) and test experiments (scored scans only, t > 0)."""
    train = df[df["fold"] != test_fold]
    test = df[(df["fold"] == test_fold) & (df["elapsed_min"] > 0)]
    return train, test


def result_frame(test, measured, predicted):
    result = test[["experiment_id", "polymer", "elapsed_min", "D0_nm"]].copy()
    result["measured"] = test[measured]
    result["predicted"] = predicted
    return result


# ------------------------------------------------------------------ feature builders
def standardize(data, reference, columns):
    """Scale columns to mean 0 and SD 1 using the statistics of `reference` (the training data)."""
    means = reference[columns].mean()
    stds = reference[columns].std().replace(0, 1)    # a constant column would give SD 0
    return (data[columns] - means) / stds


def conc_features(features=FEATURES):
    """Standardized inputs, as used by the concentration ridge model."""
    def make(data, reference):
        return standardize(data, reference, features).to_numpy()
    return make


def growth_features(data, reference):
    """Engineered inputs for the growth ridge model: sqrt(t), t and their products with each
    standardized run descriptor. All are zero at t = 0, so the model is fitted without intercept."""
    z = standardize(data, reference, STATE).to_numpy()
    t = data["elapsed_min"].to_numpy()[:, None]
    root_t = np.sqrt(t)
    return np.hstack([root_t, t, root_t * z, t * z])


# ------------------------------------------------------------------ baselines
def cross_validate_baseline(df):
    """First-order decay with one k, and the average growth curve, fitted on the training runs."""
    out = []
    for test_fold in folds_of(df):
        train, test = split(df, test_fold)
        curve = fit_growth_curve(train["elapsed_min"], train["growth_nm"])
        result = test[["experiment_id", "polymer", "elapsed_min", "D0_nm",
                       "normalized_N", "number_weighted_mean_Dp_nm"]].copy()
        result["pred_N_ratio"] = np.exp(physics_ln_ratio(test, train))
        result["pred_Dp_nm"] = test["D0_nm"] + predict_growth(curve, test["elapsed_min"])
        out.append(result)
    out = pd.concat(out)
    conc = out.rename(columns={"normalized_N": "measured", "pred_N_ratio": "predicted"})
    diam = out.rename(columns={"number_weighted_mean_Dp_nm": "measured", "pred_Dp_nm": "predicted"})
    return conc, diam


def cross_validate_root_law(df):
    """Square-root growth law, D0 + a sqrt(t), with a fitted on the training runs."""
    out = []
    for test_fold in folds_of(df):
        train, test = split(df, test_fold)
        out.append(result_frame(test, "number_weighted_mean_Dp_nm", test["D0_nm"] + physics_growth(test, train)))
    return pd.concat(out)


# ------------------------------------------------------------------ ridge regression
def cross_validate_ridge(df, make_features, target, to_original, measured, fit_intercept=True):
    """Nested CV: an inner leave-one-fold-out loop on the training folds picks alpha."""
    out = []
    for test_fold in folds_of(df):
        train, test = split(df, test_fold)
        validation_mae = []
        for alpha in ALPHAS:
            inner = []
            for val_fold in folds_of(train):
                inner_train, val = split(train, val_fold)
                model = Ridge(alpha=alpha, fit_intercept=fit_intercept)
                model.fit(make_features(inner_train, inner_train), inner_train[target])
                predicted = to_original(model.predict(make_features(val, inner_train)), val)
                inner.append(score_by_experiment(result_frame(val, measured, predicted))[1]["MAE"])
            validation_mae.append(np.mean(inner))
        best_alpha = ALPHAS[int(np.argmin(validation_mae))]

        model = Ridge(alpha=best_alpha, fit_intercept=fit_intercept)
        model.fit(make_features(train, train), train[target])
        result = result_frame(test, measured, to_original(model.predict(make_features(test, train)), test))
        result["alpha"] = best_alpha
        out.append(result)
    return pd.concat(out)


# ------------------------------------------------------------------ random forests
def forest_predict(train, test, target, settings, features=FEATURES, physics=None):
    """Fit a forest on `train` and predict `test`. With `physics`, the forest learns only the
    correction (residual) to the physical law, which is fitted on `train` as well."""
    start_train = physics(train, train) if physics else 0
    start_test = physics(test, train) if physics else 0
    forest = RandomForestRegressor(n_estimators=N_TREES, random_state=0, n_jobs=-1, **settings)
    forest.fit(train[features], train[target] - start_train)
    return start_test + forest.predict(test[features])


def cross_validate_forest(df, target, to_original, measured, features=FEATURES, physics=None):
    """Nested CV of a random forest: the inner loop picks leaf size and features per split."""
    out = []
    for test_fold in folds_of(df):
        train, test = split(df, test_fold)
        validation_mae = []
        for settings in GRID:
            inner = []
            for val_fold in folds_of(train):
                inner_train, val = split(train, val_fold)
                predicted = to_original(forest_predict(inner_train, val, target, settings, features, physics), val)
                inner.append(score_by_experiment(result_frame(val, measured, predicted))[1]["MAE"])
            validation_mae.append(np.mean(inner))
        best = GRID[int(np.argmin(validation_mae))]

        predicted = to_original(forest_predict(train, test, target, best, features, physics), test)
        result = result_frame(test, measured, predicted)
        result["min_samples_leaf"] = best["min_samples_leaf"]
        result["max_features"] = best["max_features"]
        out.append(result)
    return pd.concat(out)


def correction_importance(df, target, physics, features=FEATURES, settings=None):
    """Impurity importance of each input in a forest fitted to the physics residuals of all data
    (for interpretation only, not for scoring)."""
    settings = settings or {"min_samples_leaf": 5, "max_features": 0.5}
    forest = RandomForestRegressor(n_estimators=N_TREES, random_state=0, n_jobs=-1, **settings)
    forest.fit(df[features], df[target] - physics(df, df))
    return pd.Series(forest.feature_importances_, index=features).sort_values(ascending=False)


# ------------------------------------------------------------------ Gaussian processes
def gp_predict(train, test, target, physics, features=FEATURES):
    """GP on the physics residuals: constant x anisotropic RBF + white noise, hyperparameters by
    maximum marginal likelihood. Returns (mean prediction, standard deviation, fitted GP)."""
    start_train = physics(train, train)
    start_test = physics(test, train)
    kernel = (ConstantKernel(1.0)
              * RBF(length_scale=np.ones(len(features)), length_scale_bounds=(0.1, 1000))
              + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 10)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=3, random_state=0)
    gp.fit(standardize(train, train, features), train[target] - start_train)
    mean, sd = gp.predict(standardize(test, train, features), return_std=True)
    return start_test + mean, sd, gp


def cross_validate_gp(df, target, to_original, measured, physics, features=FEATURES):
    """Outer CV of the GP, with a 95% interval converted back to the original units."""
    out = []
    for test_fold in folds_of(df):
        train, test = split(df, test_fold)
        mean, sd, _ = gp_predict(train, test, target, physics, features)
        result = result_frame(test, measured, to_original(mean, test))
        result["lower"] = to_original(mean - 1.96 * sd, test)
        result["upper"] = to_original(mean + 1.96 * sd, test)
        out.append(result)
    return pd.concat(out)


# ------------------------------------------------------------------ extrapolation stress test
def stress_test(df, alpha_conc, alpha_diam, cutoff=20, settings=None):
    """Train on scans with t <= cutoff only, predict the later scans of the held-out experiments.

    To keep the test simple, the hyperparameters are fixed rather than tuned again: the ridge alphas passed in
    (run_all.py uses the most frequent alpha of the main cross-validation) and a forest with leaves of at least
    five scans and half of the inputs per split. The GP fits its own kernel parameters on the training scans."""
    settings = settings or {"min_samples_leaf": 5, "max_features": 0.5}
    make_conc = conc_features()
    rows = []
    for test_fold in folds_of(df):
        train = df[(df["fold"] != test_fold) & (df["elapsed_min"] <= cutoff)]
        test = df[(df["fold"] == test_fold) & (df["elapsed_min"] > cutoff)]
        if len(test) == 0:
            continue
        curve = fit_growth_curve(train["elapsed_min"], train["growth_nm"])
        ridge_c = Ridge(alpha=alpha_conc).fit(make_conc(train, train), train["ln_N_ratio"])
        ridge_g = Ridge(alpha=alpha_diam, fit_intercept=False).fit(growth_features(train, train), train["growth_nm"])
        ln_predictions = {
            "Physics baseline": physics_ln_ratio(test, train),
            "Ridge regression": ridge_c.predict(make_conc(test, train)),
            "Random forest": forest_predict(train, test, "ln_N_ratio", settings),
            "Random forest + physics": forest_predict(train, test, "ln_N_ratio", settings, physics=physics_ln_ratio),
            "Gaussian process + physics": gp_predict(train, test, "ln_N_ratio", physics_ln_ratio)[0],
        }
        growth_predictions = {
            "Physics baseline": predict_growth(curve, test["elapsed_min"]),
            "Square-root growth law": physics_growth(test, train),
            "Ridge regression": ridge_g.predict(growth_features(test, train)),
            "Random forest": forest_predict(train, test, "growth_nm", settings),
            "Random forest + physics": forest_predict(train, test, "growth_nm", settings, physics=physics_growth),
            "Gaussian process + physics": gp_predict(train, test, "growth_nm", physics_growth)[0],
        }
        for model, pred in ln_predictions.items():
            rows.append(pd.DataFrame({"model": model, "quantity": "N/N0", "experiment_id": test["experiment_id"],
                                      "elapsed_min": test["elapsed_min"], "measured": test["normalized_N"],
                                      "predicted": np.exp(pred)}))
        for model, pred in growth_predictions.items():
            rows.append(pd.DataFrame({"model": model, "quantity": "Dp (nm)", "experiment_id": test["experiment_id"],
                                      "elapsed_min": test["elapsed_min"],
                                      "measured": test["number_weighted_mean_Dp_nm"],
                                      "predicted": test["D0_nm"] + pred}))
    return pd.concat(rows)


# ------------------------------------------------------------------ re-running the main models
def run_main_models(df, features=FEATURES):
    """Per-experiment MAE of the baseline, ridge (N/N0) and RF + physics (both targets) for a given
    dataset and feature list. Used for the polymer, optional-input and outlier analyses."""
    base_conc, base_diam = cross_validate_baseline(df)
    tables = {
        "Baseline: N/N0": base_conc,
        "Baseline: Dp": base_diam,
        "Ridge: N/N0": cross_validate_ridge(df, conc_features(features), "ln_N_ratio", to_N_ratio, "normalized_N"),
        "RF + physics: N/N0": cross_validate_forest(df, "ln_N_ratio", to_N_ratio, "normalized_N",
                                                    features, physics_ln_ratio),
        "RF + physics: Dp": cross_validate_forest(df, "growth_nm", to_diameter, "number_weighted_mean_Dp_nm",
                                                  features, physics_growth),
    }
    return pd.DataFrame({name: score_by_experiment(t)[0].set_index("experiment_id")["MAE"]
                         for name, t in tables.items()})
