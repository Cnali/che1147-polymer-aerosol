"""Simple physical models: first-order decay, the average growth curve and the square-root growth law.

The two `physics_*` functions are fitted on `reference` (training data) and predict for `data`.
They are used as baselines and as the starting point of the "physics + correction" models.
"""

import numpy as np
import pandas as pd


def fit_rate_constant(times, ln_ratios):
    """Least-squares k in ln[N(t)/N0] = -k t (a line through the origin)."""
    return -np.sum(times * ln_ratios) / np.sum(times ** 2)


def fit_growth_curve(times, growths):
    """Average growth at each elapsed time (a lookup table: time -> mean growth)."""
    return pd.Series(growths.to_numpy(), index=times.to_numpy()).groupby(level=0).mean()


def predict_growth(curve, times):
    """Interpolate the growth curve; beyond its last time the last value is held."""
    return np.interp(times, curve.index, curve.to_numpy())


def fit_root_growth(times, growths):
    """Least-squares a in growth = a * sqrt(t)."""
    return np.sum(np.sqrt(times) * growths) / np.sum(times)


def physics_ln_ratio(data, reference):
    """First-order decay, -k t, with k fitted on `reference`."""
    k = fit_rate_constant(reference["elapsed_min"], reference["ln_N_ratio"])
    return -k * data["elapsed_min"].to_numpy()


def physics_growth(data, reference):
    """Square-root growth, a sqrt(t), with a fitted on `reference`."""
    a = fit_root_growth(reference["elapsed_min"], reference["growth_nm"])
    return a * np.sqrt(data["elapsed_min"].to_numpy())
