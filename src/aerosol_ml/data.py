"""Loading the decay dataset, building targets and features, and assigning cross-validation folds."""

from pathlib import Path

import numpy as np
import pandas as pd

SHEET = "Decay_ML_Ready"
POLYMERS = ["PET", "PS", "PVC"]

# The eight model inputs (order matters for the random forest's feature sampling)
FEATURES = [
    "polymer_PET", "polymer_PS", "polymer_PVC",   # polymer, one-hot encoded
    "solution_flow_mL_min",                       # SBS solution feed rate
    "elapsed_min",                                # time since the decay started
    "log10_N0",                                   # initial number concentration, log scale
    "D0_nm",                                      # initial mean diameter
    "initial_std_Dp_nm",                          # initial width of the size distribution (sigma_0)
]
# Confounded with polymer, so only tested as extra inputs
OPTIONAL_FEATURES = ["concentration_wt_pct", "gas_pressure_psi"]
# Run descriptors used by the engineered ridge model for growth (everything except time)
STATE = [f for f in FEATURES if f != "elapsed_min"]


def load_data(path):
    """Read the modelling sheet and add the targets, log10(N0) and the one-hot polymer columns."""
    df = pd.read_excel(Path(path), sheet_name=SHEET)
    df["ln_N_ratio"] = np.log(df["normalized_N"])                       # target 1: ln[N(t)/N0]
    df["growth_nm"] = df["number_weighted_mean_Dp_nm"] - df["D0_nm"]   # target 2: growth of the mean diameter
    df["log10_N0"] = np.log10(df["N0_cm3"])                             # N0 spans 40-fold
    one_hot = pd.get_dummies(df["polymer"], prefix="polymer", dtype=int)
    return pd.concat([df, one_hot], axis=1)


def assign_folds(df, n_folds=5, seed=42):
    """Deal the experiments into folds like cards, polymer by polymer, so each fold holds every polymer.

    All scans of one experiment get the same fold. PVC is dealt in reverse order so that the
    folds end up with four experiments each.
    """
    rng = np.random.default_rng(seed=seed)
    folds = df.groupby("experiment_id")["polymer"].first().reset_index()
    folds["fold"] = -1
    for polymer, reverse in [("PET", False), ("PS", False), ("PVC", True)]:
        names = rng.permutation(folds.loc[folds["polymer"] == polymer, "experiment_id"].to_numpy())
        order = list(range(n_folds))[::-1] if reverse else list(range(n_folds))
        for i, name in enumerate(names):
            folds.loc[folds["experiment_id"] == name, "fold"] = order[i % n_folds]
    df = df.copy()
    df["fold"] = df["experiment_id"].map(folds.set_index("experiment_id")["fold"])
    return df


def prepare(path, n_folds=5, seed=42):
    """Load the data and assign folds in one step."""
    return assign_folds(load_data(path), n_folds=n_folds, seed=seed)


def initial_size_distributions(path):
    """Mean normalised number size distribution of each polymer at the first decay scan (for Fig. 1).
    Returns the bin diameters (nm) and a dictionary {polymer: dN/dlogDp scaled to a maximum of 1}."""
    xls = pd.ExcelFile(Path(path))
    meta = pd.read_excel(xls, "Experiment_Metadata")
    raw = pd.read_excel(xls, "Raw_Number_Bins")
    bins = [c for c in raw.columns if isinstance(c, (int, float))]          # size-bin columns
    first = raw.merge(meta[["experiment_id", "polymer", "first_decay_scan"]], on="experiment_id")
    first = first[first["scan_number"] == first["first_decay_scan"]]
    distributions = {}
    for polymer, group in first.groupby("polymer"):
        rows = group[bins].to_numpy(dtype=float)
        distributions[polymer] = (rows / rows.max(axis=1, keepdims=True)).mean(axis=0)
    return np.array(bins, dtype=float), distributions
