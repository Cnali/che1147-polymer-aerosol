"""Run the full analysis of the paper: cross-validation of all models, the extrapolation stress test,
the paired comparisons and the sensitivity analyses. Writes CSV tables and figures to results/.

Usage:
    python scripts/run_all.py                      # full run, roughly 10-20 minutes on a laptop
    python scripts/run_all.py --skip-sensitivity   # skip the three sensitivity re-runs (about a third of the time)
    python scripts/run_all.py --out my_results     # write somewhere else and keep the committed results/
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))      # lets the script run without installing the package

from aerosol_ml import explain, figures                                 # noqa: E402
from aerosol_ml.baselines import fit_rate_constant, physics_growth, physics_ln_ratio   # noqa: E402
from aerosol_ml.data import FEATURES, OPTIONAL_FEATURES, initial_size_distributions, prepare  # noqa: E402
from aerosol_ml.evaluation import (compare_runs, coverage, paired_comparison,   # noqa: E402
                                   score_by_experiment, to_diameter, to_N_ratio)
from aerosol_ml import models as m                                       # noqa: E402

MODEL_ORDER = ["Physics baseline", "Square-root growth law", "Ridge regression", "Random forest",
               "Random forest + physics", "Gaussian process + physics"]


def log(message, start=[time.time()]):
    print(f"[{time.time() - start[0]:6.0f} s] {message}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=ROOT / "data" / "Updated data.xlsx", type=Path,
                        help="path to the Excel workbook (sheets Decay_ML_Ready, Experiment_Metadata, Raw_Number_Bins)")
    parser.add_argument("--out", default=ROOT / "results", type=Path, help="output folder")
    parser.add_argument("--skip-sensitivity", action="store_true",
                        help="skip the no-polymer, optional-input and outlier re-runs")
    args = parser.parse_args()
    tables = args.out / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    df = prepare(args.data)
    log(f"Loaded {len(df)} scans from {df['experiment_id'].nunique()} experiments; "
        f"experiments per fold: {df.groupby('fold')['experiment_id'].nunique().to_dict()}")

    # ---- cross-validated predictions of every model (Table 1, first four columns)
    base_conc, base_diam = m.cross_validate_baseline(df)
    root = m.cross_validate_root_law(df)
    log("Baselines done")
    ridge_conc = m.cross_validate_ridge(df, m.conc_features(), "ln_N_ratio", to_N_ratio, "normalized_N")
    ridge_diam_plain = m.cross_validate_ridge(df, m.conc_features(), "growth_nm", to_diameter,
                                              "number_weighted_mean_Dp_nm")
    ridge_diam = m.cross_validate_ridge(df, m.growth_features, "growth_nm", to_diameter,
                                        "number_weighted_mean_Dp_nm", fit_intercept=False)
    log("Ridge regression done")
    rf_conc = m.cross_validate_forest(df, "ln_N_ratio", to_N_ratio, "normalized_N")
    rf_diam = m.cross_validate_forest(df, "growth_nm", to_diameter, "number_weighted_mean_Dp_nm")
    rfp_conc = m.cross_validate_forest(df, "ln_N_ratio", to_N_ratio, "normalized_N", physics=physics_ln_ratio)
    rfp_diam = m.cross_validate_forest(df, "growth_nm", to_diameter, "number_weighted_mean_Dp_nm",
                                       physics=physics_growth)
    log("Random forests done")
    gp_conc = m.cross_validate_gp(df, "ln_N_ratio", to_N_ratio, "normalized_N", physics_ln_ratio)
    gp_diam = m.cross_validate_gp(df, "growth_nm", to_diameter, "number_weighted_mean_Dp_nm", physics_growth)
    log("Gaussian processes done")

    predictions = {
        "N/N0": {"Physics baseline": base_conc, "Ridge regression": ridge_conc, "Random forest": rf_conc,
                 "Random forest + physics": rfp_conc, "Gaussian process + physics": gp_conc},
        "Dp (nm)": {"Physics baseline": base_diam, "Square-root growth law": root, "Ridge regression": ridge_diam,
                    "Random forest": rf_diam, "Random forest + physics": rfp_diam,
                    "Gaussian process + physics": gp_diam},
    }
    per_run_tables, rows = {}, []
    for quantity, preds in predictions.items():
        per_run_tables[quantity] = {}
        for model, pred in preds.items():
            per_run, overall = score_by_experiment(pred)
            per_run_tables[quantity][model] = per_run
            rows.append({"Model": model, "Quantity": quantity, "MAE": overall["MAE"], "RMSE": overall["RMSE"]})
    scoreboard = pd.DataFrame(rows).pivot(index="Model", columns="Quantity", values=["MAE", "RMSE"])
    scoreboard.columns = [f"{q} {metric}" for metric, q in scoreboard.columns]
    scoreboard = scoreboard.reindex(MODEL_ORDER)[["N/N0 MAE", "N/N0 RMSE", "Dp (nm) MAE", "Dp (nm) RMSE"]]
    scoreboard.to_csv(tables / "scoreboard.csv", float_format="%.4f")
    print("\nCross-validated errors (mean over 20 experiments):\n", scoreboard.round(4).to_string(), "\n")

    plain = score_by_experiment(ridge_diam_plain)[1]["MAE"]
    log(f"Ridge for growth with plain (not engineered) inputs: MAE {plain:.2f} nm")

    per_experiment = pd.concat({f"{q} | {model}": t.set_index("experiment_id")["MAE"]
                                for q, d in per_run_tables.items() for model, t in d.items()}, axis=1)
    per_experiment.to_csv(tables / "per_experiment_mae.csv", float_format="%.4f")

    # hyperparameters chosen in each outer round
    def by_round(result, columns):
        return result.groupby(df.loc[result.index, "fold"] + 1)[columns].first()
    chosen = pd.concat({
        "ridge N/N0 alpha": by_round(ridge_conc, "alpha"),
        "ridge growth alpha": by_round(ridge_diam, "alpha"),
        "RF N/N0 leaf": by_round(rf_conc, "min_samples_leaf"), "RF N/N0 max_features": by_round(rf_conc, "max_features"),
        "RF Dp leaf": by_round(rf_diam, "min_samples_leaf"), "RF Dp max_features": by_round(rf_diam, "max_features"),
        "RF+physics N/N0 leaf": by_round(rfp_conc, "min_samples_leaf"),
        "RF+physics N/N0 max_features": by_round(rfp_conc, "max_features"),
        "RF+physics Dp leaf": by_round(rfp_diam, "min_samples_leaf"),
        "RF+physics Dp max_features": by_round(rfp_diam, "max_features"),
    }, axis=1)
    chosen.index.name = "outer round"
    chosen.to_csv(tables / "chosen_hyperparameters.csv")

    # ---- GP interval coverage
    pd.DataFrame({"Coverage of 95% interval": [coverage(gp_conc), coverage(gp_diam)]},
                 index=["N/N0", "Dp (nm)"]).to_csv(tables / "gp_coverage.csv", float_format="%.4f")
    log(f"GP 95% coverage: N/N0 {coverage(gp_conc):.3f}, Dp {coverage(gp_diam):.3f}")

    # ---- extrapolation stress test (Table 1, last two columns)
    stress = m.stress_test(df, alpha_conc=ridge_conc["alpha"].mode()[0], alpha_diam=ridge_diam["alpha"].mode()[0])
    stress_table = (stress.groupby(["quantity", "model"])
                    .apply(lambda r: score_by_experiment(r)[1]["MAE"]).unstack("quantity")
                    .reindex(MODEL_ORDER)[["N/N0", "Dp (nm)"]])
    stress_table.columns = [f"{q} MAE after 20 min" for q in stress_table.columns]
    stress_table.to_csv(tables / "stress_test.csv", float_format="%.4f")
    log(f"Stress test done ({stress['experiment_id'].nunique()} experiments with scans after 20 min)")
    print(stress_table.round(4).to_string(), "\n")

    # ---- paired comparison with the baseline (Fig. A2)
    rows = []
    for quantity, tabs in per_run_tables.items():
        base_mae = tabs["Physics baseline"].set_index("experiment_id")["MAE"]
        for model, table in tabs.items():
            if model not in ("Physics baseline", "Square-root growth law"):
                rows.append({"Quantity": quantity, "Model": model,
                             **paired_comparison(table.set_index("experiment_id")["MAE"], base_mae)})
    versus_baseline = pd.DataFrame(rows).set_index(["Quantity", "Model"])
    head_to_head = paired_comparison(per_run_tables["N/N0"]["Random forest + physics"].set_index("experiment_id")["MAE"],
                                     per_run_tables["N/N0"]["Ridge regression"].set_index("experiment_id")["MAE"])
    versus_baseline.loc[("N/N0", "RF + physics vs ridge"), :] = list(head_to_head.values())
    versus_baseline.to_csv(tables / "versus_baseline.csv", float_format="%.4f")
    print(versus_baseline.to_string(), "\n")

    # ---- what the forest corrections rely on: impurity importance (all data) and out-of-fold SHAP values (Fig. 4)
    imp_decay = m.correction_importance(df, "ln_N_ratio", physics_ln_ratio)
    imp_growth = m.correction_importance(df, "growth_nm", physics_growth)
    pd.DataFrame({"Correction to decay": imp_decay, "Correction to growth": imp_growth}).to_csv(
        tables / "feature_importance.csv", float_format="%.4f")
    shap_conc = explain.shap_by_fold(df, "ln_N_ratio", physics_ln_ratio, rfp_conc, to_N_ratio)
    shap_growth = explain.shap_by_fold(df, "growth_nm", physics_growth, rfp_diam, to_diameter)
    shap_importance = pd.concat({"Correction to decay": explain.shap_importance(shap_conc),
                                 "Correction to growth": explain.shap_importance(shap_growth)}, axis=1)
    shap_importance.to_csv(tables / "shap_importance.csv", float_format="%.4f")
    pd.concat({"Correction to decay": explain.shap_direction(df, shap_conc),
               "Correction to growth": explain.shap_direction(df, shap_growth)}, axis=1).to_csv(
        tables / "shap_direction.csv", float_format="%.4f")
    log("SHAP values done (additivity and agreement with the cross-validated predictions checked)")
    print(shap_importance.round(3).to_string(), "\n")

    # ---- sensitivity analyses (Table 2)
    if not args.skip_sensitivity:
        full = pd.DataFrame({
            "Baseline: N/N0": per_run_tables["N/N0"]["Physics baseline"].set_index("experiment_id")["MAE"],
            "Baseline: Dp": per_run_tables["Dp (nm)"]["Physics baseline"].set_index("experiment_id")["MAE"],
            "Ridge: N/N0": per_run_tables["N/N0"]["Ridge regression"].set_index("experiment_id")["MAE"],
            "RF + physics: N/N0": per_run_tables["N/N0"]["Random forest + physics"].set_index("experiment_id")["MAE"],
            "RF + physics: Dp": per_run_tables["Dp (nm)"]["Random forest + physics"].set_index("experiment_id")["MAE"],
        })
        no_polymer = m.run_main_models(df, [f for f in FEATURES if not f.startswith("polymer_")])
        compare_runs(no_polymer, full, "Without polymer", "All 8 inputs").to_csv(
            tables / "sensitivity_no_polymer.csv", float_format="%.4f")
        log("Re-run without the polymer label done")
        optional = m.run_main_models(df, FEATURES + OPTIONAL_FEATURES)
        compare_runs(optional, full, "With wt% and psi", "All 8 inputs").to_csv(
            tables / "sensitivity_optional_inputs.csv", float_format="%.4f")
        log("Re-run with the optional inputs done")

        unusual = df.groupby("experiment_id")["normalized_N"].max() > 1        # N/N0 rose above 1
        unusual_runs = unusual[unusual].index.tolist()
        clean = df[~df["experiment_id"].isin(unusual_runs)]
        without = m.run_main_models(clean, FEATURES)
        compare_runs(without, full, "Trained without the 6", "Trained on all 20").to_csv(
            tables / "sensitivity_without_unusual_runs.csv", float_format="%.4f")
        k_unusual = fit_rate_constant(df.loc[df.experiment_id.isin(unusual_runs), "elapsed_min"],
                                      df.loc[df.experiment_id.isin(unusual_runs), "ln_N_ratio"])
        k_ordinary = fit_rate_constant(clean["elapsed_min"], clean["ln_N_ratio"])
        log(f"Re-run without the 6 unusual runs done (k = {k_unusual:.3f} for them, {k_ordinary:.3f} for the rest)")

    # ---- figures
    figures.make_all({"df": df, "size_distributions": initial_size_distributions(args.data), "stress": stress,
                      "per_run_tables": per_run_tables, "versus_baseline": versus_baseline,
                      "baseline_conc": base_conc, "baseline_diam": base_diam, "rfp_conc": rfp_conc,
                      "rfp_diam": rfp_diam, "gp_conc": gp_conc, "gp_diam": gp_diam,
                      "shap_conc": shap_conc, "shap_growth": shap_growth}, args.out / "figures")
    log(f"Finished. Tables in {tables}, figures in {args.out / 'figures'}")


if __name__ == "__main__":
    main()
