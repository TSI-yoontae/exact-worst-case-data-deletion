import os

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('OSIF_ROOT', Path(__file__).resolve().parents[2] / 'outputs'))
FINAL = ROOT / "final_results"
FIGURES = ROOT / "figures_final" if (ROOT / "figures_final").exists() else ROOT / "figures"



def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    checks = []

    refined = pd.read_csv(FINAL / "nonlinear_exhaustive_refined.csv")
    require(len(refined) == 960, f"expected 960 refined direction problems, got {len(refined)}")
    smooth = refined[refined["kind"] != "quantile"]
    quantile = refined[refined["kind"] == "quantile"]
    require(len(smooth) == 768 and len(quantile) == 192, "unexpected smooth/quantile split")
    require(bool(smooth["set_equal_first_enum"].all()), "a smooth nonlinear set mismatch remains")
    require(float(smooth["value_abs_error"].max()) <= 2e-10, "smooth nonlinear value error too large")
    require(float(quantile["value_abs_error"].max()) <= 1e-10, "quantile value error too large")
    checks.append("refined nonlinear exhaustive validation")

    qaudit = pd.read_csv(FINAL / "quantile_tie_audit_refined.csv")
    require(len(qaudit) == 128, f"expected 128 quantile tie audits, got {len(qaudit)}")
    require(np.allclose(qaudit["best_jaccard_to_optimal_family"], 1.0), "OSIF left the quantile optimal family")
    require(float(qaudit["abs_error"].max()) <= 1e-10, "quantile tie-audit value error too large")
    checks.append("quantile optimal-family certificate")

    ols = pd.read_csv(FINAL / "ols_source_tie_audit.csv")
    require(len(ols) == 150, f"expected 150 source OLS direction problems, got {len(ols)}")
    mismatch = ols[~ols["set_equal"]]
    require(len(mismatch) == 8, f"expected 8 source OLS tie mismatches, got {len(mismatch)}")
    require(float(mismatch["margin"].abs().max()) <= 1e-12, "an OLS mismatch has positive boundary margin")
    require(float(ols["abs_diff"].max()) <= 2e-9, "OSIF–Dinkelbach value mismatch too large")
    checks.append("OLS/Dinkelbach equivalence and tie audit")

    critical = pd.read_csv(FINAL / "table_criticality_summary.csv").set_index("metric")["value"]
    require(int(critical["crafted_last_finite_k"]) == 39, "crafted last-finite k changed")
    require(int(critical["crafted_first_nonfinite_k"]) == 40, "crafted first-nonfinite k changed")
    require(math.isclose(float(critical["random_threshold_pass_rate"]), 1.0), "critical threshold test failed")
    require(math.isclose(float(critical["root_perturbation_bound_pass_rate"]), 1.0), "root bound failed")
    require(math.isclose(float(critical["set_sufficient_condition_valid_rate"]), 1.0), "set-stability sufficient condition failed")
    checks.append("critical transition and curvature–margin stability")

    influence = pd.read_csv(FINAL / "table_influence_flow.csv")
    require(float(influence["spearman_prediction_vs_finite_difference"].min()) >= 0.98, "influence-flow rank agreement below 0.98")
    require(float(influence["median_relative_error"].max()) <= 0.02, "influence-flow median relative error above 2%")
    checks.append("influence-flow finite-difference validation")

    mean_field = pd.read_csv(FINAL / "table_mean_field_convergence.csv")
    slope = float(mean_field["log_log_rmse_slope"].dropna().iloc[0])
    require(-0.70 <= slope <= -0.40, f"mean-field RMSE slope outside the expected neighborhood: {slope}")
    checks.append("mean-field convergence")

    real = pd.read_csv(FINAL / "table_real_aggregate.csv").set_index("estimator")
    require(int(real.loc["pseudo_huber", "tasks_less_sensitive_than_ols"]) == 11, "pseudo-Huber source-task count changed")
    require(int(real.loc["huber", "tasks_less_sensitive_than_ols"]) == 9, "Huber source-task count changed")
    require(int(real.loc["median", "tasks_less_sensitive_than_ols"]) == 7, "ridge-median source-task count changed")
    checks.append("source-data robustness comparison")

    adult = pd.read_csv(FINAL / "adult_seed_sensitivity.csv")
    require(len(adult) == 24, f"expected 24 Adult seed/direction rows, got {len(adult)}")
    require(bool(np.isfinite(adult.select_dtypes(include=[np.number]).to_numpy()).all()), "Adult sensitivity table contains non-finite values")
    checks.append("Adult cross-fitting sensitivity")

    scale = pd.read_csv(FINAL / "table_scalability.csv")
    ten_million = scale[(scale["benchmark"] == "n_scaling") & (scale["n"] == 10_000_000)]
    require(len(ten_million) == 1, "missing 10-million scalability row")
    require(int(ten_million["reps"].iloc[0]) == 3, "10-million benchmark does not have three process repetitions")
    require(float(ten_million["median_evaluations"].iloc[0]) <= 15, "unexpected envelope-iteration count")
    smeta = json.loads((FINAL / "scalability_meta.json").read_text())
    require(0.85 <= float(smeta["n_scaling_slope"]) <= 1.20, "runtime slope is not near-linear")
    checks.append("near-linear scalability")

    expected_figures = [f"fig{i:02d}_" for i in range(1, 11)]
    pngs = [p.name for p in FIGURES.glob("fig*.png")]
    for prefix in expected_figures:
        require(any(name.startswith(prefix) for name in pngs), f"missing figure with prefix {prefix}")
    require((FIGURES / "montage.png").exists(), "missing figure montage")
    checks.append("generated figures")

    print(f"PASS: {len(checks)} validation groups")
    for item in checks:
        print(f"  - {item}")
    print(f"smooth max absolute error: {smooth['value_abs_error'].max():.3e}")
    print(f"quantile max absolute error: {quantile['value_abs_error'].max():.3e}")
    print(f"10M median seconds: {float(ten_million['median_seconds'].iloc[0]):.6f}")


if __name__ == "__main__":
    main()
