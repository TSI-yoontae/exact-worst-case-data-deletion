import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from utils.experiment_utils import ROOT, adult_crossfit_offset, make_synthetic_model
from model.osif import (
    ScalarMEstimator,
    enumerate_subset_roots_vectorized,
    evaluate_deleted_set,
    exhaustive_extreme_vectorized,
    fit_scalar,
    jaccard,
    osif_extreme,
    set_equal,
)

FINAL = ROOT / "final_results"
FINAL.mkdir(parents=True, exist_ok=True)
TIGHT = dict(tol_theta=2e-12, tol_score=1e-13, max_iter=300, max_abs=1e12)
ADULT_KW = dict(tol_theta=1e-9, tol_score=1e-10, max_iter=180, max_abs=1e7)


def run_refined_exactness(seed = 20260731, reps = 24):
    rng = np.random.default_rng(seed)
    rows = []
    kinds = ["logistic", "poisson", "huber", "pseudo_huber", "quantile"]
    regimes = ["regular", "heavy_tail", "low_curvature", "small_margin"]
    case = 0
    for kind in kinds:
        for regime in regimes:
            for rep in range(reps):
                model = make_synthetic_model(kind, rng, n=14, regime=regime)
                full = fit_scalar(model, **TIGHT)
                for direction in ("max", "min"):
                    osif = osif_extreme(model, 3, direction, theta0=full.theta, **TIGHT)
                    enum = exhaustive_extreme_vectorized(
                        model, 3, direction, tol_theta=TIGHT["tol_theta"], max_iter=TIGHT["max_iter"]
                    )
                    candidate = evaluate_deleted_set(model, osif.deleted, theta0=full.theta, **TIGHT)
                    denom = 1.0 + abs(enum.theta)
                    rows.append(
                        {
                            "case": case,
                            "kind": kind,
                            "regime": regime,
                            "rep": rep,
                            "direction": direction,
                            "full_theta": full.theta,
                            "osif_theta": osif.theta,
                            "enumeration_theta": enum.theta,
                            "candidate_refit_theta": candidate.theta,
                            "value_abs_error": abs(osif.theta - enum.theta),
                            "candidate_abs_error": abs(candidate.theta - enum.theta),
                            "relative_value_error": abs(osif.theta - enum.theta) / denom,
                            "set_equal_first_enum": set_equal(osif.deleted, enum.deleted),
                            "jaccard_first_enum": jaccard(osif.deleted, enum.deleted),
                            "curvature": osif.curvature,
                            "margin": osif.margin,
                            "osif_runtime_s": osif.runtime_s,
                            "enum_runtime_s": enum.runtime_s,
                            "status": osif.status,
                        }
                    )
                case += 1
                if case % 40 == 0:
                    print(f"[refined exactness] {case}/{len(kinds) * len(regimes) * reps}", flush=True)
    pd.DataFrame(rows).to_csv(FINAL / "nonlinear_exhaustive_refined.csv", index=False)


def run_quantile_tie_audit(seed = 20260732, cases = 64):
    rng = np.random.default_rng(seed)
    rows = []
    regimes = ["regular", "heavy_tail", "small_margin", "high_leverage"]
    for case in range(cases):
        regime = regimes[case % len(regimes)]
        model = make_synthetic_model("quantile", rng, n=14, regime=regime)
        full = fit_scalar(model, **TIGHT)
        for direction in ("max", "min"):
            osif = osif_extreme(model, 3, direction, theta0=full.theta, **TIGHT)
            sets, values = enumerate_subset_roots_vectorized(
                model, 3, tol_theta=TIGHT["tol_theta"], max_iter=TIGHT["max_iter"]
            )
            oracle = float(values.max() if direction == "max" else values.min())
            optimal = np.flatnonzero(np.isclose(values, oracle, rtol=0.0, atol=1e-10))
            rows.append(
                {
                    "case": case,
                    "regime": regime,
                    "direction": direction,
                    "oracle_theta": oracle,
                    "osif_theta": osif.theta,
                    "abs_error": abs(osif.theta - oracle),
                    "optimal_set_count": len(optimal),
                    "best_jaccard_to_optimal_family": max(jaccard(osif.deleted, sets[i]) for i in optimal),
                    "first_optimal_set_equal": set_equal(osif.deleted, sets[optimal[0]]),
                    "margin": osif.margin,
                }
            )
    pd.DataFrame(rows).to_csv(FINAL / "quantile_tie_audit_refined.csv", index=False)


def adult_model(seed, ridge_per_obs = 1e-4):
    x_raw, y, offset, frame = adult_crossfit_offset(seed=seed, folds=5)
    x = (x_raw - x_raw.mean()) / x_raw.std(ddof=0)
    model = ScalarMEstimator(
        x=x,
        y=y,
        offset=offset,
        kind="logistic",
        ridge=ridge_per_obs * len(x),
        name="Adult sex contrast",
    )
    return x_raw, y, offset, frame, model


def run_adult_refinements():
    alphas = (0.01, 0.05, 0.10)
    seed_rows = []
    for seed in (20260730, 20260731, 20260732, 20260733):
        _, _, offset, _, model = adult_model(seed)
        full = fit_scalar(model, **ADULT_KW)
        for alpha in alphas:
            k = max(1, round(alpha * model.n))
            for direction in ("max", "min"):
                result = osif_extreme(model, k, direction, theta0=full.theta, **ADULT_KW)
                shift = result.theta - full.theta if direction == "max" else full.theta - result.theta
                seed_rows.append(
                    {
                        "seed": seed,
                        "n": model.n,
                        "alpha": alpha,
                        "k": k,
                        "direction": direction,
                        "full_theta": full.theta,
                        "extreme_theta": result.theta,
                        "directional_shift": shift,
                        "curvature": result.curvature,
                        "margin": result.margin,
                        "offset_mean": float(offset.mean()),
                        "offset_sd": float(offset.std()),
                    }
                )
        print(f"[Adult seed] {seed}", flush=True)
    pd.DataFrame(seed_rows).to_csv(FINAL / "adult_seed_sensitivity.csv", index=False)

    x_raw, y, offset, frame, base_model = adult_model(20260730)
    full = fit_scalar(base_model, **ADULT_KW)
    composition_rows = []
    exact_sets = {}
    for alpha in alphas:
        k = max(1, round(alpha * base_model.n))
        for direction in ("max", "min"):
            result = osif_extreme(base_model, k, direction, theta0=full.theta, **ADULT_KW)
            exact_sets[f"{direction}_{alpha:.2f}"] = result.deleted.astype(np.int64)
            deleted = frame.iloc[result.deleted]
            for sex in ("Female", "Male"):
                for income in ("<=50K", ">50K"):
                    composition_rows.append(
                        {
                            "direction": direction,
                            "alpha_target": alpha,
                            "k": k,
                            "sex": sex,
                            "income": income,
                            "fraction": float(((deleted["sex"] == sex) & (deleted["income"] == income)).mean()),
                        }
                    )
    pd.DataFrame(composition_rows).to_csv(FINAL / "adult_deleted_composition.csv", index=False)
    np.savez_compressed(FINAL / "adult_exact_alpha_sets.npz", **exact_sets)

    ridge_rows = []
    for ridge_per_obs in (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 1e-2):
        _, _, _, _, model = adult_model(20260730, ridge_per_obs=ridge_per_obs)
        full_r = fit_scalar(model, **ADULT_KW)
        k = round(0.10 * model.n)
        for direction in ("max", "min"):
            result = osif_extreme(model, k, direction, theta0=full_r.theta, **ADULT_KW)
            shift = result.theta - full_r.theta if direction == "max" else full_r.theta - result.theta
            ridge_rows.append(
                {
                    "ridge_per_obs": ridge_per_obs,
                    "direction": direction,
                    "full_theta": full_r.theta,
                    "extreme_theta": result.theta,
                    "shift": shift,
                    "curvature": result.curvature,
                    "susceptibility": 1.0 / result.curvature,
                    "margin": result.margin,
                }
            )
    pd.DataFrame(ridge_rows).to_csv(FINAL / "adult_ridge_sensitivity.csv", index=False)

    meta = {
        "n": base_model.n,
        "folds": 5,
        "ridge_per_obs": 1e-4,
        "full_theta": full.theta,
        "full_odds_ratio_per_1sd_contrast": float(np.exp(full.theta)),
        "income_rate": float(y.mean()),
        "male_rate": float(x_raw.mean()),
        "offset_mean": float(offset.mean()),
        "offset_sd": float(offset.std()),
    }
    (FINAL / "adult_model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Reproduce final high-precision and Adult sensitivity refinements.")
    parser.add_argument("--section", choices=("all", "exactness", "adult"), default="all")
    args = parser.parse_args()
    start = perf_counter()
    if args.section in ("all", "exactness"):
        run_refined_exactness()
        run_quantile_tie_audit()
    if args.section in ("all", "adult"):
        run_adult_refinements()
    print(f"finished in {perf_counter() - start:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
