import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from model.osif_core import (
    ScalarMModel, adaptive_score_greedy_path, directional_regret, fit_model,
    jaccard, newton_singleton_set, osif, static_if_set,
)


def logistic_problem(rng, n, beta, label_noise, ridge_per):
    x = rng.normal(size=n)
    leverage = rng.random(n) < 0.08
    x[leverage] *= rng.uniform(2.0, 4.5, size=leverage.sum())
    z = rng.normal(size=n)
    offset = 0.55 * z + 0.15 * np.sin(z)
    eta = offset + beta * x
    p = 1.0 / (1.0 + np.exp(-np.clip(eta, -25, 25)))
    y = rng.binomial(1, p).astype(float)
    flips = rng.random(n) < label_noise
    y[flips] = 1.0 - y[flips]
    return ScalarMModel(x, y, offset, "logistic", reg=n * ridge_per)


def robust_problem(rng, n, df, leverage_scale,
                   contamination, ridge_per):
    x = rng.normal(size=n)
    lev = rng.random(n) < 0.08
    x[lev] *= leverage_scale
    z = rng.normal(size=n)
    offset = 0.4 * z + 0.2 * np.sin(z)
    beta = 1.0
    if df >= 25:
        eps = rng.normal(size=n)
    else:
        eps = rng.standard_t(df=df, size=n)
        eps *= np.sqrt(max((df - 2.0) / df, 0.05))
    contam = rng.random(n) < contamination
    eps[contam] += rng.choice([-1.0, 1.0], size=contam.sum()) * rng.uniform(5, 12, size=contam.sum())
    y = offset + beta * x + eps
    resid0 = y - offset - beta * x
    mad = 1.4826 * np.median(np.abs(resid0 - np.median(resid0)))
    delta = 1.345 * max(mad, 0.2)
    return ScalarMModel(x, y, offset, "pseudo_huber", reg=n * ridge_per, delta=delta)


def eval_problem(model, suite, params, alphas, rep, seed):
    theta0 = fit_model(model)
    ks = sorted(set(max(1, min(model.n - 2, int(round(a * model.n)))) for a in alphas))
    K = max(ks)
    rows = []
    perturb_rows = []

    for direction in ("max", "min"):
        greedy_sets, greedy_values = adaptive_score_greedy_path(model, K, direction)
        for k in ks:
            alpha = k / model.n
            exact = osif(model, k, direction, center=theta0)
            scores0 = model.score(theta0)
            score_sd = float(np.std(model.score(exact.theta))) + 1e-12
            rel_margin = exact.margin / score_sd
            curvature_per_obs = exact.curvature / (model.n - k)
            susceptibility = 1.0 / max(curvature_per_obs, 1e-15)

            method_sets = {
                "OSIF": exact.deleted,
                "Static IF": static_if_set(model, theta0, k, direction),
                "Newton-1": newton_singleton_set(model, theta0, k, direction),
                "Adaptive greedy": greedy_sets[k - 1],
            }
            for method, deleted in method_sets.items():
                theta = exact.theta if method == "OSIF" else fit_model(model, deleted, center=theta0)
                rows.append({
                    "suite": suite,
                    "kind": model.kind,
                    "rep": rep,
                    "seed": seed,
                    "direction": direction,
                    "n": model.n,
                    "k": k,
                    "alpha": alpha,
                    "method": method,
                    "theta0": theta0,
                    "theta_star": exact.theta,
                    "theta": theta,
                    "relative_regret": directional_regret(exact.theta, theta, theta0, direction),
                    "jaccard": jaccard(deleted, exact.deleted),
                    "curvature": exact.curvature,
                    "curvature_per_obs": curvature_per_obs,
                    "susceptibility": susceptibility,
                    "margin": exact.margin,
                    "relative_margin": rel_margin,
                    "boundary_score": exact.boundary_score,
                    **params,
                })


            if k == ks[len(ks) // 2]:
                if model.kind == "logistic":
                    perturb_sd = 0.005
                    pert = np.random.default_rng(seed ^ (0xA5A5 if direction == "max" else 0x5A5A))
                    offset2 = model.offset + pert.normal(scale=perturb_sd, size=model.n)
                    m2 = ScalarMModel(model.x, model.y, offset2, model.kind, reg=model.reg)
                else:
                    y_scale = float(np.std(model.y)) + 1e-12
                    perturb_sd = 0.005 * y_scale
                    pert = np.random.default_rng(seed ^ (0xC3C3 if direction == "max" else 0x3C3C))
                    y2 = model.y + pert.normal(scale=perturb_sd, size=model.n)
                    m2 = ScalarMModel(model.x, y2, model.offset, model.kind, reg=model.reg, delta=model.delta)
                theta02 = fit_model(m2, center=theta0)
                exact2 = osif(m2, k, direction, center=theta02)
                perturb_rows.append({
                    "suite": suite,
                    "kind": model.kind,
                    "rep": rep,
                    "seed": seed,
                    "direction": direction,
                    "n": model.n,
                    "k": k,
                    "alpha": alpha,
                    "perturb_sd": perturb_sd,
                    "theta_change": abs(exact2.theta - exact.theta),
                    "set_jaccard": jaccard(exact2.deleted, exact.deleted),
                    "set_changed": set(map(int, exact2.deleted)) != set(map(int, exact.deleted)),
                    "curvature_per_obs": curvature_per_obs,
                    "susceptibility": susceptibility,
                    "margin": exact.margin,
                    "relative_margin": rel_margin,
                    **params,
                })
    return rows, perturb_rows


def critical_transition(n = 400, flips = 20, seed = 7302026):
    rng = np.random.default_rng(seed)

    x = rng.normal(size=n)
    x[np.abs(x) < 0.08] += np.sign(x[np.abs(x) < 0.08] + 1e-12) * 0.08
    y = (x > 0).astype(float)
    flip_idx = rng.choice(n, size=flips, replace=False)
    y[flip_idx] = 1.0 - y[flip_idx]
    offset = np.zeros(n)
    k_values = np.arange(max(0, flips - 8), flips + 9)
    ridge_per_values = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
    rows = []
    for ridge_per in ridge_per_values:
        model = ScalarMModel(x, y, offset, "logistic", reg=n * ridge_per)
        theta0 = fit_model(model)
        for k in k_values:
            res = osif(model, int(k), "max", center=theta0)
            rows.append({
                "n": n,
                "flips": flips,
                "critical_k": flips,
                "critical_alpha": flips / n,
                "ridge_per": ridge_per,
                "k": int(k),
                "alpha": k / n,
                "theta": res.theta,
                "curvature": res.curvature,
                "curvature_per_obs": res.curvature / (n - k),
                "susceptibility": (n - k) / res.curvature,
                "margin": res.margin,
                "boundary_score": res.boundary_score,
                "deleted_counterexamples": len(set(map(int, res.deleted)) & set(map(int, flip_idx))),
            })

    for k in k_values:
        rows.append({
            "n": n,
            "flips": flips,
            "critical_k": flips,
            "critical_alpha": flips / n,
            "ridge_per": 0.0,
            "k": int(k),
            "alpha": k / n,
            "theta": np.inf if k >= flips else np.nan,
            "curvature": 0.0 if k >= flips else np.nan,
            "curvature_per_obs": 0.0 if k >= flips else np.nan,
            "susceptibility": np.inf if k >= flips else np.nan,
            "margin": np.nan,
            "boundary_score": np.nan,
            "deleted_counterexamples": min(k, flips),
        })
    return pd.DataFrame(rows)


def summarize(df):
    baseline = df[df.method != "OSIF"].copy()
    summ = (baseline.groupby(["suite", "method", "direction", "alpha"], sort=False)
            .agg(
                runs=("rep", "size"),
                mean_regret=("relative_regret", "mean"),
                median_regret=("relative_regret", "median"),
                p90_regret=("relative_regret", lambda x: np.quantile(x, 0.90)),
                failure_rate=("relative_regret", lambda x: np.mean(np.asarray(x) > 1e-8)),
                mean_jaccard=("jaccard", "mean"),
                median_jaccard=("jaccard", "median"),
            ).reset_index())
    correlations = {}
    for (suite, method), g in baseline.groupby(["suite", "method"]):
        if len(g) < 5:
            continue
        rho_s, p_s = spearmanr(np.log10(g.susceptibility.clip(lower=1e-12)), g.relative_regret)
        rho_m, p_m = spearmanr(-np.log10(g.relative_margin.clip(lower=1e-15)), g.relative_regret)
        correlations[f"{suite}|{method}"] = {
            "n": int(len(g)),
            "rho_regret_log_susceptibility": float(rho_s),
            "p_susceptibility": float(p_s),
            "rho_regret_negative_log_margin": float(rho_m),
            "p_margin": float(p_m),
        }
    return summ, correlations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps-per-cell", type=int, default=10)
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--seed", type=int, default=20260730)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    alphas = [0.05, 0.10, 0.20]
    master = np.random.default_rng(args.seed)
    rows = []
    perturb_rows = []
    failures = []
    t0 = time.perf_counter()

    logistic_cells = list(product([0.75, 1.5, 3.0, 6.0], [0.02, 0.10], [1e-5, 1e-3]))
    for cell_id, (beta, label_noise, ridge_per) in enumerate(logistic_cells):
        for rep in range(args.reps_per_cell):
            seed = int(master.integers(0, 2**32 - 1))
            try:
                model = logistic_problem(np.random.default_rng(seed), args.n, beta, label_noise, ridge_per)
                r, p = eval_problem(model, "logistic-separation", {
                    "beta": beta, "label_noise": label_noise, "tail_df": np.nan,
                    "leverage_scale": np.nan, "contamination": np.nan, "ridge_per": ridge_per,
                    "cell_id": cell_id,
                }, alphas, rep, seed)
                rows.extend(r); perturb_rows.extend(p)
            except Exception as exc:
                failures.append({"suite": "logistic-separation", "cell_id": cell_id, "rep": rep, "seed": seed, "error": repr(exc)})
        print(f"logistic cell {cell_id + 1}/{len(logistic_cells)}", flush=True)

    robust_cells = list(product([2.2, 3.0, 5.0, 30.0], [1.0, 3.0], [0.0, 0.08], [1e-5, 1e-3]))

    robust_reps = max(4, args.reps_per_cell // 2)
    for cell_id, (df_tail, leverage_scale, contamination, ridge_per) in enumerate(robust_cells):
        for rep in range(robust_reps):
            seed = int(master.integers(0, 2**32 - 1))
            try:
                model = robust_problem(np.random.default_rng(seed), args.n, df_tail, leverage_scale, contamination, ridge_per)
                r, p = eval_problem(model, "heavy-tail-regression", {
                    "beta": np.nan, "label_noise": np.nan, "tail_df": df_tail,
                    "leverage_scale": leverage_scale, "contamination": contamination,
                    "ridge_per": ridge_per, "cell_id": cell_id,
                }, alphas, rep, seed)
                rows.extend(r); perturb_rows.extend(p)
            except Exception as exc:
                failures.append({"suite": "heavy-tail-regression", "cell_id": cell_id, "rep": rep, "seed": seed, "error": repr(exc)})
        print(f"robust cell {cell_id + 1}/{len(robust_cells)}", flush=True)

    df = pd.DataFrame(rows)
    pert = pd.DataFrame(perturb_rows)
    crit = critical_transition()
    df.to_csv(args.out / "stress_raw.csv", index=False)
    pert.to_csv(args.out / "perturbation_stability.csv", index=False)
    crit.to_csv(args.out / "critical_transition.csv", index=False)
    if failures:
        pd.DataFrame(failures).to_csv(args.out / "stress_failures.csv", index=False)

    summ, correlations = summarize(df)
    summ.to_csv(args.out / "stress_summary.csv", index=False)
    pert_summary = (pert.assign(margin_bin=pd.qcut(pert.relative_margin.rank(method="first"), 5, labels=False, duplicates="drop"))
                    .groupby(["suite", "margin_bin"])
                    .agg(runs=("rep", "size"), set_change_rate=("set_changed", "mean"), mean_set_jaccard=("set_jaccard", "mean"), median_theta_change=("theta_change", "median"), median_margin=("relative_margin", "median"), median_susceptibility=("susceptibility", "median"))
                    .reset_index())
    pert_summary.to_csv(args.out / "perturbation_summary.csv", index=False)

    meta = {
        "seed": args.seed,
        "n": args.n,
        "alphas": alphas,
        "logistic_cells": len(logistic_cells),
        "logistic_reps_per_cell": args.reps_per_cell,
        "robust_cells": len(robust_cells),
        "robust_reps_per_cell": robust_reps,
        "rows": int(len(df)),
        "perturbation_rows": int(len(pert)),
        "failures": len(failures),
        "elapsed_seconds": time.perf_counter() - t0,
        "correlations": correlations,
    }
    (args.out / "stress_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "correlations"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
