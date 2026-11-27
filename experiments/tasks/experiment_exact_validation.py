import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from model.osif_core import (
    ScalarMModel, directional_regret, exact_greedy_set, exhaustive, fit_model,
    jaccard, newton_singleton_set, osif, singleton_refit_set, static_if_set,
)


def make_problem(kind, rng, n = 16):
    x = rng.normal(size=n)

    leverage = rng.choice(n, size=max(2, n // 8), replace=False)
    x[leverage] *= rng.uniform(1.8, 3.5, size=leverage.size)
    z = rng.normal(size=n)
    offset = 0.35 * z + 0.15 * np.sin(1.5 * z)

    if kind == "logistic":
        beta = rng.uniform(0.8, 2.5)
        p = 1.0 / (1.0 + np.exp(-np.clip(offset + beta * x, -20, 20)))
        y = rng.binomial(1, p).astype(float)

        flip = rng.random(n) < 0.10
        y[flip] = 1.0 - y[flip]
        reg = n * 5e-3
        return ScalarMModel(x, y, offset, "logistic", reg=reg)

    if kind == "poisson":
        beta = rng.uniform(0.25, 0.8)
        mu = np.exp(np.clip(offset + beta * x, -2.2, 2.2))
        y = rng.poisson(mu).astype(float)

        if rng.random() < 0.6:
            j = int(rng.integers(n))
            y[j] += rng.integers(4, 12)
        reg = n * 2e-3
        return ScalarMModel(x, y, offset, "poisson", reg=reg)

    beta = rng.uniform(0.7, 1.5)

    eps = rng.standard_t(df=rng.choice([2.2, 3.0, 5.0]), size=n)
    eps += 0.35 * (rng.exponential(size=n) - 1.0)
    if rng.random() < 0.75:
        contam = rng.choice(n, size=2, replace=False)
        eps[contam] += rng.choice([-1.0, 1.0], size=2) * rng.uniform(4, 9, size=2)
    y = offset + beta * x + eps
    scale = 1.4826 * np.median(np.abs((y - offset - beta * x) - np.median(y - offset - beta * x)))
    scale = max(scale, 0.25)

    if kind == "huber":
        return ScalarMModel(x, y, offset, "huber", reg=n * 1e-3, delta=1.345 * scale)
    if kind == "pseudo_huber":
        return ScalarMModel(x, y, offset, "pseudo_huber", reg=n * 1e-3, delta=1.345 * scale)
    if kind == "quantile":
        return ScalarMModel(x, y, offset, "quantile", reg=n * 2e-3, tau=0.5)
    raise ValueError(kind)


def run_one(model, k, rep, seed):
    theta0 = fit_model(model)
    ex = exhaustive(model, k, center=theta0)
    rows = []

    for direction in ("max", "min"):
        theta_star = ex[f"{direction}_theta"]
        set_star = ex[f"{direction}_set"]
        methods = {
            "OSIF": osif(model, k, direction, center=theta0).deleted,
            "Static IF": static_if_set(model, theta0, k, direction),
            "Newton-1": newton_singleton_set(model, theta0, k, direction),
            "Singleton refit": singleton_refit_set(model, theta0, k, direction),
            "Adaptive greedy": exact_greedy_set(model, theta0, k, direction),
        }
        for method, deleted in methods.items():
            theta = fit_model(model, deleted, center=theta0)
            value_error = abs(theta - theta_star)
            rows.append({
                "kind": model.kind,
                "rep": rep,
                "seed": seed,
                "n": model.n,
                "k": k,
                "direction": direction,
                "method": method,
                "theta0": theta0,
                "theta_star": theta_star,
                "theta": theta,
                "abs_value_error": value_error,
                "relative_regret": directional_regret(theta_star, theta, theta0, direction),
                "jaccard": jaccard(deleted, set_star),
                "exact_value": value_error <= 2e-8 * (1 + abs(theta_star)),
                "exact_set": set(map(int, deleted)) == set(map(int, set_star)),
                "deleted": " ".join(map(str, deleted.tolist())),
                "oracle_deleted": " ".join(map(str, set_star.tolist())),
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20260730)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kinds", type=str, default="logistic,poisson,huber,pseudo_huber,quantile")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    master = np.random.default_rng(args.seed)
    rows = []
    failures = []
    t0 = time.perf_counter()
    for kind in kinds:
        for rep in range(args.reps):
            seed = int(master.integers(0, 2**32 - 1))
            rng = np.random.default_rng(seed)
            try:
                model = make_problem(kind, rng, n=args.n)
                rows.extend(run_one(model, args.k, rep, seed))
            except Exception as exc:
                failures.append({"kind": kind, "rep": rep, "seed": seed, "error": repr(exc)})
        print(f"finished {kind}: {args.reps} reps", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "exact_validation_raw.csv", index=False)
    if failures:
        pd.DataFrame(failures).to_csv(args.out / "exact_validation_failures.csv", index=False)

    summary = (df.groupby(["kind", "direction", "method"], sort=False)
               .agg(
                   runs=("rep", "size"),
                   exact_value_rate=("exact_value", "mean"),
                   exact_set_rate=("exact_set", "mean"),
                   median_regret=("relative_regret", "median"),
                   mean_regret=("relative_regret", "mean"),
                   p95_regret=("relative_regret", lambda x: np.quantile(x, 0.95)),
                   max_regret=("relative_regret", "max"),
                   median_jaccard=("jaccard", "median"),
                   mean_jaccard=("jaccard", "mean"),
                   max_abs_value_error=("abs_value_error", "max"),
               ).reset_index())
    summary.to_csv(args.out / "exact_validation_summary.csv", index=False)

    meta = {
        "reps_per_model": args.reps,
        "n": args.n,
        "k": args.k,
        "master_seed": args.seed,
        "failures": len(failures),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (args.out / "exact_validation_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
