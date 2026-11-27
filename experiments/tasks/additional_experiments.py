import itertools
import json
import os
from dataclasses import asdict, make_dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('OSIF_ROOT', HERE.parents[1] / 'outputs'))
RESULTS = ROOT / 'analysis_results'
LOGS = ROOT / 'analysis_logs'
RESULTS.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

from model.osif import (
    ScalarMEstimator,
    fit_scalar,
    osif_extreme,
    solve_monotone_root,
)
from utils.experiment_utils import (
    adult_crossfit_offset,
    make_real_estimators,
    prepare_real_residualized_tasks,
)

KW = dict(tol_theta=2e-12, tol_score=1e-13, max_iter=240, max_abs=1e8)


PartitionExtreme = make_dataclass(
    "PartitionExtreme",
    [
        "theta",
        "direction",
        "deleted",
        "retained",
        "curvature",
        "margin",
        "boundary_score",
        "iterations",
        "converged",
        "runtime_s",
        "quotas",
    ],
    module=__name__,
)


def _partition_active_indices(
    scores,
    groups,
    quotas,
    direction,
):
    scores = np.asarray(scores, float)
    groups = np.asarray(groups)
    deleted_parts = []
    for group, q in sorted(quotas.items()):
        idx = np.flatnonzero(groups == group)
        if q < 0 or q >= len(idx):
            raise ValueError(f"quota {q} invalid for group {group} of size {len(idx)}")
        if q == 0:
            continue
        local = scores[idx]
        if direction == "max":
            chosen = idx[np.argpartition(local, len(local) - q)[-q:]]
        elif direction == "min":
            chosen = idx[np.argpartition(local, q - 1)[:q]]
        else:
            raise ValueError(direction)
        deleted_parts.append(np.asarray(chosen, dtype=np.int64))
    deleted = np.sort(np.concatenate(deleted_parts)) if deleted_parts else np.empty(0, dtype=np.int64)
    mask = np.ones(len(scores), dtype=bool)
    mask[deleted] = False
    retained = np.flatnonzero(mask).astype(np.int64)
    return deleted, retained


def _partition_margin(
    scores,
    groups,
    quotas,
    direction,
):
    gaps = []
    boundaries = []
    for group, q in sorted(quotas.items()):
        local = np.sort(scores[groups == group])
        if q == 0:
            continue
        if direction == "max":
            gaps.append(float(local[-q] - local[-q - 1]))
            boundaries.append(float(local[-q]))
        else:
            gaps.append(float(local[q] - local[q - 1]))
            boundaries.append(float(local[q - 1]))
    return (float(min(gaps)) if gaps else np.inf,
            float(np.mean(boundaries)) if boundaries else np.nan)


def partition_osif_extreme(
    model,
    groups,
    quotas,
    direction,
    theta0 = None,
):
    start = perf_counter()
    groups = np.asarray(groups)
    if len(groups) != model.n:
        raise ValueError("groups must have length n")
    if theta0 is None:
        theta0 = fit_scalar(model, **KW).theta

    def envelope(theta):
        scores = model.score(theta)
        _, retained = _partition_active_indices(scores, groups, quotas, direction)
        h = model.curvature(theta)
        f = model.reg_score(theta) + float(scores[retained].sum())
        c = model.reg_curvature(theta) + float(h[retained].sum())
        return f, c

    root = solve_monotone_root(envelope, theta0=float(theta0), smooth=True, **KW)
    if not root.finite:
        raise RuntimeError(f"nonfinite partition root: {root.status}")
    scores = model.score(root.theta)
    deleted, retained = _partition_active_indices(scores, groups, quotas, direction)
    refit = fit_scalar(model, retained=retained, theta0=root.theta, **KW)
    theta = float(refit.theta)
    scores = model.score(theta)
    deleted2, retained2 = _partition_active_indices(scores, groups, quotas, direction)
    if not np.array_equal(deleted, deleted2):
        deleted, retained = deleted2, retained2
        refit = fit_scalar(model, retained=retained, theta0=theta, **KW)
        theta = float(refit.theta)
        scores = model.score(theta)
    h = model.curvature(theta)
    curvature = model.reg_curvature(theta) + float(h[retained].sum())
    margin, boundary = _partition_margin(scores, groups, quotas, direction)
    return PartitionExtreme(
        theta=theta,
        direction=direction,
        deleted=deleted,
        retained=retained,
        curvature=float(curvature),
        margin=float(margin),
        boundary_score=float(boundary),
        iterations=int(root.iterations + refit.iterations),
        converged=bool(root.converged and refit.converged),
        runtime_s=float(perf_counter() - start),
        quotas={int(k): int(v) for k, v in quotas.items()},
    )


def exhaustive_partition_extreme(
    model,
    groups,
    quotas,
    direction,
):
    start = perf_counter()
    group_choices = []
    for group, q in sorted(quotas.items()):
        idx = np.flatnonzero(groups == group).tolist()
        group_choices.append(list(itertools.combinations(idx, q)))
    best = -np.inf if direction == "max" else np.inf
    best_deleted = None
    optimal_count = 0
    tol = 5e-10
    for pieces in itertools.product(*group_choices):
        deleted = np.sort(np.fromiter(itertools.chain.from_iterable(pieces), dtype=np.int64))
        mask = np.ones(model.n, dtype=bool)
        mask[deleted] = False
        retained = np.flatnonzero(mask)
        theta = float(fit_scalar(model, retained=retained, **KW).theta)
        improves = theta > best + tol if direction == "max" else theta < best - tol
        tied = abs(theta - best) <= tol
        if improves:
            best = theta
            best_deleted = deleted.copy()
            optimal_count = 1
        elif tied:
            optimal_count += 1
    if best_deleted is None:
        raise RuntimeError("enumeration found no feasible set")
    return float(best), best_deleted, int(optimal_count), float(perf_counter() - start)


def adult_model(seed = 20260730):
    x_raw, y, offset, frame = adult_crossfit_offset(seed=seed, folds=5)
    x = (x_raw - x_raw.mean()) / x_raw.std(ddof=0)
    model = ScalarMEstimator(
        x=x,
        y=y,
        offset=offset,
        kind="logistic",
        ridge=1e-4 * len(x),
        name="Adult sex contrast",
    )
    return model, x_raw.astype(int), frame


def run_partition_exhaustive(model, sex, reps = 16):
    rng = np.random.default_rng(20260730)
    female = np.flatnonzero(sex == 0)
    male = np.flatnonzero(sex == 1)
    patterns = [(1, 1), (2, 2), (1, 3)]
    rows = []
    case = 0
    for rep in range(reps):
        ids = np.concatenate([
            rng.choice(female, 8, replace=False),
            rng.choice(male, 8, replace=False),
        ])
        rng.shuffle(ids)
        sub = ScalarMEstimator(
            x=model.x[ids], y=model.y[ids], offset=model.offset[ids],
            kind="logistic", ridge=1e-4 * len(ids), name=f"Adult subset {rep}",
        )
        groups = sex[ids]
        for qf, qm in patterns:
            quotas = {0: qf, 1: qm}
            for direction in ("max", "min"):
                case += 1
                osif = partition_osif_extreme(sub, groups, quotas, direction)
                enum_theta, enum_set, optimal_count, enum_s = exhaustive_partition_extreme(
                    sub, groups, quotas, direction
                )
                rows.append({
                    "case": case,
                    "rep": rep,
                    "direction": direction,
                    "quota_female": qf,
                    "quota_male": qm,
                    "n": len(ids),
                    "k": qf + qm,
                    "osif_theta": osif.theta,
                    "enumeration_theta": enum_theta,
                    "abs_error": abs(osif.theta - enum_theta),
                    "set_equal_first": bool(np.array_equal(osif.deleted, enum_set)),
                    "optimal_set_count": optimal_count,
                    "margin": osif.margin,
                    "curvature": osif.curvature,
                    "osif_runtime_s": osif.runtime_s,
                    "enumeration_runtime_s": enum_s,
                    "speedup": enum_s / max(osif.runtime_s, 1e-12),
                })
                print(f"[partition-exact] {case}/{reps*len(patterns)*2}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "partition_exhaustive_adult.csv", index=False)
    return out


def proportional_quotas(sex, k):
    n = len(sex)
    n_male = int((sex == 1).sum())
    n_female = n - n_male
    q_male = int(round(k * n_male / n))
    q_male = min(max(q_male, 0), n_male - 1)
    q_female = k - q_male
    if q_female >= n_female:
        q_female = n_female - 1
        q_male = k - q_female
    if q_male >= n_male:
        q_male = n_male - 1
        q_female = k - q_male
    return {0: int(q_female), 1: int(q_male)}


def _directional_reversal(full_theta, theta):
    return bool(theta <= 0) if full_theta > 0 else bool(theta >= 0)


def find_min_reversal_k(
    model,
    direction,
    max_k,
    solver,
):
    cache = {}

    def get(k):
        if k not in cache:
            cache[k] = solver(k, direction)
        return cache[k]

    full = float(fit_scalar(model, **KW).theta)
    if max_k < 1 or not _directional_reversal(full, float(get(max_k).theta)):
        return None, None
    lo, hi = 1, max_k
    while lo < hi:
        mid = (lo + hi) // 2
        if _directional_reversal(full, float(get(mid).theta)):
            hi = mid
        else:
            lo = mid + 1
    return int(lo), get(lo)


def run_adult_structured_path(model, sex):
    full = fit_scalar(model, **KW)
    alphas = np.array([0.0, .0025, .005, .0075, .01, .015, .02, .03, .04, .05, .06, .075, .09, .10])
    ks = np.unique(np.round(alphas * model.n).astype(int))
    rows = []
    for direction in ("max", "min"):
        theta_u = full.theta
        theta_q = full.theta
        for k in ks:
            if k == 0:
                records = [
                    ("unconstrained", full.theta, model.reg_curvature(full.theta) + model.curvature(full.theta).sum(), np.inf, 0, 0),
                    ("proportional-quota", full.theta, model.reg_curvature(full.theta) + model.curvature(full.theta).sum(), np.inf, 0, 0),
                ]
            else:
                u = osif_extreme(model, int(k), direction, theta0=theta_u, **KW)
                theta_u = u.theta
                quotas = proportional_quotas(sex, int(k))
                q = partition_osif_extreme(model, sex, quotas, direction, theta0=theta_q)
                theta_q = q.theta
                records = [
                    ("unconstrained", u.theta, u.curvature, u.margin, int((sex[u.deleted] == 0).sum()), int((sex[u.deleted] == 1).sum())),
                    ("proportional-quota", q.theta, q.curvature, q.margin, quotas[0], quotas[1]),
                ]
            for constraint, theta, curvature, margin, qf, qm in records:
                rows.append({
                    "constraint": constraint,
                    "direction": direction,
                    "n": model.n,
                    "k": int(k),
                    "alpha": k / model.n,
                    "full_theta": full.theta,
                    "extreme_theta": theta,
                    "directional_shift": (theta - full.theta) if direction == "max" else (full.theta - theta),
                    "curvature": curvature,
                    "susceptibility": 1.0 / curvature,
                    "margin": margin,
                    "quota_female": qf,
                    "quota_male": qm,
                })
            print(f"[adult-structured] {direction} k={k}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "adult_structured_path.csv", index=False)


    direction = "min" if full.theta > 0 else "max"
    max_k = int(np.floor(.20 * model.n))
    k_uncon, r_uncon = find_min_reversal_k(
        model, direction, max_k,
        lambda k, d: osif_extreme(model, k, d, **KW),
    )
    k_quota, r_quota = find_min_reversal_k(
        model, direction, max_k,
        lambda k, d: partition_osif_extreme(model, sex, proportional_quotas(sex, k), d),
    )
    summary = {
        "n": model.n,
        "full_theta": float(full.theta),
        "reversal_direction": direction,
        "unconstrained_k": k_uncon,
        "unconstrained_alpha": None if k_uncon is None else k_uncon / model.n,
        "unconstrained_theta": None if r_uncon is None else float(r_uncon.theta),
        "quota_k": k_quota,
        "quota_alpha": None if k_quota is None else k_quota / model.n,
        "quota_theta": None if r_quota is None else float(r_quota.theta),
        "quota_at_reversal": None if k_quota is None else proportional_quotas(sex, k_quota),
    }
    (RESULTS / "adult_structured_summary.json").write_text(json.dumps(summary, indent=2))
    return out, summary


def ols_random_deleted_thetas(model, k, draws, rng):
    if model.kind != "ols" or model.ridge != 0:
        raise ValueError("closed form is for unregularized OLS")
    xy = model.x * (model.y - model.offset)
    xx = model.x * model.x
    total_xy = float(xy.sum())
    total_xx = float(xx.sum())
    out = np.empty(draws, dtype=float)
    for b in range(draws):
        deleted = rng.choice(model.n, k, replace=False)
        out[b] = (total_xy - float(xy[deleted].sum())) / (total_xx - float(xx[deleted].sum()))
    return out


def exact_reversal_budget(model, max_fraction = .5):
    full = fit_scalar(model, **KW)
    direction = "min" if full.theta > 0 else "max"
    max_k = min(model.n - 2, int(np.floor(max_fraction * model.n)))
    k, result = find_min_reversal_k(
        model, direction, max_k,
        lambda kk, d: osif_extreme(model, kk, d, **KW),
    )
    return full, direction, k, result


def run_source_reversal_budgets(seed = 20260730):
    tasks = prepare_real_residualized_tasks(seed)
    rng = np.random.default_rng(seed + 17)
    rows = []
    random_rows = []
    for task_name, task in tasks.items():
        model = make_real_estimators(task)["ols"]
        full, direction, k, result = exact_reversal_budget(model, max_fraction=.5)
        row = {
            "task": task_name,
            "dataset": task["dataset"],
            "n": model.n,
            "full_theta": full.theta,
            "direction": direction,
            "critical_k": k,
            "critical_alpha": np.nan if k is None else k / model.n,
            "critical_theta": np.nan if result is None else result.theta,
            "critical_margin": np.nan if result is None else result.margin,
            "critical_curvature": np.nan if result is None else result.curvature,
            "searched_max_fraction": .5,
        }
        if k is not None:
            draws = 2000
            rand = ols_random_deleted_thetas(model, k, draws, rng)
            reversals = rand <= 0 if full.theta > 0 else rand >= 0
            directional = (full.theta - rand) if direction == "min" else (rand - full.theta)
            osif_shift = (full.theta - result.theta) if direction == "min" else (result.theta - full.theta)
            row.update({
                "random_draws": draws,
                "random_reversal_rate": float(reversals.mean()),
                "random_shift_median": float(np.median(directional)),
                "random_shift_p95": float(np.quantile(directional, .95)),
                "osif_directional_shift": float(osif_shift),
                "osif_to_random_p95_ratio": float(osif_shift / max(np.quantile(directional, .95), 1e-14)),
            })

            keep = task_name in {"wine_alcohol", "tsetse_tsi", "communities_pctilleg", "microcredit_bih"}
            if keep or reversals.any():
                for b, theta in enumerate(rand):
                    random_rows.append({
                        "task": task_name,
                        "draw": b,
                        "k": k,
                        "alpha": k / model.n,
                        "theta": theta,
                        "reversed": bool(reversals[b]),
                        "directional_shift": float(directional[b]),
                        "osif_theta": result.theta,
                        "full_theta": full.theta,
                    })
        rows.append(row)
        print(f"[source-reversal] {task_name}: k={k}", flush=True)
    out = pd.DataFrame(rows)
    raw = pd.DataFrame(random_rows)
    out.to_csv(RESULTS / "source_ols_reversal_budgets.csv", index=False)
    raw.to_csv(RESULTS / "source_ols_random_at_critical.csv", index=False)
    return out, raw


def random_adult_refits(
    model,
    sex,
    k,
    draws,
    structured,
    rng,
):
    out = np.empty(draws, dtype=float)
    if structured:
        quotas = proportional_quotas(sex, k)
        female = np.flatnonzero(sex == 0)
        male = np.flatnonzero(sex == 1)
    all_idx = np.arange(model.n)
    theta0 = fit_scalar(model, **KW).theta
    for b in range(draws):
        if structured:
            deleted = np.concatenate([
                rng.choice(female, quotas[0], replace=False),
                rng.choice(male, quotas[1], replace=False),
            ])
        else:
            deleted = rng.choice(model.n, k, replace=False)
        mask = np.ones(model.n, dtype=bool)
        mask[deleted] = False
        retained = all_idx[mask]
        out[b] = fit_scalar(model, retained=retained, theta0=theta0, **KW).theta
        if (b + 1) % 50 == 0:
            print(f"[adult-random {'quota' if structured else 'uncon'}] {b+1}/{draws}", flush=True)
    return out


def run_adult_random_critical(
    model,
    sex,
    summary,
    draws = 300,
):
    rng = np.random.default_rng(20260731)
    rows = []
    full = float(summary["full_theta"])
    for constraint, structured, k, osif_theta in [
        ("unconstrained", False, summary["unconstrained_k"], summary["unconstrained_theta"]),
        ("proportional-quota", True, summary["quota_k"], summary["quota_theta"]),
    ]:
        if k is None:
            continue
        vals = random_adult_refits(model, sex, int(k), draws, structured, rng)
        for b, theta in enumerate(vals):
            rows.append({
                "constraint": constraint,
                "draw": b,
                "n": model.n,
                "k": int(k),
                "alpha": int(k) / model.n,
                "full_theta": full,
                "theta": float(theta),
                "reversed": bool(theta <= 0 if full > 0 else theta >= 0),
                "directional_shift": float(full - theta if full > 0 else theta - full),
                "osif_theta": float(osif_theta),
            })
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "adult_random_at_critical.csv", index=False)
    return out


def main():
    manifest = {
        "source_data": os.environ.get("FINDING_MIS_DATA"),
        "osif_root": os.environ.get("OSIF_ROOT"),
        "strict_root_kwargs": KW,
    }
    t0 = perf_counter()
    model, sex, _ = adult_model()
    manifest["adult_preparation_seconds"] = perf_counter() - t0
    print(f"[adult] n={model.n}", flush=True)

    t = perf_counter()
    pe = run_partition_exhaustive(model, sex)
    manifest["partition_exhaustive"] = {
        "rows": len(pe),
        "seconds": perf_counter() - t,
        "max_abs_error": float(pe.abs_error.max()),
        "set_match_rate": float(pe.set_equal_first.mean()),
        "median_speedup": float(pe.speedup.median()),
    }

    t = perf_counter()
    _, adult_summary = run_adult_structured_path(model, sex)
    manifest["adult_structured_seconds"] = perf_counter() - t
    manifest["adult_structured_summary"] = adult_summary

    t = perf_counter()
    rev, _ = run_source_reversal_budgets()
    manifest["source_reversal"] = {
        "seconds": perf_counter() - t,
        "tasks": len(rev),
        "reversed_within_50pct": int(rev.critical_k.notna().sum()),
    }

    t = perf_counter()
    ar = run_adult_random_critical(model, sex, adult_summary)
    manifest["adult_random"] = {
        "seconds": perf_counter() - t,
        "rows": len(ar),
        "summary": ar.groupby("constraint").agg(
            reversal_rate=("reversed", "mean"),
            median_theta=("theta", "median"),
            q025_theta=("theta", lambda x: float(np.quantile(x, .025))),
            q975_theta=("theta", lambda x: float(np.quantile(x, .975))),
        ).reset_index().to_dict(orient="records"),
    }

    manifest["total_seconds"] = perf_counter() - t0
    (RESULTS / "additional_experiments_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
