#!/usr/bin/env python3

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"


def main():
    ap = argparse.ArgumentParser(description='Rebuild conditional scalar sandwich diagnostics from the raw data.')
    ap.add_argument("--code-root", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["FINDING_MIS_DATA"] = str(args.data_root.resolve())
    os.environ["OSIF_ROOT"] = str(args.cache_root.resolve())
    sys.path.insert(0, str(args.code_root.resolve()))
    import numpy as np
    import pandas as pd
    import scipy
    import sklearn
    from model.osif import ScalarMEstimator, fit_scalar
    from utils.experiment_utils import prepare_real_residualized_tasks, adult_crossfit_offset

    seed = 20260730
    prepared = prepare_real_residualized_tasks(seed=seed)
    models = {}
    definitions = {}
    for key, task in prepared.items():
        models[key] = ScalarMEstimator(task["x"], task["y"], 0.0, kind="ols", ridge=0.0, name=key)
        definitions[key] = {k: v for k, v in task.items() if k not in {"x", "y", "raw_index"}}
        definitions[key]["post_residualization_scaling"] = "Divide each residual vector by its own standard deviation with ddof=0; do not apply additional centering."
        if not key.startswith("microcredit_"):
            definitions[key].update(folds=5, fold_shuffle=True, fold_seed={"wine_alcohol":seed,"housing_income":seed+1,"communities_pctilleg":seed+2,"tsetse_tsi":seed+3}[key], nuisance_ridge_alpha=10.0 if key=="communities_pctilleg" else 1.0,
                                    numeric_imputation="median", numeric_scaling="StandardScaler", categorical_imputation="most_frequent", categorical_encoding="OneHotEncoder(handle_unknown='ignore', min_frequency=5)")
        else:
            definitions[key].update(nuisance_fit="Least squares against an intercept; full-data centering of treatment and outcome",fold_seed=None)
    rawx, y, offset, _ = adult_crossfit_offset(seed=seed, folds=5)
    x = (rawx-rawx.mean())/rawx.std(ddof=0)
    models["adult"] = ScalarMEstimator(x, y, offset, kind="logistic", ridge=1e-4*len(y), name="adult")
    definitions["adult"] = {"dataset": "Adult Income", "target": "centered-standardized male indicator", "outcome": "income >50K", "nuisance": "all supplied Adult columns except income and sex", "residualization": "5-fold stratified cross-fitted logistic logit offset", "fold_seed": seed, "nuisance_solver": "liblinear", "nuisance_C": 1.0, "nuisance_tol": 1e-8, "nuisance_max_iter": 2000, "nuisance_random_state": None, "probability_clip": [1e-6, 1-1e-6], "numeric_imputation": "median", "numeric_scaling": "StandardScaler", "categorical_imputation": "most_frequent", "categorical_encoding": "OneHotEncoder(handle_unknown='ignore', min_frequency=10)"}
    reference_path = args.code_root/"results/reference/table_reversal_budgets_with_adult.csv"
    reference = pd.read_csv(reference_path).set_index("task")
    fit_kw = dict(tol_theta=2e-12, tol_score=1e-13, max_iter=240, max_abs=1e8)
    rows = []
    array_hashes = {}
    for key in reference.index:
        model = models[key]
        theta = float(fit_scalar(model, **fit_kw).theta)
        scores = model.score(theta)
        curvature = float(model.ridge + model.curvature(theta).sum())
        centered = scores-scores.mean()
        meat = float((model.n/(model.n-1))*np.dot(centered, centered))
        se = float(np.sqrt(meat)/curvature)
        ref = reference.loc[key]
        row = dict(task=key, dataset=str(ref.dataset), n=model.n, kind=model.kind, ridge=model.ridge,
                   full_theta=theta, reference_full_theta=float(ref.full_theta),
                   coefficient_difference=theta-float(ref.full_theta), conditional_se=se,
                   total_curvature=curvature, centered_score_meat=meat,
                   score_mean=float(scores.mean()), full_score_residual=float(model.ridge*theta+scores.sum()),
                   critical_k_reference=int(ref.critical_k), critical_alpha_reference=float(ref.critical_alpha),
                   directional_amplification_reference=float(ref.osif_to_random_p95_ratio))
        rows.append(row)
        array_hashes[key] = {name: hashlib.sha256(np.ascontiguousarray(getattr(model,name),dtype=np.float64).tobytes()).hexdigest() for name in ("x", "y", "offset")}
        print(json.dumps({k: row[k] for k in ("task", "n", "full_theta", "conditional_se", "coefficient_difference")}), flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out/"conditional_standard_errors.csv", index=False)
    (args.out/"conditional_standard_errors.json").write_text(json.dumps({r["task"]: r for r in rows}, indent=2)+"\n")
    np.savez_compressed(args.out/"conditional_score_inputs.npz", **{f"{key}__{name}":np.asarray(getattr(model,name)) for key,model in models.items() for name in ("x","y","offset")})
    metadata = dict(formula="SE_cond = sqrt((n/(n-1))*sum_i (psi_i(theta_hat)-mean_j psi_j(theta_hat))^2)/(ridge+sum_i psi_i_prime(theta_hat))", interpretation="Conditional working-independence sandwich diagnostic, fixing nuisance fits, offsets, transformations, and ridge. Does not account for nuisance fitting or design-/cluster-specific dependence and is not a causal inference statement.",
                    continuous_score="x_i*(offset_i+x_i*theta-y_i)", continuous_curvature="x_i^2", adult_score="x_i*(expit(offset_i+x_i*theta)-y_i)", adult_curvature="x_i^2*p_i*(1-p_i)",
                    nuisance_seed=seed, full_fit_settings=fit_kw, task_definitions=definitions, array_sha256=array_hashes,
                    score_inputs_provenance="Prepared with the experiment_utils.py helpers, reusing their caches where present. Fixed transformed x, y, and offset vectors are included in conditional_score_inputs.npz and identified by SHA-256. Adult liblinear random_state is unspecified in the original helper, so the archived offsets determine exact numerical reproducibility.",
                    reference_file=str(reference_path), reference_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                    code_sha256={str(p.relative_to(args.code_root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.code_root/"model/osif.py", args.code_root/"utils/experiment_utils.py", args.code_root/"data_provider/rds_reader.py")},
                    environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,sklearn=sklearn.__version__),
                    verification=dict(tasks=len(rows), max_abs_reference_coefficient_difference=float(frame.coefficient_difference.abs().max()), all_n_match_reference=bool(all(int(reference.loc[r["task"],"n"])==r["n"] for r in rows)), all_finite_positive_se=bool(np.isfinite(frame.conditional_se).all() and (frame.conditional_se>0).all())),
                    random_deletion_reference=dict(continuous_trials=2000,continuous_rng_seed=20260747,continuous_shared_rng_task_order=list(prepared),adult_trials=300,adult_rng_seed=20260731,uniform_sampling="exactly k observations without replacement",numerator="full coefficient minus exact lower endpoint if full coefficient is positive; exact upper endpoint minus full coefficient if negative",denominator="max(0.95 quantile of same oriented random-deletion shifts, 1e-14)",quantile_method="NumPy default linear interpolation",status="Reference amplification values retained; random deletion experiments are not rerun by this script."))
    (args.out/"conditional_standard_errors_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    assert len(rows)==12 and metadata["verification"]["all_n_match_reference"]
    assert metadata["verification"]["all_finite_positive_se"]
    assert metadata["verification"]["max_abs_reference_coefficient_difference"] < 1e-7
    print(json.dumps(metadata["verification"]), flush=True)


if __name__ == "__main__":
    main()
