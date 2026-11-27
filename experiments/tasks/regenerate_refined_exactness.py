import os

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import run_exactness_baselines as base

TIGHT_ROOT_KW = dict(tol_theta=2e-12, tol_score=1e-13, max_iter=240)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path,
                    default=Path(os.environ.get('OSIF_ROOT', str(Path(__file__).resolve().parents[2] / 'outputs'))) / 'final_results' / 'nonlinear_exhaustive_refined.csv')
    ap.add_argument('--tie-out', type=Path,
                    default=Path(os.environ.get('OSIF_ROOT', str(Path(__file__).resolve().parents[2] / 'outputs'))) / 'final_results' / 'quantile_tie_audit_refined.csv')
    ap.add_argument('--seed', type=int, default=20260731)
    ap.add_argument('--tie-seed', type=int, default=20260732)
    args = ap.parse_args()

    base.ROOT_KW = TIGHT_ROOT_KW.copy()
    df = base.run_nonlinear_exhaustive(seed=args.seed, reps=24)

    df = df.rename(columns={'osif_status': 'status'})
    df['relative_value_error'] = df['value_abs_error'] / (1.0 + np.abs(df['enumeration_theta']))
    cols = [
        'case', 'kind', 'regime', 'rep', 'direction', 'full_theta', 'osif_theta',
        'enumeration_theta', 'candidate_refit_theta', 'value_abs_error',
        'candidate_abs_error', 'relative_value_error', 'set_equal_first_enum',
        'jaccard_first_enum', 'curvature', 'margin', 'osif_runtime_s',
        'enum_runtime_s', 'status',
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(args.out, index=False)

    qt = base.quantile_tie_audit(seed=args.tie_seed, cases=64)
    args.tie_out.parent.mkdir(parents=True, exist_ok=True)
    qt.to_csv(args.tie_out, index=False)
    print({'refined_rows': len(df), 'tie_rows': len(qt),
           'max_value_error': float(df.value_abs_error.max()),
           'smooth_set_match_rate': float(df.loc[df.kind.ne('quantile'), 'set_equal_first_enum'].mean()),
           'tie_family_rate': float((qt.best_jaccard_to_optimal_family == 1).mean())})


if __name__ == '__main__':
    main()
