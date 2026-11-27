import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from utils.experiment_utils import ROOT


def max_abs_difference(left, right, column):
    a = left[column].to_numpy(float)
    b = right[column].to_numpy(float)
    return float(np.max(np.abs(a - b))) if len(a) else 0.0


def main():
    final = ROOT / 'final_results'
    temp = ROOT / 'reproduction_check'
    temp.mkdir(parents=True, exist_ok=True)
    nonlinear_rerun = temp / 'nonlinear_exhaustive_refined_rerun.csv'
    quantile_rerun = temp / 'quantile_tie_audit_refined_rerun.csv'
    script = Path(__file__).with_name('regenerate_refined_exactness.py')
    subprocess.run(
        [
            sys.executable,
            str(script),
            '--out',
            str(nonlinear_rerun),
            '--tie-out',
            str(quantile_rerun),
        ],
        check=True,
    )

    authoritative = pd.read_csv(final / 'nonlinear_exhaustive_refined.csv')
    rerun = pd.read_csv(nonlinear_rerun)
    numeric_columns = [
        'full_theta',
        'osif_theta',
        'enumeration_theta',
        'candidate_refit_theta',
        'value_abs_error',
        'candidate_abs_error',
        'relative_value_error',
        'curvature',
        'margin',
    ]
    numeric_differences = {
        column: max_abs_difference(authoritative, rerun, column)
        for column in numeric_columns
    }
    set_flag_mismatches = int(
        np.sum(
            authoritative['set_equal_first_enum'].astype(bool).to_numpy()
            != rerun['set_equal_first_enum'].astype(bool).to_numpy()
        )
    )

    quantile_authoritative = pd.read_csv(final / 'quantile_tie_audit_refined.csv')
    quantile_check = pd.read_csv(quantile_rerun)
    quantile_theta_difference = max_abs_difference(
        quantile_authoritative, quantile_check, 'osif_theta'
    )
    quantile_set_count_mismatches = int(
        np.sum(
            quantile_authoritative['optimal_set_count'].to_numpy(int)
            != quantile_check['optimal_set_count'].to_numpy(int)
        )
    )

    payload = {
        'nonlinear_rows_authoritative': len(authoritative),
        'nonlinear_rows_rerun': len(rerun),
        'numeric_max_abs_diff': numeric_differences,
        'set_flag_mismatch_count': set_flag_mismatches,
        'quantile_rows_authoritative': len(quantile_authoritative),
        'quantile_rows_rerun': len(quantile_check),
        'quantile_osif_theta_max_abs_diff': quantile_theta_difference,
        'quantile_optimal_set_count_mismatch_count': quantile_set_count_mismatches,
        'tolerances': {
            'tol_theta': 2e-12,
            'tol_score': 1e-13,
            'max_iter': 240,
        },
        'seed': 20260731,
        'tie_seed': 20260732,
    }
    target = final / 'refined_reproduction_check.json'
    target.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(payload)


if __name__ == '__main__':
    main()
