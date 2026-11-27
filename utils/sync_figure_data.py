import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='Collect generated inputs for the analysis plots')
    parser.add_argument('--output_path', default='./outputs')
    args = parser.parse_args()
    root = Path(args.output_path).resolve()
    target = root / 'figure_data'
    target.mkdir(parents=True, exist_ok=True)
    mapping = {
        root / 'results' / 'critical_separability_path.csv': 'critical_separability_path.csv',
        root / 'results' / 'critical_threshold_tests.csv': 'critical_threshold_tests.csv',
        root / 'results' / 'curvature_margin_grid.csv': 'curvature_margin_grid.csv',
        root / 'results' / 'source_flow_validation.csv': 'source_flow_validation.csv',
        root / 'results' / 'mean_field_convergence.csv': 'mean_field_convergence.csv',
        root / 'final_results' / 'nonlinear_exhaustive_refined.csv': 'nonlinear_exhaustive_refined.csv',
        root / 'final_results' / 'table_ols_equivalence.csv': 'table_ols_equivalence.csv',
        root / 'final_results' / 'table_nonlinear_exactness.csv': 'table_nonlinear_exactness.csv',
        root / 'final_results' / 'table_baseline_summary.csv': 'table_baseline_summary.csv',
        root / 'final_results' / 'table_mean_field_convergence.csv': 'table_mean_field_convergence.csv',
        root / 'final_results' / 'table_scalability.csv': 'table_scalability.csv',
        root / 'final_results' / 'scalability_meta.json': 'scalability_meta.json',
    }
    missing = [str(src) for src in mapping if not src.exists()]
    if missing:
        raise FileNotFoundError('Missing generated figure inputs\n' + '\n'.join(missing))
    for src, name in mapping.items():
        shutil.copy2(src, target / name)


if __name__ == '__main__':
    main()
