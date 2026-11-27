import shutil
from pathlib import Path

from utils.experiment_utils import ROOT


def copy_file(source, target):
    source = Path(source)
    target = Path(target)
    if not source.exists():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def main():
    raw = ROOT / 'results'
    final = ROOT / 'final_results'
    mapping = {
        raw / 'real_data_paths.csv': final / 'real_residualized_paths.csv',
        raw / 'real_data_summary.csv': final / 'real_residualized_summary.csv',
        raw / 'real_data_model_meta.csv': final / 'real_residualized_model_meta.csv',
        raw / 'real_data_sets.npz': final / 'real_residualized_sets.npz',
        raw / 'adult_logistic_path.csv': final / 'adult_logistic_path.csv',
        raw / 'adult_sets.npz': final / 'adult_logistic_sets.npz',
    }
    for source, target in mapping.items():
        copy_file(source, target)
    print({'promoted_files': len(mapping)})


if __name__ == '__main__':
    main()
