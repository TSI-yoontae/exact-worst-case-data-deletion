import numpy as np
import pandas as pd

from utils.experiment_utils import ROOT, prepare_real_residualized_tasks
from model.osif import ScalarMEstimator, dinkelbach_ols, jaccard, osif_extreme, set_equal


ROOT_KW = dict(tol_theta=2e-10, tol_score=1e-9, max_iter=160)


def encode_set(values):
    return ','.join(str(int(x)) for x in np.asarray(values, dtype=np.int64))


def main(seed=20260730):
    rows = []
    tasks = prepare_real_residualized_tasks(seed)
    for task_name, task in tasks.items():
        model = ScalarMEstimator(
            x=task['x'], y=task['y'], offset=np.zeros(len(task['x'])), kind='ols'
        )
        n = model.n
        k_values = sorted(set([
            1, 2, 5, 10, max(1, round(.01 * n)),
            max(1, round(.05 * n)), max(1, round(.10 * n)),
        ]))
        k_values = [k for k in k_values if k < n - 1]
        for k in k_values:
            for direction in ('max', 'min'):
                osif = osif_extreme(model, k, direction, **ROOT_KW)
                dink = dinkelbach_ols(model, k, direction)
                rows.append({
                    'task': task_name,
                    'n': n,
                    'k': k,
                    'direction': direction,
                    'osif_theta': osif.theta,
                    'dink_theta': dink.theta,
                    'abs_diff': abs(osif.theta - dink.theta),
                    'set_equal': set_equal(osif.deleted, dink.deleted),
                    'jaccard': jaccard(osif.deleted, dink.deleted),
                    'margin': osif.margin,
                    'osif_set': encode_set(osif.deleted),
                    'dink_set': encode_set(dink.deleted),
                })
    out = pd.DataFrame(rows)
    target = ROOT / 'final_results' / 'ols_source_tie_audit.csv'
    target.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(target, index=False)
    print({'rows': len(out), 'max_abs_diff': float(out.abs_diff.max()),
           'set_match_rate': float(out.set_equal.mean())})


if __name__ == '__main__':
    main()
