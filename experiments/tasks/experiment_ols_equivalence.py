import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from model.osif_core import ScalarMModel, dinkelbach_ols, fit_model, jaccard, osif
from data_provider.source_data import load_ols_source_problems


def synthetic_validation(reps, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for rep in range(reps):
        n = 18
        k = 3
        x = rng.normal(size=n)
        x[rng.integers(n)] *= rng.uniform(2, 5)
        y = rng.normal(size=n) + rng.uniform(-2, 2) * x
        model = ScalarMModel(x, y, np.zeros(n), 'ols', reg=0.0)
        theta0 = fit_model(model)
        vals = []
        sets = []
        xx = np.dot(x, x)
        xy = np.dot(x, y)
        for S in combinations(range(n), k):
            Sarr = np.asarray(S)
            theta = (xy - np.dot(x[Sarr], y[Sarr])) / (xx - np.dot(x[Sarr], x[Sarr]))
            vals.append(theta); sets.append(S)
        vals = np.asarray(vals)
        for direction in ('max', 'min'):
            idx = int(np.argmax(vals) if direction == 'max' else np.argmin(vals))
            theta_enum = float(vals[idx])
            set_enum = np.asarray(sets[idx])
            r_osif = osif(model, k, direction, center=theta0)
            r_dink = dinkelbach_ols(x, y, k, direction)
            rows.append({
                'rep': rep, 'direction': direction, 'theta_enum': theta_enum,
                'theta_osif': r_osif.theta, 'theta_dinkelbach': r_dink['theta'],
                'osif_enum_error': abs(r_osif.theta - theta_enum),
                'dinkelbach_enum_error': abs(r_dink['theta'] - theta_enum),
                'osif_dinkelbach_error': abs(r_osif.theta - r_dink['theta']),
                'osif_enum_jaccard': jaccard(r_osif.deleted, set_enum),
                'dinkelbach_enum_jaccard': jaccard(r_dink['deleted'], set_enum),
                'osif_dinkelbach_jaccard': jaccard(r_osif.deleted, r_dink['deleted']),
                'dinkelbach_iterations': r_dink['iterations'],
            })
    return pd.DataFrame(rows)


def source_validation():
    rows = []
    datasets = []
    for problem in load_ols_source_problems():
        name = problem['name']; x = problem['x']; y = problem['y']; n = len(x)
        model = ScalarMModel(x, y, np.zeros(n), 'ols', reg=0.0)
        theta0 = fit_model(model)
        ks = sorted(set([1, 5, 10, max(1, round(0.01*n)), max(1, round(0.05*n)), max(1, round(0.10*n))]))
        ks = [int(k) for k in ks if k < n - 2]
        datasets.append({'dataset': name, 'n': n, 'theta0': theta0, 'k_values': ' '.join(map(str, ks)),
                         'x_curvature': float(np.dot(x, x)), 'x_sd': float(np.std(x)), 'y_sd': float(np.std(y))})
        for k in ks:
            for direction in ('max', 'min'):
                t = time.perf_counter(); r_osif = osif(model, k, direction, center=theta0); tosif = time.perf_counter()-t
                t = time.perf_counter(); r_dink = dinkelbach_ols(x, y, k, direction); tdink = time.perf_counter()-t
                rows.append({
                    'dataset': name, 'n': n, 'k': k, 'alpha': k/n, 'direction': direction,
                    'theta0': theta0, 'theta_osif': r_osif.theta, 'theta_dinkelbach': r_dink['theta'],
                    'abs_value_difference': abs(r_osif.theta-r_dink['theta']),
                    'set_jaccard': jaccard(r_osif.deleted, r_dink['deleted']),
                    'same_set': set(map(int,r_osif.deleted)) == set(map(int,r_dink['deleted'])),
                    'osif_residual': abs(r_osif.residual), 'dinkelbach_iterations': r_dink['iterations'],
                    'osif_seconds': tosif, 'dinkelbach_seconds': tdink,
                    'curvature': r_osif.curvature, 'margin': r_osif.margin,
                })
        print(f'finished {name}: n={n}, {len(ks)} k values', flush=True)
    return pd.DataFrame(rows), pd.DataFrame(datasets)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--synthetic-reps',type=int,default=500); ap.add_argument('--seed',type=int,default=20260730); ap.add_argument('--out',type=Path,required=True); args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter()
    syn=synthetic_validation(args.synthetic_reps,args.seed); syn.to_csv(args.out/'ols_synthetic_equivalence.csv',index=False)
    src,ds=source_validation(); src.to_csv(args.out/'ols_source_equivalence.csv',index=False); ds.to_csv(args.out/'ols_source_datasets.csv',index=False)
    summary={
        'synthetic_reps':args.synthetic_reps,
        'synthetic_max_osif_enum_error':float(syn.osif_enum_error.max()),
        'synthetic_max_dinkelbach_enum_error':float(syn.dinkelbach_enum_error.max()),
        'synthetic_osif_exact_set_rate':float((syn.osif_enum_jaccard==1).mean()),
        'source_rows':len(src),
        'source_max_value_difference':float(src.abs_value_difference.max()),
        'source_same_set_rate':float(src.same_set.mean()),
        'source_min_set_jaccard':float(src.set_jaccard.min()),
        'source_max_osif_residual':float(src.osif_residual.max()),
        'elapsed_seconds':time.perf_counter()-t0,
    }
    (args.out/'ols_equivalence_meta.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
