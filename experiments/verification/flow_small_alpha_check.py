from pathlib import Path
import argparse
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument('--code-root', type=Path, required=True)
parser.add_argument('--data-root', type=Path)
parser.add_argument('--fixed-inputs', type=Path)
parser.add_argument('--output-dir', type=Path, required=True)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
if args.data_root is not None:
    os.environ['FINDING_MIS_DATA'] = str(args.data_root.resolve())
os.environ['OSIF_ROOT'] = str((args.output_dir / 'flow_work').resolve())
sys.path.insert(0, str(args.code_root.resolve()))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from model.osif_core import ScalarMModel, fit_model, osif

cache_path = args.output_dir / 'flow_fixed_arrays.npz'
if args.fixed_inputs is not None:
    arrays = np.load(args.fixed_inputs, allow_pickle=False)
elif cache_path.exists():
    arrays = np.load(cache_path, allow_pickle=False)
else:
    if args.data_root is None:
        parser.error("--fixed-inputs or --data-root is required")
    from data_provider.nuisance_utils import crossfit_fixed_problem
    from data_provider.data_utils import read_wine, read_housing, read_tsetse
    wine = read_wine()
    housing = read_housing()
    tsetse = read_tsetse()
    problems = {
        'tsetse_logistic': crossfit_fixed_problem(
            'Tsetse plow / TSI', tsetse, 'plow', 'TSI',
            ['prop_tropics','meantemp','meanrh','itx','malaria_index','coast','river','lon','abslat','meanalt','SI'],
            (), 'binary', 'gaussian'),
        'wine_poisson': crossfit_fixed_problem(
            'Wine sulfur count / alcohol', wine, 'total sulfur dioxide', 'alcohol',
            [c for c in wine.columns if c not in ['total sulfur dioxide','alcohol']],
            (), 'poisson', 'gaussian'),
        'wine_continuous': crossfit_fixed_problem(
            'Wine quality / alcohol', wine, 'quality', 'alcohol',
            [c for c in wine.columns if c not in ['quality','alcohol']],
            (), 'gaussian', 'gaussian'),
        'housing_continuous': crossfit_fixed_problem(
            'Housing value / income', housing, 'median_house_value', 'median_income',
            ['longitude','latitude','housing_median_age','total_rooms','total_bedrooms','population','households'],
            ['ocean_proximity'], 'gaussian', 'gaussian'),
    }
    arrays = {}
    for name, problem in problems.items():
        for field in ['x', 'y', 'offset']:
            arrays[f'{name}__{field}'] = getattr(problem, field)
    np.savez_compressed(cache_path, **arrays)

models = []
for dataset, key, kind in [('tsetse','tsetse_logistic','logistic'), ('wine_poisson','wine_poisson','poisson')]:
    x, y, offset = [arrays[f'{key}__{f}'].astype(float) for f in ['x','y','offset']]
    base = ScalarMModel(x, y, offset, kind, reg=0.)
    theta = fit_model(base)
    curvature = float(np.sum(base.curvature(theta)))
    reg = (1e-4 if kind == 'logistic' else 1e-6) * curvature
    models.append((dataset, kind, ScalarMModel(x, y, offset, kind, reg=max(reg, 1e-10))))
for dataset, key, kind in [('wine','wine_continuous','pseudo_huber'), ('housing','housing_continuous','ols')]:
    x, y, offset = [arrays[f'{key}__{f}'].astype(float) for f in ['x','y','offset']]
    reg = 1e-4 * np.sum(x*x)
    if kind == 'pseudo_huber':
        theta = fit_model(ScalarMModel(x,y,offset,'ols'))
        residual = y-(offset+x*theta)
        scale = max(1e-3, 1.4826*np.median(np.abs(residual-np.median(residual))))
        model = ScalarMModel(x,y,offset,kind,reg=reg,delta=1.345*scale)
    else:
        model = ScalarMModel(x,y,offset,kind,reg=reg)
    models.append((dataset,kind,model))

rows = []
for dataset, kind, model in models:
    limit = min(200, int(.2*model.n))
    for direction in ['max','min']:
        center = fit_model(model)
        path = []
        for k in range(limit+1):
            result = osif(model,k,direction,center=center,tol=1e-10,deterministic_set=True)
            center = result.theta
            path.append(result)
        for k, (before, after) in enumerate(zip(path[:-1],path[1:])):
            scores = model.score(before.theta)
            keep = np.ones(model.n,dtype=bool)
            keep[before.deleted] = False
            q = float(np.max(scores[keep]) if direction == 'max' else np.min(scores[keep]))
            prediction = q/before.curvature
            observed = after.theta-before.theta
            orientation = 1 if direction == 'max' else -1
            rows.append(dict(dataset=dataset,kind=kind,direction=direction,n=model.n,k=k,alpha=k/model.n,
                             actual_increment=observed,flow_prediction=prediction,
                             oriented_actual=orientation*observed,oriented_prediction=orientation*prediction,
                             relative_error=abs(observed-prediction)/max(abs(observed),1e-10)))
        print('Completed',kind,direction,limit,flush=True)
frame = pd.DataFrame(rows)
frame.to_csv(args.output_dir/'flow_small_alpha.csv',index=False)
summary = dict(points=len(frame),spearman=float(spearmanr(frame.oriented_actual,frame.oriented_prediction).statistic),
               median_relative_error=float(frame.relative_error.median()),
               p90_relative_error=float(frame.relative_error.quantile(.9)),
               small_alpha_limit=.02,small_alpha_points=int((frame.alpha<=.02).sum()),
               small_alpha_median_relative_error=float(frame.loc[frame.alpha<=.02,'relative_error'].median()))
(args.output_dir/'flow_small_alpha_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)
