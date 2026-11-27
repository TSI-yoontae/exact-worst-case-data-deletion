from itertools import combinations
from pathlib import Path
from time import perf_counter
import json
import traceback

import numpy as np
import pandas as pd

from utils.experiment_utils import ROOT, make_synthetic_model, prepare_real_residualized_tasks
from model.osif import (
    ScalarMEstimator, adaptive_greedy_baseline_fast, dinkelbach_ols,
    evaluate_deleted_set, exhaustive_extreme, exhaustive_extreme_vectorized,
    enumerate_subset_roots_vectorized, fit_scalar, jaccard,
    local_fractional_baseline, osif_extreme, relative_regret,
    set_equal, static_score_baseline_fast,
)

RESULTS = ROOT / 'results'
LOGS = ROOT / 'logs'
RESULTS.mkdir(exist_ok=True)
LOGS.mkdir(exist_ok=True)

ROOT_KW = dict(tol_theta=2e-10, tol_score=1e-9, max_iter=160)


def run_ols_equivalence(seed = 20260730):
    rng = np.random.default_rng(seed)
    rows = []

    for rep in range(120):
        regime = ['regular','heavy_tail','high_leverage','small_margin'][rep % 4]
        model = make_synthetic_model('ols', rng, n=14, regime=regime)
        k = 1 + (rep % 4)
        for direction in ('max','min'):
            osif = osif_extreme(model, k, direction, **ROOT_KW)
            dink = dinkelbach_ols(model, k, direction)
            enum = exhaustive_extreme(model, k, direction, max_combinations=5000, **ROOT_KW)
            rows.append({
                'source':'synthetic','task':regime,'rep':rep,'n':model.n,'k':k,
                'direction':direction,'osif_theta':osif.theta,'dinkelbach_theta':dink.theta,
                'enumeration_theta':enum.theta,
                'osif_vs_dink_abs':abs(osif.theta-dink.theta),
                'osif_vs_enum_abs':abs(osif.theta-enum.theta),
                'osif_dink_set_equal':set_equal(osif.deleted,dink.deleted),
                'osif_enum_set_equal':set_equal(osif.deleted,enum.deleted),
                'osif_runtime_s':osif.runtime_s,'dinkelbach_runtime_s':dink.runtime_s,
                'enum_runtime_s':enum.runtime_s,'status':osif.status,
            })

    tasks = prepare_real_residualized_tasks(seed)
    for task_name, task in tasks.items():
        model = ScalarMEstimator(x=task['x'], y=task['y'], offset=np.zeros(len(task['x'])), kind='ols')
        n = model.n
        k_values = sorted(set([1,2,5,10,max(1,round(.01*n)),max(1,round(.05*n)),max(1,round(.10*n))]))
        k_values = [k for k in k_values if k < n-1]
        for k in k_values:
            for direction in ('max','min'):
                osif = osif_extreme(model,k,direction,**ROOT_KW)
                dink = dinkelbach_ols(model,k,direction)
                rows.append({
                    'source':'source_data','task':task_name,'rep':-1,'n':n,'k':k,
                    'direction':direction,'osif_theta':osif.theta,'dinkelbach_theta':dink.theta,
                    'enumeration_theta':np.nan,
                    'osif_vs_dink_abs':abs(osif.theta-dink.theta),
                    'osif_vs_enum_abs':np.nan,
                    'osif_dink_set_equal':set_equal(osif.deleted,dink.deleted),
                    'osif_enum_set_equal':np.nan,
                    'osif_runtime_s':osif.runtime_s,'dinkelbach_runtime_s':dink.runtime_s,
                    'enum_runtime_s':np.nan,'status':osif.status,
                })
    return pd.DataFrame(rows)


def run_nonlinear_exhaustive(seed = 20260731, reps = 24):
    rng = np.random.default_rng(seed)
    rows=[]
    kinds=['logistic','poisson','huber','pseudo_huber','quantile']
    regimes=['regular','heavy_tail','low_curvature','small_margin']
    case=0
    for kind in kinds:
        for regime in regimes:

            for rep in range(reps):
                model=make_synthetic_model(kind,rng,n=14,regime=regime)
                k=3
                full=fit_scalar(model,**ROOT_KW)
                for direction in ('max','min'):
                    t0=perf_counter()
                    osif=osif_extreme(model,k,direction,theta0=full.theta,**ROOT_KW)
                    enum=exhaustive_extreme_vectorized(model,k,direction,tol_theta=ROOT_KW['tol_theta'],max_iter=100)
                    cand=evaluate_deleted_set(model,osif.deleted,theta0=full.theta,**ROOT_KW)
                    rows.append({
                        'case':case,'kind':kind,'regime':regime,'rep':rep,'n':model.n,'k':k,
                        'direction':direction,'full_theta':full.theta,'osif_theta':osif.theta,
                        'candidate_refit_theta':cand.theta,'enumeration_theta':enum.theta,
                        'value_abs_error':abs(osif.theta-enum.theta),
                        'candidate_abs_error':abs(cand.theta-enum.theta),
                        'set_equal_first_enum':set_equal(osif.deleted,enum.deleted),
                        'jaccard_first_enum':jaccard(osif.deleted,enum.deleted),
                        'osif_runtime_s':osif.runtime_s,'enum_runtime_s':enum.runtime_s,
                        'curvature':osif.curvature,'margin':osif.margin,
                        'osif_status':osif.status,
                    })
                case+=1
                if case % 40 == 0:
                    print(f'[exhaustive] completed {case}/{len(kinds)*len(regimes)*reps} model instances',flush=True)
    return pd.DataFrame(rows)


def quantile_tie_audit(seed = 20260732, cases = 32):
    rng=np.random.default_rng(seed)
    rows=[]
    for case in range(cases):
        regime=['regular','heavy_tail','small_margin','high_leverage'][case%4]
        model=make_synthetic_model('quantile',rng,n=14,regime=regime)
        full=fit_scalar(model,**ROOT_KW)
        for direction in ('max','min'):
            osif=osif_extreme(model,3,direction,theta0=full.theta,**ROOT_KW)
            sets, vals = enumerate_subset_roots_vectorized(model,3,tol_theta=ROOT_KW['tol_theta'],max_iter=100)
            best=vals.max() if direction=='max' else vals.min()
            opt=np.flatnonzero(np.isclose(vals,best,rtol=0,atol=5e-9))
            best_j=max(jaccard(osif.deleted,sets[i]) for i in opt)
            rows.append({
                'case':case,'regime':regime,'direction':direction,'oracle_theta':best,
                'osif_theta':osif.theta,'abs_error':abs(osif.theta-best),
                'optimal_set_count':len(opt),'best_jaccard_to_optimal_family':best_j,
                'first_optimal_set_equal':set_equal(osif.deleted,sets[opt[0]]),
                'margin':osif.margin,
            })
    return pd.DataFrame(rows)


def run_baselines(seed = 20260733, reps = 14):
    rng=np.random.default_rng(seed)
    rows=[]
    kinds=['ols','logistic','poisson','huber','pseudo_huber','quantile']
    regimes=['regular','heavy_tail','low_curvature','small_margin','high_leverage']
    total=len(kinds)*len(regimes)*reps
    instance=0
    for kind in kinds:
        for regime in regimes:
            for rep in range(reps):
                model=make_synthetic_model(kind,rng,n=50,regime=regime)
                k=5
                full=fit_scalar(model,**ROOT_KW)
                for direction in ('max','min'):
                    oracle=osif_extreme(model,k,direction,theta0=full.theta,**ROOT_KW)
                    methods=[
                        static_score_baseline_fast(model,k,direction,exact_singletons=False,**ROOT_KW),
                        static_score_baseline_fast(model,k,direction,exact_singletons=True,**ROOT_KW),
                        local_fractional_baseline(model,k,direction,**ROOT_KW),
                        adaptive_greedy_baseline_fast(model,k,direction,**ROOT_KW),
                    ]
                    for cand in methods:
                        rows.append({
                            'instance':instance,'kind':kind,'regime':regime,'rep':rep,
                            'n':model.n,'k':k,'direction':direction,'method':cand.method,
                            'full_theta':full.theta,'oracle_theta':oracle.theta,
                            'candidate_theta':cand.theta,
                            'relative_regret':relative_regret(full.theta,oracle.theta,cand.theta,direction),
                            'jaccard':jaccard(oracle.deleted,cand.deleted),
                            'set_equal':set_equal(oracle.deleted,cand.deleted),
                            'oracle_curvature':oracle.curvature,'oracle_margin':oracle.margin,
                            'oracle_runtime_s':oracle.runtime_s,'candidate_runtime_s':cand.runtime_s,
                            'candidate_status':cand.status,'oracle_status':oracle.status,
                        })
                instance+=1
                if instance%25==0:
                    print(f'[baselines] completed {instance}/{total} model instances',flush=True)
    return pd.DataFrame(rows)


def main():
    manifest={}
    t=perf_counter()
    print('Running OLS equivalence...',flush=True)
    df=run_ols_equivalence(); path=RESULTS/'ols_equivalence.csv';df.to_csv(path,index=False)
    manifest['ols_equivalence']={'rows':len(df),'seconds':perf_counter()-t}
    print(manifest['ols_equivalence'],flush=True)

    t=perf_counter();print('Running nonlinear exhaustive validation...',flush=True)
    df=run_nonlinear_exhaustive();path=RESULTS/'nonlinear_exhaustive.csv';df.to_csv(path,index=False)
    manifest['nonlinear_exhaustive']={'rows':len(df),'seconds':perf_counter()-t}
    print(manifest['nonlinear_exhaustive'],flush=True)

    t=perf_counter();print('Running quantile tie audit...',flush=True)
    df=quantile_tie_audit();path=RESULTS/'quantile_tie_audit.csv';df.to_csv(path,index=False)
    manifest['quantile_tie_audit']={'rows':len(df),'seconds':perf_counter()-t}
    print(manifest['quantile_tie_audit'],flush=True)

    t=perf_counter();print('Running approximation baselines...',flush=True)
    df=run_baselines();path=RESULTS/'baseline_benchmark.csv';df.to_csv(path,index=False)
    manifest['baseline_benchmark']={'rows':len(df),'seconds':perf_counter()-t}
    print(manifest['baseline_benchmark'],flush=True)
    (RESULTS/'exactness_manifest.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':
    try:
        main()
    except Exception:
        (LOGS/'exactness_error.log').write_text(traceback.format_exc())
        raise
