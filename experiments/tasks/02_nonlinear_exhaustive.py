import os
import json,time,traceback
from pathlib import Path
import numpy as np
import pandas as pd

from model.osif_core import (
    ScalarMModel,fit_model,osif,exhaustive,static_if_set,newton_singleton_set,
    singleton_refit_set,exact_greedy_set,adaptive_score_greedy_path,
    directional_regret,jaccard
)

ROOT=Path(os.environ.get('OSIF_ROOT', Path(__file__).resolve().parents[2] / 'outputs')); RES=ROOT/'results'; LOG=ROOT/'logs'; CACHE=ROOT/'cache'
RES.mkdir(exist_ok=True); LOG.mkdir(exist_ok=True)
A=np.load(CACHE/'fixed_problem_arrays.npz')
RNG=np.random.default_rng(20260730)

specs={
 'logistic': [('adult_logistic','logistic'),('tsetse_logistic','logistic')],
 'poisson': [('wine_poisson','poisson')],
 'huber': [('wine_continuous','huber'),('housing_continuous','huber'),('communities_continuous','huber')],
 'pseudo_huber': [('wine_continuous','pseudo_huber'),('housing_continuous','pseudo_huber'),('communities_continuous','pseudo_huber')],
 'smooth_quantile': [('wine_continuous','smooth_quantile'),('housing_continuous','smooth_quantile'),('communities_continuous','smooth_quantile')],
 'quantile': [('wine_continuous','quantile'),('housing_continuous','quantile'),('communities_continuous','quantile')],
}

def make_model(family, rep, n=16):
    key,kind=specs[family][rep % len(specs[family])]
    xall=A[f'{key}__x'];yall=A[f'{key}__y'];oall=A[f'{key}__offset']
    for attempt in range(100):
        idx=RNG.choice(len(xall),n,replace=False)
        x=xall[idx].astype(float); y=yall[idx].astype(float); o=oall[idx].astype(float)
        if kind=='logistic' and np.unique(y).size<2: continue
        if np.std(x)<1e-6: continue
        reg={'logistic':.05,'poisson':.10,'huber':.02,'pseudo_huber':.02,
             'smooth_quantile':.02,'quantile':.02}[kind]
        delta=1.345
        smooth=.15
        m=ScalarMModel(x,y,o,kind,reg=reg,delta=delta,tau=.5,smooth=smooth)
        try:
            th=fit_model(m)
            if np.isfinite(th) and abs(th)<100: return key,idx,m,th
        except Exception: pass
    raise RuntimeError(f'could not draw valid sample for {family}')

rows=[]; problem_rows=[]
reps=40; n=16; k=4
for family in specs:
    for rep in range(reps):
        key,idx,m,theta0=make_model(family,rep,n)
        t=time.perf_counter(); ex=exhaustive(m,k,center=theta0); enum_sec=time.perf_counter()-t
        problem_rows.append({'family':family,'source':key,'rep':rep,'n':n,'k':k,'theta0':theta0,
                             'enum_seconds':enum_sec,'value_range':float(ex['max_theta']-ex['min_theta'])})
        for direction in ('max','min'):
            star=float(ex[f'{direction}_theta'])
            val_arr=ex['values']; sets=ex['sets']
            opt_tol=1e-8*(1+abs(star))
            optmask=np.abs(val_arr-star)<=opt_tol
            optsets=[tuple(sets[i]) for i in np.flatnonzero(optmask)]
            optset_lookup=set(optsets)
            methods={}
            runtimes={}
            try:
                t=time.perf_counter(); oo=osif(m,k,direction,center=theta0); runtimes['OSIF']=time.perf_counter()-t
                methods['OSIF']=oo.deleted
            except Exception:
                print('OSIF ERROR',family,rep,direction,traceback.format_exc(),flush=True); raise
            t=time.perf_counter(); methods['Static-IF']=static_if_set(m,theta0,k,direction); runtimes['Static-IF']=time.perf_counter()-t
            t=time.perf_counter(); methods['One-step Newton']=newton_singleton_set(m,theta0,k,direction); runtimes['One-step Newton']=time.perf_counter()-t
            t=time.perf_counter(); methods['Singleton refit']=singleton_refit_set(m,theta0,k,direction); runtimes['Singleton refit']=time.perf_counter()-t
            t=time.perf_counter(); methods['Exact greedy']=exact_greedy_set(m,theta0,k,direction); runtimes['Exact greedy']=time.perf_counter()-t
            t=time.perf_counter(); gsets,gvals=adaptive_score_greedy_path(m,k,direction); methods['Adaptive-score greedy']=gsets[-1]; runtimes['Adaptive-score greedy']=time.perf_counter()-t
            for method,S in methods.items():
                t=time.perf_counter(); cand=fit_model(m,S,center=theta0); refit_sec=time.perf_counter()-t
                st=tuple(sorted(map(int,S)))
                best_j=max(jaccard(st,z) for z in optsets) if optsets else np.nan
                rows.append({
                    'family':family,'source':key,'rep':rep,'direction':direction,'method':method,
                    'n':n,'k':k,'theta0':theta0,'theta_star':star,'theta_candidate':cand,
                    'theta_abs_error':abs(cand-star),'regret':directional_regret(star,cand,theta0,direction),
                    'optimal_value':int(abs(cand-star)<=opt_tol),
                    'optimal_set_member':int(st in optset_lookup),
                    'best_optimal_jaccard':best_j,'optimal_set_multiplicity':len(optsets),
                    'selection_seconds':runtimes[method],'candidate_refit_seconds':refit_sec,
                    'enum_seconds':enum_sec,
                })
        print('DONE',family,rep,'enum',round(enum_sec,3),flush=True)

raw=pd.DataFrame(rows); raw.to_csv(RES/'nonlinear_exhaustive_raw.csv',index=False)
pd.DataFrame(problem_rows).to_csv(RES/'nonlinear_exhaustive_problems.csv',index=False)
summary=(raw.groupby(['family','direction','method'],as_index=False)
         .agg(cases=('regret','size'),mean_regret=('regret','mean'),median_regret=('regret','median'),
              p95_regret=('regret',lambda x:float(np.quantile(x,.95))),max_regret=('regret','max'),
              exact_value_rate=('optimal_value','mean'),optimal_set_rate=('optimal_set_member','mean'),
              mean_best_jaccard=('best_optimal_jaccard','mean'),median_selection_seconds=('selection_seconds','median')))
summary.to_csv(RES/'nonlinear_exhaustive_summary.csv',index=False)

overall=(raw.groupby('method',as_index=False)
         .agg(cases=('regret','size'),mean_regret=('regret','mean'),p95_regret=('regret',lambda x:float(np.quantile(x,.95))),
              max_regret=('regret','max'),exact_value_rate=('optimal_value','mean'),
              optimal_set_rate=('optimal_set_member','mean'),mean_best_jaccard=('best_optimal_jaccard','mean')))
overall.to_csv(RES/'nonlinear_exhaustive_overall.csv',index=False)
osifrow=overall[overall.method=='OSIF'].iloc[0]
checks={
 'problems':len(problem_rows),'directional_cases':len(problem_rows)*2,'method_evaluations':len(raw),
 'osif_exact_value_rate':float(osifrow.exact_value_rate),'osif_max_regret':float(osifrow.max_regret),
 'osif_mean_best_jaccard':float(osifrow.mean_best_jaccard),
 'quantile_naive_issue_addressed':'one-sided active-set certification used',
 'baseline_exact_rates':{r.method:float(r.exact_value_rate) for _,r in overall[overall.method!='OSIF'].iterrows()},
}
(RES/'02_nonlinear_summary.json').write_text(json.dumps(checks,indent=2))
print('\nOVERALL\n',overall.to_string(index=False));print(json.dumps(checks,indent=2))
