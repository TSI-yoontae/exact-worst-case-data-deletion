import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from scipy.special import expit

from model.osif_core import ScalarMModel, adaptive_score_greedy_path, fit_model, solve_score_root


def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / 1024**2


def make_logistic(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    eta = 1.25 * x
    y = (rng.random(n) < expit(eta)).astype(float)
    del eta
    offset = np.zeros(n, dtype=float)
    return ScalarMModel(x, y, offset, 'logistic', reg=n * 1e-3)


def benchmark_full(model, k):
    theta0 = fit_model(model)
    evals = 0
    select_seconds = 0.0
    score_seconds = 0.0

    def f(theta):
        nonlocal evals, select_seconds, score_seconds
        evals += 1
        t = time.perf_counter(); s = model.score(theta); score_seconds += time.perf_counter() - t
        t = time.perf_counter(); idx = np.argpartition(s, model.n - k)[model.n-k:]; select_seconds += time.perf_counter() - t
        return model.reg * theta + float(np.sum(s) - np.sum(s[idx]))

    before = rss_mb(); t0 = time.perf_counter(); theta = solve_score_root(f, center=theta0, nonsmooth=False, tol=1e-9); elapsed = time.perf_counter()-t0; after = rss_mb()
    residual = f(theta)
    return {'theta0':theta0,'theta':theta,'evaluations':evals,'elapsed_seconds':elapsed,'score_seconds':score_seconds,
            'select_seconds':select_seconds,'other_seconds':max(0.0,elapsed-score_seconds-select_seconds),
            'residual':residual,'rss_before_mb':before,'rss_after_mb':after}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--max-n',type=int,default=10_000_000); args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    n_values=[10_000,30_000,100_000,300_000,1_000_000,3_000_000,10_000_000]
    n_values=[n for n in n_values if n<=args.max_n]
    rows=[]; t_all=time.perf_counter()
    for n in n_values:
        model=make_logistic(n,20260730+n); k=max(1,int(round(.01*n)))
        reps=3 if n<=1_000_000 else 1
        for rep in range(reps):
            gc.collect(); r=benchmark_full(model,k); rows.append({'benchmark':'n_scaling','n':n,'k':k,'alpha':k/n,'rep':rep,**r})
        print(f'n={n:,} done; rss={rss_mb():.1f} MB',flush=True)
        del model; gc.collect()


    n=min(1_000_000,args.max_n)
    if n>=10_000:
        model=make_logistic(n,20260730+77)
        for alpha in [0.001,0.01,0.1,0.3]:
            k=max(1,int(round(alpha*n)))
            for rep in range(2):
                r=benchmark_full(model,k); rows.append({'benchmark':'k_scaling','n':n,'k':k,'alpha':k/n,'rep':rep,**r})
        del model; gc.collect()

    df=pd.DataFrame(rows); df.to_csv(args.out/'scalability_raw.csv',index=False)
    summ=(df.groupby(['benchmark','n','k','alpha']).agg(reps=('rep','size'),median_seconds=('elapsed_seconds','median'),
            median_evaluations=('evaluations','median'),median_score_seconds=('score_seconds','median'),median_select_seconds=('select_seconds','median'),
            max_rss_mb=('rss_after_mb','max'),max_abs_residual=('residual',lambda x:np.max(np.abs(x)))).reset_index())
    summ.to_csv(args.out/'scalability_summary.csv',index=False)
    g=summ[summ.benchmark=='n_scaling']
    slope=float(np.polyfit(np.log(g.n),np.log(g.median_seconds),1)[0]) if len(g)>=2 else None


    grows=[]
    for n in [1_000,3_000,10_000,30_000,100_000]:
        if n>args.max_n: continue
        model=make_logistic(n,20260801+n); K=min(100,max(10,int(.01*n)))
        t=time.perf_counter(); _,vals=adaptive_score_greedy_path(model,K,'max',tol=1e-9); elapsed=time.perf_counter()-t
        grows.append({'n':n,'K':K,'elapsed_seconds':elapsed,'seconds_per_deletion':elapsed/K,'last_theta':float(vals[-1])})
        del model; gc.collect()
        print(f'greedy n={n:,}, K={K} done',flush=True)
    gd=pd.DataFrame(grows); gd.to_csv(args.out/'greedy_scalability.csv',index=False)
    gslope=float(np.polyfit(np.log(gd.n),np.log(gd.elapsed_seconds),1)[0]) if len(gd)>=2 else None
    meta={'max_n':max(n_values),'n_scaling_slope':slope,'greedy_n_slope':gslope,'rows':len(df),'elapsed_seconds':time.perf_counter()-t_all}
    (args.out/'scalability_meta.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
