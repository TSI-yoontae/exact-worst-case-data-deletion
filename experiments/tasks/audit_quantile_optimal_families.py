import os
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.tasks.experiment_exact_validation import make_problem
from model.osif_core import fit_model, jaccard

base=Path(os.environ.get('OSIF_ROOT', str(Path(__file__).resolve().parents[2] / 'outputs'))) / 'results' / 'exact_validation_full_combined'
raw=pd.read_csv(base/'exact_validation_raw.csv')
q=raw[(raw.kind=='quantile')&(raw.method=='OSIF')].copy()
rows=[]
for rep, seed in q[['rep','seed']].drop_duplicates().sort_values('rep').itertuples(index=False):
    model=make_problem('quantile',np.random.default_rng(int(seed)),n=16)
    theta0=fit_model(model)
    vals=[]; sets=[]
    for comb in itertools.combinations(range(model.n),3):
        a=np.asarray(comb,dtype=int)
        vals.append(fit_model(model,a,center=theta0)); sets.append(a)
    vals=np.asarray(vals)
    for direction in ('max','min'):
        qr=q[(q.rep==rep)&(q.direction==direction)].iloc[0]
        target=vals.max() if direction=='max' else vals.min()
        tol=2e-8*(1+abs(target))
        mask=np.abs(vals-target)<=tol
        osset=np.fromstring(str(qr.deleted),sep=' ',dtype=int)
        opts=[sets[i] for i in np.flatnonzero(mask)]
        best=max(jaccard(osset,s) for s in opts)
        rows.append(dict(rep=int(rep),seed=int(seed),direction=direction,theta_star=target,osif_theta=float(qr.theta),abs_error=abs(float(qr.theta)-target),optimal_set_count=int(mask.sum()),osif_in_optimal_family=bool(best==1.0),best_jaccard_to_optimal_family=float(best),first_optimal_set_equal=bool(set(osset)==set(opts[0]))))
out=pd.DataFrame(rows)
out.to_csv(base/'quantile_optimal_family_audit.csv',index=False)
print(out.groupby('direction').agg(cases=('rep','size'),value_max_error=('abs_error','max'),all_in_family=('osif_in_optimal_family','all'),median_optimal_sets=('optimal_set_count','median'),mean_optimal_sets=('optimal_set_count','mean'),max_optimal_sets=('optimal_set_count','max'),first_set_match_rate=('first_optimal_set_equal','mean')).to_string())
