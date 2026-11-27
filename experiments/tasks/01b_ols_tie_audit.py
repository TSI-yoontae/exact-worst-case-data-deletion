import os
from pathlib import Path
import numpy as np,pandas as pd
from data_provider.data_utils import source_residual_datasets,standardize_xy
from model.osif_core import ScalarMModel,fit_model,osif,exhaustive,dinkelbach_ols,jaccard
RNG=np.random.default_rng(20260730);rows=[]
for key,d in source_residual_datasets().items():
 xall,yall,_,_=standardize_xy(d.x,d.y);nall=len(xall);nsub=min(16,nall);reps=8 if nall>=16 else 1
 for rep in range(reps):
  idx=RNG.choice(nall,nsub,replace=False);x=xall[idx];y=yall[idx]
  if np.dot(x,x)<1e-10:continue
  m=ScalarMModel(x,y,np.zeros(nsub),'ols');t0=fit_model(m);k=min(4,nsub-2);ex=exhaustive(m,k,center=t0)
  for direction in ['max','min']:
   star=ex[direction+'_theta'];tol=1e-9*(1+abs(star));opt=np.flatnonzero(np.abs(ex['values']-star)<=tol)
   opts={tuple(ex['sets'][i]) for i in opt};oo=osif(m,k,direction,center=t0);q=dinkelbach_ols(x,y,k,direction)
   rows.append({'dataset':key,'rep':rep,'direction':direction,'optimal_set_count':len(opt),
                'osif_optimal_member':int(tuple(oo.deleted) in opts),'dinkelbach_optimal_member':int(tuple(q['deleted']) in opts),
                'first_set_jaccard':jaccard(oo.deleted,ex[direction+'_set']),'theta_error':abs(oo.theta-star)})
df=pd.DataFrame(rows);df.to_csv(str(Path(os.environ.get('OSIF_ROOT', Path(__file__).resolve().parents[2] / 'outputs'))) + '/results/ols_tie_audit.csv',index=False)
print(df.groupby(df.first_set_jaccard<1).agg(cases=('dataset','size'),mean_mult=('optimal_set_count','mean'),osif_member=('osif_optimal_member','mean'),maxerr=('theta_error','max')).to_string())
