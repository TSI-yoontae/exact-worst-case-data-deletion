import os
from pathlib import Path
import numpy as np, pandas as pd
from model.osif_core import ScalarMModel, fit_model, osif
out=Path(os.environ.get('OSIF_ROOT', str(Path(__file__).resolve().parents[2] / 'outputs'))) / 'results' / 'stress_full' / 'critical_transition_unregularized.csv'
rng=np.random.default_rng(7302026); n=400; flips=20
x=rng.normal(size=n); x[np.abs(x)<.08]+=np.sign(x[np.abs(x)<.08]+1e-12)*.08
y=(x>0).astype(float); flip_idx=rng.choice(n,size=flips,replace=False); y[flip_idx]=1-y[flip_idx]
model=ScalarMModel(x,y,np.zeros(n),'logistic',reg=0.0); theta0=fit_model(model)
rows=[]
for k in range(0,29):
    try:
        r=osif(model,k,'max',center=theta0)
        rows.append({'n':n,'flips':flips,'critical_k':flips,'critical_alpha':flips/n,'k':k,'alpha':k/n,'theta':r.theta,'finite_equilibrium':True,'curvature':r.curvature,'susceptibility':(n-k)/r.curvature,'margin':r.margin,'deleted_counterexamples':len(set(map(int,r.deleted))&set(map(int,flip_idx)))})
    except RuntimeError as e:
        rows.append({'n':n,'flips':flips,'critical_k':flips,'critical_alpha':flips/n,'k':k,'alpha':k/n,'theta':np.inf,'finite_equilibrium':False,'curvature':0.0,'susceptibility':np.inf,'margin':np.nan,'deleted_counterexamples':min(k,flips),'error':str(e)})
pd.DataFrame(rows).to_csv(out,index=False)
print(pd.DataFrame(rows).tail(12).to_string(index=False))
