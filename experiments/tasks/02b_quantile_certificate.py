import os
import numpy as np,pandas as pd
from model.osif_core import ScalarMModel,fit_model,osif,exhaustive,_select_indices
A=np.load(str(Path(os.environ.get('OSIF_ROOT', Path(__file__).resolve().parents[2] / 'outputs'))) + '/cache/fixed_problem_arrays.npz');rng=np.random.default_rng(20260799);rows=[]
keys=['wine_continuous','housing_continuous','communities_continuous']
for rep in range(100):
 key=keys[rep%3];xall=A[key+'__x'];yall=A[key+'__y'];oall=A[key+'__offset'];idx=rng.choice(len(xall),16,False)
 m=ScalarMModel(xall[idx],yall[idx],oall[idx],'quantile',reg=.02,tau=.5);t0=fit_model(m);ex=exhaustive(m,4,center=t0)
 for d in ['max','min']:
  star=ex[d+'_theta'];cert=osif(m,4,d,center=t0);s=m.score(cert.theta)
  naive=np.sort(_select_indices(s,4,largest=(d=='max'),deterministic=True));nv=fit_model(m,naive,center=cert.theta)
  cv=fit_model(m,cert.deleted,center=cert.theta);tol=1e-8*(1+abs(star))
  rows.append({'rep':rep,'source':key,'direction':d,'theta_star':star,'naive_theta':nv,'certified_theta':cv,
               'naive_exact':int(abs(nv-star)<=tol),'certified_exact':int(abs(cv-star)<=tol),
               'naive_abs_error':abs(nv-star),'certified_abs_error':abs(cv-star)})
df=pd.DataFrame(rows);df.to_csv(str(Path(os.environ.get('OSIF_ROOT', Path(__file__).resolve().parents[2] / 'outputs'))) + '/results/quantile_certificate_audit.csv',index=False)
print(df.groupby('direction').agg(cases=('rep','size'),naive_exact=('naive_exact','mean'),cert=('certified_exact','mean'),naive_max=('naive_abs_error','max'),certmax=('certified_abs_error','max')).to_string())
