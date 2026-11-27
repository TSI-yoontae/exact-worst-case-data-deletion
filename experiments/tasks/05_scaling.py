import os
import gc,json,math,resource,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit

from model.osif_core import ScalarMModel,fit_model,osif,solve_score_root,adaptive_score_greedy_path
ROOT=Path(os.environ.get('OSIF_ROOT', Path(__file__).resolve().parents[2] / 'outputs'));RES=ROOT/'results';LOG=ROOT/'logs'
RES.mkdir(exist_ok=True);LOG.mkdir(exist_ok=True)
RNG=np.random.default_rng(20260730)

def make_data(n):
 x=RNG.normal(size=n).astype(np.float64)
 p=expit(.5*x)
 y=(RNG.random(n)<p).astype(np.float64)
 o=np.zeros(n,dtype=np.float64)
 return x,y,o

def envelope_value(x,y,theta,k,reg):
 s=x*(expit(x*theta)-y)
 if k:
  idx=np.argpartition(s,len(s)-k)[len(s)-k:]
  return reg*theta+float(np.sum(s)-np.sum(s[idx]))
 return reg*theta+float(np.sum(s))

def counted_root(x,y,k,reg,tol=1e-7):
 count=0
 def f(th):
  nonlocal count
  count+=1
  return envelope_value(x,y,th,k,reg)
 t=time.perf_counter();th=solve_score_root(f,center=.5,nonsmooth=False,tol=tol);sec=time.perf_counter()-t
 return th,count,sec

rows=[]
sizes=[10_000,100_000,1_000_000,5_000_000,10_000_000]
for n in sizes:
 x,y,o=make_data(n);reg=.001*n
 for alpha in [.001,.10,.40]:
  k=max(1,int(alpha*n))

  envelope_value(x,y,.5,k,reg)
  times=[]
  for rep in range(3):
   t=time.perf_counter();v=envelope_value(x,y,.5,k,reg);times.append(time.perf_counter()-t)
  rows.append({'benchmark':'envelope_eval','n':n,'alpha':alpha,'k':k,'replicate_times_json':json.dumps(times),
               'seconds_median':float(np.median(times)),'seconds_min':float(np.min(times)),'value':v,
               'maxrss_mb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024})
  print('EVAL',n,alpha,np.median(times),flush=True)

 k=int(.10*n);th,neval,sec=counted_root(x,y,k,reg)
 rows.append({'benchmark':'full_root','n':n,'alpha':.10,'k':k,'seconds_median':sec,'seconds_min':sec,
              'theta':th,'function_evaluations':neval,'maxrss_mb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024})
 print('ROOT',n,sec,neval,th,flush=True)
 del x,y,o;gc.collect()


for n in [10_000,100_000,1_000_000]:
 x,y,o=make_data(n);m=ScalarMModel(x,y,o,'logistic',reg=.001*n);t0=fit_model(m,tol=1e-8)
 for alpha in [.001,.10,.40]:
  k=max(1,int(alpha*n));t=time.perf_counter();oo=osif(m,k,'max',center=t0,tol=1e-7,deterministic_set=False);sec=time.perf_counter()-t
  rows.append({'benchmark':'full_osif_result','n':n,'alpha':alpha,'k':k,'seconds_median':sec,'seconds_min':sec,
               'theta':oo.theta,'residual':oo.residual,'maxrss_mb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024})
  print('OSIF',n,alpha,sec,flush=True)
 del x,y,o,m;gc.collect()


greedy_rows=[]
for n in [10_000,100_000]:
 x,y,o=make_data(n);m=ScalarMModel(x,y,o,'logistic',reg=.001*n)
 for K in [10,30,100]:
  t=time.perf_counter();sets,vals=adaptive_score_greedy_path(m,K,'max',tol=1e-7);sec=time.perf_counter()-t
  greedy_rows.append({'n':n,'K':K,'seconds':sec,'seconds_per_deletion':sec/K,'theta_final':vals[-1],
                      'maxrss_mb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024})
  print('GREEDY',n,K,sec,flush=True)
 del x,y,o,m;gc.collect()

rdf=pd.DataFrame(rows);rdf.to_csv(RES/'scaling_benchmarks.csv',index=False)
gdf=pd.DataFrame(greedy_rows);gdf.to_csv(RES/'scaling_greedy.csv',index=False)

slopes=[]
for (bench,alpha),g in rdf.groupby(['benchmark','alpha'],dropna=False):
 if len(g)>=3:
  z=g.groupby('n',as_index=False).seconds_median.median()
  slope,intercept=np.polyfit(np.log(z.n),np.log(z.seconds_median),1)
  slopes.append({'benchmark':bench,'alpha':alpha,'points':len(z),'loglog_slope':slope,'intercept':intercept})
pd.DataFrame(slopes).to_csv(RES/'scaling_slopes.csv',index=False)
summary={'max_n':int(rdf.n.max()),'max_rss_mb':float(rdf.maxrss_mb.max()),'slopes':slopes,
         'root_function_evaluations':rdf[rdf.benchmark=='full_root'].function_evaluations.dropna().astype(int).tolist(),
         'greedy_time_ratio_K100_vs_K10':{str(n):float(gdf[(gdf.n==n)&(gdf.K==100)].seconds.iloc[0]/gdf[(gdf.n==n)&(gdf.K==10)].seconds.iloc[0]) for n in [10000,100000]}}
(RES/'05_scaling_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
