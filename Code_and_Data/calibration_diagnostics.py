from pathlib import Path
import numpy as np,pandas as pd
from service_simulation import telemetry,fit_rates,P,SPEC
R=Path(__file__).resolve().parent.parent;O=R/'Results/Internal_Validation';rows=[]
for seed in range(10):
 for ri,reg in enumerate(P['regimes']):
  for delay in P['delays']:
   ts=2000000+10000*seed+100*ri+10*delay;rate=fit_rates(telemetry(8192,ts,SPEC['regimes'][reg],delay));z=telemetry(4096,ts+1,SPEC['regimes'][reg],delay);sel=z['assigned'].astype(bool)&z['elig'];truth=z['status']==1
   for state in [0,1]:
    for j in range(3):
     mask=sel[:,j]&(z['seen'][:,j]==state);n=int(mask.sum());k=int(truth[mask,j].sum())
     for model in ['state','blind']:
      p=rate[model][state,j] if model=='state' else rate[model][j];rows.append(dict(seed=seed,regime=reg,delay=delay,provider=j,readiness=state,model=model,count=n,successes=k,prediction=p,frequency=k/n if n else np.nan,gap=p-k/n if n else np.nan,brier=((truth[mask,j]-p)**2).mean() if n else np.nan))
x=pd.DataFrame(rows);x.to_csv(O/'validation_calibration_cells.csv',index=False);out=[]
for key,g in x.groupby(['regime','delay','provider','readiness','model']):
 for m in ['frequency','gap','brier']:
  a=g[m].dropna().to_numpy();n=len(a)
  if n:
   ix=np.random.default_rng(520005).integers(n,size=(10000,n));lo,hi=np.quantile(a[ix].mean(1),[.025,.975]);mean=a.mean()
  else:mean=lo=hi=np.nan
  out.append(dict(zip(['regime','delay','provider','readiness','model'],key),metric=m,total_attempts=int(g['count'].sum()),nonempty_seeds=n,mean=mean,low=lo,high=hi))
pd.DataFrame(out).to_csv(O/'validation_calibration_intervals.csv',index=False);print('validation cells',len(x),flush=True)
