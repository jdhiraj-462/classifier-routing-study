from pathlib import Path
import numpy as np,pandas as pd,json
from state_stress import cache_root
R=Path(__file__).resolve().parent.parent;O=R/'Results/Cost_and_Comparisons'
d=pd.read_csv(O/'cost_extension.csv');count=0;worst=0
for (ds,seed),g in d.groupby(['dataset','seed']):
 a=np.load(cache_root(ds)/f'predictions_{ds}_heterogeneous_{seed:02}.npz');z=np.load(O/f'cost_events_{ds}_{seed:02}.npz');n=len(a['y_test'])
 for row in g.itertuples():
  ci=0 if row.charge==0 else 1;pre=f'{row.regime}_{row.delay}_{ci}_{row.method}_';assigned=z[pre+'assigned'];status=z[pre+'status'];lat=z[pre+'latency'];assert np.isin(assigned,[0,1]).all() and (assigned.sum(1)<=1).all();assert np.array_equal(status>0,assigned.astype(bool));assert np.isin(status,range(6)).all()
  for i in range(0,n,64):
   q=assigned[i:i+64];assert q.sum()<=int(.4*len(q)) and (q.sum(0)<=int(.25*len(q))).all()
  pred=a['local_predictions'].copy();ii,jj=np.nonzero(status==1);pred[ii]=a['expert_predictions'][ii,jj]
  vals=dict(accuracy=(pred==a['y_test']).mean(),attempt_rate=assigned.sum()/n,success_rate=(status==1).sum()/n,unready_reject_rate=(status==2).sum()/n,capacity_reject_rate=(status==3).sum()/n,timeout_rate=(status==4).sum()/n,execution_fail_rate=(status==5).sum()/n,mean_response_ms=lat.mean(),p95_response_ms=np.quantile(lat,.95));vals['utility']=vals['accuracy']-row.charge*vals['attempt_rate']-row.penalty*(vals['attempt_rate']-vals['success_rate'])
  for k,v in vals.items():
   delta=abs(v-getattr(row,k));worst=max(worst,delta);assert delta<1e-10,(row,k,v)
  count+=1
assert count==5120
(O/'event_audit.json').write_text(json.dumps(dict(status='passed',new_rows_reconstructed=count,maximum_absolute_error=worst,budget_capacity_assignment_checks=True,source='saved sixth-stage assigned/status/latency arrays and declared classifier labels',independent_researcher=False),indent=2));print('Event audit passed',count,worst)
