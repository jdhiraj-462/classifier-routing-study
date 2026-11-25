from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd,json,time
from threadpoolctl import threadpool_limits
from service_simulation import run_policy
from state_stress import cache_root,potential,SPEC
R=Path(__file__).resolve().parent.parent;O=R/'Results/Cost_and_Comparisons';DS=['digits','synthetic','dry_bean','wdbc'];REG=['reference','persistent','rapid','overload'];METHOD=['local','gain_blind','gain_pruned','completion_blind','completion_state','completion_gate','completion_mean','completion_shuffled'];COST=[(0,.05),(.01,0)]
def work(key):
 ds,seed=key;a=dict(np.load(cache_root(ds)/f'predictions_{ds}_heterogeneous_{seed:02}.npz'));a['seed']=seed;old=np.load(R/f'Results/Service_and_Robustness/operational_{ds}_{seed:02}.npz');cal=pd.read_csv(R/'Results/Service_and_Robustness/completion_calibration.csv');u=potential(len(a['y_test']),seed);rows=[];saved={}
 with threadpool_limits(limits=1):
  for reg in REG:
   for delay in [0,3]:
    rates={'state':old[f'{reg}_{delay}_state_rates'],'blind':old[f'{reg}_{delay}_blind_rates']};gate=bool(cal[(cal.dataset==ds)&(cal.seed==seed)&(cal.regime==reg)&(cal.delay==delay)].use_state.iloc[0])
    for ci,(c,l) in enumerate(COST):
     for method in METHOD:
      row,z=run_policy(a,u,SPEC['regimes'][reg],delay,method,c,l,rates,gate);rows.append(dict(dataset=ds,seed=seed,regime=reg,delay=delay,charge=c,penalty=l,method=method,**row))
      for k in ['assigned','status','latency']:saved[f'{reg}_{delay}_{ci}_{method}_{k}']=z[k]
 np.savez_compressed(O/f'cost_events_{ds}_{seed:02}.npz',**saved);return rows
if __name__=='__main__':
 (R/'Code_and_Data/cost_protocol.json').write_text(json.dumps({'status':'Exploratory extension after prior results; reconstructed after workspace resets; not preregistered','charge':[0,.01],'penalty':[0,.05],'new_pairs':COST,'seeds':list(range(10)),'datasets':DS,'regimes':REG,'delays':[0,3],'inputs':'Frozen current classifier predictions, round4 telemetry rates and gate decisions','bootstrap_seed':620006,'bootstrap_replicates':10000},indent=2));start=time.time();rows=[]
 with ProcessPoolExecutor(max_workers=4) as ex:
  for r in ex.map(work,[(d,s) for d in DS for s in range(10)]):rows+=r;print(r[0]['dataset'],r[0]['seed'],round(time.time()-start,1),flush=True)
 new=pd.DataFrame(rows);new.to_csv(O/'cost_extension.csv',index=False);d=pd.concat([pd.read_csv(R/'Results/Service_and_Robustness/operational.csv'),new],ignore_index=True);assert len(d)==10240;d.to_csv(O/'cost_grid.csv',index=False);(O/'cost_execution.json').write_text(json.dumps({'status':'passed','new_rows':len(new),'total_rows':len(d),'seconds':time.time()-start},indent=2))
