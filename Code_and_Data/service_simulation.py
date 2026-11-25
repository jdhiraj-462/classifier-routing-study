"""Completion-aware routing with independently generated randomized service telemetry."""
from pathlib import Path
import json,time,hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import f1_score
from model_primitives import allocate
from state_stress import potential,events,cache_root,SPEC
R=Path(__file__).resolve().parent.parent;O=R/'Results/Service_and_Robustness';P=json.loads((R/'Code_and_Data/service_protocol.json').read_text())['operational']
def run_policy(a,u,cfg,delay,method,charge=0,penalty=0,rates=None,gate=False):
 nall=len(a['y_test']);elig=a['availability_uniform']>=.25;states,backlog=events(u,cfg)
 assigned=np.zeros((nall,3),np.int8);status=assigned.copy();latency=np.zeros(nall);seenall=np.zeros_like(elig);rall=np.zeros((nall,3));scoreall=np.zeros_like(rall)
 g=a['gain_scores'];g=np.broadcast_to(a['gain_train_targets'].mean(0),g.shape) if method=='completion_mean' else g
 if method=='completion_shuffled':g=g[np.random.default_rng(3100000+int(a.get('seed',0))).permutation(nall)]
 for b,beg in enumerate(range(0,nall,64)):
  end=min(beg+64,nall);n=end-beg;cap=int(.25*n);t=3+2*b;sl=slice(beg,end);seen=np.broadcast_to(states[t-delay],(n,3));seenall[sl]=seen
  if rates is not None:
   use=method=='completion_state' or (method in ['completion_gate','completion_mean','completion_shuffled'] and gate)
   r=rates['state'][seen.astype(int),np.arange(3)] if use else np.broadcast_to(rates['blind'],(n,3));r=r*elig[sl]
  else:r=np.ones((n,3))
  score=r*g[sl]-charge-penalty*(1-r) if method.startswith('completion') else g[sl]
  mask=(seen&elig[sl]) if method=='gain_pruned' else np.ones((n,3),bool)
  z=np.zeros((n,3),np.int8) if method=='local' else allocate(score,mask,cap,int(.4*n),False)
  assigned[sl]=z;rall[sl]=r;scoreall[sl]=score
  free=cap-(u['race_uniform'][b,:,:cap]<cfg['race']).sum(1);used=np.zeros(3,int)
  workers=np.repeat((backlog[b]*np.array([8,12,18])/2)[:,None],2,axis=1).astype(float)
  for i,j in zip(*np.nonzero(z)):
   ix=beg+i
   if not elig[ix,j] or not states[t+1,j]:code=2;latency[ix]=1
   elif used[j]>=free[j]:code=3;latency[ix]=1
   else:
    used[j]+=1;k=workers[j].argmin();workers[j,k]+=u['job_duration_ms'][ix,j];latency[ix]=min(workers[j,k],cfg['deadline_ms']);code=4 if workers[j,k]>cfg['deadline_ms'] else 5 if u['execution_failure'][ix,j] else 1
   status[ix,j]=code
 success=status==1;pred=a['local_predictions'].copy();ii,jj=np.nonzero(success);pred[ii]=a['expert_predictions'][ii,jj]
 acc=(pred==a['y_test']).mean();attempt=assigned.sum()/nall;done=success.sum()/nall
 row=dict(accuracy=acc,macro_f1=f1_score(a['y_test'],pred,average='macro'),attempt_rate=attempt,success_rate=done,completion_given_attempt=done/attempt if attempt else 0,unready_reject_rate=(status==2).sum()/nall,capacity_reject_rate=(status==3).sum()/nall,timeout_rate=(status==4).sum()/nall,execution_fail_rate=(status==5).sum()/nall,mean_response_ms=latency.mean(),p50_response_ms=np.quantile(latency,.5),p95_response_ms=np.quantile(latency,.95),p99_response_ms=np.quantile(latency,.99),utility=acc-charge*attempt-penalty*(attempt-done),estimated_objective=(assigned*scoreall).sum()/nall)
 return row,dict(assigned=assigned,status=status,latency=latency,seen=seenall,estimated_completion=rall,score=scoreall)
def telemetry(n,seed,cfg,delay):
 rng=np.random.default_rng(seed+2);a=dict(y_test=np.zeros(n,int),local_predictions=np.zeros(n,int),expert_predictions=np.zeros((n,3),int),gain_scores=rng.random((n,3)),availability_uniform=rng.random((n,3)))
 _,z=run_policy(a,potential(n,seed),cfg,delay,'gain_blind');z['elig']=a['availability_uniform']>=.25
 return z
def fit_rates(t):
 sel=t['assigned'].astype(bool)&t['elig'];done=t['status']==1
 rates=np.zeros((2,3));counts=np.zeros((2,3),int)
 for s in [0,1]:
  for j in range(3):
   mask=sel[:,j]&(t['seen'][:,j]==s);counts[s,j]=mask.sum();rates[s,j]=(done[mask,j].sum()+1)/(mask.sum()+2)
 return dict(state=rates,blind=((done&sel).sum(0)+1)/(sel.sum(0)+2),counts=counts)
def worker(item):
 name,seed=item;rows=[];cal=[];a=dict(np.load(cache_root(name)/f'predictions_{name}_heterogeneous_{seed:02}.npz'));a['seed']=seed;u=potential(len(a['y_test']),seed);saved={}
 with threadpool_limits(limits=1):
  for ri,regime in enumerate(P['regimes']):
   cfg=SPEC['regimes'][regime]
   for delay in P['delays']:
    ts=2000000+10000*seed+100*ri+10*delay
    train=telemetry(P['telemetry_requests'],ts,cfg,delay);valid=telemetry(P['telemetry_validation_requests'],ts+1,cfg,delay);rates=fit_rates(train)
    mask=valid['assigned'].astype(bool)&valid['elig'];truth=(valid['status']==1).astype(float)
    ps=rates['state'][valid['seen'].astype(int),np.arange(3)];pb=np.broadcast_to(rates['blind'],ps.shape)
    bs=np.mean((ps[mask]-truth[mask])**2);bb=np.mean((pb[mask]-truth[mask])**2);gate=bool(bs<bb)
    cal.append(dict(dataset=name,seed=seed,regime=regime,delay=delay,state_brier=bs,blind_brier=bb,use_state=gate,train_attempts=int(train['assigned'].sum()),validation_attempts=int(mask.sum())))
    saved[f'{regime}_{delay}_state_rates']=rates['state'];saved[f'{regime}_{delay}_blind_rates']=rates['blind'];saved[f'{regime}_{delay}_counts']=rates['counts']
    for ci,(charge,penalty) in enumerate(P['costs']):
     for method in P['methods']:
      row,z=run_policy(a,u,cfg,delay,method,charge,penalty,rates,gate)
      rows.append(dict(dataset=name,seed=seed,regime=regime,delay=delay,charge=charge,penalty=penalty,method=method,**row))
      for key in ['assigned','status','latency','estimated_completion','score']:saved[f'{regime}_{delay}_{ci}_{method}_{key}']=z[key]
 np.savez_compressed(O/f'operational_{name}_{seed:02}.npz',**saved)
 return rows,cal
if __name__=='__main__':
 O.mkdir(exist_ok=True);start=time.time();rows=[];cal=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for r,c in pool.map(worker,[(n,s) for n in P['datasets'] for s in P['seeds']]):
   rows+=r;cal+=c;print(r[0]['dataset'],r[0]['seed'],round(time.time()-start,1),flush=True)
 pd.DataFrame(rows).to_csv(O/'operational.csv',index=False);pd.DataFrame(cal).to_csv(O/'completion_calibration.csv',index=False)
 (O/'operational_execution.json').write_text(json.dumps(dict(rows=len(rows),retained_prediction_configurations=40,elapsed_s=time.time()-start,protocol_sha256=hashlib.sha256((R/'Code_and_Data/service_protocol.json').read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='New telemetry completion fits; retained predictor fits; simulated service times; no external data or deployment validation'),indent=2))
