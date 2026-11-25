from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,time,hashlib
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from service_simulation import run_policy,telemetry,fit_rates
from state_stress import potential,cache_root,SPEC
from cleaned_benchmarks import clean_data
from model_primitives import dataset,allocate
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier
R=Path(__file__).resolve().parent.parent;O=R/'Results/Policy_and_Access';DS=['digits','synthetic','dry_bean','wdbc'];METHOD=['local','gain_blind','gain_pruned','completion_blind','completion_state','completion_gate','completion_mean','completion_shuffled']
def op(key):
 ds,seed=key;a=dict(np.load(cache_root(ds)/f'predictions_{ds}_heterogeneous_{seed:02}.npz'));a['seed']=seed;rows=[];cal=[];meta=[];saved={}
 with threadpool_limits(limits=1):
  for delay in [0,3]:
   ts=7100000+10000*seed+100*delay;t=telemetry(8192,ts,SPEC['regimes']['reference'],delay);v=telemetry(4096,ts+1,SPEC['regimes']['reference'],delay);rates=fit_rates(t);mask=v['assigned'].astype(bool)&v['elig'];truth=(v['status']==1).astype(float);ps=rates['state'][v['seen'].astype(int),np.arange(3)];pb=np.broadcast_to(rates['blind'],ps.shape);bs=((ps[mask]-truth[mask])**2).mean();bb=((pb[mask]-truth[mask])**2).mean();gate=bool(bs<bb);meta.append(dict(dataset=ds,seed=seed,delay=delay,state_brier=bs,blind_brier=bb,use_state=gate,train_seed=ts,validation_seed=ts+1));u=potential(len(a['y_test']),8100000+10000*seed+100*delay)
   for reg in ['reference','overload']:
    for method in METHOD:
     row,z=run_policy(a,u,SPEC['regimes'][reg],delay,method,.01,.05,rates,gate);ctx=dict(dataset=ds,seed=seed,regime=reg,delay=delay,method=method);rows.append(dict(**ctx,**row));pre=f'{reg}_{delay}_{method}_'
     for k in ['assigned','status','latency','estimated_completion','seen']:saved[pre+k]=z[k]
     mask=z['assigned'].astype(bool)&(a['availability_uniform']>=.25);truth=(z['status']==1).astype(float);load=np.zeros_like(z['assigned'])
     for i in range(0,len(load),64):load[i:i+64]=z['assigned'][i:i+64].sum(0)
     ps=rates['state'][z['seen'].astype(int),np.arange(3)];pb=np.broadcast_to(rates['blind'],ps.shape)
     for model,pred in [('state',ps),('marginal',pb),('gate',ps if gate else pb)]:
      cells=[('overall','all',mask)]+[('probability',str(b),mask&(np.clip((pred*5).astype(int),0,4)==b)) for b in range(5)]+[('provider_load',lab,mask&m) for lab,m in [('1-4',load<=4),('5-8',(load>4)&(load<=8)),('9+',load>8)]]
      for typ,lab,m in cells:
       if m.any():cal.append(dict(**ctx,completion_model=model,stratum_type=typ,stratum=lab,n=int(m.sum()),predicted=pred[m].mean(),observed=truth[m].mean(),signed_gap=(pred[m]-truth[m]).mean(),brier=((pred[m]-truth[m])**2).mean()))
   for k in ['state','blind','counts']:saved[f'rates_{delay}_{k}']=rates[k]
 np.savez_compressed(O/f'policy_events_{ds}_{seed:02}.npz',**saved);return rows,cal,meta

def feature(key):
 ds,seed=key;rows=[];saved={};diag=[]
 with threadpool_limits(limits=1):
  x,y,_=clean_data(ds,seed) if ds in ['dry_bean','wdbc'] else dataset(ds,seed);tr,rest=train_test_split(np.arange(len(y)),test_size=.6,stratify=y,random_state=seed);rt,rest=train_test_split(rest,test_size=2/3,stratify=y[rest],random_state=seed+100);va,te=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=seed+200);assert len(np.unique(np.r_[tr,rt,va,te]))==len(y);saved.update(train_ids=tr,router_ids=rt,validation_ids=va,test_ids=te,y_test=y[te]);ep=[]
  for j in range(3):
   ix=tr[np.random.default_rng(100000+seed*3+j).random(len(tr))<np.where(y[tr]%3==j,.9,.2)];model=make_pipeline(StandardScaler(),SVC(C=5)) if j==0 else RandomForestClassifier(n_estimators=200,min_samples_leaf=2,max_features='sqrt',random_state=seed,n_jobs=1) if j==1 else make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=7,weights='distance',n_jobs=1));model.fit(x[ix],y[ix]);ep.append([model.predict(x[k]) for k in [rt,va,te]])
  er,ev,et=[np.column_stack([p[i] for p in ep]) for i in range(3)];saved['expert_test']=et;full=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000)).fit(x[tr],y[tr]);fl=full.predict(x[te]);saved['full_local']=fl
  groups=[np.arange(0,64,4),np.arange(2,64,4),np.arange(0,64,2)] if ds=='digits' else [np.arange(4),np.arange(4,8),np.arange(8)] if ds=='dry_bean' else [np.arange(10),np.arange(10,20),np.arange(20)] if ds=='wdbc' else [np.arange(5),np.arange(5,10),np.arange(10)];avail=np.random.default_rng(200000+seed).random((len(te),3))>=.25;saved['availability']=avail
  for group,feat in zip(['original','shifted','expanded'],groups):
   local=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000)).fit(x[tr][:,feat],y[tr]);pr,pv,pt=[local.predict_proba(x[k][:,feat]) for k in [rt,va,te]];lr,lv,lt=[p.argmax(1) for p in [pr,pv,pt]];target=(er==y[rt,None]).astype(float)-(lr==y[rt])[:,None];reg=RandomForestRegressor(n_estimators=150,max_depth=6,min_samples_leaf=15,max_features=1.,random_state=seed,n_jobs=1).fit(np.c_[x[rt][:,feat],pr],target);gv=reg.predict(np.c_[x[va][:,feat],pv]);g=reg.predict(np.c_[x[te][:,feat],pt]);truth=(et==y[te,None]).astype(float)-(lt==y[te])[:,None];tv=(ev==y[va,None]).astype(float)-(lv==y[va])[:,None];saved[group+'_gain']=g;saved[group+'_local']=lt;saved[group+'_features']=feat;diag.append(dict(dataset=ds,seed=seed,group=group,validation_mae=np.abs(gv-tv).mean(),test_mae=np.abs(g-truth).mean()))
   for method in ['restricted_local','gain_exact','gain_greedy','full_local']:
    pred=fl.copy() if method=='full_local' else lt.copy();zs=[];ms=0
    for i in range(0,len(te),64):
     n=len(te[i:i+64]);t=time.perf_counter();z=np.zeros((n,3),np.int8) if method.endswith('local') else allocate(g[i:i+64],avail[i:i+64],int(.25*n),int(.4*n),method=='gain_greedy');ms+=1000*(time.perf_counter()-t);zs.append(z)
    z=np.concatenate(zs);ii,jj=np.nonzero(z);pred[ii]=et[ii,jj];saved[group+'_'+method+'_assignment']=z;rows.append(dict(dataset=ds,seed=seed,group=group,method=method,n_test=len(te),accuracy=(pred==y[te]).mean(),attempt_rate=z.sum()/len(te),allocation_ms_per_batch=ms/len(zs)))
 np.savez_compressed(O/f'feature_events_{ds}_{seed:02}.npz',**saved);return rows,diag,dict(dataset=ds,seed=seed,data_sha256=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest(),splits={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in [('train',tr),('router',rt),('validation',va),('test',te)]})
if __name__=='__main__':
 start=time.time()
 for fun,seeds,names,expected in [(op,range(10,20),['policy_outcomes','policy_calibration','telemetry_selection'],1280),(feature,range(20,30),['feature_outcomes','feature_gain_diagnostics','feature_split_manifest'],480)]:
  output=[[],[],[]]
  with ProcessPoolExecutor(max_workers=4) as pool:
   for result in pool.map(fun,[(d,s) for d in DS for s in seeds]):
    for i,x in enumerate(result):output[i].extend(x if isinstance(x,list) else [x])
  for name,x in zip(names,output):pd.DataFrame(x).to_csv(O/(name+'.csv'),index=False)
  assert len(output[0])==expected;print(names[0],expected,round(time.time()-start,1),flush=True)
 (O/'execution.json').write_text(json.dumps(dict(status='passed',policy_rows=1280,feature_rows=480,provider_configurations=40,local_gain_configurations=120,seconds=time.time()-start,protocol_sha256=hashlib.sha256((R/'Code_and_Data/policy_access_protocol.json').read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='Reconstructed rerun after loss of unsaved prior execution; not a new preregistered study or independent domain'),indent=2))
