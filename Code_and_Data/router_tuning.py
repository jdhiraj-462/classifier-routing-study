"""Equal candidate-count selection using only an inner router holdout."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import itertools,json,time,hashlib
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from scipy.stats import spearmanr
from benchmark_models import data,allocate,P
from cleaned_benchmarks import clean_data
R=Path(__file__).resolve().parent.parent;O=R/'Results/Mechanisms_and_HTTP';O.mkdir(exist_ok=True)

def bfit(x,y,params,seed):
 return float(y[0]) if len(np.unique(y))==1 else HistGradientBoostingClassifier(max_iter=150,min_samples_leaf=15,l2_regularization=1,early_stopping=False,random_state=seed,**params).fit(x,y)
def proba(m,x):return np.full(len(x),m) if isinstance(m,float) else m.predict_proba(x)[:,1]
def fit(fam,z,t,correct,params,seed):
 if fam=='gain':return RandomForestRegressor(n_estimators=150,random_state=seed,n_jobs=1,**params).fit(z,t)
 if fam=='pooled':return bfit(np.c_[np.repeat(z,3,axis=0),np.tile(np.eye(3),(len(z),1))],correct.ravel(),params,seed)
 return [bfit(z,correct[:,j],params,seed+j) for j in range(3)]
def scores(fam,m,z,p):
 if fam=='gain':return m.predict(z)
 if fam=='pooled':return proba(m,np.c_[np.repeat(z,3,axis=0),np.tile(np.eye(3),(len(z),1))]).reshape(len(z),3)-p.max(1)[:,None]
 return np.column_stack([proba(h,z) for h in m])-p.max(1)[:,None]
def assign(g,u):
 zs=[]
 for i in range(0,len(g),64):
  n=len(g[i:i+64]);zs.append(allocate(g[i:i+64],u[i:i+64]>=.25,int(.25*n),int(.4*n),False))
 return np.concatenate(zs)
def job(key):
 name,seed=key;start=time.perf_counter()
 with threadpool_limits(limits=1):
  x,y,feat=clean_data(name,seed) if name in ['dry_bean','wdbc'] else data(name,seed)
  root=R/('Results/Cleaned_Predictions' if name in ['dry_bean','wdbc'] else 'Results/Benchmark_Predictions')
  a=dict(np.load(root/f'predictions_{name}_heterogeneous_{seed:02}.npz'));tr,va,te=[a[k] for k in ['train_ids','router_ids','test_ids']]
  local=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000)).fit(x[tr][:,feat],y[tr])
  pv=local.predict_proba(x[va][:,feat]);pt=local.predict_proba(x[te][:,feat]);assert np.array_equal(pt.argmax(1),a['local_predictions'])
  zv=np.c_[x[va][:,feat],pv];zt=np.c_[x[te][:,feat],pt];target=a['gain_train_targets'];corr=(target+(pv.argmax(1)==y[va])[:,None]).astype(int)
  inner,hold=train_test_split(np.arange(len(va)),test_size=.3,stratify=y[va],random_state=300+seed)
  assert not set(va[inner])&set(va[hold]) and not set(va)&set(te)
  u=np.random.default_rng(800000+seed).random((len(hold),3));val=[];test=[];cache={'inner_ids':va[inner],'selection_ids':va[hold],'test_ids':te}
  for fam in ['gain','pooled','independent']:
   grid=[dict(max_depth=d,min_samples_leaf=l) for d,l in itertools.product([3,6],[5,15])] if fam=='gain' else [dict(max_leaf_nodes=l,learning_rate=lr) for l,lr in itertools.product([7,15],[.05,.1])]
   choices=[];begin=time.perf_counter()
   for cid,param in enumerate(grid):
    tick=time.perf_counter();m=fit(fam,zv[inner],target[inner],corr[inner],param,seed);g=scores(fam,m,zv[hold],pv[hold]);z=assign(g,u)
    acc=(pv[hold].argmax(1)==y[va[hold]]).mean()+(z*target[hold]).sum()/len(hold)
    choices.append(acc);val.append(dict(dataset=name,seed=seed,family=fam,candidate=cid,params=json.dumps(param),accuracy=acc,seconds=time.perf_counter()-tick))
   selected=int(np.argmax(choices));search=time.perf_counter()-begin;begin=time.perf_counter();m=fit(fam,zv,target,corr,grid[selected],seed);fit_s=time.perf_counter()-begin
   begin=time.perf_counter();g=scores(fam,m,zt,pt);infer_s=time.perf_counter()-begin;begin=time.perf_counter();z=assign(g,a['availability_uniform']);alloc_s=time.perf_counter()-begin
   pred=a['local_predictions'].copy();ii,jj=np.nonzero(z);pred[ii]=a['expert_predictions'][ii,jj]
   target_test=a['gain_test_targets'];flat=g.ravel();truth=target_test.ravel();cal=[]
   for ids in np.array_split(np.argsort(flat),10):cal.append((len(ids),float(flat[ids].mean()),float(truth[ids].mean())))
   test.append(dict(dataset=name,seed=seed,family=fam,selected_candidate=selected,accuracy=(pred==y[te]).mean(),macro_f1=f1_score(y[te],pred,average='macro'),search_s=search,refit_s=fit_s,inference_s=infer_s,allocation_s=alloc_s,mae=np.abs(flat-truth).mean(),spearman=spearmanr(flat,truth).statistic,calibration_gap=sum(n*abs(gm-tm) for n,gm,tm in cal)/len(flat),predicted_objective=(z*g).sum(),attempts=int(z.sum())))
   cache[f'{fam}_scores']=g;cache[f'{fam}_assignments']=z;cache[f'{fam}_calibration']=np.array(cal)
  for variant,f in [('restricted_logistic',feat),('full_logistic',np.arange(x.shape[1])),('full_random_forest',np.arange(x.shape[1]))]:
   begin=time.perf_counter();m=RandomForestClassifier(n_estimators=200,min_samples_leaf=2,max_features='sqrt',random_state=seed,n_jobs=1) if variant=='full_random_forest' else make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000))
   m.fit(x[tr][:,f],y[tr]);fit_s=time.perf_counter()-begin;begin=time.perf_counter();pred=m.predict(x[te][:,f]);infer_s=time.perf_counter()-begin
   test.append(dict(dataset=name,seed=seed,family=variant,accuracy=(pred==y[te]).mean(),macro_f1=f1_score(y[te],pred,average='macro'),refit_s=fit_s,inference_s=infer_s))
   cache[variant+'_predictions']=pred
  np.savez_compressed(O/f'tuned_{name}_{seed:02}.npz',**cache)
 return val,test,time.perf_counter()-start
if __name__=='__main__':
 spec=json.loads((R/'Code_and_Data/mechanism_protocol.json').read_text());start=time.time();tasks=list(itertools.product(spec['tuning']['datasets'],spec['tuning']['seeds']));vals=[];tests=[]
 with ProcessPoolExecutor(max_workers=4) as ex:
  for key,(v,t,seconds) in zip(tasks,ex.map(job,tasks)):
   vals+=v;tests+=t;print(key,round(seconds,1),flush=True)
 pd.DataFrame(vals).to_csv(O/'tuning_selection.csv',index=False);pd.DataFrame(tests).to_csv(O/'tuning_test.csv',index=False)
 (O/'tuning_execution.json').write_text(json.dumps({'elapsed_s':time.time()-start,'configurations':len(tasks),'candidates':len(vals),'test_rows':len(tests),'protocol_sha256':hashlib.sha256((R/'Code_and_Data/mechanism_protocol.json').read_bytes()).hexdigest(),'note':'Equal candidate counts, not equal compute. Ten exploratory seeds, same held-out tests as fixed policies; not independent domain replication.'},indent=2))
