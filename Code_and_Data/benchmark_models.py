"""Revision experiments. See Code_and_Data/benchmark_protocol.json; no network required to rerun."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import time,json,hashlib,sys,platform
from pathlib import Path
import numpy as np,pandas as pd,scipy,sklearn
from scipy.stats import pearsonr,spearmanr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score,precision_score,recall_score,ndcg_score
from threadpoolctl import threadpool_limits
from model_primitives import dataset,allocate
ROOT=Path(__file__).resolve().parent.parent; OUT=ROOT/'Results/Benchmark_Predictions'; OUT.mkdir(exist_ok=True)
P=json.loads((ROOT/'Code_and_Data/benchmark_protocol.json').read_text())

def data(name,seed):
 if name!='dry_bean':return dataset(name,seed)
 d=pd.read_csv(ROOT/'Code_and_Data/data/dry_bean.csv');return d.iloc[:,:-1].to_numpy(float),LabelEncoder().fit_transform(d.iloc[:,-1]),np.arange(4)

def boost(seed):
 return HistGradientBoostingClassifier(loss='log_loss',max_iter=150,max_leaf_nodes=15,learning_rate=.05,min_samples_leaf=15,l2_regularization=1,early_stopping=False,random_state=seed)

def binary_fit(x,y,seed):
 if len(np.unique(y))==1:return float(y[0])
 return boost(seed).fit(x,y)

def prob(model,x):
 return np.full(len(x),model) if isinstance(model,float) else model.predict_proba(x)[:,1]

def fit_routers(x,y,tr,va,te,feat,ev,et,seed):
 start=time.perf_counter();local=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000)).fit(x[tr][:,feat],y[tr]);local_fit=time.perf_counter()-start
 pv=local.predict_proba(x[va][:,feat]);pt=local.predict_proba(x[te][:,feat]);lv=pv.argmax(1);lt=pt.argmax(1)
 zv=np.c_[x[va][:,feat],pv];zt=np.c_[x[te][:,feat],pt];tv=(ev==y[va,None]).astype(float)-(lv==y[va])[:,None];tt=(et==y[te,None]).astype(float)-(lt==y[te])[:,None]
 start=time.perf_counter();reg=RandomForestRegressor(n_estimators=150,max_depth=6,min_samples_leaf=15,max_features=1.0,random_state=seed,n_jobs=1).fit(zv,tv);gain_fit=time.perf_counter()-start
 gtr=reg.predict(zv);start=time.perf_counter();g=reg.predict(zt);gain_ms=1000*(time.perf_counter()-start)/len(te)
 k=ev.shape[1];ids=np.tile(np.eye(k),(len(va),1));pooled=np.c_[np.repeat(zv,k,axis=0),ids]
 start=time.perf_counter();hem=binary_fit(pooled,(ev==y[va,None]).ravel().astype(int),seed);hem_fit=time.perf_counter()-start
 start=time.perf_counter();hs=prob(hem,np.c_[np.repeat(zt,k,axis=0),np.tile(np.eye(k),(len(te),1))]).reshape(len(te),k)-pt.max(1)[:,None];hem_ms=1000*(time.perf_counter()-start)/len(te)
 start=time.perf_counter();heads=[binary_fit(zv,(ev[:,j]==y[va]).astype(int),seed+j) for j in range(k)];ova_fit=time.perf_counter()-start
 start=time.perf_counter();ovs=np.column_stack([prob(h,zt) for h in heads])-pt.max(1)[:,None];ova_ms=1000*(time.perf_counter()-start)/len(te)
 quality=(ev==y[va,None]).mean(0);conf=(1-pt.max(1))[:,None]*quality
 cq=np.vstack([((ev[lv==c]==y[va][lv==c,None]).sum(0)+1)/((lv==c).sum()+2) for c in range(pv.shape[1])]);cs=cq[lt]-pt.max(1)[:,None]
 rng=np.random.default_rng(200000+seed);u=rng.random((len(te),k));rand=rng.random((len(te),k))
 arrays=dict(train_ids=tr,router_ids=va,test_ids=te,y_test=y[te],local_predictions=lt,expert_predictions=et,gain_scores=g,gain_train_scores=gtr,gain_train_targets=tv,gain_test_targets=tt,hem_scores=hs,ova_scores=ovs,confidence_scores=conf,class_scores=cs,random_scores=rand,availability_uniform=u)
 times=dict(local_fit_s=local_fit,gain_fit_s=gain_fit,hem_fit_s=hem_fit,ova_fit_s=ova_fit,gain_ms_per_request=gain_ms,hem_ms_per_request=hem_ms,ova_ms_per_request=ova_ms)
 return arrays,times

def diag(a,context):
 rows=[];bins=[]
 for split in ['train','test']:
  g=a['gain_train_scores' if split=='train' else 'gain_scores'];t=a['gain_'+split+'_targets'];gf=g.ravel();tf=t.ravel();pred=gf>0;truth=tf>0; informative=t.ptp(axis=1)>0 if hasattr(t,'ptp') else np.ptp(t,axis=1)>0
  top=t[np.arange(len(t)),g.argmax(1)]==t.max(1);positive=(t>0).any(1)
  row=dict(context,split=split,mae=np.abs(gf-tf).mean(),rmse=np.sqrt(np.mean((gf-tf)**2)),pearson=pearsonr(gf,tf).statistic,spearman=spearmanr(gf,tf).statistic,positive_precision=precision_score(truth,pred,zero_division=0),positive_recall=recall_score(truth,pred,zero_division=0),positive_f1=f1_score(truth,pred,zero_division=0),top1=top.mean(),top1_informative=top[informative].mean() if informative.any() else np.nan,ndcg_positive=ndcg_score((t[positive]>0).astype(int),g[positive]) if positive.any() else np.nan,negative_fraction=(gf<0).mean(),nonpositive_fraction=(gf<=0).mean(),near_zero_fraction=(np.abs(gf)<=.1).mean(),near_zero_mae=np.abs(gf[np.abs(gf)<=.1]-tf[np.abs(gf)<=.1]).mean() if (np.abs(gf)<=.1).any() else np.nan)
  ix=np.clip(np.digitize(gf,np.linspace(-1,1,11))-1,0,9);cal=0
  for b in range(10):
   mask=ix==b
   if not mask.any():continue
   count=int(mask.sum());pg=gf[mask].mean();tg=tf[mask].mean();cal+=count*abs(pg-tg)/len(gf)
   bins.append(dict(context,split=split,bin=b,count=count,mean_prediction=pg,mean_realized=tg))
  row['calibration_gap']=cal;rows.append(row)
 return rows,bins

def score(a,method):
 return a[{'gain_flow':'gain_scores','gain_greedy':'gain_scores','blind_flow':'gain_scores','hem_flow':'hem_scores','ova_flow':'ova_scores','confidence_flow':'confidence_scores','class_flow':'class_scores','random_flow':'random_scores','oracle_flow':'gain_test_targets'}[method]]

def evaluate(a,method,cfg,context):
 nall=len(a['y_test']);m=cfg['partners'];mask=a['availability_uniform'][:,:m]>=cfg['outage'];zs=[];ms=0
 for beg in range(0,nall,cfg['batch_size']):
  sl=slice(beg,min(beg+cfg['batch_size'],nall));n=len(mask[sl]);t=time.perf_counter()
  z=np.zeros((n,m),np.int8) if method=='local' else allocate(score(a,method)[sl,:m],np.ones((n,m),bool) if method=='blind_flow' else mask[sl],int(cfg['capacity']*n),int(cfg['budget']*n),method=='gain_greedy')
  ms+=1000*(time.perf_counter()-t);zs.append(z)
 z=np.concatenate(zs);exe=z*mask;pred=a['local_predictions'].copy();ii,jj=np.nonzero(exe);pred[ii]=a['expert_predictions'][ii,jj];sel=a['gain_test_targets'][:,:m][exe.astype(bool)]
 row=dict(context,**cfg,method=method,n_test=nall,accuracy=(pred==a['y_test']).mean(),macro_f1=f1_score(a['y_test'],pred,average='macro'),attempt_rate=z.sum()/nall,success_rate=exe.sum()/nall,failure_rate=(z-exe).sum()/nall,positive_selected_fraction=(sel>0).mean() if len(sel) else 0,harmful_selected_fraction=(sel<0).mean() if len(sel) else 0,predicted_objective=(z*a['gain_scores'][:,:m]).sum(),allocation_ms_per_batch=ms/len(zs))
 return row,z

def service(a,seed,ctx):
 """Paired potential service events. Time is simulated, not measured wall time."""
 N=len(a['y_test']);bs=64;m=3;nb=(N+bs-1)//bs;rng=np.random.default_rng(700000+seed)
 states=np.zeros((2*nb+8,m),bool);states[0]=rng.random(m)<.75
 for t in range(1,len(states)):
  u=rng.random(m);states[t]=np.where(states[t-1],u>=.1,u<.3)
 eligibility=a['availability_uniform']>=.25; race=rng.random((nb,m,64));backlog=rng.poisson(2,(nb,m));jobs=rng.lognormal(np.log(np.array([8,12,18]))-.35**2/2,.35,size=(N,m));fail=rng.random((N,m))<.05
 rows=[];alloc={};events={}
 for delay in [0,1,3]:
  for method in P['service_simulation']['methods']:
   zall=np.zeros((N,m),np.int8);success=np.zeros((N,m),np.int8);status=np.zeros((N,m),np.int8);pred=a['local_predictions'].copy();elapsed=np.zeros(N);reasons=np.zeros(5,int)
   for batch,beg in enumerate(range(0,N,bs)):
    end=min(beg+bs,N);n=end-beg;cap=int(.25*n);t=3+2*batch
    obs=eligibility[beg:end]&states[t-delay]
    z=allocate(score(a,method)[beg:end],np.ones((n,m),bool) if method=='blind_flow' else obs,cap,int(.4*n),method=='gain_greedy');zall[beg:end]=z
    free=cap-(race[batch,:,:cap]<.2).sum(1);used=np.zeros(m,int);workers=np.repeat((backlog[batch]*np.array([8,12,18])/2)[:,None],2,axis=1).astype(float)
    for i,j in zip(*np.nonzero(z)):
     ix=beg+i
     if not eligibility[ix,j] or not states[t+1,j]:code=1;elapsed[ix]=1
     elif used[j]>=free[j]:code=2;elapsed[ix]=1
     else:
      used[j]+=1;k=workers[j].argmin();workers[j,k]+=jobs[ix,j];finish=workers[j,k];elapsed[ix]=min(finish,100)
      if finish>100:code=3
      elif fail[ix,j]:code=4
      else:code=0;success[ix,j]=1;pred[ix]=a['expert_predictions'][ix,j]
     status[ix,j]=code+1;reasons[code]+=1
   attempts=int(zall.sum());key=f'{method}_d{delay}';alloc[key]=zall;events[key+'_success']=success;events[key+'_status']=status;events[key+'_latency']=elapsed
   rows.append(dict(ctx,delay=delay,method=method,accuracy=(pred==a['y_test']).mean(),macro_f1=f1_score(a['y_test'],pred,average='macro'),attempt_rate=attempts/N,success_rate=success.sum()/N,unready_reject_rate=reasons[1]/N,capacity_reject_rate=reasons[2]/N,timeout_rate=reasons[3]/N,execution_fail_rate=reasons[4]/N,mean_response_ms=elapsed.mean(),p95_response_ms=np.quantile(elapsed,.95)))
 events.update(states=states,eligibility=eligibility,race_uniform=race,backlog=backlog,job_duration_ms=jobs,execution_failure=fail)
 return rows,alloc,events

def run():
 metrics=[];diags=[];cal=[];sens=[];svcs=[];metadata=[];full=[];start=time.time()
 for name in P['datasets']:
  for seed in P['seeds']:
   x,y,feat=data(name,seed);tr,rest=train_test_split(np.arange(len(y)),test_size=.6,stratify=y,random_state=seed);va,te=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=seed+100)
   for pool in P['pools']:
    ctx=dict(dataset=name,seed=seed,pool=pool);partners=[];sizes=[];t=time.perf_counter()
    for j in range(3):
     rng=np.random.default_rng(100000+seed*3+j);keep=rng.random(len(tr))<np.where(y[tr]%3==j,.9,.2);ix=tr[keep];sizes.append(len(ix))
     if pool=='svc' or j==0:model=make_pipeline(StandardScaler(),SVC(C=5,kernel='rbf',gamma='scale'))
     elif j==1:model=RandomForestClassifier(n_estimators=200,min_samples_leaf=2,max_features='sqrt',random_state=seed,n_jobs=1)
     else:model=make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=7,weights='distance',n_jobs=1))
     partners.append(model.fit(x[ix],y[ix]))
    fit_time=time.perf_counter()-t;ev=np.column_stack([m.predict(x[va]) for m in partners]);et=np.column_stack([m.predict(x[te]) for m in partners]);a,times=fit_routers(x,y,tr,va,te,feat,ev,et,seed)
    tag=f'{name}_{pool}_{seed:02}';np.savez_compressed(OUT/f'predictions_{tag}.npz',**a);allocs={}
    for method in P['methods']:
     row,z=evaluate(a,method,P['primary'],ctx);metrics.append(row);allocs[method]=z
    np.savez_compressed(OUT/f'allocations_{tag}.npz',**allocs)
    dd,cc=diag(a,ctx);diags.extend(dd);cal.extend(cc)
    cent=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000)).fit(x[tr],y[tr]);central=(cent.predict(x[te])==y[te]).mean()
    metadata.append(dict(ctx,train=len(tr),router=len(va),test=len(te),expert_train_sizes=sizes,expert_test_accuracies=(et==y[te,None]).mean(0).tolist(),central_accuracy=central,partner_fit_s=fit_time,**times,data_sha256=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()))
    if seed<5:
     sa={}
     for factor,values in P['sensitivity_one_factor'].items():
      for value in values:
       cfg=dict(P['primary']);cfg[factor]=value
       for method in P['sensitivity_methods']:
        context=dict(ctx,factor=factor,value=value);row,z=evaluate(a,method,cfg,context);sens.append(row);sa[f'{factor}_{value}_{method}']=z
     np.savez_compressed(OUT/f'sensitivity_allocations_{tag}.npz',**sa)
    if pool=='heterogeneous':
     sr,za,ea=service(a,seed,ctx);svcs.extend(sr);np.savez_compressed(OUT/f'service_{tag}.npz',**za,**ea)
     af,tf=fit_routers(x,y,tr,va,te,np.arange(x.shape[1]),ev,et,seed);np.savez_compressed(OUT/f'full_view_{tag}.npz',**af);fz={}
     for method in P['full_local_view_ablation']['methods']:
      row,z=evaluate(af,method,P['primary'],ctx);full.append(row);fz[method]=z
     np.savez_compressed(OUT/f'full_allocations_{tag}.npz',**fz)
    for fn,rows in [('primary',metrics),('diagnostics',diags),('calibration',cal),('sensitivity',sens),('service',svcs),('full_view',full)]:pd.DataFrame(rows).to_csv(OUT/f'{fn}.csv',index=False)
    (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2))
    print(f'{tag} elapsed={time.time()-start:.1f}s',flush=True)
 (OUT/'environment.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,pandas=pd.__version__,platform=platform.platform(),seconds=time.time()-start,protocol_sha256=hashlib.sha256((ROOT/'Code_and_Data/benchmark_protocol.json').read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
if __name__=='__main__':
 with threadpool_limits(limits=1):run()
