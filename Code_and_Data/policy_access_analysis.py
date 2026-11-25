from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.stats import spearmanr
from model_primitives import allocate
from state_stress import cache_root
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent.parent;O=R/'Results/Policy_and_Access';DS=['digits','synthetic','dry_bean','wdbc']
def stats(x):
 x=np.asarray(x,float);x=x[np.isfinite(x)];b=x[np.random.default_rng(720007).integers(len(x),size=(10000,len(x)))].mean(1)
 return dict(n=len(x),mean=x.mean(),sd=x.std(ddof=1) if len(x)>1 else np.nan,low=np.quantile(b,.025) if len(x)>1 else np.nan,high=np.quantile(b,.975) if len(x)>1 else np.nan)
def summary(d,keys,metrics):
 out=[]
 for key,g in d.groupby(keys):
  if not isinstance(key,tuple):key=(key,)
  for m in metrics:out.append(dict(zip(keys,key),metric=m,**stats(g[m])))
 return pd.DataFrame(out)
p=pd.read_csv(O/'policy_outcomes.csv');c=pd.read_csv(O/'policy_calibration.csv');f=pd.read_csv(O/'feature_outcomes.csv');metrics=['accuracy','utility','attempt_rate','success_rate','unready_reject_rate','capacity_reject_rate','timeout_rate','execution_fail_rate','mean_response_ms','p95_response_ms'];pairs=[]
for (ds,reg,delay),g in p.groupby(['dataset','regime','delay']):
 for method,m in g.groupby('method'):
  for comp in ['local','gain_pruned','gain_blind','completion_blind']:
   z=m.set_index('seed')[metrics]-g[g.method==comp].set_index('seed')[metrics]
   for seed,row in z.iterrows():pairs.append(dict(dataset=ds,regime=reg,delay=delay,method=method,comparator=comp,seed=seed,**row.to_dict()))
pairs=pd.DataFrame(pairs);pairs.to_csv(O/'policy_paired_seeds.csv',index=False);summary(pairs,['dataset','regime','delay','method','comparator'],metrics).to_csv(O/'policy_paired_intervals.csv',index=False);summary(p,['dataset','regime','delay','method'],metrics).to_csv(O/'policy_absolute.csv',index=False);g=pairs.groupby(['dataset','regime','method','comparator','seed'],as_index=False)[metrics].mean();summary(g,['dataset','regime','method','comparator'],metrics).to_csv(O/'policy_grid_paired.csv',index=False)
c['absolute_gap']=abs(c.signed_gap);summary(c,['dataset','regime','delay','method','completion_model','stratum_type','stratum'],['predicted','observed','signed_gap','absolute_gap','brier']).to_csv(O/'calibration_intervals.csv',index=False);g=c[(c.stratum_type=='overall')&(c.completion_model=='gate')].groupby(['dataset','regime','method','seed'],as_index=False)[['brier','signed_gap','absolute_gap']].mean();summary(g,['dataset','regime','method'],['brier','signed_gap','absolute_gap']).to_csv(O/'calibration_grid.csv',index=False)
fr=[]
for (ds,group),g in f.groupby(['dataset','group']):
 v=g.pivot(index='seed',columns='method',values='accuracy')
 for con,a,b in [('exact_minus_greedy','gain_exact','gain_greedy'),('exact_minus_restricted','gain_exact','restricted_local'),('exact_minus_full','gain_exact','full_local')]:
  for seed,val in (100*(v[a]-v[b])).items():fr.append(dict(dataset=ds,group=group,contrast=con,seed=seed,effect_pp=val))
fr=pd.DataFrame(fr);fr.to_csv(O/'feature_paired_seeds.csv',index=False);summary(fr,['dataset','group','contrast'],['effect_pp']).to_csv(O/'feature_intervals.csv',index=False)
decomp=[];gain=[];reli=[];strata=[];count=0;worst=0
for ds in DS:
 for seed in range(10,20):
  a=np.load(cache_root(ds)/f'predictions_{ds}_heterogeneous_{seed:02}.npz');z=np.load(O/f'policy_events_{ds}_{seed:02}.npz');local=a['local_predictions'];et=a['expert_predictions'];y=a['y_test'];n=len(y);truth=(et==y[:,None]).astype(float)-(local==y)[:,None];scores=a['gain_scores'];ideal={}
  for method,sc in [('oracle',truth),('exact',scores)]:
   zz=np.concatenate([allocate(sc[i:i+64],np.ones_like(sc[i:i+64],bool),int(.25*len(sc[i:i+64])),int(.4*len(sc[i:i+64]))) for i in range(0,n,64)]);ideal[method]=(local==y).mean()+(zz*truth).sum()/n
  gain.append(dict(dataset=ds,seed=seed,mae=np.abs(scores-truth).mean(),spearman=spearmanr(scores.ravel(),truth.ravel()).statistic,positive_precision=(truth[scores>0]>0).mean()))
  for lab in np.unique(y):
   m=y==lab;strata.append(dict(dataset=ds,seed=seed,true_class=int(lab),n=int(m.sum()),local_error=1-(local[m]==y[m]).mean(),gain_mae=np.abs(scores[m]-truth[m]).mean()))
  ix=np.clip(np.digitize(scores,np.linspace(-1,1,11))-1,0,9)
  for b in range(10):
   m=ix==b
   if m.any():reli.append(dict(dataset=ds,seed=seed,bin=b,n=int(m.sum()),predicted=scores[m].mean(),observed=truth[m].mean()))
  for row in p[(p.dataset==ds)&(p.seed==seed)].itertuples():
   pre=f'{row.regime}_{row.delay}_{row.method}_';zz=z[pre+'assigned'];st=z[pre+'status'];lat=z[pre+'latency'];assert np.isin(zz,[0,1]).all() and (zz.sum(1)<=1).all() and np.array_equal(st>0,zz.astype(bool))
   for i in range(0,n,64):
    q=zz[i:i+64];assert q.sum()<=int(.4*len(q)) and (q.sum(0)<=int(.25*len(q))).all()
   pred=local.copy();ii,jj=np.nonzero(st==1);pred[ii]=et[ii,jj];acc=(pred==y).mean();attempt=zz.sum()/n;success=(st==1).sum()/n;vals=dict(accuracy=acc,attempt_rate=attempt,success_rate=success,utility=acc-.01*attempt-.05*(attempt-success),mean_response_ms=lat.mean(),p95_response_ms=np.quantile(lat,.95))
   for code,k in [(2,'unready_reject_rate'),(3,'capacity_reject_rate'),(4,'timeout_rate'),(5,'execution_fail_rate')]:vals[k]=(st==code).sum()/n
   for k,v in vals.items():worst=max(worst,abs(v-getattr(row,k)));assert abs(v-getattr(row,k))<1e-10
   pi=(local==y).mean()+(zz*truth).sum()/n;a1=ideal['oracle']-ideal['exact'];a2=ideal['exact']-pi;a3=pi-acc;assert abs(a1+a2+a3-ideal['oracle']+acc)<1e-12;decomp.append(dict(dataset=ds,seed=seed,regime=row.regime,delay=row.delay,method=row.method,oracle_to_fitted=100*a1,fitted_to_policy=100*a2,noncompletion=100*a3,total=100*(ideal['oracle']-acc)));count+=1
for (ds,seed),g in f.groupby(['dataset','seed']):
 a=np.load(O/f'feature_events_{ds}_{seed:02}.npz');ids=[a[k] for k in ['train_ids','router_ids','validation_ids','test_ids']];assert len(np.unique(np.concatenate(ids)))==sum(map(len,ids))
 for row in g.itertuples():
  z=a[row.group+'_'+row.method+'_assignment'];pred=a['full_local'].copy() if row.method=='full_local' else a[row.group+'_local'].copy();assert (z.sum(1)<=1).all() and (z<=a['availability']).all()
  for i in range(0,len(z),64):
   q=z[i:i+64];assert q.sum()<=int(.4*len(q)) and (q.sum(0)<=int(.25*len(q))).all()
  ii,jj=np.nonzero(z);pred[ii]=a['expert_test'][ii,jj];assert abs((pred==a['y_test']).mean()-row.accuracy)<1e-12;count+=1
for name,d in [('decomposition',decomp),('gain_diagnostics',gain),('gain_reliability',reli),('gain_class_strata',strata)]:pd.DataFrame(d).to_csv(O/(name+'.csv'),index=False)
d=pd.DataFrame(decomp).groupby(['dataset','regime','method','seed'],as_index=False)[['oracle_to_fitted','fitted_to_policy','noncompletion','total']].mean();summary(d,['dataset','regime','method'],['oracle_to_fitted','fitted_to_policy','noncompletion','total']).to_csv(O/'decomposition_intervals.csv',index=False)
for typ in ['gain','completion']:
 fig,axs=plt.subplots(1,4,figsize=(12,3.2),sharex=True,sharey=True)
 for ax,ds in zip(axs,DS):
  groups=[('gain',pd.DataFrame(reli).query('dataset==@ds'),'bin')] if typ=='gain' else [(reg,c[(c.dataset==ds)&(c.regime==reg)&(c.method=='completion_gate')&(c.completion_model=='gate')&(c.stratum_type=='probability')],'stratum') for reg in ['reference','overload']]
  for lab,q,key in groups:
   pts=np.array([[np.average(g.predicted,weights=g.n),np.average(g.observed,weights=g.n)] for _,g in q.groupby(key)]);ax.plot(pts[:,0],pts[:,1],'o-',label=lab)
  lo=-1 if typ=='gain' else 0;ax.plot([lo,1],[lo,1],'k--',lw=.7);ax.set(title=ds,xlabel='Predicted '+typ,xlim=(lo,1),ylim=(lo,1));ax.grid(alpha=.15)
 axs[0].set_ylabel('Observed '+typ);axs[-1].legend(fontsize=7);fig.tight_layout();fig.savefig(O/(typ+'_calibration.png'),dpi=180);plt.close(fig)
# Recover original HTTP phase counts with caller/server identities.
http=[]
for path in (R/'Results/Mechanisms_and_HTTP').glob('prototype_requests_*.csv'):
 tag=path.stem.removeprefix('prototype_requests_');d=pd.read_csv(path);sv=pd.read_csv(path.with_name('prototype_service_'+tag+'.csv'));hb=pd.read_csv(path.with_name('prototype_heartbeats_'+tag+'.csv'));accepted=set(zip(sv.request_id,sv.partner));d['server_accepted']=[(a,b) in accepted for a,b in zip(d.request_id,d.partner)]
 for phase,g in d[d.phase!='warm'].groupby('phase'):
  lo,hi={'baseline':(.5,1.5),'outage_overload':(1.5,2.),'recovery':(2.,3.)}[phase];h=hb[(hb.time_s>=lo)&(hb.time_s<hi)]
  http.append(dict(rate=g.rate.iloc[0],poll=g.heartbeat_s.iloc[0],rep=g.rep.iloc[0],phase=phase,requests=len(g),attempts=int(g.attempt.sum()),server_accepted=int(g.server_accepted.sum()),returned=int(g.returned_partner.sum()),admission_rejected=int((g.status==429).sum()),unready_rejected=int((g.status==503).sum()),transport_timeout=int((g.status==0).sum()),fallbacks=int(g.fallback.sum()),p50_ms=g.latency_ms.quantile(.5),p95_ms=g.latency_ms.quantile(.95),p99_ms=g.latency_ms.quantile(.99),sampled_peak_pending=h.pending.max(),sampled_mean_pending=h.pending.mean()))
pd.DataFrame(http).to_csv(O/'http_counts.csv',index=False)
assert count==1760;(O/'analysis_audit.json').write_text(json.dumps(dict(status='passed',reconstructed_rows=count,maximum_error=worst,split_disjointness=True,decomposition_identity=True),indent=2));print('Audit passed',count,flush=True)
