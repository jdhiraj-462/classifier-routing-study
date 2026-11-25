"""Reproducible cooperative classifier routing experiment. See Code_and_Data/base_protocol.json.
All expert test predictions are cached for evaluation; deployable routing scores
never read those predictions or test labels. The oracle is explicitly privileged.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json, time, hashlib, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy, sklearn
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack, kron, eye
from sklearn.datasets import load_digits, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent.parent
P=json.loads((ROOT/'Code_and_Data/base_protocol.json').read_text())
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)

def constraints(n,j,capacity,budget):
    rows=kron(eye(n,format='csr'),np.ones((1,j)),format='csr')
    cols=kron(np.ones((1,n)),eye(j,format='csr'),format='csr')
    return vstack([rows,cols,csr_matrix(np.ones((1,n*j)))],format='csr'),np.r_[np.ones(n),np.repeat(capacity,j),budget]

def allocate(scores,available,capacity,budget,greedy=False):
    n,j=scores.shape
    if greedy:
        z=np.zeros((n,j),dtype=np.int8); used=np.zeros(j,dtype=int); total=0
        for k in np.argsort(-scores.ravel(),kind='stable'):
            i,e=divmod(int(k),j)
            if scores[i,e]<=0: break
            if total>=budget: break
            if available[i,e] and not z[i].any() and used[e]<capacity:
                z[i,e]=1; used[e]+=1; total+=1
    else:
        a,b=constraints(n,j,capacity,budget)
        allowed=available & (scores>0)
        sol=linprog(-scores.ravel(),A_ub=a,b_ub=b,bounds=list(zip(np.zeros(n*j),allowed.ravel().astype(float))),method='highs')
        if not sol.success: raise RuntimeError(sol.message)
        if np.max(np.abs(sol.x-np.rint(sol.x)))>1e-6: raise AssertionError('Nonintegral allocation')
        z=np.rint(sol.x).astype(np.int8).reshape(n,j)
    assert np.all(z.sum(1)<=1) and np.all(z.sum(0)<=capacity) and z.sum()<=budget
    assert np.all(z<=available)
    return z

def dataset(name,seed):
    if name=='digits':
        d=load_digits(); return d.data,d.target,np.arange(0,64,4)
    x,y=make_classification(n_samples=6000,n_features=20,n_informative=8,n_redundant=6,n_classes=4,n_clusters_per_class=2,class_sep=1.0,flip_y=0.08,random_state=10000+seed)
    return x,y,np.arange(5)

def run():
    records=[]; metadata=[]
    methods=['local','random_flow','confidence_flow','class_flow','gain_greedy','gain_flow','blind_flow','oracle_flow']
    start=time.time()
    for name in P['datasets']:
      for seed in P['seeds']:
        x,y,feat=dataset(name,seed)
        ids=np.arange(len(y)); tr,rest=train_test_split(ids,test_size=0.6,stratify=y,random_state=seed)
        va,te=train_test_split(rest,test_size=0.5,stratify=y[rest],random_state=seed+100)
        local=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000))
        local.fit(x[tr][:,feat],y[tr]); pv=local.predict_proba(x[va][:,feat]); pt=local.predict_proba(x[te][:,feat])
        lv=pv.argmax(1); lt=pt.argmax(1); experts=[]; sizes=[]
        for e in range(3):
            rng=np.random.default_rng(100000+seed*3+e)
            keep=rng.random(len(tr)) < np.where(y[tr]%3==e,0.9,0.2)
            ix=tr[keep]; sizes.append(len(ix))
            model=make_pipeline(StandardScaler(),SVC(C=5,kernel='rbf',gamma='scale'))
            model.fit(x[ix],y[ix]); experts.append(model)
        ev=np.column_stack([m.predict(x[va]) for m in experts]); et=np.column_stack([m.predict(x[te]) for m in experts])
        zv=np.c_[x[va][:,feat],pv]; zt=np.c_[x[te][:,feat],pt]
        targets=(ev==y[va,None]).astype(float)-(lv==y[va]).astype(float)[:,None]
        reg=RandomForestRegressor(n_estimators=150,max_depth=6,min_samples_leaf=15,max_features=1.0,random_state=seed,n_jobs=1)
        reg.fit(zv,targets); gains=reg.predict(zt)
        quality=(ev==y[va,None]).mean(0)
        conf=(1-pt.max(1))[:,None]*quality[None,:]
        class_quality=np.vstack([((ev[lv==k]==y[va][lv==k,None]).sum(0)+1)/((lv==k).sum()+2) for k in range(pv.shape[1])])
        class_scores=class_quality[lt]-pt.max(1)[:,None]
        oracle=(et==y[te,None]).astype(float)-(lt==y[te]).astype(float)[:,None]
        rng=np.random.default_rng(200000+seed)
        availability_uniform=rng.random((len(te),3)); random_scores=rng.random((len(te),3))
        # Store row order and model outputs for an audit without retraining.
        arrays={'train_ids':tr,'router_ids':va,'test_ids':te,'y_test':y[te],'local_predictions':lt,'expert_predictions':et,'gain_scores':gains,'confidence_scores':conf,'class_scores':class_scores,'random_scores':random_scores,'availability_uniform':availability_uniform}
        np.savez_compressed(OUT/f'predictions_{name}_{seed:02}.npz',**arrays)
        metadata.append({'dataset':name,'seed':seed,'train':len(tr),'router':len(va),'test':len(te),'expert_train_sizes':sizes,'local_accuracy':float((lt==y[te]).mean()),'expert_test_accuracies':(et==y[te,None]).mean(0).tolist(),'data_sha256':hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()})
        allocs={}
        for budget_fraction in P['budgets']:
          for outage in P['outages']:
            avail=availability_uniform>=outage
            for method in methods:
                pred=lt.copy(); attempted=0; calls=0; failures=0; maxload=0; elapsed=0.; zs=[]
                for begin in range(0,len(te),P['batch_size']):
                    sl=slice(begin,min(begin+P['batch_size'],len(te))); n=len(lt[sl]); cap=int(np.floor(P['expert_capacity_fraction']*n)); budget=int(np.floor(budget_fraction*n))
                    t=time.perf_counter()
                    if method=='local': z=np.zeros((n,3),dtype=np.int8)
                    else:
                        scores={'random_flow':random_scores,'confidence_flow':conf,'class_flow':class_scores,'gain_greedy':gains,'gain_flow':gains,'blind_flow':gains,'oracle_flow':oracle}[method][sl]
                        mask=np.ones((n,3),bool) if method=='blind_flow' else avail[sl]
                        z=allocate(scores,mask,cap,budget,method=='gain_greedy')
                    elapsed+=time.perf_counter()-t
                    attempted+=int(z.sum()); executed=z*avail[sl]; calls+=int(executed.sum()); failures+=int((z-executed).sum()); maxload=max(maxload,int(z.sum(0).max()))
                    rows,cols=np.nonzero(executed); pred[begin+rows]=et[begin+rows,cols]; zs.append(z)
                allocs[f'{method}_b{budget_fraction}_p{outage}']=np.concatenate(zs)
                records.append({'dataset':name,'seed':seed,'budget':budget_fraction,'outage':outage,'method':method,'n_test':len(te),'accuracy':float((pred==y[te]).mean()),'macro_f1':f1_score(y[te],pred,average='macro'),'attempt_rate':attempted/len(te),'success_rate':calls/len(te),'failure_rate':failures/len(te),'routing_ms_per_batch':1000*elapsed/len(zs)})
        np.savez_compressed(OUT/f'allocations_{name}_{seed:02}.npz',**allocs)
        pd.DataFrame(records).to_csv(OUT/'metrics.csv',index=False)
        (OUT/'data_metadata.json').write_text(json.dumps(metadata,indent=2))
        print(f'{name} seed={seed:02} local={metadata[-1]["local_accuracy"]:.3f} elapsed={time.time()-start:.1f}s',flush=True)
    versions={'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'scikit_learn':sklearn.__version__,'pandas':pd.__version__,'platform':platform.platform(),'protocol_sha256':hashlib.sha256((ROOT/'Code_and_Data/base_protocol.json').read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'elapsed_seconds':time.time()-start}
    (OUT/'environment.json').write_text(json.dumps(versions,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1): run()
