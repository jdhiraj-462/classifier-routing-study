"""Paired service-mechanism stress experiment; parameters fixed in protocol JSON."""
import hashlib,json,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from model_primitives import allocate

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'Results/State_Stress'
SPEC=json.loads((ROOT/'Code_and_Data/cleaned_benchmark_protocol.json').read_text())['service_stress']

def cache_root(name):
    return ROOT/('Results/Cleaned_Predictions' if name in ['dry_bean','wdbc'] else 'Results/Benchmark_Predictions')

def potential(n,seed):
    nb=(n+63)//64;rng=np.random.default_rng(900000+seed)
    return dict(state_uniform=rng.random((2*nb+8,3)),race_uniform=rng.random((nb,3,64)),backlog_uniform=rng.random((nb,3)),job_duration_ms=rng.lognormal(np.log(np.array([8,12,18]))-.35**2/2,.35,size=(n,3)),execution_failure=rng.random((n,3))<.05)

def events(u,cfg):
    q=u['state_uniform'];q=np.repeat(q[:,:1],3,axis=1) if cfg['synchronized'] else q
    states=np.zeros(q.shape,bool);states[0]=q[0]<.75
    for t in range(1,len(q)):
        states[t]=np.where(states[t-1],q[t]>=cfg['down'],q[t]<cfg['up'])
    backlog=poisson.ppf(u['backlog_uniform'],cfg['backlog']).astype(int)
    return states,backlog

def simulate(a,u,cfg,delay,method):
    nall=len(a['y_test']);elig=a['availability_uniform']>=.25
    states,backlog=events(u,cfg)
    assigned=np.zeros((nall,3),np.int8);status=assigned.copy();latency=np.zeros(nall)
    for batch,beg in enumerate(range(0,nall,64)):
        end=min(beg+64,nall);n=end-beg;cap=int(.25*n);t=3+2*batch
        seen=elig[beg:end]&states[t-delay]
        z=allocate(a['gain_scores'][beg:end],np.ones((n,3),bool) if method=='blind_flow' else seen,cap,int(.4*n),method=='gain_greedy')
        assigned[beg:end]=z
        free=cap-(u['race_uniform'][batch,:,:cap]<cfg['race']).sum(1)
        used=np.zeros(3,int)
        workers=np.repeat((backlog[batch]*np.array([8,12,18])/2)[:,None],2,axis=1).astype(float)
        for i,j in zip(*np.nonzero(z)):
            ix=beg+i
            if not elig[ix,j] or not states[t+1,j]:code=2;latency[ix]=1
            elif used[j]>=free[j]:code=3;latency[ix]=1
            else:
                used[j]+=1;k=workers[j].argmin();workers[j,k]+=u['job_duration_ms'][ix,j]
                latency[ix]=min(workers[j,k],cfg['deadline_ms'])
                code=4 if workers[j,k]>cfg['deadline_ms'] else 5 if u['execution_failure'][ix,j] else 1
            status[ix,j]=code
    success=status==1
    pred=a['local_predictions'].copy();ii,jj=np.nonzero(success);pred[ii]=a['expert_predictions'][ii,jj]
    row=dict(accuracy=(pred==a['y_test']).mean(),macro_f1=f1_score(a['y_test'],pred,average='macro'),attempt_rate=assigned.sum()/nall,success_rate=success.sum()/nall,unready_reject_rate=(status==2).sum()/nall,capacity_reject_rate=(status==3).sum()/nall,timeout_rate=(status==4).sum()/nall,execution_fail_rate=(status==5).sum()/nall,mean_response_ms=latency.mean(),p95_response_ms=np.quantile(latency,.95),predicted_objective=(assigned*a['gain_scores']).sum())
    return row,dict(assigned=assigned,status=status,latency=latency)

def worker(item):
    name,seed=item;rows=[]
    with threadpool_limits(limits=1):
            root=cache_root(name);tag=f'{name}_heterogeneous_{seed:02}'
            base=dict(np.load(root/f'predictions_{tag}.npz'));u=potential(len(base['y_test']),seed)
            np.savez_compressed(OUT/f'events_{name}_{seed:02}.npz',**u)
            for view in SPEC['views']:
                a=base if view=='restricted' else dict(np.load(root/f'full_view_{tag}.npz'))
                assert np.array_equal(base['test_ids'],a['test_ids'])
                for regime,cfg in SPEC['regimes'].items():
                    output={}
                    for delay in SPEC['delays']:
                        for method in SPEC['methods']:
                            row,z=simulate(a,u,cfg,delay,method)
                            rows.append(dict(dataset=name,seed=seed,view=view,regime=regime,delay=delay,method=method,**row))
                            for k,val in z.items():output[f'{method}_d{delay}_{k}']=val
                    np.savez_compressed(OUT/f'outcomes_{name}_{seed:02}_{view}_{regime}.npz',**output)
    return rows

def run():
    OUT.mkdir(exist_ok=True);rows=[];start=time.time()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for result in pool.map(worker,[(n,s) for n in SPEC['datasets'] for s in SPEC['seeds']]):
            rows.extend(result)
            pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)
            print(result[0]['dataset'],result[0]['seed'],'elapsed',round(time.time()-start,1),flush=True)
    assert len(rows)==SPEC['rows']
    (OUT/'execution.json').write_text(json.dumps(dict(rows=len(rows),seconds=time.time()-start,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=hashlib.sha256((ROOT/'Code_and_Data/cleaned_benchmark_protocol.json').read_bytes()).hexdigest()),indent=2)+'\n')

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
