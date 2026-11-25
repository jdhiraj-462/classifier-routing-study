"""Constructed conditional-gain experiment; all means known, no empirical-fit claim."""
from pathlib import Path
import itertools,json,hashlib,time
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent.parent;O=R/'Results/Mechanisms_and_HTTP';O.mkdir(exist_ok=True)
ASSIGN=np.array(list(itertools.product([-1,0,1],repeat=2)),dtype=np.int8)
Z=np.zeros((9,2,2),np.int8)
for k,a in enumerate(ASSIGN):
 for i,j in enumerate(a):
  if j>=0:Z[k,i,j]=1
def exact(g,mask,cap):
 value=np.einsum('kij,nij->nk',Z,g)
 invalid=(Z.sum(1)>cap).any(1)[None,:] | np.einsum('kij,nij->nk',Z,~mask).astype(bool)
 value[invalid]=-np.inf
 return Z[value.argmax(1)]
def greedy(g,mask,cap):
 z=np.zeros_like(g,dtype=np.int8)
 for n in range(len(g)):
  used=[0,0];taken=[False,False]
  for k in np.argsort(-g[n].ravel(),kind='stable'):
   i,j=divmod(int(k),2)
   if g[n,i,j]>0 and mask[n,i,j] and not taken[i] and used[j]<cap:z[n,i,j]=1;used[j]+=1;taken[i]=True
 return z
if __name__=='__main__':
 spec=json.loads((R/'Code_and_Data/mechanism_protocol.json').read_text())['mechanism'];rows=[];start=time.time()
 grid=list(itertools.product(spec['capacities'],spec['stationary_outage'],spec['heartbeat_delay'],spec['score_noise_sd'],spec['complementarity'],spec['cost_scale'],spec['failure_penalty']))
 for seed in spec['seeds']:
  n=spec['pairs_per_seed'];rng=np.random.default_rng(1200000+seed);state_u=rng.random((n,2));completion_u=rng.random((n,2));noise=rng.normal(size=(n,2,2));local_u=rng.random((n,2));partner_u=rng.random((n,2,2));saved={}
  for cid,(cap,outage,delay,sd,comp,cost,penalty) in enumerate(grid):
   g=np.broadcast_to(np.array(spec['gains_'+comp]),(n,2,2));est=np.clip(g+sd*noise,-.5,.5)
   observed=state_u>=outage;r=(1-outage)+(observed-(1-outage))*.6**(delay+1);rp=np.broadcast_to(r[:,None,:],g.shape)
   done=completion_u<r;local=local_u<.5;partner=partner_u<(.5+g);trueg=rp*g
   charge=cost*np.array(spec['costs']);utility=trueg-charge-penalty*(1-rp);allmask=np.ones_like(g,bool);pruned=np.broadcast_to(observed[:,None,:],g.shape)
   oracle=exact(utility,allmask,cap);oracle_value=np.einsum('nij,nij->n',oracle,utility).mean()/2
   allocations={'blind_exact':exact(est,allmask,cap),'prune_exact':exact(est,pruned,cap),'prune_greedy':greedy(est,pruned,cap),'completion_exact':exact(rp*est-charge-penalty*(1-rp),allmask,cap)}
   for method,z in allocations.items():
    realized=((partner-local[:,:,None])*1.0) if False else partner.astype(float)-local[:,:,None].astype(float)
    success=z*done[:,None,:];expected_accuracy=.5+(z*trueg).sum()/n/2
    acc=local.mean()+(success*realized).sum()/n/2
    eu=(z*utility).sum()/n/2;realutility=acc-(z*charge).sum()/n/2-penalty*(z-success).sum()/n/2
    assert (z.sum(2)<=1).all() and (z.sum(1)<=cap).all()
    regret=oracle_value-eu;assert regret>=-1e-10
    rows.append(dict(seed=seed,condition=cid,capacity=cap,outage=outage,delay=delay,noise_sd=sd,complementarity=comp,cost_scale=cost,failure_penalty=penalty,method=method,expected_accuracy=expected_accuracy,realized_accuracy=acc,expected_utility=.5+eu,realized_utility=realutility,conditional_regret=regret,estimated_objective=(z*est).sum()/n/2,attempt_rate=z.sum()/n/2,assignment_difference_from_prune_greedy=np.any(z!=allocations['prune_greedy'],axis=(1,2)).mean()))
    saved[f'{cid}_{method}']=z
   assert (allocations['prune_exact']*est).sum()+1e-10 >=(allocations['prune_greedy']*est).sum()
   if sd==0:assert abs((allocations['completion_exact']*utility).sum()/n/2-oracle_value)<1e-10
  np.savez_compressed(O/f'mechanism_{seed:02}.npz',state_u=state_u,completion_u=completion_u,noise=noise,local_u=local_u,partner_u=partner_u,**saved)
 df=pd.DataFrame(rows);df.to_csv(O/'mechanism.csv',index=False)
 df.groupby(['capacity','outage','delay','noise_sd','complementarity','cost_scale','failure_penalty','method'],as_index=False).mean(numeric_only=True).to_csv(O/'mechanism_means.csv',index=False)
 (O/'mechanism_execution.json').write_text(json.dumps({'rows':len(df),'conditions':len(grid),'seeds':20,'elapsed_s':time.time()-start,'protocol_sha256':hashlib.sha256((R/'Code_and_Data/mechanism_protocol.json').read_bytes()).hexdigest(),'analytic_specialized_zero_outage_zero_noise_regret_per_request':.125,'interpretation':'Designed disjoint two-request two-partner bottlenecks, not observed independent service domains. Exact selection exhaustively enumerates the nine possible request choices.'},indent=2))
 print('Mechanism rows',len(df),flush=True)
