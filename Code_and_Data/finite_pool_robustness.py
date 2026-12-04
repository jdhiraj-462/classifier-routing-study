"""Broader finite-pool known-mean mechanism control, exhaustive assignment reference."""
from pathlib import Path
import json,itertools,time,hashlib
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent.parent;O=R/'Results/Service_and_Robustness';P=json.loads((R/'Code_and_Data/service_protocol.json').read_text())['mechanism_robustness']
choices=np.array(list(itertools.product(range(-1,3),repeat=4)));Z=np.zeros((len(choices),4,3),np.int8)
for k,a in enumerate(choices):
 for i,j in enumerate(a):
  if j>=0:Z[k,i,j]=1
def exact(g,mask,cap):
 val=np.round(np.einsum('kij,nij->nk',Z,g),12);invalid=(Z.sum(1)>cap).any(1)[None,:]|(np.einsum('kij,nij->nk',Z,~mask)>0);val[invalid]=-np.inf
 return Z[val.argmax(1)]
def greedy(g,mask,cap):
 out=np.zeros_like(g,dtype=np.int8)
 for b in range(len(g)):
  used=np.zeros(3,int);taken=np.zeros(4,bool)
  for edge in np.argsort(-g[b].ravel(),kind='stable'):
   i,j=divmod(int(edge),3)
   if g[b,i,j]>0 and mask[b,i,j] and not taken[i] and used[j]<cap:out[b,i,j]=1;used[j]+=1;taken[i]=True
 return out
if __name__=='__main__':
 start=time.time();rows=[];grid=list(itertools.product(P['capacities'],P['structures'],P['noise'],P['scales'],P['delay']))
 for seed in range(P['seeds']):
  rng=np.random.default_rng(4000000+seed);n=P['blocks'];base=rng.uniform(-.1,.4,(n,4,3));normal=rng.normal(size=base.shape);lap=rng.laplace(scale=1/np.sqrt(2),size=base.shape);bias=np.broadcast_to(rng.normal(size=(n,1,3)),base.shape);seen=rng.random((n,3))<.75;saved=dict(base=base,normal=normal,laplace=lap,bias=bias,seen=seen)
  for cid,(cap,struct,noise,sd,delay) in enumerate(grid):
   if struct=='independent':g=base.copy()
   elif struct=='redundant':g=np.repeat(base[:,:,:1],3,axis=2)
   else:
    g=base*.3
    for i in range(4):g[:,i,i%3]=.25+.15*(base[:,i,i%3]+.1)/.5
   est=np.clip(g+sd*dict(gaussian=normal,laplace=lap,provider_bias=bias)[noise],-.5,.5);r=.75+(seen-.75)*.6**(delay+1);r=np.broadcast_to(r[:,None,:],g.shape);mask=np.ones_like(g,bool);prune=np.broadcast_to(seen[:,None,:],g.shape)
   trueu=r*g-P['cost']-P['failure_penalty']*(1-r);oracle=exact(trueu,mask,cap);opt=(oracle*trueu).sum()/n/4
   alloc=dict(blind_exact=exact(est,mask,cap),prune_exact=exact(est,prune,cap),prune_greedy=greedy(est,prune,cap),completion_exact=exact(r*est-P['cost']-P['failure_penalty']*(1-r),mask,cap))
   for method,z in alloc.items():
    eu=(z*trueu).sum()/n/4;regret=opt-eu;assert regret>=-1e-12
    if method=='completion_exact' and sd==0:assert abs(regret)<1e-12
    rows.append(dict(seed=seed,condition=cid,capacity=cap,structure=struct,noise=noise,scale=sd,delay=delay,method=method,expected_accuracy=.5+(z*r*g).sum()/n/4,expected_utility=.5+eu,conditional_regret=regret,attempt_rate=z.sum()/n/4))
    saved[f'{cid}_{method}']=z
  np.savez_compressed(O/f'robustness_{seed:02}.npz',**saved)
 df=pd.DataFrame(rows);df.to_csv(O/'robustness.csv',index=False)
 (O/'robustness_execution.json').write_text(json.dumps(dict(rows=len(rows),conditions=len(grid),blocks=P['blocks'],seeds=P['seeds'],elapsed_s=time.time()-start,protocol_sha256=hashlib.sha256((R/'Code_and_Data/service_protocol.json').read_bytes()).hexdigest()),indent=2))
 print(len(rows),time.time()-start)
