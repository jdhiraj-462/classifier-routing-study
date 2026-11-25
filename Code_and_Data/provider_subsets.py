"""Every partner subset under a common total capacity target."""
from pathlib import Path
import itertools,time
import numpy as np,pandas as pd
from benchmark_models import allocate
R=Path(__file__).resolve().parent.parent;O=R/'Results/Mechanisms_and_HTTP'
if __name__=='__main__':
 rows=[]
 for name,seed in itertools.product(['digits','synthetic','dry_bean','wdbc'],range(20)):
  root=R/('Results/Cleaned_Predictions' if name in ['dry_bean','wdbc'] else 'Results/Benchmark_Predictions');a=dict(np.load(root/f'predictions_{name}_heterogeneous_{seed:02}.npz'));N=len(a['y_test'])
  for count in [1,2,3]:
   for sub in itertools.combinations(range(3),count):
    g=a['gain_scores'][:,sub];mask=a['availability_uniform'][:,sub]>=.25
    for method in ['gain_flow','gain_greedy']:
     zs=[];totalcap=0
     for beg in range(0,N,64):
      n=min(64,N-beg);cap=int(.5*n/count);totalcap+=cap*count
      zs.append(allocate(g[beg:beg+n],mask[beg:beg+n],cap,int(.4*n),method=='gain_greedy'))
     z=np.concatenate(zs);pred=a['local_predictions'].copy();ii,jj=np.nonzero(z);pred[ii]=a['expert_predictions'][ii,np.array(sub)[jj]]
     assert (z<=mask).all()
     rows.append(dict(dataset=name,seed=seed,count=count,subset=''.join(map(str,sub)),method=method,accuracy=(pred==a['y_test']).mean(),predicted_objective=(z*g).sum(),attempt_rate=z.sum()/N,rounded_capacity_per_request=totalcap/N))
 pd.DataFrame(rows).to_csv(O/'partner_subsets.csv',index=False);print('Subset rows',len(rows))
