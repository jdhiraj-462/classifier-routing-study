from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent.parent;O=R/'Results/Service_and_Robustness'
def md(df):
 return '| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+''.join('| '+' | '.join(f'{x:.5f}' if isinstance(x,(float,np.floating)) else str(x) for x in row)+' |\n' for row in df.itertuples(index=False,name=None))
d=pd.read_csv(O/'operational.csv');keys=['dataset','regime','delay','charge','penalty','method'];means=d.groupby(keys,as_index=False).mean(numeric_only=True);means.to_csv(O/'operational_condition_means.csv',index=False)
w=d.pivot(index=['dataset','seed','regime','delay','charge','penalty'],columns='method',values='utility');diff=(w.completion_gate-w.gain_pruned)*100;stats=[];rng=np.random.default_rng(420004)
for key,s in diff.groupby(level=['dataset','regime','delay','charge','penalty']):
 a=s.to_numpy();boot=rng.choice(a,(10000,len(a)),replace=True).mean(1);stats.append(dict(zip(['dataset','regime','delay','charge','penalty'],key),mean_pp=a.mean(),min_seed_pp=a.min(),max_seed_pp=a.max(),descriptive_low=np.quantile(boot,.025),descriptive_high=np.quantile(boot,.975)))
pd.DataFrame(stats).to_csv(O/'operational_paired_differences.csv',index=False)
# Joint prototype table: per-trial quantities, not pooled independent requests.
prows=[]
for f in sorted((R/'Results/Mechanisms_and_HTTP').glob('prototype_requests_*.csv')):
 q=pd.read_csv(f);rate=q.rate.iloc[0];hb=q.heartbeat_s.iloc[0];rep=q.rep.iloc[0];h=pd.read_csv(R/'Results/Mechanisms_and_HTTP'/f'prototype_heartbeats_{rate}_{hb}_{rep}.csv')
 for phase,a in q.groupby('phase'):
  if phase=='warm':continue
  lo={'baseline':.5,'outage_overload':1.5,'recovery':2.0}[phase];hi={'baseline':1.5,'outage_overload':2.0,'recovery':3.0}[phase]
  hh=h[(h.time_s>=lo)&(h.time_s<hi)];ages=[]
  for rr in a[a.attempt].itertuples():
   t=rr.scheduled_s+rr.dispatch_lag_ms/1000;past=h[(h.partner==rr.partner)&(h.time_s<=t)&(h.status==200)]
   if len(past):ages.append(1000*(t-past.time_s.max()))
  prows.append(dict(rate=rate,heartbeat_s=hb,rep=rep,phase=phase,requests=len(a),accuracy=a.correct.mean(),local_counterfactual_accuracy=(a.local_prediction==a.label).mean(),completion=a.returned_partner.sum()/max(1,a.attempt.sum()),attempt_rate=a.attempt.mean(),p50_ms=a.latency_ms.quantile(.5),p95_ms=a.latency_ms.quantile(.95),p99_ms=a.latency_ms.quantile(.99),achieved_dispatch_per_s=len(a)/(hi-lo),heartbeat_json_bytes=hh.json_payload_bytes.sum(),mean_last_heartbeat_age_ms=np.mean(ages) if ages else np.nan,rejection_rate=a.status.isin([429,503]).mean(),transport_failure_rate=((a.status==0)&a.attempt).mean()))
pr=pd.DataFrame(prows);pr.to_csv(O/'prototype_joint.csv',index=False);pr.groupby(['rate','heartbeat_s','phase']).agg(['mean','std','min','max']).to_csv(O/'prototype_joint_summary.csv')
r=pd.read_csv(O/'robustness.csv');rw=r.pivot(index=['seed','condition','capacity','structure','noise','scale','delay'],columns='method',values='expected_accuracy');rw['exact_minus_greedy_pp']=100*(rw.prune_exact-rw.prune_greedy);rr=rw.reset_index().groupby(['condition','capacity','structure','noise','scale','delay'],as_index=False).exact_minus_greedy_pp.agg(['mean','min','max']).reset_index();rr.to_csv(O/'robustness_condition_gaps.csv',index=False)
fig,axs=plt.subplots(1,3,figsize=(10,3.4),sharey=True)
for ax,(cap,g) in zip(axs,rw.reset_index().groupby('capacity')):
 for k,struct in enumerate(['independent','redundant','specialized']):
  v=g[g.structure==struct].groupby(['condition','scale']).exact_minus_greedy_pp.mean().reset_index();ax.scatter(v.scale+(k-1)*.009,v.exact_minus_greedy_pp,s=15,alpha=.65,label=struct)
 ax.axhline(0,color='gray',lw=.6);ax.set(title=f'Capacity {cap} per partner',xlabel='Score error scale');ax.set_xticks([0,.1,.25])
axs[0].set_ylabel('Exact minus greedy accuracy (pp)');axs[-1].legend(fontsize=7);fig.tight_layout();fig.savefig(R/'Figures/finite_pool_robustness.png',dpi=200);plt.close(fig)
summary=d[d.charge==.01].groupby(['dataset','method'],as_index=False)[['accuracy','utility','attempt_rate','success_rate','unready_reject_rate','capacity_reject_rate','timeout_rate','execution_fail_rate','p95_response_ms']].mean()
text='# Fourth revision supplementary results\n\nAll simulations are designed conditions. Seed intervals describe the repeated-split procedure; overlapping source records preclude treating these as independent domain confidence intervals. Condition means are equal-weight summaries of the declared grid, not prevalence estimates. Costs are normalized sensitivity parameters, not money.\n\n## Learned completion comparison\n\n'+md(summary)+'\nFull joint results and paired differences for every dataset/regime/delay/cost are in operational_condition_means.csv and operational_paired_differences.csv. Accuracy and completion fractions have denominator all requests except completion_given_attempt. Simulated response times count only additional delegation delay; local compute is zero by convention.\n\n## All finite-pool control conditions\n\n'+md(rr)+'\n## Joint HTTP measurements\n\n'+md(pr)+'\nThese are reconstructed original trial logs, not new runs. Last-heartbeat age is reconstructed from logged observation times and is an approximation, not the exact internal cache-read timestamp. JSON traffic excludes headers and transport overhead. Local accuracy is a paired counterfactual using saved local predictions; local-only wall-clock performance was not measured. Achieved dispatch rate is requests scheduled in each phase divided by phase duration, not steady-state successful throughput. Standard deviations and ranges across three trials are in prototype_joint_summary.csv. Worker count and queue capacity were fixed, not subjected to a sensitivity study.\n'
(O/'Supplementary_Round4_Results.md').write_text(text)
print('summaries',len(d),len(r),len(pr))
