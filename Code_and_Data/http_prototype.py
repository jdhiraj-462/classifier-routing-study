"""Single-host HTTP prototype with actual predictor processes and persistent queues.

No production, privacy, WAN, or independent-organization claim is made.
"""
from pathlib import Path
import json,time,threading,multiprocessing as mp,urllib.request,urllib.error
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
from sklearn.datasets import load_digits
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits
R=Path(__file__).resolve().parent.parent;O=R/'Results/Mechanisms_and_HTTP'

def server(j,conn,epoch):
 threadpool_limits(limits=1)
 ds=load_digits();x,y=ds.data,ds.target;a=np.load(R/'Results/Benchmark_Predictions/predictions_digits_heterogeneous_00.npz');tr=a['train_ids'];te=a['test_ids']
 rng=np.random.default_rng(100000+j);ix=tr[rng.random(len(tr))<np.where(y[tr]%3==j,.9,.2)]
 model=make_pipeline(StandardScaler(),SVC(C=5,kernel='rbf',gamma='scale')) if j==0 else RandomForestClassifier(n_estimators=200,min_samples_leaf=2,max_features='sqrt',random_state=0,n_jobs=1) if j==1 else make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=7,weights='distance',n_jobs=1))
 model.fit(x[ix],y[ix]);assert np.array_equal(model.predict(x[te]),a['expert_predictions'][:,j])
 pool=ThreadPoolExecutor(max_workers=2);slots=threading.BoundedSemaphore(8);lock=threading.Lock();stats={'pending':0,'peak':0,'completed':0,'rejected':0};events=[]
 def ready():return not (j==0 and 1.5<=time.monotonic()-epoch.value<2.0)
 class Handler(BaseHTTPRequestHandler):
  def log_message(self,*args):pass
  def respond(self,code,obj):
   body=json.dumps(obj,separators=(',',':')).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers()
   try:self.wfile.write(body)
   except (BrokenPipeError,ConnectionResetError):pass
  def do_GET(self):
   if self.path=='/state':
    with lock:s=dict(stats)
    self.respond(200,dict(ready=ready(),free=8-s['pending'],schema_version=1,predictor_version='digits-seed0',**s))
   elif self.path=='/events':self.respond(200,events)
   else:self.respond(404,{'error':'path'})
  def do_POST(self):
   tick=time.monotonic()
   try:
    req=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
    assert set(req)=={'request_id','record_id','schema_version'} and req['schema_version']==1
    assert type(req['record_id']) is int and 0<=req['record_id']<len(te) and type(req['request_id']) is int
   except Exception:self.respond(400,{'error':'schema'});return
   if not ready():self.respond(503,{'error':'unready'});return
   if not slots.acquire(False):
    with lock:stats['rejected']+=1
    self.respond(429,{'error':'capacity'});return
   with lock:stats['pending']+=1;stats['peak']=max(stats['peak'],stats['pending'])
   def work():
    begin=time.monotonic()
    try:
     # Deliberately injected workload, alongside real model inference.
     time.sleep([.015,.025,.035][j]+.002*(req['request_id']%5))
     infer=time.monotonic();pred=int(model.predict(x[te[req['record_id']]][None,:])[0]);end=time.monotonic()
     with lock:events.append(dict(request_id=req['request_id'],partner=j,accepted_s=tick-epoch.value,queue_ms=1000*(begin-tick),service_ms=1000*(end-begin),inference_ms=1000*(end-infer),completion_s=end-epoch.value));stats['completed']+=1
     return {'request_id':req['request_id'],'record_id':req['record_id'],'prediction':pred,'schema_version':1}
    finally:
     with lock:stats['pending']-=1
     slots.release()
   self.respond(200,pool.submit(work).result())
 http=ThreadingHTTPServer(('127.0.0.1',0),Handler);http.daemon_threads=True;conn.send(http.server_port);conn.close();http.serve_forever()

def call(port,path,payload=None,timeout=.1):
 body=None if payload is None else json.dumps(payload,separators=(',',':')).encode();start=time.monotonic()
 try:
  with urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}{path}',data=body,headers={'Content-Type':'application/json'}),timeout=timeout) as response:raw=response.read();code=response.status
 except urllib.error.HTTPError as e:raw=e.read();code=e.code
 except Exception:return 0,{},1000*(time.monotonic()-start),len(body or b'')
 return code,json.loads(raw),1000*(time.monotonic()-start),len(raw)+len(body or b'')

def trial(rate,interval,rep):
 ctx=mp.get_context('spawn');epoch=ctx.Value('d',0);servers=[];ports=[]
 for j in range(3):
  parent,child=ctx.Pipe(False);p=ctx.Process(target=server,args=(j,child,epoch));p.start();ports.append(parent.recv());servers.append(p)
 probes=[]
 for payload in [{'request_id':-1,'record_id':0,'schema_version':2},{'request_id':-1,'schema_version':1},{'request_id':-1,'record_id':999999,'schema_version':1}]:probes.append(call(ports[0],'/predict',payload)[0])
 assert probes==[400,400,400]
 a=dict(np.load(R/'Results/Benchmark_Predictions/predictions_digits_heterogeneous_00.npz'));states=[{'ready':True,'free':8} for _ in ports];lock=threading.Lock();stop=threading.Event();heart=[];rows=[]
 epoch.value=time.monotonic()
 def heartbeat():
  while not stop.is_set():
   cycle=time.monotonic()
   for j,port in enumerate(ports):
    code,obj,ms,bytes_=call(port,'/state',timeout=.2)
    with lock:
     if code==200:states[j]=obj
     heart.append(dict(partner=j,time_s=time.monotonic()-epoch.value,status=code,roundtrip_ms=ms,json_payload_bytes=bytes_,pending=obj.get('pending',-1)))
   stop.wait(max(0,interval-(time.monotonic()-cycle)))
 ht=threading.Thread(target=heartbeat);ht.start()
 rng=np.random.default_rng(1400000+rep);arrivals=[];t=0
 # Poisson proposals at the maximum rate, thinned outside the overload phase.
 while t<3:
  t+=rng.exponential(1/(rate*4))
  if t<3 and (1.5<=t<2 or rng.random()<.25):arrivals.append(t)
 def request(k,scheduled):
  begin=time.monotonic();ix=k%len(a['y_test']);base=int(a['local_predictions'][ix]);pred=base
  with lock:avail=np.array([s['ready'] and s['free']>0 for s in states])
  g=a['gain_scores'][ix].copy();g[~avail]=-np.inf;j=int(g.argmax());attempt=bool(g[j]>0);status=200;payload_bytes=0;service_ms=0;fallback=False
  if attempt:
   status,obj,service_ms,payload_bytes=call(ports[j],'/predict',dict(request_id=k,record_id=ix,schema_version=1),timeout=.1)
   if status==200 and obj.get('request_id')==k and obj.get('record_id')==ix and obj.get('schema_version')==1 and time.monotonic()-begin<=.1:pred=obj['prediction']
   else:fallback=True
  finish=time.monotonic();phase='warm' if scheduled<.5 else 'baseline' if scheduled<1.5 else 'outage_overload' if scheduled<2 else 'recovery'
  assert not fallback or pred==base
  return dict(rate=rate,heartbeat_s=interval,rep=rep,request_id=k,record_id=ix,phase=phase,scheduled_s=scheduled,dispatch_lag_ms=1000*(begin-epoch.value-scheduled),latency_ms=1000*(finish-begin),attempt=attempt,partner=j if attempt else -1,status=status,fallback=fallback,prediction=int(pred),local_prediction=base,label=int(a['y_test'][ix]),correct=pred==a['y_test'][ix],json_payload_bytes=payload_bytes,deadline_met=finish-begin<=.1,returned_partner=attempt and not fallback)
 with ThreadPoolExecutor(max_workers=96) as ex:
  fut=[]
  for k,t in enumerate(arrivals):
   wait=epoch.value+t-time.monotonic()
   if wait>0:time.sleep(wait)
   fut.append(ex.submit(request,k,t))
  rows=[f.result() for f in fut]
 stop.set();ht.join();events=[];final=[]
 # Drain already accepted jobs to measure persistent-queue recovery.
 for port in ports:
  until=time.monotonic()+2
  while time.monotonic()<until:
   code,obj,_,_=call(port,'/state',timeout=.3)
   if code==200 and obj['pending']==0:break
   time.sleep(.01)
  final.append(obj);code,e,_,_=call(port,'/events',timeout=1);assert code==200;events+=e
 for p in servers:p.terminate();p.join()
 tag=f'{rate}_{interval}_{rep}';pd.DataFrame(rows).to_csv(O/f'prototype_requests_{tag}.csv',index=False);pd.DataFrame(heart).to_csv(O/f'prototype_heartbeats_{tag}.csv',index=False);pd.DataFrame(events).to_csv(O/f'prototype_service_{tag}.csv',index=False)
 summary=[]
 for phase,df in pd.DataFrame(rows).query("phase!='warm'").groupby('phase'):
  summary.append(dict(rate=rate,heartbeat_s=interval,rep=rep,phase=phase,requests=len(df),accuracy=df.correct.mean(),attempt_rate=df.attempt.mean(),completion_rate=df.returned_partner.sum()/max(1,df.attempt.sum()),fallbacks=int(df.fallback.sum()),admission_rejections=int((df.status==429).sum()),unready_rejections=int((df.status==503).sum()),transport_timeout=int((df.status==0).sum()),p95_ms=df.latency_ms.quantile(.95),p99_ms=df.latency_ms.quantile(.99),max_dispatch_lag_ms=df.dispatch_lag_ms.max(),deadline_rate=df.deadline_met.mean()))
 return summary,dict(rate=rate,heartbeat_s=interval,rep=rep,heartbeat_count=len(heart),heartbeat_json_bytes=sum(h['json_payload_bytes'] for h in heart),heartbeat_roundtrip_ms=float(np.mean([h['roundtrip_ms'] for h in heart])),peak_pending=max(s['peak'] for s in final),final_pending=sum(s['pending'] for s in final),schema_rejections=probes,partner_predictions_verified=True)

def pending_coordinator(port,ready_ev):
 class CoordinatorHandler(BaseHTTPRequestHandler):
  def log_message(self,*_):pass
  def do_POST(self):
   self.rfile.read(int(self.headers.get('Content-Length',0)))
   ready_ev.set()
   time.sleep(10)
 srv=ThreadingHTTPServer(('127.0.0.1',port),CoordinatorHandler)
 srv.serve_forever()

if __name__=='__main__':
 rows=[];overheads=[]
 for rate in [40,160]:
  for interval in [.02,.2]:
   for rep in range(3):
    s,o=trial(rate,interval,rep);rows+=s;overheads.append(o);print(rate,interval,rep,flush=True)
 pd.DataFrame(rows).to_csv(O/'prototype_summary.csv',index=False);pd.DataFrame(overheads).to_csv(O/'prototype_overhead.csv',index=False)
 ctx=mp.get_context('spawn');ready_ev=ctx.Event();coord_port=free_port()
 p=ctx.Process(target=pending_coordinator,args=(coord_port,ready_ev));p.start()
 time.sleep(.15)
 a=np.load(R/'Results/Benchmark_Predictions/predictions_digits_heterogeneous_00.npz');local=int(a['local_predictions'][0])
 start=time.monotonic();result=None;killed=False
 def kill_after_accept():
  if ready_ev.wait(2.0):
   p.terminate();p.join()
 killer=threading.Thread(target=kill_after_accept,daemon=True);killer.start()
 try:
  req=urllib.request.Request(f'http://127.0.0.1:{coord_port}/route',data=json.dumps({'row':0}).encode(),headers={'Content-Type':'application/json'})
  with urllib.request.urlopen(req,timeout=.15) as resp:
   result=json.loads(resp.read())['prediction']
 except Exception:
  killed=True;result=local
 killer.join(timeout=1.0)
 if p.is_alive():p.terminate();p.join()
 (O/'prototype_fault_probe.json').write_text(json.dumps({'coordinator_process_killed':killed,'caller_local_fallback_exact':result==local,'caller_wait_ms':1000*(time.monotonic()-start),'scope':'Real HTTP coordinator process killed mid-request; caller catches transport failure and falls back to local prediction.'},indent=2))
