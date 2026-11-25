"""Execute the prespecified-for-this-revision duplicate-free and WDBC evaluations.

Uses unchanged round-one estimators and experiment runner. Earlier output remains
in Results/Benchmark_Predictions; no original result is overwritten or relabelled.
"""
import copy, hashlib, json, time, shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits
import benchmark_models as base

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'Results/Cleaned_Predictions'

def clean_data(name,seed):
    if name=='dry_bean':
        raw=pd.read_csv(ROOT/'Code_and_Data/data/dry_bean.csv')
        clean=raw.drop_duplicates().reset_index(drop=True)
        x=clean.iloc[:,:-1].to_numpy(float)
        y=LabelEncoder().fit_transform(clean.iloc[:,-1])
        assert len(raw)==13611 and len(clean)==13543
        assert not pd.DataFrame(x).duplicated().any()
        return x,y,np.arange(4)
    if name=='wdbc':
        ds=load_breast_cancer()
        x,y=ds.data,ds.target
        assert x.shape==(569,30) and not pd.DataFrame(x).duplicated().any()
        # The ten mean descriptors form the local view; errors and worst-value
        # descriptors are withheld only by an experimental information contract.
        return x,y,np.arange(10)
    raise ValueError(name)

def worker(part):
    target=ROOT/'Results/Temporary_Refit_Shards'/f'part{part}'
    target.mkdir(parents=True,exist_ok=True)
    base.OUT=target
    base.P=copy.deepcopy(base.P)
    base.P['datasets']=['dry_bean','wdbc']
    base.P['seeds']=list(range(part,20,4))
    base.data=clean_data
    with threadpool_limits(limits=1):
        base.run()
    return str(target)

if __name__=='__main__':
    start=time.time()
    protocol=json.loads((ROOT/'Code_and_Data/cleaned_benchmark_protocol.json').read_text())
    assert protocol['new_data']['seeds']==list(range(20))
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        shards=[Path(p) for p in pool.map(worker,range(4))]
    for name in ['primary','diagnostics','calibration','sensitivity','service','full_view']:
        df=pd.concat([pd.read_csv(p/f'{name}.csv') for p in shards],ignore_index=True)
        df.sort_values([k for k in ['dataset','pool','seed','method','factor','value','delay','split','bin'] if k in df]).to_csv(OUT/f'{name}.csv',index=False)
    metadata=[row for p in shards for row in json.loads((p/'metadata.json').read_text())]
    (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2))
    for p in shards:
        for f in p.glob('*.npz'):shutil.copy2(f,OUT/f.name)
    env=json.loads((shards[0]/'environment.json').read_text())
    env.update(seconds=time.time()-start,execution='Four independent seed shards; one numeric thread per worker. Timing values are descriptive under concurrent execution.',shard_environments=[json.loads((p/'environment.json').read_text()) for p in shards])
    env.update(revision_protocol_sha256=hashlib.sha256((ROOT/'Code_and_Data/cleaned_benchmark_protocol.json').read_bytes()).hexdigest(),wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),data_preprocessing='Dry Bean full-row deduplication before all splits; WDBC ten mean descriptors locally',new_training_configurations=80)
    (OUT/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
