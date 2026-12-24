"""Audit historical Table VI data without distributing labels or coordinates."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.integrate import trapezoid
from paper import (fixed_stratified_validation, make_active_learning_split, load_scene,
                   replay_sets, read_queries, coord_hash, write_csv)


def audit(root, queries, logs, output):
    rows = []
    for ds in ('Augsburg','Berlin'):
        _,_,tr,te = load_scene(root,ds)
        gt = np.maximum(tr,te)
        for method in ('random','cmis'):
            curves = []
            for seed in range(3):
                initial,pool,test = make_active_learning_split(tr,te,gt,seed=seed,pool_ratio=.3)
                val = fixed_stratified_validation(initial,gt,.15,seed,'clustered')
                batches = [read_queries(queries/f'selection_{ds.lower()}_sgff_{method}_full_cycle{i}_seed{seed}.csv')
                           for i in range(1,7)]
                path = logs/f'retrain_{ds.lower()}_{method}_seed{seed}.csv'
                if not path.exists():
                    path = logs/f'{ds}_{method}_{seed}'/'metrics.csv'
                with path.open(encoding='utf-8-sig') as f:
                    records = list(csv.DictReader(f))
                if len(records)!=7:
                    raise ValueError(path)
                curve = []
                for row,(b,L,T) in zip(records,replay_sets(initial,pool,val,batches,100)):
                    if (int(row['Budget'])!=b or coord_hash(L)!=row['CoordinateSHA256']
                            or len(T)!=int(row['TrainingLabeled']) or len(val)!=int(row['ValidationLabeled'])):
                        raise ValueError(f'Mismatch at {path} budget {b}')
                    curve.append([float(row[x]) for x in ('OA','AA','Kappa')])
                curves.append(curve)
            curves = np.asarray(curves)
            if not np.isfinite(curves).all():
                raise ValueError('Invalid metrics')
            area = trapezoid(curves[:,:,0],dx=100,axis=1)/600
            print(ds,method,'OA-AULC',area.mean(),area.std(ddof=1),'final',curves[:,-1].mean(0))
            for i in range(7):
                row = dict(dataset=ds,method=method,budget=i*100)
                for key,values in zip(['OA','AA','Kappa100','OA_AULC'],[*curves[:,i].T,area]):
                    row[key] = values.mean()
                    row[key+'_sd'] = values.std(ddof=1)
                rows.append(row)
    if output.exists():
        raise FileExistsError(output)
    write_csv(output,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','queries','logs','output'):
        p.add_argument('--'+name,type=Path,required=True)
    audit(**vars(p.parse_args()))
