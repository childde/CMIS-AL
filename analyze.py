"""Summarize newly run experiments using matched budgets and seeds."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from benchmark import load_augsburg
from paper import GRID, METHODS, VARIANTS, read_queries, write_csv, active_scores


def final(folder):
    return json.loads((folder/'final.json').read_text())


def contributions(root):
    effects = []
    for seed in range(3):
        dirs = [root/f'Berlin_{name}_{seed}' for name in ('random','cmis')]
        cm = np.stack([np.loadtxt(d/'600_cm.csv',delimiter=',') for d in dirs])
        n = cm.sum(2)
        if not np.array_equal(n[0],n[1]) or np.any(n==0):
            raise ValueError('Inconsistent class supports')
        recall = 100*cm.diagonal(axis1=1,axis2=2)/n
        delta = recall[1]-recall[0]
        effects.append(np.stack([delta,delta*n[0]/n[0].sum(),delta/len(delta)],axis=1))
    return [dict(class_id=i+1,delta_recall=r,delta_OA=o,delta_AA=a)
            for i,(r,o,a) in enumerate(np.mean(effects,axis=0))]


def disagreement(a):
    if not a.checkpoint:
        raise ValueError('Specify a common reference checkpoint')
    torch.set_num_threads(4)
    model,dl,pool,*_ = load_augsburg(torch.device('cpu'),a.data_root,a.checkpoint)
    c = active_scores(model,dl,'cpu',.2)[3]
    lookup = dict(zip(map(tuple,pool),c))
    threshold = np.quantile(c,.7)
    ref = final(a.root/'Augsburg'/'random')
    rows = []
    for method in METHODS:
        d = a.root/'Augsburg'/method
        files = sorted(d.glob('selection_*csv'))
        pts = np.vstack([read_queries(f) for f in files])
        if len(pts)!=600 or len(set(map(tuple,pts)))!=600:
            raise ValueError(d)
        values = [lookup[tuple(x)] for x in pts]
        f = final(d)
        rows.append(dict(method=method,top30_percent=100*np.mean(values>=threshold),
                         OA_gain=f['OA']-ref['OA'],Kappa100_gain=f['Kappa']-ref['Kappa']))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('table',type=int,choices=[5,7,8,9,10])
    p.add_argument('root',type=Path)
    p.add_argument('--data-root',type=Path,default=Path('data'))
    p.add_argument('--checkpoint',type=Path)
    a = p.parse_args()
    output = a.root/f'table_{a.table}.csv'
    if output.exists():
        raise FileExistsError(output)
    if a.table==10:
        rows = contributions(a.root)
    elif a.table==8:
        rows = disagreement(a)
    elif a.table==7:
        rows = [dict(variant=v,**final(a.root/v)) for v in VARIANTS]
    elif a.table==5:
        rows = [dict(dataset=d,method=m,**final(a.root/d/m))
                for d in ('Augsburg','Berlin') for m in METHODS]
    else:
        rows = []
        for d in ('Augsburg','Berlin'):
            for i,(alpha,beta) in enumerate(GRID):
                oa = [final(a.root/f'{d}_{s}_{i}')['OA'] for s in range(3)]
                rows.append(dict(dataset=d,alpha=alpha,beta=beta,OA=np.mean(oa),sd=np.std(oa,ddof=1)))
    write_csv(output,rows)


if __name__=='__main__':
    main()
