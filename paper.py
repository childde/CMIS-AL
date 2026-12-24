"""Paper experiment drivers. See REPRODUCE.md for protocol and audit limits."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.spatial import cKDTree
from model import PatchDataset, SARGuidedFusionCNN, set_seed, train_epoch, evaluate
from data import load_scene
from cmis_al import (make_active_learning_split, compute_structure_map, active_scores,
                     select_active_batch_quota)
from paper_helpers import (coord_hash, fixed_stratified_validation, pool_predictions,
                           badge_select, kcenter_select, qbc_modality_scores)

METHODS = ('cmis','random','entropy','margin','coreset','badge','qbc')
VARIANTS = ('full','no_uncertainty','no_disagreement','no_structure','no_balance',
            'no_balance_quota','no_spatial')
GRID = [(0,.05),(.1,.05),(.2,0),(.2,.05),(.2,.1),(.3,0),(.3,.05),(.5,.05)]


def select(model, loader, device, method, pool, labels, k, n, rng, structure,
           weights, variant):
    alpha, beta, eta = weights
    if method == 'random':
        return rng.permutation(len(pool))[:n]
    if method == 'qbc':
        return np.argsort(qbc_modality_scores(model, loader, device)[1])[::-1][:n]
    if method == 'cmis':
        pos, _, u, c, pred = active_scores(model, loader, device, alpha)
        score = u.copy()
        if variant == 'no_uncertainty':
            score.fill(0)
        if variant != 'no_disagreement':
            score += alpha*c
        if variant != 'no_structure':
            score += beta*structure[tuple(pool.T)]
        return select_active_batch_quota(
            pos, score, n, pred, labels, k, pool,
            0 if variant in ('no_balance','no_balance_quota') else .5,
            0 if variant == 'no_spatial' else 5,
            0 if variant == 'no_balance_quota' else eta)[0]
    _, prob, _, emb = pool_predictions(model, loader, device)
    if method == 'entropy':
        ent = -(prob*np.log(prob+1e-8)).sum(1)
        return np.argsort(ent)[::-1][:n]
    if method == 'margin':
        top = np.sort(prob, axis=1)
        return np.argsort(top[:,-1]-top[:,-2])[:n]
    if method == 'badge':
        return badge_select(prob,n,rng)
    coords = pool.astype(np.float32)
    coords = (coords-coords.mean(0,keepdims=True))/(coords.std(0,keepdims=True)+1e-8)
    return kcenter_select(np.concatenate([emb,.2*coords],1),n,rng)


def read_queries(path):
    with path.open(encoding='utf-8-sig') as f:
        return np.asarray([(int(r['Row']),int(r['Col'])) for r in csv.DictReader(f)],dtype=np.int64)


def replay_sets(initial, pool, validation, batches, step):
    allowed = set(map(tuple,pool))
    labeled = initial.copy()
    tree = cKDTree(validation)
    for i in range(len(batches)+1):
        if i:
            q = batches[i-1]
            keys = set(map(tuple,q))
            if len(q)!=step or len(keys)!=step or not keys <= allowed:
                raise ValueError(f'Invalid or repeated coordinates at cycle {i}')
            allowed -= keys
            labeled = np.vstack([labeled,q])
        train = labeled[tree.query(labeled,p=np.inf)[0]>3]
        if not len(train):
            raise ValueError('No training samples outside validation buffer')
        yield i*step,labeled,train


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(a):
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    ds, seed, out = a.dataset, a.seed, a.output
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    h,s,tr,te = load_scene(a.data_root,ds)
    gt = np.maximum(tr,te)
    k = int(gt.max())
    initial,pool,test = make_active_learning_split(tr,te,gt,seed=seed,pool_ratio=.3)
    weights = (.2,.05,.2) if ds=='Augsburg' else (.3,0,.35)
    if a.grid is not None:
        weights = (*GRID[a.grid],weights[2])
    step = a.step or (100 if a.protocol in ('generate','replay','audit') else
                      (300 if ds=='Augsburg' else 200))
    if a.budget<0 or step<=0 or a.budget%step or a.budget>len(pool):
        raise ValueError('Budget must fit the pool and be divisible by step')
    cycles = a.budget//step+1
    mode = a.protocol
    epochs = a.epochs or {'generate':105,'fixed':100}.get(mode,300)
    if epochs<1 or (mode in ('fixed','generate') and epochs<cycles):
        raise ValueError('Insufficient epochs')
    rng = np.random.default_rng(seed+303)
    def labels(coords):
        return gt[tuple(coords.T)]-1
    def loader(coords, train=False, hidden=False, gen=None):
        y = np.zeros(len(coords),dtype=int) if hidden else labels(coords)
        return DataLoader(PatchDataset(h,s,coords,y,7),batch_size=64 if train else
                          (512 if mode in ('replay','control') else 256),
                          shuffle=train,generator=gen)
    def setup():
        net = SARGuidedFusionCNN(h.shape[2],s.shape[2],k).to(device)
        return net,torch.optim.Adam(net.parameters(),lr=.0005,weight_decay=.005)
    def metrics(net,budget,epoch,tag):
        oa,aa,kap,cm,_ = evaluate(net,test_loader,device,k)
        np.savetxt(out/f'{tag}_cm.csv',cm,fmt='%d',delimiter=',')
        return dict(Budget=budget,Epoch=epoch,OA=oa*100,AA=aa*100,Kappa=kap*100)
    test_loader = loader(test)
    np.savez(out/'split.npz',initial=initial,pool=pool,heldout=test)
    (out/'config.json').write_text(json.dumps(dict(vars(a),weights=weights,
        patch=7,hsi_bands=h.shape[2],sar_channels=s.shape[2],num_classes=k,pool_batch=256,
        resolved_step=step,resolved_epochs=epochs,torch=torch.__version__),default=str,indent=2))
    rows = []
    if mode in ('replay','audit','control'):
        validation = fixed_stratified_validation(initial,gt,.15,seed,'clustered')
        val_loader = loader(validation)
        if mode=='control':
            batches = [pool[rng.permutation(len(pool))[:a.budget]]] if a.budget else []
            step = a.budget
        else:
            batches = [read_queries(a.queries/f'selection_{ds.lower()}_sgff_{a.method}_full_cycle{i}_seed{seed}.csv')
                       for i in range(1,cycles)]
        np.save(out/'validation.npy',validation)
        for budget,labeled,train in replay_sets(initial,pool,validation,batches,step):
            if mode=='control' and budget!=a.budget:
                continue
            row = dict(Budget=budget,CoordinateSHA256=coord_hash(labeled),
                       TrainingLabeled=len(train),ValidationLabeled=len(validation))
            if mode=='audit':
                rows.append(row)
                continue
            np.save(out/f'train_{budget}.npy',train)
            set_seed(10000+seed)
            net,opt = setup()
            gen = torch.Generator().manual_seed(10707+seed)
            dl = loader(train,True,gen=gen)
            best = -1
            for ep in range(1,epochs+1):
                train_epoch(net,dl,opt,device)
                if ep%5 and ep!=epochs:
                    continue
                score = evaluate(net,val_loader,device,k)[0]
                if score>best+1e-12:
                    best,chosen = score,ep
                    state = {key:v.detach().cpu().clone() for key,v in net.state_dict().items()}
                if ep>=100 and ep-chosen>=50:
                    break
            net.load_state_dict(state)
            torch.save(state,out/f'model_{budget}.pt')
            row.update(metrics(net,budget,chosen,str(budget)),BestValidationOA=best*100)
            rows.append(row)
            print(row,flush=True)
            write_csv(out/'metrics.csv',rows)
    else:
        set_seed(seed)
        net,opt = setup()
        # The original profiler generated these two inputs before shuffling.
        if not a.skip_profile_inputs:
            for x in (h,s):
                torch.randn(1,x.shape[2],7,7,device=device)
        structure = compute_structure_map(h,s)
        labeled = initial
        epoch = 0
        for i in range(cycles):
            budget = i*step
            dl = loader(labeled,True)
            count = epochs//cycles + int(i<epochs%cycles)
            for _ in range(count):
                epoch += 1
                train_epoch(net,dl,opt,device)
                if epoch%(15 if mode=='generate' else 20)==0 or epoch==epochs:
                    rows.append(metrics(net,budget,epoch,f'epoch_{epoch}'))
                    print(rows[-1],flush=True)
            if mode=='generate':
                # Preserve the boundary evaluation and its DataLoader RNG draw.
                evaluate(net,test_loader,device,k)
            torch.save(net.state_dict(),out/f'model_{budget}.pt')
            if i==cycles-1:
                break
            picked = select(net,loader(pool,hidden=True),device,a.method,pool,
                            labels(labeled),k,step,rng,structure,weights,a.variant)
            if len(np.unique(picked))!=step or len(picked)!=step:
                raise ValueError('Nonunique query batch')
            q = pool[picked]
            path = out/f'selection_{ds.lower()}_sgff_{a.method}_full_cycle{i+1}_seed{seed}.csv'
            np.savetxt(path,q,fmt='%d',delimiter=',',header='Row,Col',comments='')
            labeled = np.vstack([labeled,q])
            pool = np.delete(pool,picked,axis=0)
        # Do not use historical test maxima as the final-budget estimate.
        (out/'final.json').write_text(json.dumps(rows[-1],indent=2))
    write_csv(out/'metrics.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('protocol', choices=['fixed','generate','replay','audit','control'])
    p.add_argument('--dataset',choices=['Augsburg','Berlin'],required=True)
    p.add_argument('--method',choices=METHODS,default='cmis')
    p.add_argument('--data-root',type=Path,default=Path('data'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--queries',type=Path)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device',default='cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--step',type=int)
    p.add_argument('--budget',type=int,default=600)
    p.add_argument('--epochs',type=int)
    p.add_argument('--skip-profile-inputs',action='store_true')
    p.add_argument('--variant',choices=VARIANTS,default='full')
    p.add_argument('--grid',type=int,choices=range(8))
    args = p.parse_args()
    if args.protocol in ('audit','replay') and not args.queries:
        p.error('Provide --queries with the per-cycle coordinate files')
    if (args.variant!='full' or args.grid is not None) and (args.method!='cmis' or args.protocol!='fixed'):
        p.error('Ablations and sensitivity runs require fixed CMIS')
    run(args)
