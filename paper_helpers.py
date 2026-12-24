"""Helpers ported from the original comparison and nested retraining scripts."""
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from model import logits_only

def coord_hash(coords: np.ndarray) -> str:
    arr = np.asarray(coords, dtype="<i8", order="C")
    order = np.lexsort((arr[:, 1], arr[:, 0]))
    return hashlib.sha256(arr[order].tobytes()).hexdigest()


def fixed_stratified_validation(initial, gt, ratio, seed, mode="random"):
    """Take a fixed class-stratified validation subset from initial labels only."""
    if ratio <= 0:
        return np.empty((0, 2), dtype=np.int64)
    rng = np.random.default_rng(50000 + seed)
    labels = gt[initial[:, 0], initial[:, 1]] - 1
    chosen = []
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        n = max(1, int(round(len(idx) * ratio)))
        n = min(n, max(1, len(idx) - 1))
        if mode == "clustered":
            anchor = initial[int(rng.choice(idx))]
            distances = np.sum((initial[idx] - anchor) ** 2, axis=1)
            selected = idx[np.argsort(distances)[:n]]
        else:
            selected = rng.choice(idx, size=n, replace=False)
        chosen.extend(selected.tolist())
    return np.asarray(initial[np.asarray(sorted(chosen))], dtype=np.int64)



def pool_predictions(model, loader, device):
    model.eval(); positions=[]; probs=[]; preds=[]; embeds=[]
    with torch.no_grad():
        for h,s,_,local_idx in loader:
            h=h.to(device); s=s.to(device); out=model(h,s); logits=logits_only(out)
            prob=F.softmax(logits,dim=1)
            positions.extend(local_idx.cpu().numpy().tolist())
            probs.append(prob.cpu().numpy())
            preds.extend(prob.argmax(1).cpu().numpy().tolist())
            embeds.append(prob.cpu().numpy())
    return np.asarray(positions,dtype=np.int64), np.concatenate(probs,0), np.asarray(preds,dtype=np.int64), np.concatenate(embeds,0)


def kcenter_select(embeddings, budget, rng, init_size=16):
    n=len(embeddings); budget=min(int(budget),n)
    if budget<=0: return np.array([],dtype=np.int64)
    emb=np.asarray(embeddings,dtype=np.float32)
    emb=emb/(np.linalg.norm(emb,axis=1,keepdims=True)+1e-8)
    first=int(rng.integers(0,n))
    selected=[first]
    dist=np.sum((emb-emb[first:first+1])**2,axis=1)
    while len(selected)<budget:
        dist[selected] = -np.inf
        idx=int(np.argmax(dist)); selected.append(idx)
        new_dist=np.sum((emb-emb[idx:idx+1])**2,axis=1)
        dist=np.minimum(dist,new_dist)
    return np.asarray(selected,dtype=np.int64)



def badge_select(prob, budget, rng):
    prob = np.asarray(prob, dtype=np.float32)
    pred = prob.argmax(1)
    onehot = np.zeros_like(prob); onehot[np.arange(len(prob)), pred] = 1.0
    grad_emb = prob - onehot
    strength = np.linalg.norm(grad_emb, axis=1, keepdims=True)
    emb = np.concatenate([grad_emb, strength], axis=1)
    return kcenter_select(emb, budget, rng)


def qbc_modality_scores(model, loader, device):
    model.eval(); all_positions=[]; all_qbc=[]; all_ent=[]; all_pred=[]
    with torch.no_grad():
        for h,s,_,local_idx in loader:
            h=h.to(device); s=s.to(device); out=model(h,s); logits=logits_only(out)
            prob=F.softmax(logits,dim=1)
            if isinstance(out,(tuple,list)) and len(out)>=3:
                h_prob=F.softmax(out[1],dim=1); s_prob=F.softmax(out[2],dim=1)
            else:
                h_prob=F.softmax(logits_only(model(h,torch.zeros_like(s))),dim=1)
                s_prob=F.softmax(logits_only(model(torch.zeros_like(h),s)),dim=1)
            mix=0.5*(h_prob+s_prob)
            js=0.5*(torch.sum(h_prob*(torch.log(h_prob+1e-8)-torch.log(mix+1e-8)),dim=1)+torch.sum(s_prob*(torch.log(s_prob+1e-8)-torch.log(mix+1e-8)),dim=1))
            ent=-torch.sum(prob*torch.log(prob+1e-8),dim=1)
            all_positions.extend(local_idx.cpu().numpy().tolist())
            all_qbc.extend(js.cpu().numpy().tolist())
            all_ent.extend(ent.cpu().numpy().tolist())
            all_pred.extend(prob.argmax(1).cpu().numpy().tolist())
    return np.asarray(all_positions,dtype=np.int64), np.asarray(all_qbc,dtype=np.float32), np.asarray(all_ent,dtype=np.float32), np.asarray(all_pred,dtype=np.int64)
