"""Portable reference workflow, NOT the historical paper experiment driver.

Retrains at each budget; validation selection by default, final epoch if val-ratio=0.
Benchmark ground truth serves only as a simulated annotation oracle after selection.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from data import load_scene

from cmis_al import (active_scores, compute_structure_map,
                     make_active_learning_split, select_active_batch_quota)
from model import (PatchDataset, SARGuidedFusionCNN, evaluate, set_seed, train_epoch)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['Augsburg', 'Berlin'], required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--method', choices=['cmis', 'random', 'entropy'], default='cmis')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--budget', type=int, default=600)
    p.add_argument('--step', type=int, default=100)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--pool-batch', type=int, default=256)
    p.add_argument('--patch', type=int, default=7)
    p.add_argument('--alpha', type=float, default=None)
    p.add_argument('--beta', type=float, default=None)
    p.add_argument('--quota-ratio', type=float, default=None)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--weight-decay', type=float, default=5e-3)
    p.add_argument('--aux-weight', type=float, default=0.2)
    p.add_argument('--balance-weight', type=float, default=0.5)
    p.add_argument('--spatial-radius', type=int, default=5)
    p.add_argument('--pool-ratio', type=float, default=0.3)
    p.add_argument('--val-ratio', type=float, default=0.15,
                   help='Stratified initial-label holdout; 0 selects final epoch. Not historical clustered replay.')
    p.add_argument('--eval-every', type=int, default=5)
    args = p.parse_args()
    if args.epochs < 1 or args.step < 1 or args.budget < 0 or args.patch < 3 or args.patch % 2 == 0:
        p.error('Positive epochs/step and odd patch required; budget must be nonnegative.')
    if args.batch < 2 or args.pool_batch < 1:
        p.error('batch >= 2 and pool-batch >= 1 required.')
    if not 0 <= args.val_ratio < 1 or not 0 < args.pool_ratio < 1 or args.eval_every < 1 or args.threads < 1:
        p.error('Invalid validation/pool ratio, eval-every or threads.')
    if args.lr <= 0 or args.weight_decay < 0 or args.aux_weight < 0 or args.spatial_radius < 0:
        p.error('Invalid optimization or spatial settings.')
    torch.set_num_threads(args.threads)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        p.error('CUDA is unavailable; install a compatible build or use --device cpu.')
    if args.output.exists() and any(args.output.iterdir()):
        p.error('Output directory must be empty; previous results will not be overwritten.')
    args.alpha = args.alpha if args.alpha is not None else (0.2 if args.dataset == 'Augsburg' else 0.3)
    args.beta = args.beta if args.beta is not None else (0.05 if args.dataset == 'Augsburg' else 0.0)
    args.quota_ratio = args.quota_ratio if args.quota_ratio is not None else (0.2 if args.dataset == 'Augsburg' else 0.35)
    if not 0 <= args.quota_ratio <= 1:
        p.error('quota-ratio must be between 0 and 1.')
    hsi, sar, tr, te = load_scene(args.data_root, args.dataset)
    gt = np.maximum(tr, te)
    nc = int(gt.max())
    if not np.array_equal(np.unique(gt[gt > 0]), np.arange(1, nc+1)):
        raise ValueError('Labels must be contiguous 1..K; background is 0.')
    initial, pool, heldout = make_active_learning_split(tr, te, gt, seed=args.seed, pool_ratio=args.pool_ratio)
    # Random stratification without spatial buffering: new reference protocol.
    vrng = np.random.RandomState(50000 + args.seed)
    vi = []
    for cls in range(1, nc+1):
        indices = np.flatnonzero(gt[initial[:, 0], initial[:, 1]] == cls)
        if args.val_ratio > 0:
            if len(indices) < 2:
                raise ValueError(f'Class {cls}: at least two initial labels required for validation.')
            nval = min(len(indices)-1, max(1, int(round(len(indices)*args.val_ratio))))
            vi.extend(vrng.choice(indices, nval, replace=False).tolist())
    validation = initial[np.asarray(sorted(vi), dtype=int)]
    labeled = np.delete(initial, vi, axis=0)
    if len(labeled) < 2 or not len(heldout) or args.budget > len(pool):
        raise ValueError('Insufficient initial labels, heldout samples or acquisition pool.')
    structure = compute_structure_map(hsi, sar)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config['protocol'] = 'reference_cumulative_validation_selected' if len(validation) else 'reference_cumulative_final_epoch'
    config['paper_reproduction'] = False
    config['torch_version'] = torch.__version__
    config['numpy_version'] = np.__version__
    (args.output / 'config.json').write_text(json.dumps(config, indent=2))
    config.update(hsi_bands=hsi.shape[2], sar_channels=sar.shape[2], num_classes=nc)
    (args.output / 'config.json').write_text(json.dumps(config, indent=2))
    np.savez(args.output / 'split.npz', initial=initial, training_initial=labeled,
             validation=validation, pool=pool, heldout=heldout)
    device = torch.device(args.device)
    def loader(coords, labels, batch, shuffle=False):
        return DataLoader(PatchDataset(hsi, sar, coords, labels, args.patch),
                          batch_size=batch, shuffle=shuffle, num_workers=0)
    test_loader = loader(heldout, gt[heldout[:, 0], heldout[:, 1]]-1, args.pool_batch)
    val_loader = loader(validation, gt[validation[:, 0], validation[:, 1]]-1, args.pool_batch) if len(validation) else None
    rng = np.random.RandomState(args.seed + 9000)
    added = 0
    results = []
    while True:
        set_seed(10000 + args.seed)
        model = SARGuidedFusionCNN(hsi.shape[2], sar.shape[2], nc, patch=args.patch).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        labels = gt[labeled[:, 0], labeled[:, 1]]-1
        train = loader(labeled, labels, args.batch, True)
        best_state, best_val, chosen_epoch = None, -1.0, args.epochs
        for epoch in range(1, args.epochs+1):
            train_epoch(model, train, opt, device, aux_weight=args.aux_weight)
            if val_loader is not None and (epoch % args.eval_every == 0 or epoch == args.epochs):
                val_oa, _, _, _, _ = evaluate(model, val_loader, device, nc)
                if val_oa > best_val:
                    best_val, chosen_epoch = val_oa, epoch
                    best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        if best_state is not None:
            model.load_state_dict(best_state)
        oa, aa, kappa, cm, _ = evaluate(model, test_loader, device, nc)
        coord_hash = hashlib.sha256(np.asarray(labeled, dtype='<i8').tobytes()).hexdigest()
        results.append(dict(budget=added, OA=oa*100, AA=aa*100, Kappa100=kappa*100,
                            training_samples=len(labeled), validation_samples=len(validation),
                            checkpoint_epoch=chosen_epoch, coordinate_sha256=coord_hash))
        np.savetxt(args.output / f'confusion_{added}.csv', cm, fmt='%d', delimiter=',')
        np.savetxt(args.output / f'labeled_{added}.csv', labeled, fmt='%d', delimiter=',',
                   header='Row,Col', comments='')
        (args.output / 'metrics.json').write_text(json.dumps(results, indent=2))
        torch.save(model.state_dict(), args.output / f'model_{added}.pt')
        print(json.dumps(results[-1]), flush=True)
        if added == args.budget:
            break
        n = min(args.step, args.budget-added)
        if args.method == 'random':
            picked = rng.choice(len(pool), n, replace=False)
        else:
            # Hidden pool targets are not provided to the scorer.
            pool_loader = loader(pool, np.zeros(len(pool), dtype=np.int64), args.pool_batch)
            if args.method == 'entropy':
                entropies = []
                model.eval()
                with torch.no_grad():
                    for hi, si, _, _ in pool_loader:
                        prob = model(hi.to(device), si.to(device))[0].softmax(1)
                        entropies.append((-(prob * (prob+1e-8).log()).sum(1)).cpu().numpy())
                picked = np.argsort(np.concatenate(entropies))[::-1][:n]
            else:
                positions, base, _, _, predicted = active_scores(model, pool_loader, device, args.alpha)
                score = base + args.beta * structure[pool[:, 0], pool[:, 1]]
                picked, _, _, _ = select_active_batch_quota(
                    positions, score, n, predicted, labels, nc, pool,
                    balance_weight=args.balance_weight, spatial_radius=args.spatial_radius,
                    min_quota_ratio=args.quota_ratio)
        if len(picked) != n or len(np.unique(picked)) != n:
            raise AssertionError('Query batch must contain exactly n unique candidates.')
        np.savetxt(args.output / f'query_{added+n}.csv', pool[picked], fmt='%d', delimiter=',',
                   header='Row,Col', comments='')
        labeled = np.vstack([labeled, pool[picked]])
        pool = np.delete(pool, picked, axis=0)
        added += n


if __name__ == '__main__':
    main()
