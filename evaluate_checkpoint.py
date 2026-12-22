"""Re-evaluate a trusted checkpoint on the saved held-out split."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from data import load_scene
from model import PatchDataset, SARGuidedFusionCNN, evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--budget', type=int, required=True)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads((args.run / 'config.json').read_text())
    h, s, tr, te = load_scene(args.data_root, cfg['dataset'])
    with np.load(args.run / 'split.npz', allow_pickle=False) as split:
        pts = split['heldout']
    gt = np.maximum(tr, te)
    ds = PatchDataset(h, s, pts, gt[pts[:, 0], pts[:, 1]]-1, cfg['patch'])
    device = torch.device(args.device)
    m = SARGuidedFusionCNN(cfg['hsi_bands'], cfg['sar_channels'], cfg['num_classes']).to(device)
    m.load_state_dict(torch.load(args.run / f'model_{args.budget}.pt', map_location=device, weights_only=True))
    oa, aa, k, _, per = evaluate(m, DataLoader(ds, batch_size=cfg['pool_batch']), device, cfg['num_classes'])
    print(json.dumps(dict(OA=oa*100, AA=aa*100, Kappa100=k*100, class_recall_percent=(per*100).tolist())))


if __name__ == '__main__':
    main()
