"""Export full-scene predicted class IDs from a trusted checkpoint."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from data import load_scene
from model import PatchDataset, SARGuidedFusionCNN


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--budget', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    if a.output.exists() or a.output.suffix != '.npy':
        p.error('Specify a new .npy output file.')
    torch.set_num_threads(1)
    cfg = json.loads((a.run / 'config.json').read_text())
    h, s, _, _ = load_scene(a.data_root, cfg['dataset'])
    points = np.indices(h.shape[:2]).reshape(2, -1).T
    loader = DataLoader(PatchDataset(h, s, points, np.zeros(len(points), dtype=int), cfg['patch']),
                        batch_size=cfg['pool_batch'], shuffle=False)
    device = torch.device(a.device)
    model = SARGuidedFusionCNN(cfg['hsi_bands'], cfg['sar_channels'], cfg['num_classes']).to(device)
    model.load_state_dict(torch.load(a.run / f'model_{a.budget}.pt', map_location=device, weights_only=True))
    model.eval()
    pred = np.empty(len(points), dtype=np.int64)
    with torch.no_grad():
        for hi, si, _, idx in loader:
            pred[idx.numpy()] = model(hi.to(device), si.to(device))[0].argmax(1).cpu().numpy()+1
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(a.output, pred.reshape(h.shape[:2]))
    print(f'Saved predicted labels: {a.output}; not a ground-truth map.')


if __name__ == '__main__':
    main()
