"""Matched acquisition timing for the archived Table XI configuration."""
import argparse
import json
import platform
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from model import PatchDataset, SARGuidedFusionCNN, logits_only
from cmis_al import make_active_learning_split, compute_structure_map, select_active_batch_quota
from data import load_scene
from paper import write_csv

def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_augsburg(device, root, checkpoint):
    hsi,sar,train_gt,test_gt = load_scene(root,'Augsburg')
    gt = np.maximum(train_gt, test_gt)
    labeled, pool, heldout = make_active_learning_split(
        train_gt, test_gt, gt, seed=0, pool_ratio=0.3, protocol="disjoint"
    )
    labels = gt[labeled[:, 0], labeled[:, 1]] - 1
    loader = DataLoader(
        PatchDataset(hsi, sar, pool, np.full(len(pool), -1), 7),
        batch_size=256,
        shuffle=False,
        num_workers=0,
    )
    model = SARGuidedFusionCNN(hsi.shape[2],sar.shape[2],int(gt.max())).to(device)
    state = torch.load(checkpoint,map_location=device,weights_only=True)
    state = {k: v for k, v in state.items() if not k.endswith("total_ops") and not k.endswith("total_params")}
    model.load_state_dict(state, strict=True)
    model.eval()
    structure = compute_structure_map(hsi, sar)[pool[:, 0], pool[:, 1]]
    return model, loader, pool, labels, int(gt.max()), structure, len(labeled), len(heldout), checkpoint


@torch.no_grad()
def score_entropy(model, loader, device):
    values, predictions = [], []
    for hsi, sar, _, _ in loader:
        prob = F.softmax(logits_only(model(hsi.to(device), sar.to(device))), dim=1)
        values.append((-torch.sum(prob * torch.log(prob + 1e-8), dim=1)).cpu().numpy())
        predictions.append(prob.argmax(1).cpu().numpy())
    return np.concatenate(values), np.concatenate(predictions)


@torch.no_grad()
def score_qbc(model, loader, device):
    values, predictions = [], []
    for hsi, sar, _, _ in loader:
        hsi, sar = hsi.to(device), sar.to(device)
        hp = F.softmax(logits_only(model(hsi, torch.zeros_like(sar))), dim=1)
        sp = F.softmax(logits_only(model(torch.zeros_like(hsi), sar)), dim=1)
        mean = 0.5 * (hp + sp)
        js = 0.5 * (
            torch.sum(hp * (torch.log(hp + 1e-8) - torch.log(mean + 1e-8)), dim=1)
            + torch.sum(sp * (torch.log(sp + 1e-8) - torch.log(mean + 1e-8)), dim=1)
        )
        values.append(js.cpu().numpy())
        predictions.append(mean.argmax(1).cpu().numpy())
    return np.concatenate(values), np.concatenate(predictions)


@torch.no_grad()
def score_cmis(model, loader, device, structure):
    entropy, disagreement, predictions = [], [], []
    for hsi, sar, _, _ in loader:
        hsi, sar = hsi.to(device), sar.to(device)
        fused = F.softmax(logits_only(model(hsi, sar)), dim=1)
        hp = F.softmax(logits_only(model(hsi, torch.zeros_like(sar))), dim=1)
        sp = F.softmax(logits_only(model(torch.zeros_like(hsi), sar)), dim=1)
        mean = 0.5 * (hp + sp)
        ent = -torch.sum(fused * torch.log(fused + 1e-8), dim=1)
        js = 0.5 * (
            torch.sum(hp * (torch.log(hp + 1e-8) - torch.log(mean + 1e-8)), dim=1)
            + torch.sum(sp * (torch.log(sp + 1e-8) - torch.log(mean + 1e-8)), dim=1)
        )
        entropy.append(ent.cpu().numpy())
        disagreement.append(js.cpu().numpy())
        predictions.append(fused.argmax(1).cpu().numpy())
    entropy = np.concatenate(entropy)
    disagreement = np.concatenate(disagreement)
    return entropy + 0.2 * disagreement + 0.05 * structure, np.concatenate(predictions)


def run_method(method, model, loader, pool, labeled_labels, num_classes, structure, device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    start = time.perf_counter()
    if method == "Entropy":
        score, pred = score_entropy(model, loader, device)
    elif method == "QBC":
        score, pred = score_qbc(model, loader, device)
    else:
        score, pred = score_cmis(model, loader, device, structure)
    sync(device)
    inference_seconds = time.perf_counter() - start

    start = time.perf_counter()
    if method == "CMIS":
        positions = np.arange(len(pool), dtype=np.int64)
        selected, _, _, _ = select_active_batch_quota(
            positions, score, 300, pred, labeled_labels, num_classes, pool,
            balance_weight=0.5, spatial_radius=5, min_quota_ratio=0.35,
        )
    else:
        selected = np.argsort(score)[::-1][:300]
    selection_seconds = time.perf_counter() - start
    peak_mb = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0
    return inference_seconds, selection_seconds, peak_mb, len(selected)


def main():
    p = argparse.ArgumentParser()
    for name in ('data-root','checkpoint','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a = p.parse_args()
    OUT = a.output
    OUT.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    for sub in ["configs", "raw", "tables", "logs"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, loader, pool, labeled_labels, nc, structure, n_labeled, n_heldout, checkpoint = load_augsburg(device,a.data_root,a.checkpoint)
    metadata = {
        "dataset": "Augsburg",
        "seed": 0,
        "initial_labeled": n_labeled,
        "pool": len(pool),
        "heldout": n_heldout,
        "query_budget": 300,
        "batch_size": 256,
        "warmups": 1,
        "repetitions": 5,
        "checkpoint": str(checkpoint),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "python": platform.python_version(),
    }
    (OUT / "configs" / "acquisition_overhead.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    rows = []
    for method in ["Entropy", "QBC", "CMIS"]:
        for repetition in range(6):
            inference, selection, peak, selected = run_method(
                method, model, loader, pool, labeled_labels, nc, structure, device
            )
            if repetition > 0:
                rows.append({
                    "method": method,
                    "repetition": repetition,
                    "pool_inference_seconds": inference,
                    "selection_seconds": selection,
                    "total_acquisition_seconds": inference + selection,
                    "peak_gpu_memory_mb": peak,
                    "selected": selected,
                })
            print(method, repetition, inference, selection, peak, flush=True)

    write_csv(OUT/'raw'/'timing.csv',rows)
    summary = []
    for method in ['Entropy','QBC','CMIS']:
        runs = [r for r in rows if r['method']==method]
        row = dict(method=method)
        for key in ['pool_inference_seconds','selection_seconds','total_acquisition_seconds']:
            values = [r[key] for r in runs]
            row[key] = np.mean(values)
            row[key+'_sd'] = np.std(values,ddof=1)
        row['peak_gpu_memory_mb'] = max(r['peak_gpu_memory_mb'] for r in runs)
        summary.append(row)
        row['relative_to_entropy'] = row['total_acquisition_seconds']/summary[0]['total_acquisition_seconds']
    write_csv(OUT/'tables'/'summary.csv',summary)


if __name__=='__main__':
    main()
