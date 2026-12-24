from pathlib import Path
import numpy as np
from paper import read_queries as load_selection
import argparse
import torch
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from model import PatchDataset, SARGuidedFusionCNN
from data import load_scene
from cmis_al import make_active_learning_split, active_scores, compute_structure_map

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']
plt.rcParams['font.size'] = 7.0
plt.rcParams['axes.linewidth'] = 0.4
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

COLORS = np.array([
    [1.00, 1.00, 1.00], [0.82, 0.12, 0.18], [0.13, 0.47, 0.71],
    [0.20, 0.63, 0.17], [1.00, 0.50, 0.05], [0.58, 0.40, 0.74],
    [0.55, 0.34, 0.29], [0.89, 0.47, 0.76], [0.50, 0.50, 0.50],
], dtype=float)


def rgb_from_hsi(hsi):
    b = hsi.shape[2]
    idx = [max(0, min(b - 1, int(x))) for x in [0.65*b, 0.35*b, 0.15*b]]
    rgb = hsi[:, :, idx]
    lo = np.percentile(rgb, 2, axis=(0,1), keepdims=True)
    hi = np.percentile(rgb, 98, axis=(0,1), keepdims=True)
    return np.clip((rgb-lo)/(hi-lo+1e-8), 0, 1)


def scatter_query(ax, pts, size=5.2):
    ax.scatter(pts[:,1], pts[:,0], s=size, marker='o', c='red', edgecolors='black',
               linewidths=0.18, alpha=0.95, zorder=5)


def sparse_to_heatmap(points, values, shape, sigma=2.0):
    H, W = shape
    val_map = np.zeros((H,W), np.float32); mask = np.zeros((H,W), np.float32)
    points = np.asarray(points, dtype=int); values = np.asarray(values, dtype=np.float32)
    val_map[points[:,0], points[:,1]] = values; mask[points[:,0], points[:,1]] = 1.0
    num = gaussian_filter(val_map, sigma=sigma, mode='nearest')
    den = gaussian_filter(mask, sigma=sigma, mode='nearest')
    heat = np.divide(num, den + 1e-6); heat[den < 1e-5] = np.nan
    lo, hi = np.nanpercentile(heat, [2, 98])
    return np.clip((heat-lo)/(hi-lo+1e-6), 0, 1).astype(np.float32)


def compute_maps(a):
    hsi,sar,tr,te = load_scene(a.data_root,'Augsburg')
    gt = np.maximum(tr,te)
    L, U, T = make_active_learning_split(tr, te, gt, seed=0, pool_ratio=0.3, protocol='disjoint')
    hb, sc, nc = hsi.shape[2], sar.shape[2], int(gt.max())
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = SARGuidedFusionCNN(hb,sc,nc).to(dev)
    state = torch.load(a.checkpoint, map_location=dev, weights_only=True)
    state = {k:v for k,v in state.items() if not k.endswith('total_ops') and not k.endswith('total_params')}
    model.load_state_dict(state, strict=True)
    loader = DataLoader(PatchDataset(hsi, sar, U, np.full(len(U), -1), 7), batch_size=256, shuffle=False, num_workers=0)
    pos, score, ent, dis, pred = active_scores(model, loader, dev, disagreement_weight=0.2)
    struct = compute_structure_map(hsi, sar)[U[:,0], U[:,1]]
    cmis = score + 0.05 * struct
    return hsi, sar, gt, sparse_to_heatmap(U, dis, gt.shape), sparse_to_heatmap(U, cmis, gt.shape)


def draw(ax, image, label, cmap=None, pts=None, vmin=None, vmax=None, green=False):
    ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
    if pts is not None:
        scatter_query(ax, pts)
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.5, -0.075, label, transform=ax.transAxes, ha='center', va='top', fontsize=7.2)
    for sp in ax.spines.values():
        sp.set_linewidth(0.38); sp.set_edgecolor('#222222')
    if green:
        for sp in ax.spines.values():
            sp.set_edgecolor('#2ca25f'); sp.set_linewidth(1.0)


def main():
    p = argparse.ArgumentParser()
    for name in ('data-root','runs','checkpoint','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    PIC = a.output
    PIC.mkdir(parents=True,exist_ok=False)
    hsi, sar, gt, dis_heat, cmis_heat = compute_maps(a)
    rgb = rgb_from_hsi(hsi)
    sar_img = sar.mean(2)
    cmap = ListedColormap(COLORS[:int(gt.max())+1])
    base = a.runs
    entropy = load_selection(base/'entropy'/'selection_augsburg_sgff_entropy_full_cycle1_seed0.csv')
    coreset = load_selection(base/'coreset'/'selection_augsburg_sgff_coreset_full_cycle1_seed0.csv')
    cmis = load_selection(base/'cmis'/'selection_augsburg_sgff_cmis_full_cycle1_seed0.csv')

    fig = plt.figure(figsize=(6.9, 5.05), dpi=300)
    fig.patch.set_facecolor('white')

    specs = {
        'a': [0.145,0.735,0.285,0.205],
        'b': [0.570,0.735,0.285,0.205],
        'c': [0.045,0.475,0.285,0.205],
        'd': [0.360,0.475,0.285,0.205],
        'e': [0.675,0.475,0.285,0.205],
        'f': [0.145,0.165,0.285,0.205],
        'g': [0.570,0.165,0.285,0.205],
    }
    draw(fig.add_axes(specs['a']), rgb, '(a) HSI false-color')
    draw(fig.add_axes(specs['b']), sar_img, '(b) SAR intensity', cmap='gray')
    draw(fig.add_axes(specs['c']), gt, '(c) Entropy sampling', cmap=cmap, pts=entropy, vmin=0, vmax=int(gt.max()))
    draw(fig.add_axes(specs['d']), gt, '(d) Core-set sampling', cmap=cmap, pts=coreset, vmin=0, vmax=int(gt.max()))
    draw(fig.add_axes(specs['e']), gt, '(e) CMIS sampling', cmap=cmap, pts=cmis, vmin=0, vmax=int(gt.max()), green=True)
    draw(fig.add_axes(specs['f']), dis_heat, '(f) Cross-modal evidence disagreement map', cmap='magma', pts=cmis, vmin=0, vmax=1)
    draw(fig.add_axes(specs['g']), cmis_heat, '(g) CMIS informativeness map', cmap='viridis', pts=cmis, vmin=0, vmax=1)

    out_pdf = PIC / 'selection_visualization.pdf'
    out_png = PIC / 'selection_visualization_preview.png'
    fig.savefig(out_pdf, bbox_inches='tight', pad_inches=0.025)
    fig.savefig(out_png, bbox_inches='tight', pad_inches=0.025, dpi=450)
    plt.close(fig)
    print('saved', out_pdf)
    print('saved', out_png)

if __name__ == '__main__':
    main()
