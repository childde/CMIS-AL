"""Validated scene loading shared by training and inference."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from model import normalize_cube


def load_scene(data_root, dataset):
    root = Path(data_root) / dataset
    def read(name):
        mat = loadmat(root / name)
        keys = [k for k in mat if not k.startswith('__')]
        if len(keys) != 1:
            raise ValueError(f'{name}: expected exactly one data variable; found {keys}')
        x = mat[keys[0]]
        if not np.issubdtype(x.dtype, np.number) or not np.isfinite(x).all():
            raise ValueError(f'{name}: expected finite numeric data')
        return x
    h, s = read('data_HS_LR.mat'), read('data_SAR_HR.mat')
    if s.ndim == 2:
        s = s[:, :, None]
    tr, te = read('TrainImage.mat'), read('TestImage.mat')
    if h.ndim != 3 or s.ndim != 3 or min(h.shape[:2]) < 2:
        raise ValueError('HSI/SAR must have shape H x W x C with H,W >= 2')
    if h.shape[:2] != s.shape[:2] or tr.shape != h.shape[:2] or te.shape != tr.shape:
        raise ValueError('Scene arrays must be co-registered; label maps must be H x W')
    for a in (tr, te):
        if (a < 0).any() or not np.equal(a, np.floor(a)).all():
            raise ValueError('Labels must be nonnegative integers')
    tr, te = tr.astype(np.int64), te.astype(np.int64)
    if ((tr > 0) & (te > 0)).any():
        raise ValueError('Official train/test coordinates overlap')
    gt = np.maximum(tr, te)
    if gt.max() < 2 or not np.array_equal(np.unique(gt[gt > 0]), np.arange(1, int(gt.max())+1)):
        raise ValueError('Expected at least two contiguous classes 1..K (background=0)')
    return normalize_cube(h), normalize_cube(s), tr, te
