"""Generate tiny synthetic scenes for software smoke tests, not accuracy claims."""
import argparse
from pathlib import Path
import numpy as np
from scipy.io import savemat


def generate(root):
    for dataset in ['Augsburg', 'Berlin']:
        dest = Path(root) / dataset
        if dest.exists() and any(dest.iterdir()):
            raise ValueError(f'Refusing to overwrite {dest}')
        dest.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(42)
        labels = np.tile(np.repeat(np.arange(1, 4), 8), (24, 1))
        h = (rng.normal(0, .1, (24, 24, 6)) + labels[:, :, None]).astype('float32')
        s = (rng.normal(0, .2, (24, 24, 2)) + labels[:, :, None]).astype('float32')
        tr = np.zeros_like(labels)
        for cls in range(1, 4):
            pts = np.argwhere(labels == cls)
            pts = pts[rng.choice(len(pts), 12, replace=False)]
            tr[pts[:, 0], pts[:, 1]] = cls
        te = np.where(tr > 0, 0, labels)
        for name, x in [('data_HS_LR.mat', h), ('data_SAR_HR.mat', s), ('TrainImage.mat', tr), ('TestImage.mat', te)]:
            savemat(dest / name, {'data': x})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    generate(p.parse_args().output)


if __name__ == '__main__':
    main()
