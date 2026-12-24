"""Compare seed-zero fixed CMIS runs with archived evaluation logs."""
import argparse
import csv
import json
from pathlib import Path


REFERENCE = {
    'Augsburg': [(0,91.39,67.05,87.54), (300,89.48,65.65,84.97),
                 (300,92.96,67.70,89.79), (600,90.89,64.86,86.84),
                 (600,95.62,79.20,93.70)],
    'Berlin': [(0,70.13,68.37,57.79), (200,76.62,67.20,65.03),
               (400,82.31,63.51,71.08), (600,75.62,72.17,63.48),
               (600,77.18,68.22,65.72)]
}


def verify(folder, dataset):
    config = json.loads((folder/'config.json').read_text())
    expected = dict(dataset=dataset, method='cmis', variant='full', seed=0,
                    protocol='fixed', resolved_epochs=100, budget=600, grid=None)
    for key, value in expected.items():
        if key not in config or config[key] != value:
            raise ValueError(f'{folder}: expected {key}={value}')
    with (folder/'metrics.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 5:
        raise ValueError('Expected five evaluation records')
    for epoch, row, ref in zip(range(20,101,20), rows, REFERENCE[dataset]):
        actual = (int(row['Epoch']), int(row['Budget']),
                  *(round(float(row[key]),2) for key in ('OA','AA','Kappa')))
        if actual != (epoch,*ref):
            raise ValueError(f'{dataset}: expected {(epoch,*ref)}, got {actual}')
    print(f'{dataset}: all five budgets and metrics match at log precision')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('augsburg', type=Path)
    parser.add_argument('berlin', type=Path)
    args = parser.parse_args()
    verify(args.augsburg, 'Augsburg')
    verify(args.berlin, 'Berlin')
