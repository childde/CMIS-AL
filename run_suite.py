"""Run matched-seed experiments and summarize each budget separately."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', choices=['Augsburg', 'Berlin'], default=['Augsburg', 'Berlin'])
    p.add_argument('--methods', nargs='+', choices=['cmis', 'random', 'entropy'], default=['cmis', 'random', 'entropy'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--device', default='cpu')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--budget', type=int, default=600)
    p.add_argument('--step', type=int, default=100)
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds):
        p.error('Seeds must be unique.')
    if a.output.exists() and any(a.output.iterdir()):
        p.error('Suite output must be empty.')
    a.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for dataset in a.datasets:
        for method in a.methods:
            by_budget = {}
            for seed in a.seeds:
                out = a.output / f'{dataset}_{method}_seed{seed}'
                subprocess.run([sys.executable, str(Path(__file__).with_name('run_active.py')),
                    '--data-root', str(a.data_root), '--dataset', dataset, '--method', method,
                    '--seed', str(seed), '--output', str(out), '--device', a.device,
                    '--epochs', str(a.epochs), '--budget', str(a.budget), '--step', str(a.step)], check=True)
                for row in json.loads((out / 'metrics.json').read_text()):
                    by_budget.setdefault(row['budget'], []).append(row)
            for budget, rows in sorted(by_budget.items()):
                result = dict(dataset=dataset, method=method, budget=budget, seeds=a.seeds)
                for metric in ['OA', 'AA', 'Kappa100']:
                    v = [r[metric] for r in rows]
                    result[metric] = dict(mean=float(np.mean(v)),
                        sample_std=float(np.std(v, ddof=1)) if len(v) > 1 else None)
                summaries.append(result)
    (a.output / 'summary.json').write_text(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
