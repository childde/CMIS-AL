import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from make_demo_data import generate
from data import load_scene
from scipy.io import savemat

ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def test_invalid_data_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            generate(tmp)
            path = Path(tmp) / 'Augsburg/data_HS_LR.mat'
            savemat(path, {'x': np.ones((24, 24, 6)), 'y': np.ones((24, 24, 6))})
            with self.assertRaises(ValueError):
                load_scene(tmp, 'Augsburg')

    def test_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); generate(base / 'data')
            subprocess.run([sys.executable, str(ROOT / 'run_suite.py'), '--data-root', str(base / 'data'),
                '--output', str(base / 'suite'), '--datasets', 'Augsburg', '--methods', 'random',
                '--seeds', '0', '1', '--epochs', '1', '--budget', '0'],
                check=True, capture_output=True, timeout=180)
            summary = json.loads((base / 'suite/summary.json').read_text())
            self.assertEqual(len(summary), 1)
            self.assertEqual(summary[0]['seeds'], [0, 1])
            self.assertIsNotNone(summary[0]['OA']['sample_std'])

    def test_training_evaluation_and_nesting(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            generate(base / 'data')
            for dataset in ['Augsburg', 'Berlin']:
                for method in ['cmis', 'entropy', 'random']:
                    run = base / f'{dataset}_{method}'
                    cmd = [sys.executable, str(ROOT / 'run_active.py'), '--dataset', dataset,
                           '--data-root', str(base / 'data'), '--output', str(run),
                           '--method', method, '--epochs', '1', '--budget', '6', '--step', '3',
                           '--batch', '16', '--pool-batch', '64']
                    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=120)
                    records = json.loads((run / 'metrics.json').read_text())
                    self.assertEqual([r['budget'] for r in records], [0, 3, 6])
                    with np.load(run / 'split.npz') as splits:
                        val = set(map(tuple, splits['validation']))
                        held = set(map(tuple, splits['heldout']))
                        pool = set(map(tuple, splits['pool']))
                    previous = set()
                    for budget in [0, 3, 6]:
                        points = np.loadtxt(run / f'labeled_{budget}.csv', delimiter=',', skiprows=1, dtype=int)
                        now = set(map(tuple, points))
                        self.assertFalse(now & val or now & held)
                        self.assertTrue(previous <= now)
                        if budget:
                            self.assertEqual(len(now-previous), 3)
                            self.assertTrue(now-previous <= pool)
                        previous = now
                    proc = subprocess.run([sys.executable, str(ROOT / 'evaluate_checkpoint.py'),
                        '--run', str(run), '--data-root', str(base / 'data'), '--budget', '6'],
                        check=True, capture_output=True, text=True, timeout=120)
                    reported = json.loads(proc.stdout)
                    self.assertAlmostEqual(reported['OA'], records[-1]['OA'])
                    if dataset == 'Augsburg' and method == 'cmis':
                        prediction = base / 'prediction.npy'
                        subprocess.run([sys.executable, str(ROOT / 'predict_scene.py'), '--run', str(run),
                            '--data-root', str(base / 'data'), '--budget', '6', '--output', str(prediction)],
                            check=True, capture_output=True, timeout=120)
                        pm = np.load(prediction)
                        self.assertEqual(pm.shape, (24, 24))
                        self.assertTrue(np.all((pm >= 1) & (pm <= 3)))
                    # Do not overwrite completed runs.
                    self.assertNotEqual(subprocess.run(cmd, capture_output=True, timeout=120).returncode, 0)

    def test_final_epoch_and_partial_batch_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); generate(base / 'data')
            subprocess.run([sys.executable, str(ROOT / 'run_active.py'), '--dataset', 'Augsburg',
                '--data-root', str(base / 'data'), '--output', str(base / 'run'),
                '--epochs', '1', '--budget', '5', '--step', '3', '--val-ratio', '0'],
                check=True, capture_output=True, timeout=120)
            records = json.loads((base / 'run/metrics.json').read_text())
            self.assertEqual([r['budget'] for r in records], [0, 3, 5])
            self.assertTrue(all(r['validation_samples'] == 0 for r in records))


if __name__ == '__main__':
    unittest.main()
