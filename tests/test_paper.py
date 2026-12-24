import argparse
import tempfile
import unittest
from pathlib import Path
import numpy as np
from make_demo_data import generate
from paper import run, METHODS, VARIANTS, replay_sets, read_queries


class TestPaper(unittest.TestCase):
    def test_all_selectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            generate(root)
            def launch(protocol, method='cmis', variant='full', queries=None):
                out = root / f'{protocol}_{method}_{variant}'
                run(argparse.Namespace(data_root=root, output=out, device='cpu',
                    dataset='Augsburg', budget=6, epochs=3, step=3, seed=0, threads=1,
                    method=method, variant=variant, protocol=protocol, queries=queries,
                    grid=None, skip_profile_inputs=False))
                return out
            for method in METHODS:
                folder = launch('fixed',method)
                q = np.vstack([read_queries(f) for f in folder.glob('selection*')])
                self.assertEqual(len(np.unique(q,axis=0)),6)
            for variant in VARIANTS[1:]:
                launch('fixed',variant=variant)
            src = launch('generate')
            launch('control')
            out = launch('replay',queries=src)
            val = np.load(out/'validation.npy')
            train = np.load(out/'train_6.npy')
            self.assertTrue((np.abs(train[:,None]-val).max(2)>3).all())
            self.assertTrue((out/'model_6.pt').exists())

    def test_reject_repeated_queries(self):
        with self.assertRaises(ValueError):
            list(replay_sets(np.array([[8,8]]), np.array([[9,9]]), np.array([[0,0]]),
                             [np.array([[9,9]])]*2,1))
