import unittest
import numpy as np
import torch
from torch.utils.data import DataLoader
from cmis_al import compute_structure_map, make_active_learning_split, active_scores, select_active_batch_quota
from model import PatchDataset, SARGuidedFusionCNN, train_epoch


class CoreTests(unittest.TestCase):
    def test_structure_constant(self):
        x = np.ones((8, 8, 3))
        self.assertTrue(np.allclose(compute_structure_map(x, x), 0))

    def test_split(self):
        tr = np.zeros((8, 8), dtype=int); tr[0, :] = 1
        te = np.ones_like(tr); te[0, :] = 0
        initial, pool, test = make_active_learning_split(tr, te, np.maximum(tr, te))
        sets = [set(map(tuple, a.tolist())) for a in [initial, pool, test]]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        self.assertEqual(len(pool)+len(test), int(np.count_nonzero(te)))

    def test_model_train_score_select(self):
        torch.set_num_threads(1)
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        h = rng.random((10, 10, 6)).astype('float32')
        s = rng.random((10, 10, 2)).astype('float32')
        points = np.array([[2, 2], [3, 4], [5, 6], [7, 7]])
        ds = PatchDataset(h, s, points, np.array([0, 1, 0, 1]), 7)
        loader = DataLoader(ds, batch_size=4)
        model = SARGuidedFusionCNN(6, 2, 2)
        loss = train_epoch(model, loader, torch.optim.Adam(model.parameters()), torch.device('cpu'))
        self.assertTrue(np.isfinite(loss))
        pos, base, ent, js, pred = active_scores(model, loader, torch.device('cpu'), .5)
        self.assertTrue(np.all(np.isfinite(base)))
        self.assertTrue(np.all(js >= -1e-6))
        self.assertTrue(np.allclose(base, ent+.5*js))
        picked, _, _, _ = select_active_batch_quota(pos, base, 3, pred, [0, 1], 2, points)
        self.assertEqual(len(set(picked)), 3)

    def test_budget_edges(self):
        pos = np.arange(4)
        scores = np.array([.4, .1, .3, .2], dtype=np.float32)
        points = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        for budget, expected in [(0, 0), (1, 1), (4, 4), (8, 4)]:
            picked, _, _, _ = select_active_batch_quota(pos, scores, budget,
                np.array([0, 1, 0, 1]), [0, 1], 2, points)
            self.assertEqual(len(picked), expected)
            self.assertEqual(len(set(picked)), expected)

    def test_acquisition_ignores_pool_targets(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(2)
        h = rng.random((8, 8, 4)).astype('float32')
        s = rng.random((8, 8, 2)).astype('float32')
        pts = np.array([[2, 2], [3, 3], [4, 4]])
        m = SARGuidedFusionCNN(4, 2, 2)
        a = active_scores(m, DataLoader(PatchDataset(h, s, pts, [0, 0, 0], 7), batch_size=3), 'cpu')
        b = active_scores(m, DataLoader(PatchDataset(h, s, pts, [1, 1, 1], 7), batch_size=3), 'cpu')
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


if __name__ == '__main__':
    unittest.main()
