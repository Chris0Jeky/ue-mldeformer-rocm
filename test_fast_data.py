"""The stand-in gives the same batches as torch's DataLoader. Run with any environment that has torch: python test_fast_data.py"""
import unittest
from unittest import mock

try: import torch
except ImportError: raise unittest.SkipTest("needs torch: run it in the port's own environment (README)")
import numpy as np
from torch.utils.data import DataLoader

import fast_data


class TensorUploadDataset:
    def __init__(self, n): self.inputs, self.outputs, self.device = np.random.rand(n, 4).astype("f4"), np.random.rand(n, 6).astype("f4"), "cpu"
    def __getitem__(self, i): return self.inputs[i], self.outputs[i], i
    def __len__(self): return len(self.inputs)
    def collate(self, a): return torch.tensor(np.stack([v[0] for v in a])), torch.tensor(np.stack([v[1] for v in a])), [v[2] for v in a]



class TwoPart(TensorUploadDataset):
    """Vertex Delta's: the same class name in Epic's script, without the sample numbers."""
    def __getitem__(self, i): return self.inputs[i], self.outputs[i]
    def collate(self, a): return torch.tensor(np.stack([v[0] for v in a])), torch.tensor(np.stack([v[1] for v in a]))


TwoPart.__name__ = "TensorUploadDataset"


class Same(unittest.TestCase):
    def test_batches_and_random_state(self):
        d = TensorUploadDataset(300)
        for shuffle in (True, False):
            torch.manual_seed(777); a = [b for _ in range(3) for b in DataLoader(d, batch_size=128, shuffle=shuffle, collate_fn=d.collate)]; after_a = torch.rand(1)
            torch.manual_seed(777); b = [b for _ in range(3) for b in fast_data.DeviceLoader(d, 128, shuffle)]; after_b = torch.rand(1)
            self.assertEqual(len(a), 9); self.assertEqual(len(a), len(b)); self.assertTrue(torch.equal(after_a, after_b))
            for (x, y, i), (u, v, j) in zip(a, b): self.assertEqual(i, j); self.assertTrue(torch.equal(x, u) and torch.equal(y, v))

    def test_vertex_delta_gets_two_parts(self):
        d = TwoPart(10)
        with mock.patch.object(fast_data, "fits", return_value=True): fast = fast_data.Loader(d, batch_size=4, shuffle=True, collate_fn=d.collate)
        self.assertIsInstance(fast, fast_data.DeviceLoader); torch.manual_seed(3); x, y = next(iter(fast))
        torch.manual_seed(3); u, v = next(iter(DataLoader(d, batch_size=4, shuffle=True, collate_fn=d.collate))); self.assertTrue(torch.equal(x, u) and torch.equal(y, v))

    def test_a_namesake_that_changes_its_batches_keeps_torchs_loader(self):
        class Scaled(TwoPart):
            def collate(self, a): x, y = super().collate(a); return 2 * x, y
        Scaled.__name__ = "TensorUploadDataset"; d = Scaled(10)
        with mock.patch.object(fast_data, "fits", return_value=True): self.assertIsInstance(fast_data.Loader(d, batch_size=2, collate_fn=d.collate), DataLoader)
        d = TwoPart(10); del d.device
        with mock.patch.object(fast_data, "fits", return_value=True): self.assertIsInstance(fast_data.Loader(d, batch_size=2, collate_fn=d.collate), DataLoader)

    def test_other_uses_get_torchs_loader(self):
        d = TensorUploadDataset(10); plain = [torch.zeros(1)] * 4
        with mock.patch.object(fast_data, "fits", return_value=True):
            for l in (fast_data.Loader(plain, 2), fast_data.Loader(d, 2, False, None, collate_fn=d.collate), fast_data.Loader(d, batch_size=2, collate_fn=d.collate, drop_last=True)):
                self.assertIsInstance(l, DataLoader); self.assertGreater(len(list(l)), 0)

    def test_others_keep_torchs_loader(self):
        d = TensorUploadDataset(10); self.assertIsInstance(fast_data.Loader(d, batch_size=2, collate_fn=d.collate), DataLoader)  # not on a card


if __name__ == "__main__": unittest.main()
