import unittest

import numpy as np
import torch

from ashreader.data import input_tensor, pack_tile
from ashreader.metrics import summarize
from ashreader.model import InkReader
from ashreader.training import objective


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(8)

    def test_depth_and_label_separation(self):
        volume = np.broadcast_to(np.arange(65, dtype=np.uint8)[:, None, None], (65, 128, 128)).copy()
        labels = np.zeros((128, 128), dtype=np.uint8)
        mask = np.ones_like(labels)
        packed = pack_tile(volume, labels, mask)
        x = input_tensor(packed[:65])
        self.assertEqual(tuple(x.shape), (48, 128, 128))
        self.assertEqual((x[0, 0, 0].item(), x[-1, 0, 0].item()), (8, 55))
        with self.assertRaises(ValueError):
            pack_tile(volume, labels, np.zeros_like(mask))

    def test_constant_ties_and_mask(self):
        p = np.array([[0.5, 0.5, 0.9]], dtype=np.float32)
        y = np.array([[0, 1, 0]], dtype=np.uint8)
        m = np.array([[1, 1, 0]], dtype=np.uint8)
        metrics = summarize([p], [y], [m])
        self.assertEqual(metrics["mean_within_auc"], 0.5)
        self.assertEqual(metrics["mean_within_ap_lift"], 0.0)
        self.assertEqual(metrics["masked_pixels"], 2)

    def test_model_and_masked_loss(self):
        model = InkReader()
        x = torch.linspace(0, 255, 48*128*128).reshape(1, 48, 128, 128)
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (1, 128, 128))
        mask = torch.zeros_like(logits)
        mask[:, :64] = 1
        y = torch.zeros_like(logits)
        loss = objective(logits, y, mask, .4)
        y[:, 64:] = 1
        self.assertTrue(torch.equal(loss, objective(logits, y, mask, .4)))
        self.assertTrue(torch.isfinite(loss).item())
        with self.assertRaises(ValueError):
            model(torch.zeros((1, 65, 128, 128)))


if __name__ == "__main__":
    unittest.main()
