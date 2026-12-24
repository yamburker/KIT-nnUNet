"""Exercise the common loss and the exact scope of the binary-to-video transfer."""
from pathlib import Path
import tempfile
import unittest

import torch

from nnunetv2.nets.blocks import SpatialUNet
from nnunetv2.nets.kit_unet import KITUNet
from nnunetv2.pretraining.transfer import load_spatial_checkpoint
from nnunetv2.training.loss.needle_cldice import needle_soft_cldice


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_needle_frames_only(self):
        pred = torch.randn(1, 3, 3, 24, 24, requires_grad=True)
        labels = torch.zeros(1, 1, 3, 24, 24, dtype=torch.long)
        empty = needle_soft_cldice(pred, labels)
        self.assertEqual(empty.item(), 0)
        empty.backward()
        self.assertTrue((pred.grad == 0).all())
        labels[:, :, 1, 10, 4:20] = 2
        loss = needle_soft_cldice(pred, labels)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertGreater(pred.grad[:, :, 1].abs().sum().item(), 0)
        self.assertEqual(pred.grad[:, :, [0, 2]].abs().sum().item(), 0)

    def test_full_spatial_transfer(self):
        image = SpatialUNet(1, 2)
        net = KITUNet(1, 3)
        saved = image.state_dict()
        other = {k: v.clone() for k, v in net.state_dict().items()
                 if k.startswith(("temporal_", "segmentation_head."))}
        state = dict(model=saved, next_epoch=2, recipe={"epochs": 2},
                     stage1={"sha256": "0" * 64}, best_encoder={})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stage2_latest.pt"
            torch.save(state, path)
            result = load_spatial_checkpoint(net, path)
            self.assertEqual((result["tensors"], result["parameters"]), (90, 15725952))
            for k, v in net.state_dict().items():
                self.assertTrue(torch.equal(v, other[k] if k in other else saved[k]), k)
            torch.save({"encoder": {}}, path)
            with self.assertRaises(ValueError):
                load_spatial_checkpoint(net, path)
