"""A CPU-only test of both trainers and the image-to-video transfer path."""
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from nnunetv2.nets.kit_unet import KITUNet
from nnunetv2.pretraining.prepare_manifest import prepare
from nnunetv2.pretraining.train_ssl import parser, train
from nnunetv2.pretraining.transfer import load_encoder, STAGES
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerKIT import nnUNetTrainerKIT, nnUNetTrainerKITPretrained
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class


class KITTest(unittest.TestCase):
    def test_trainers(self):
        for cls, widths in [(nnUNetTrainerKIT, (32, 64, 128)), (nnUNetTrainerKITPretrained, (32, 64, 128))]:
            folder = Path(__file__).resolve().parents[1] / "nnunetv2/training/nnUNetTrainer"
            found = recursive_find_python_class(str(folder), cls.__name__, "nnunetv2.training.nnUNetTrainer")
            self.assertIs(found, cls)
            with torch.device("meta"):
                model = cls.build_network_architecture(None, None, 1, 3, False)
            self.assertEqual(model.temporal_hidden, widths)

    def test_transfer(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        widths = (4, 8, 8, 16, 16, 16, 16)
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            images = tmp / "images"
            images.mkdir()
            for i in range(2):
                image = Image.linear_gradient("L").rotate(i * 90)
                image.save(images / f"{i}.png")
            image.save(images / "duplicate.png")
            prepare(images, tmp / "index")
            out = tmp / "pretrain"
            args = parser().parse_args([
                "--root", str(images), "--manifest", str(tmp / "index/train.jsonl"),
                "--out", str(out), "--device", "cpu", "--workers", "0", "--cpu-threads", "1",
                "--size", "128", "--epochs", "1", "--batch-size", "1", "--max-steps", "1",
                "--decoder-width", "8", "--features", *map(str, widths)])
            train(args)
            args.resume = out / "checkpoint_latest.pt"
            args.max_steps = 0
            train(args)
            net = KITUNet(1, 3, features=widths)
            before = {k: v.clone() for k, v in net.state_dict().items() if k.split(".")[0] not in STAGES}
            report = load_encoder(net, out / "encoder_latest.pt")
            self.assertEqual(report["metadata"]["step"], 2)
            self.assertTrue(report["metadata"]["complete"])
            for k, v in before.items():
                self.assertTrue(torch.equal(v, net.state_dict()[k]))
            for i in (5, 6, 7):
                getattr(net, f"temporal_e{i}").raw_temporal_scale.data.fill_(0.2)
            x = torch.randn(1, 1, 3, 128, 128)
            y = net(x)
            self.assertEqual(tuple(y.shape), (1, 3, 3, 128, 128))
            y.square().mean().backward()
            for i in (5, 6, 7):
                grad = getattr(net, f"temporal_e{i}").temporal_model.gain_head[-1].weight.grad
                self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
            with torch.no_grad():
                net.eval()
                torch.testing.assert_close(net(x)[:, :, :2], net(x[:, :, :2]), atol=1e-4, rtol=1e-4)
