"""Frame metrics and video-level aggregation checks."""
import contextlib
import csv
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import SimpleITK as sitk
from nnunetv2.evaluation import kit_video as ev



class ClDiceTests(unittest.TestCase):
    def setUp(self):
        self.target = np.zeros((9, 9), np.uint8)
        self.target[4, 1:8] = 2

    def test_perfect_and_disjoint(self):
        self.assertEqual(ev.frame_cldice(self.target, self.target, 2), 1)
        pred = np.roll(self.target, 2, axis=0)
        self.assertEqual(ev.frame_cldice(pred, self.target, 2), 0)

    def test_partial_centerline_has_known_value(self):
        pred = np.zeros_like(self.target)
        pred[4, 1:5] = 2
        self.assertAlmostEqual(ev.frame_cldice(pred, self.target, 2), 8/11)

    def test_complete_miss_and_false_positive_are_zero(self):
        empty = np.zeros_like(self.target)
        self.assertEqual(ev.frame_cldice(empty, self.target, 2), 0)
        self.assertEqual(ev.frame_cldice(self.target, empty, 2), 0)

    def test_empty_policy_and_presence_filter(self):
        empty = np.zeros_like(self.target)
        self.assertTrue(math.isnan(ev.frame_cldice(empty, empty, 2)))
        self.assertEqual(ev.frame_cldice(empty, empty, 2, "one"), 1)
        self.assertEqual(ev.frame_cldice(empty, empty, 2, "zero"), 0)
        self.assertTrue(math.isnan(ev.frame_cldice(self.target, empty, 2, "ignore", True)))

    def test_missing_frame_is_never_a_perfect_empty(self):
        ref = np.full((9, 9), 255)
        self.assertTrue(math.isnan(ev.frame_cldice(self.target, ref, 2, "one", ignore_label=255)))
        self.assertTrue(math.isnan(ev.frame_overlap_metrics(self.target, ref, 2, "one", ignore_label=255)[0]))

    def test_ignored_pixels(self):
        ref = self.target.copy()
        ref[0, 0] = 255
        pred = self.target.copy()
        pred[0, 0] = 2
        self.assertEqual(ev.frame_cldice(pred, ref, 2, ignore_label=255), 1)

    def test_time_stack_is_rejected(self):
        with self.assertRaises(ValueError):
            ev.frame_cldice(self.target[None], self.target[None], 2)

    def test_sd_keeps_zero_and_has_explicit_ddof(self):
        a = ev.finite_summary([0, 1, None, np.nan])
        self.assertEqual(a, {"mean": 0.5, "std": 0.5, "count": 2})
        self.assertAlmostEqual(ev.finite_summary([0, 1], 1)["std"], math.sqrt(0.5))
        self.assertIsNone(ev.finite_summary([1], 1)["std"])
        self.assertEqual(ev.finite_summary([1], 0)["std"], 0)


class FileWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write_nii(self, path, array, spacing=(1., 1., 1.)):
        image = sitk.GetImageFromArray(array)
        image.SetSpacing(spacing)
        sitk.WriteImage(image, str(path), True)

    def test_saved_mask_pipeline_and_table_sd_without_torch(self):
        model, raw, pred = (self.root/n for n in ("model", "raw", "pred"))
        for p in (model, raw/"imagesTs", raw/"labelsTs", pred):
            p.mkdir(parents=True)
        (model/"dataset.json").write_text(json.dumps({
            "labels": {"background": 0, "lesion": 1, "needle": 2},
            "file_ending": ".nii.gz", "channel_names": {"0": "US"}}), encoding="utf-8")
        # No checkpoint, plans, torch or nnU-Net are available for this branch.
        for name, frames, perfect in (("short", 1, False), ("long", 3, True)):
            ref = np.zeros((frames, 9, 9), np.uint8)
            ref[:, 1, 1] = 1
            ref[:, 4, 1:8] = 2
            prediction = ref.copy()
            if not perfect:
                prediction[prediction == 2] = 0
            self.write_nii(raw/"imagesTs"/f"{name}_0000.nii.gz", np.zeros_like(ref))
            self.write_nii(raw/"labelsTs"/f"{name}.nii.gz", ref)
            self.write_nii(pred/f"{name}.nii.gz", prediction)
        output = self.root/"results"
        argv = ["eval", "--model", str(model), "--test-dataset-root", str(raw),
                "--predictions-dir", str(pred), "--output", str(output),
                "--cohort", "External", "--method-name", "KIT"]
        with patch.object(sys, "argv", argv), patch.dict(sys.modules, {"torch": None, "nnunetv2": None}), contextlib.redirect_stdout(io.StringIO()):
            ev.main()
        report = json.loads((output/"video_segmentation_summary.json").read_text())
        cl = report["per_class"]["needle"]["cldice"]
        self.assertEqual(cl["video_macro"]["mean"], 0.5)
        self.assertEqual(cl["video_macro"]["std"], 0.5)
        self.assertEqual(cl["frame_macro"]["mean"], 0.75)
        self.assertAlmostEqual(cl["frame_macro"]["std"], math.sqrt(3/16))
        self.assertIsNone(report["run"]["tta_enabled"])
        row = (output/"table3_row.tex").read_text()
        self.assertIn(r"& External & $1.0000 \pm 0.0000$", row)
        self.assertIn(r"$0.5000 \pm 0.5000$", row)
        with (output/"table3_summary.csv").open(newline="") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 2)

    def test_saved_mask_geometry_mismatch_rejected(self):
        a, b = self.root/"a.nii.gz", self.root/"b.nii.gz"
        self.write_nii(a, np.zeros((2, 3, 4), np.uint8))
        self.write_nii(b, np.zeros((2, 3, 4), np.uint8), (2., 1., 1.))
        with self.assertRaisesRegex(ValueError, "geometry"):
            ev.read_saved_nifti_pair(a, b, "case")
