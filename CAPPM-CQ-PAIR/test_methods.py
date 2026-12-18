"""Small CPU tests for the release. All inputs are synthetic."""

from pathlib import Path
import sys
import unittest
import tempfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "cq_extension"))
import inference
import review
from adni.evaluate import result_rows, summarize
from adni.train import patch_native


class MethodTests(unittest.TestCase):
    def test_review_requires_both_modalities(self):
        fusion = np.array([[0.43, 0.41, 0.16]] * 3)
        mri = np.array([[0.2, 0.7, 0.1], [0.2, 0.7, 0.1], [0.405, 0.415, 0.18]])
        protein = np.array([[0.3, 0.5, 0.2], [0.5, 0.3, 0.2], [0.3, 0.5, 0.2]])
        before = fusion.copy()
        rules = review.decision_rules(fusion, mri, protein, [1 / 3] * 3)
        np.testing.assert_array_equal(rules["v2"], [1, 0, 0])
        np.testing.assert_array_equal(fusion, before)
        penalized = review.decision_rules(fusion, mri, protein, [0.7, 0.2, 0.1])
        np.testing.assert_array_equal(penalized["v2"], [0, 0, 0])

    def test_prior_counts_people_once(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            pd.DataFrame(
                {"ID_Visit": ["x_1", "x_2", "y_1", "z_1"], "label": [0, 0, 1, 2]}
            ).to_csv(base / "y_train.csv", index=False)
            np.testing.assert_allclose(review.training_prior(base), [1 / 3] * 3)

    def test_augmentation_is_training_only(self):
        template = "def train_epoch():\n    if True:\n        label = label.to(device)\n\ndef valid():\n    return 7\n"
        patched = patch_native(template)
        self.assertEqual(
            template.split("def valid(")[1], patched.split("def valid(")[1]
        )
        self.assertEqual(patched.count("F.pad("), 1)
        compile(patched, "synthetic_train.py", "exec")

    def test_paired_report(self):
        y = np.array([0, 1, 2, 0, 1, 2])
        subjects = np.array(["a", "b", "c", "a", "b", "c"])
        heads = np.tile(np.eye(3)[y] * 0.7 + 0.1, (5, 3, 1, 1))
        rows = []
        preds = {}
        for prefix in ("", "aug_"):
            for arm in ("baseline", "full"):
                r, p = result_rows(
                    "ADNI",
                    prefix,
                    arm,
                    "test",
                    y,
                    heads,
                    np.ones(3) / 3,
                    inference,
                    review,
                )
                rows.extend(r)
                preds.update(p)
        with tempfile.TemporaryDirectory() as folder:
            summarize("ADNI", rows, preds, y, subjects, Path(folder), inference)
            delta = pd.read_csv(Path(folder) / "ADNI_test_deltas_pp.csv")
            self.assertEqual(len(delta), 8)
            np.testing.assert_allclose(
                delta[["macro_f1", "accuracy", "f1_boot_low_pp", "f1_boot_high_pp"]], 0
            )
            self.assertTrue(all(row["macro_f1"] == 1 for row in rows))


if __name__ == "__main__":
    unittest.main()
