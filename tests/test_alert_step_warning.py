"""A false-alert target that the split is too small for must say so (issue #17, first point)."""

import json
import tempfile
import unittest
from pathlib import Path

from jepa_ids.config import load_config
from jepa_ids.errors import GateError
from jepa_ids.evidence import verify_run
from jepa_ids.metrics import alert_step_warnings
from jepa_ids.runner import run_training

ROOT = Path(__file__).resolve().parents[1]
WARNING = "calibration has 16 benign rows, so one false alert is already 6.25 %; the target of 5 % means no false alert at all"


def warnings(benign, target):
    rows = [{"arm": "a", "seed": seed, "split": "validation", "label": label} for seed in (1, 2) for label in [0] * benign + [1] * 5]
    return alert_step_warnings(rows, {"target_fpr": target, "threshold_source": "validation"})


class AlertStepWarningTests(unittest.TestCase):
    def test_the_border(self):
        self.assertEqual([], warnings(20, 0.05))  # one in 20 is exactly the target
        self.assertEqual(1, len(warnings(19, 0.05)))
        self.assertIn("19 benign rows", warnings(19, 0.05)[0])

    def test_committed_runs_say_it_without_being_rewritten(self):
        # rivet: verifies REQ-015
        for name, expected in (("synthetic-comparison", [WARNING]), ("p0-controls", [WARNING]), ("representation-controls", [WARNING]), ("event-controls", [])):
            with self.subTest(name):
                self.assertEqual(expected, [text for text in verify_run(ROOT / "evidence" / name)["warnings"] if text.startswith("calibration")])

    def test_a_new_run_says_it_and_evaluate_checks_it(self):
        # rivet: verifies REQ-015
        config = load_config(ROOT / "configs" / "comparison.json")
        config.update(device="cpu", seeds=[42], arms=["supervised_linear"])
        with tempfile.TemporaryDirectory() as temporary:
            run_training(config, ROOT, temporary)
            path = Path(temporary) / "metrics.json"
            metrics = json.loads(path.read_text())
            self.assertEqual([WARNING], metrics["warnings"])
            self.assertIn(f"**Warning:** {WARNING}.", (Path(temporary) / "comparison.md").read_text())
            metrics["warnings"] = []
            path.write_text(json.dumps(metrics))
            with self.assertRaisesRegex(GateError, "saved warnings differ"):
                verify_run(temporary)


if __name__ == "__main__":
    unittest.main()
