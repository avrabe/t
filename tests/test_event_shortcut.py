"""frequency_control finds a planted shortcut, and only that (issue #15)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from jepa_ids.config import load_config, validate_config
from jepa_ids.data import load_dataset
from jepa_ids.errors import GateError
from jepa_ids.evidence import verify_run
from jepa_ids.metrics import constant_score_arms
from jepa_ids.runner import run_training

ROOT = Path(__file__).resolve().parents[1]


class EventShortcutTests(unittest.TestCase):
    def run_control(self, shortcut):
        config = load_config(ROOT / "configs" / "event-controls.json")
        config["device"] = "cpu"
        config["seeds"] = [42]
        config["arms"] = ["frequency_control", "quantile_control"]
        config["data"].update(train_sequences=960, validation_sequences=480, calibration_sequences=480, test_sequences=1920)
        config["data"]["event"]["shortcut"] = shortcut
        with tempfile.TemporaryDirectory() as temporary:
            run_training(config, ROOT, temporary)
            constant = verify_run(temporary)["constant_score_arms"]
            metrics = json.loads((Path(temporary) / "metrics.json").read_text())
            checkpoint = json.loads((Path(temporary) / "checkpoints" / "frequency_control-seed42.json").read_text())
            page = (Path(temporary) / "comparison.md").read_text()
        self.assertEqual(constant, metrics["constant_score_arms"])
        self.assertEqual(bool(constant), "The same score for every test row" in page)
        return config, metrics["records"][0]["test"], constant, checkpoint["state_dict"]["counts"]["values"]

    def test_a_planted_shortcut_is_found(self):
        _, test, constant, _ = self.run_control("linked")
        self.assertEqual([], constant)
        self.assertGreater(test["pr_auc_average_precision"], 0.95)

    def test_without_the_link_to_the_label_the_control_is_at_chance(self):
        _, test, constant, counts = self.run_control("unlinked")
        self.assertEqual([], constant)
        self.assertAlmostEqual(0.5, test["roc_auc"], delta=0.06)
        # The same number of rare combinations as in the planted case, only elsewhere.
        self.assertEqual(sum(self.run_control("linked")[3][24:]), sum(counts[24:]))

    def test_the_committed_kind_of_fixture_is_flagged(self):
        self.assertEqual(["frequency_control seed 42"], self.run_control(None)[2])
        flagged = verify_run(ROOT / "evidence" / "event-controls")["constant_score_arms"]
        self.assertEqual([f"frequency_control seed {seed}" for seed in (42, 43, 44)], flagged)

    def test_any_arm_is_flagged_and_only_on_test_rows(self):
        rows = [{"arm": arm, "seed": 1, "split": split, "score": score} for arm, split, score in (
            ("a", "test", 0.5), ("a", "test", 0.5), ("a", "validation", 0.1),
            ("b", "test", 0.5), ("b", "test", 0.6), ("b", "validation", 0.1),
        )]
        self.assertEqual(["a seed 1"], constant_score_arms(rows))

    def test_the_counts_come_from_the_training_split_only(self):
        # rivet: verifies REQ-024
        config, _, _, counts = self.run_control("linked")
        metadata = load_dataset(config, ROOT).splits["train"].metadata
        expected = np.zeros((4, 6, 4))
        np.add.at(expected, tuple(metadata[key] for key in ("event_type", "source_group", "destination_group")), 1)
        self.assertEqual(expected.reshape(-1).tolist(), counts)

    def test_unknown_shortcuts_are_refused(self):
        # rivet: verifies REQ-024
        config = load_config(ROOT / "configs" / "event-controls.json")
        config["data"]["event"]["shortcut"] = "other"
        with self.assertRaises(GateError):
            validate_config(config)


if __name__ == "__main__":
    unittest.main()
