import copy
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa_ids.config import load_config, validate_config
from jepa_ids.controls import class_weight_report, oversample_minority, representation_diagnostics, rolling_capture_folds
from jepa_ids.data import SplitData, load_dataset
from jepa_ids.errors import GateError
from jepa_ids.evidence import verify_run
from jepa_ids.models import build_model, load_state_dict_json, parameter_count
from jepa_ids.runner import run_training


class PriorityZeroControlTests(unittest.TestCase):
    def focused_config(self):
        config = load_config(ROOT / "configs" / "p0-controls.json")
        config["seed"] = 7
        config["seeds"] = [7]
        config["data"].update({
            "train_sequences": 24,
            "validation_sequences": 12,
            "calibration_sequences": 12,
            "test_sequences": 12,
        })
        config["model"].update({
            "hidden_dim": 8,
            "latent_dim": 4,
            "pretrain_epochs": 3,
            "plateau_patience": 2,
            "detector_epochs": 1,
            "baseline_epochs": 1,
            "batch_size": 8,
        })
        validate_config(config)
        return config

    def test_class_weight_and_oversampling_are_training_only(self):
        # rivet: verifies REQ-022
        report = class_weight_report(np.asarray([0, 0, 0, 1]))
        self.assertEqual(3.0, report["positive_weight"])
        self.assertEqual("train", report["fit_split"])
        split = SplitData(
            "train",
            np.arange(24, dtype=np.float32).reshape(6, 2, 2),
            np.asarray([0, 0, 0, 0, 1, 1]),
            np.asarray(["benign"] * 4 + ["attack"] * 2),
            np.asarray(["capture"] * 6),
            np.arange(6),
        )
        resampled, ros_report = oversample_minority(split, 7)
        self.assertEqual(6, len(split.y))
        self.assertEqual(8, len(resampled.y))
        self.assertEqual(4, int(np.sum(resampled.y == 0)))
        self.assertEqual(4, int(np.sum(resampled.y == 1)))
        self.assertEqual(2, ros_report["added_minority_rows"])
        self.assertEqual("train", ros_report["fit_split"])

    def test_quantile_and_representation_diagnostics(self):
        # rivet: verifies REQ-022
        # rivet: verifies REQ-023
        config = self.focused_config()
        model = build_model("quantile_control", 2, 2, config["model"])
        values = np.asarray([
            [[0.0, 10.0], [2.0, 14.0]],
            [[2.0, 12.0], [4.0, 16.0]],
            [[4.0, 14.0], [6.0, 18.0]],
            [[6.0, 16.0], [8.0, 20.0]],
        ], dtype=np.float32)
        model.fit(values)
        self.assertEqual(0, parameter_count(model))
        self.assertEqual([4.0, 15.0], model.median.tolist())
        constant = representation_diagnostics(np.ones((5, 3)))
        self.assertTrue(constant["constant_map"])
        self.assertEqual(1.0, constant["effective_rank"])
        self.assertEqual(1.0, constant["mean_pairwise_cosine"])
        self.assertEqual(1.0, constant["dimension_zero_variance_fraction"])
        random = representation_diagnostics(np.random.default_rng(7).normal(size=(20, 4)))
        self.assertFalse(random["constant_map"])
        self.assertGreater(random["effective_rank"], 1.0)
        self.assertGreater(random["dimension_variance_min"], 0.0)

    def test_grouped_fixture_and_invalid_controls_fail_closed(self):
        # rivet: verifies REQ-022
        config = self.focused_config()
        dataset = load_dataset(config, ROOT)
        combined = SplitData(
            "all",
            np.concatenate([split.x for split in dataset.splits.values()]),
            np.concatenate([split.y for split in dataset.splits.values()]),
            np.concatenate([split.families for split in dataset.splits.values()]),
            np.concatenate([split.sources for split in dataset.splits.values()]),
            np.concatenate([split.row_ids for split in dataset.splits.values()]),
        )
        folds = rolling_capture_folds(combined, 3)
        self.assertEqual(3, len(folds["folds"]))
        for fold in folds["folds"]:
            self.assertEqual(0, fold["group_overlap"])
            self.assertEqual(0, fold["row_id_overlap"])
        self.assertIn("not a confirmatory test result", folds["caution"])
        invalid = copy.deepcopy(config)
        invalid["arms"] = ["temporal_jepa_ros"]
        with self.assertRaisesRegex(GateError, "restricted to supervised_linear"):
            validate_config(invalid)
        invalid = copy.deepcopy(config)
        invalid["evaluation"]["threshold_source_overrides"]["supervised_linear_train_threshold"] = "validation"
        with self.assertRaisesRegex(GateError, "explicit training"):
            validate_config(invalid)
        invalid = copy.deepcopy(config)
        invalid["controls"]["grouped_folds"] = 4
        with self.assertRaisesRegex(GateError, r"grouped_folds \+ 3"):
            validate_config(invalid)

    def test_legacy_synthetic_data_hash_is_preserved(self):
        # rivet: verifies REQ-014
        config = load_config(ROOT / "configs" / "smoke.json")
        current = load_dataset(config, ROOT).data_sha256
        legacy = json.loads((ROOT / "evidence" / "synthetic-smoke" / "run-manifest.json").read_text())
        self.assertEqual(legacy["data_sha256"], current)

    def test_legacy_temporal_checkpoint_remains_loadable(self):
        # rivet: verifies REQ-023
        checkpoint = json.loads((ROOT / "evidence" / "synthetic-comparison" / "checkpoints" / "temporal_jepa-seed42.json").read_text())
        model = build_model(
            "temporal_jepa",
            len(checkpoint["feature_names"]),
            checkpoint["data_config"]["sequence_length"],
            checkpoint["model_config"],
        )
        load_state_dict_json(model, checkpoint["state_dict"])
        config = self.focused_config()
        other = build_model("temporal_value_only", 8, 4, config["model"])
        self.assertEqual(set(model.state_dict()), set(other.state_dict()))

    def test_p0_end_to_end_controls_and_evidence(self):
        # rivet: verifies REQ-022
        # rivet: verifies REQ-023
        config = self.focused_config()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            run_training(config, ROOT, output, device_override="cpu")
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(9, len(metrics["records"]))
            by_arm = {record["arm"]: record for record in metrics["records"]}
            self.assertEqual(0, by_arm["quantile_control"]["parameter_count"])
            self.assertEqual(0, by_arm["quantile_control"]["trainable_parameter_count"])
            self.assertEqual("training", by_arm["supervised_linear_train_threshold"]["threshold_selection"]["selection_split"])
            self.assertIn("training", by_arm["supervised_linear_train_threshold"])
            weight_report = by_arm["supervised_linear_class_weight"]["control_report"]
            self.assertEqual(1.0, weight_report["positive_weight"])
            self.assertEqual({"negative": 12, "positive": 12}, {key: weight_report[key] for key in ("negative", "positive")})
            self.assertEqual("minority random oversampling with replacement", by_arm["supervised_linear_ros"]["control_report"]["method"])
            temporal_counts = {
                by_arm[arm]["parameter_count"]
                for arm in ("temporal_latent_zero", "temporal_value_only", "temporal_jepa")
            }
            self.assertEqual(1, len(temporal_counts))
            self.assertEqual([], by_arm["temporal_latent_zero"]["losses"]["pretrain"]["epochs"])
            self.assertEqual("value", by_arm["temporal_value_only"]["losses"]["pretrain"]["objective"])
            for arm in ("temporal_latent_zero", "temporal_value_only", "temporal_jepa"):
                diagnostics = by_arm[arm]["representation_diagnostics"]
                self.assertEqual("validation", diagnostics["split"])
                self.assertIn("effective_rank", diagnostics["target"])
                self.assertIn("effective_rank", diagnostics["predictor"])
                self.assertIn("paired_cosine_mean", diagnostics)
                self.assertIn("plateau", by_arm[arm]["losses"]["pretrain"])
            with (output / "predictions.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(336, len(rows))
            def validation_scores(arm):
                return [float(row["score"]) for row in rows if row["arm"] == arm and row["split"] == "validation"]
            for left, right in zip(
                validation_scores("supervised_linear"),
                validation_scores("supervised_linear_train_threshold"),
            ):
                self.assertAlmostEqual(left, right, delta=1e-7)
            self.assertEqual(48, sum(row["arm"] == "supervised_linear_train_threshold" for row in rows))
            grouped = json.loads((output / "grouped-folds.json").read_text())
            self.assertEqual(3, grouped["fold_count"])
            for record in metrics["records"]:
                checkpoint = json.loads((output / record["checkpoint"]["path"]).read_text())
                model = build_model(record["arm"], 8, 4, config["model"])
                load_state_dict_json(model, checkpoint["state_dict"])
                self.assertEqual(record["base_arm"], checkpoint["base_arm"])
            verification = verify_run(output)
            self.assertEqual(9, verification["records_checked"])
            self.assertEqual(336, verification["predictions_checked"])


if __name__ == "__main__":
    unittest.main()
