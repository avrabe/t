import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa_ids.arms import DENSE_EVENT_UNIT_ARMS, EVENT_UNIT_ARMS, SUPPORTED_BASE_ARMS
from jepa_ids.config import load_config, validate_config
from jepa_ids.data import load_dataset, split_manifest
from jepa_ids.errors import GateError
from jepa_ids.event import EVENT_METADATA_FIELDS

PHASE_C_CONFIG = ROOT / "configs" / "exp-005" / "causal-dense-event-jepa.json"


class CausalDenseEventJepaFoundationTests(unittest.TestCase):
    def focused_config(self):
        config = load_config(PHASE_C_CONFIG)
        config["seed"] = 7
        config["seeds"] = [7]
        config["data"].update({
            "train_sequences": 48,
            "validation_sequences": 16,
            "calibration_sequences": 16,
            "test_sequences": 16,
        })
        config["model"].update({
            "hidden_dim": 8,
            "latent_dim": 4,
            "pretrain_epochs": 1,
            "detector_epochs": 1,
            "baseline_epochs": 1,
            "batch_size": 8,
        })
        config["controls"]["grouped_folds"] = 0
        validate_config(config)
        return config

    def test_phase_c_config_loads_and_validates(self):
        # rivet: verifies REQ-016
        config = load_config(PHASE_C_CONFIG)
        validate_config(config)
        self.assertEqual("dense_event", config["data"]["unit"])
        self.assertEqual(4, config["data"]["sequence_length"])
        self.assertEqual(8, config["data"]["features"])
        self.assertEqual(42, config["seed"])
        self.assertEqual([42, 43, 44], config["seeds"])
        self.assertEqual(["causal_dense_event_jepa"], config["arms"])
        self.assertIn("causal_dense_event_jepa", SUPPORTED_BASE_ARMS)
        self.assertEqual({"causal_dense_event_jepa"}, DENSE_EVENT_UNIT_ARMS)
        self.assertNotIn("causal_dense_event_jepa", EVENT_UNIT_ARMS)
        self.assertEqual(6, len(EVENT_UNIT_ARMS))
        self.assertEqual("calibration", config["evaluation"]["threshold_source"])
        self.assertEqual(0.05, config["evaluation"]["target_fpr"])
        self.assertEqual(0.05, config["evaluation"]["min_validation_recall"])
        self.assertEqual("smoke", config["data"]["quality_gate"])
        self.assertEqual(0, config["controls"]["grouped_folds"])
        self.assertEqual(6, config["data"]["capture_groups"])
        dataset = load_dataset(config, ROOT)
        expected = {"train": 96, "validation": 32, "calibration": 32, "test": 32}
        self.assertEqual(set(expected), set(dataset.splits))
        manifest = split_manifest(dataset)
        for name, count in expected.items():
            split = dataset.splits[name]
            self.assertEqual((count, 4, 8), split.x.shape)
            self.assertEqual(count, len(split.y))
            self.assertEqual(count, manifest[name]["sequences"])
            self.assertIn("event_metadata", manifest[name])
            self.assertEqual(
                {"context_window": 4, "target_position": "last", "metadata_per_position": True},
                manifest[name]["dense_event"],
            )

    def test_dense_event_shapes_and_per_position_metadata(self):
        config = self.focused_config()
        dataset = load_dataset(config, ROOT)
        window = config["data"]["sequence_length"]
        features = config["data"]["features"]
        expected = {"train": 48, "validation": 16, "calibration": 16, "test": 16}
        self.assertEqual(set(expected), set(dataset.splits))
        for name, count in expected.items():
            split = dataset.splits[name]
            self.assertEqual((count, window, features), split.x.shape)
            self.assertEqual(count, len(split.y))
            self.assertEqual(count, len(split.families))
            self.assertEqual(count, len(split.sources))
            self.assertEqual(count, len(split.row_ids))
            self.assertEqual(EVENT_METADATA_FIELDS, set(split.metadata))
            for key in EVENT_METADATA_FIELDS:
                self.assertEqual((count, window), split.metadata[key].shape, key)
            # Row-level labels and families describe the LAST (target) position only.
            self.assertEqual((split.y == 0).tolist(), (split.families == "benign").tolist())
            attack_rows = split.y == 1
            self.assertTrue(attack_rows.any(), name)
            self.assertTrue((~attack_rows).any(), name)
            # Target-position campaign metadata stays consistent with the target label.
            self.assertTrue((split.metadata["campaign_label"][attack_rows, -1] == 1).all(), name)
            self.assertTrue(
                (split.metadata["attack_start_timestamp"][attack_rows, -1]
                 <= split.metadata["arrival_timestamp"][attack_rows, -1]).all(),
                name,
            )
            audit = dataset.audit["event_splits"][name]
            self.assertEqual("dense_event", audit["unit"])
            self.assertEqual(window, audit["context_window"])
            self.assertEqual(count, audit["windows"])
            self.assertEqual("last", audit["target_position"])

    def test_dense_event_generation_is_deterministic(self):
        config = self.focused_config()
        first = load_dataset(config, ROOT)
        second = load_dataset(config, ROOT)
        self.assertEqual(first.data_sha256, second.data_sha256)
        self.assertEqual(split_manifest(first), split_manifest(second))
        for name in first.splits:
            np.testing.assert_array_equal(first.splits[name].x, second.splits[name].x)
            np.testing.assert_array_equal(first.splits[name].y, second.splits[name].y)
            np.testing.assert_array_equal(first.splits[name].row_ids, second.splits[name].row_ids)
            for key in EVENT_METADATA_FIELDS:
                np.testing.assert_array_equal(
                    first.splits[name].metadata[key], second.splits[name].metadata[key]
                )
        other = self.focused_config()
        other["seed"] = 8
        other["seeds"] = [8]
        validate_config(other)
        self.assertNotEqual(first.data_sha256, load_dataset(other, ROOT).data_sha256)

    def test_dense_event_windows_are_past_only_and_splits_are_disjoint(self):
        # rivet: verifies REQ-002
        config = self.focused_config()
        dataset = load_dataset(config, ROOT)
        for name, split in dataset.splits.items():
            arrival = split.metadata["arrival_timestamp"]
            # Context positions never include the future: within a window arrivals are
            # nondecreasing and the target (last position) is the latest event.
            self.assertTrue((np.diff(arrival, axis=1) >= 0).all(), name)
            self.assertTrue((arrival[:, -1] >= arrival[:, :-1].max(axis=1)).all(), name)
            # Windows slide over ONE consecutive event stream (stride 1): adjacent
            # windows share their overlapping positions exactly.
            if len(split.y) > 1:
                np.testing.assert_array_equal(arrival[1:, :-1], arrival[:-1, 1:])
                np.testing.assert_array_equal(split.x[1:, :-1], split.x[:-1, 1:])
            self.assertEqual(split.row_ids.tolist(), sorted(split.row_ids.tolist()))
        names = list(dataset.splits)
        for index, name in enumerate(names):
            for other in names[index + 1:]:
                left = dataset.splits[name]
                right = dataset.splits[other]
                self.assertFalse(set(left.row_ids.tolist()) & set(right.row_ids.tolist()))
                left_arrival = left.metadata["arrival_timestamp"]
                right_arrival = right.metadata["arrival_timestamp"]
                self.assertTrue(
                    left_arrival.max() < right_arrival.min()
                    or right_arrival.max() < left_arrival.min(),
                    f"{name} vs {other}",
                )

    def test_dense_event_invalid_configs_fail_closed(self):
        # rivet: verifies REQ-016
        config = self.focused_config()
        invalid = json.loads(json.dumps(config))
        invalid["data"]["sequence_length"] = 1
        with self.assertRaisesRegex(GateError, "at least 2 for dense_event"):
            validate_config(invalid)
        invalid = json.loads(json.dumps(config))
        invalid["data"]["kind"] = "reference"
        with self.assertRaisesRegex(GateError, "approved synthetic event fixture"):
            validate_config(invalid)
        invalid = json.loads(json.dumps(config))
        invalid["arms"] = ["temporal_jepa"]
        with self.assertRaisesRegex(GateError, "dense-event-compatible"):
            validate_config(invalid)
        invalid = json.loads(json.dumps(config))
        invalid["arms"] = ["supervised_linear"]
        with self.assertRaisesRegex(GateError, "dense-event-compatible"):
            validate_config(invalid)
        invalid = json.loads(json.dumps(config))
        invalid["data"]["capture_groups"] = 7
        with self.assertRaisesRegex(GateError, "cannot exceed"):
            validate_config(invalid)
        invalid = json.loads(json.dumps(config))
        invalid["data"]["unit"] = "dense"
        with self.assertRaisesRegex(GateError, "data.unit must be window, event, or dense_event"):
            validate_config(invalid)
        # Regression guard: the Event-P1 contract is untouched — unit=event still
        # forces sequence_length exactly 1 and fails closed on length 2.
        invalid = json.loads(json.dumps(config))
        invalid["data"]["unit"] = "event"
        invalid["data"]["sequence_length"] = 2
        invalid["arms"] = ["supervised_linear"]
        with self.assertRaisesRegex(GateError, "must be 1"):
            validate_config(invalid)
        # Regression guard: unit=window rules are unchanged.
        invalid = json.loads(json.dumps(config))
        invalid["data"]["unit"] = "window"
        invalid["data"]["sequence_length"] = 1
        invalid["arms"] = ["supervised_mlp"]
        with self.assertRaisesRegex(GateError, "at least 2 for window data"):
            validate_config(invalid)
        # Regression guard: existing units keep their manifest shape (no dense_event key).
        event_config = load_config(ROOT / "configs" / "event-controls.json")
        event_manifest = split_manifest(load_dataset(event_config, ROOT))
        for name in event_manifest:
            self.assertNotIn("dense_event", event_manifest[name])
            self.assertIn("event_metadata", event_manifest[name])


if __name__ == "__main__":
    unittest.main()
