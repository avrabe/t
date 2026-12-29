import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa_ids.arms import DENSE_EVENT_UNIT_ARMS, EVENT_UNIT_ARMS, SUPPORTED_BASE_ARMS
from jepa_ids.config import load_config, validate_config
from jepa_ids.data import load_dataset, split_manifest
from jepa_ids.errors import GateError
from jepa_ids.evidence import verify_run
from jepa_ids.event import EVENT_METADATA_FIELDS, event_detection_metrics, first_event_detection_metrics
from jepa_ids.metrics import (
    aggregate_campaign_evaluation,
    classification_metrics,
    per_position_dense_event_metrics,
)
from jepa_ids.models import (
    build_model,
    load_state_dict_json,
    parameter_count,
    state_dict_json,
    trainable_parameter_count,
)
from jepa_ids.runner import _target_position_metadata, run_training

PHASE_C_CONFIG = ROOT / "configs" / "exp-005" / "causal-dense-event-jepa.json"


def _campaign_seed_record(seed, detected, attacks, recall, scorable, threshold):
    """Minimal arm/seed record fixture for campaign-aggregation tests."""
    return {
        "arm": "causal_dense_event_jepa",
        "seed": seed,
        "threshold_selection": {"threshold": threshold, "selection_split": "calibration"},
        "event_metrics": {"test": {
            "attack_campaigns": attacks,
            "detected_campaigns": detected,
            "campaign_detection_rate": detected / attacks,
        }},
        "first_event_metrics": {"test": {
            "attack_campaigns": attacks,
            "first_events_scorable": scorable,
            "first_events_not_scorable": attacks - scorable,
            "first_events_detected": int(round(recall * scorable)),
            "first_event_recall": recall,
        }},
    }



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
        # Conscious controls-slice rule extension (plan section 13 open decision,
        # documented in arms.py/config.py and tests/test_event_jepa_causal_controls.py):
        # DENSE_EVENT_UNIT_ARMS was pinned to the singleton {causal_dense_event_jepa}
        # by the foundation slice; the controls slice deliberately extends it with the
        # matched comparator/control arms so the EXP-005 controls run on identical
        # Phase C data. The pin below is updated to the extended set — not weakened:
        # it still pins the exact set, and EVENT_UNIT_ARMS below is unchanged.
        self.assertEqual(
            {
                "causal_dense_event_jepa",
                "supervised_linear",
                "supervised_mlp",
                "frequency_control",
                "pca_control",
                "dependency_control",
            },
            DENSE_EVENT_UNIT_ARMS,
        )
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
        # Conscious controls-slice rule extension: supervised_linear is now a valid
        # dense_event comparator (capacity-matched control, see arms.py), so this
        # fail-closed pin moves to quantile_control — deliberately NOT extended to
        # dense_event in this slice — preserving the rejection coverage.
        invalid = json.loads(json.dumps(config))
        invalid["arms"] = ["quantile_control"]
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


class CausalDenseEventJepaMetricsTests(unittest.TestCase):
    """Phase C metrics slice: first-event recall, cross-seed campaign aggregation,
    per-position fail-closed, and legacy metric key-set preservation."""

    def test_first_event_recall_on_synthetic_fixture(self):
        # rivet: verifies REQ-001
        # rivet: verifies REQ-024
        # Campaigns: 10 benign; 11 attack, scorable first event detected; 12 attack,
        # scorable first event missed; 13 attack whose declared first attack event
        # (arrival 6.5) is NOT among the scored rows (context-only position), while a
        # LATER attack row of the same campaign is predicted — that must not count as
        # a first-event detection.
        labels = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0])
        predicted = np.array([False, False, True, False, False, False, False, True, False, False])
        metadata = {
            "arrival_timestamp": np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]),
            "campaign_id": np.array([10, 10, 11, 11, 12, 12, 12, 13, 13, 13]),
            "campaign_label": np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1]),
            "attack_start_timestamp": np.array([-1.0, -1.0, 2.0, 2.0, 5.0, 5.0, 5.0, 6.5, 6.5, 6.5]),
        }
        result = first_event_detection_metrics(labels, predicted, metadata)
        self.assertEqual("first_event_recall", result["metric"])
        self.assertIn("attack_start_timestamp", result["definition"])
        self.assertEqual(3, result["attack_campaigns"])
        self.assertEqual(2, result["first_events_scorable"])
        self.assertEqual(1, result["first_events_not_scorable"])
        self.assertEqual(1, result["first_events_detected"])
        self.assertEqual(0.5, result["first_event_recall"])
        by_campaign = {campaign["campaign_id"]: campaign for campaign in result["campaigns"]}
        self.assertEqual({11: True, 12: False, 13: None}, {key: by_campaign[key]["detected"] for key in (11, 12, 13)})
        self.assertTrue(by_campaign[11]["first_event_scorable"])
        self.assertEqual(2.0, by_campaign[11]["first_event_arrival_timestamp"])
        self.assertFalse(by_campaign[13]["first_event_scorable"])
        self.assertIsNone(by_campaign[13]["first_event_arrival_timestamp"])
        self.assertEqual(6.5, by_campaign[13]["attack_start_timestamp"])
        # Fail closed on inconsistent or ambiguous campaign metadata.
        with self.assertRaisesRegex(GateError, "missing metadata"):
            first_event_detection_metrics(labels, predicted, {"arrival_timestamp": metadata["arrival_timestamp"]})
        inconsistent = dict(metadata)
        inconsistent["attack_start_timestamp"] = np.array([-1.0, -1.0, 2.0, 2.0, 6.0, 6.0, 6.0, 6.5, 6.5, 6.5])
        with self.assertRaisesRegex(GateError, "before the declared attack start"):
            first_event_detection_metrics(labels, predicted, inconsistent)
        nonuniform = dict(metadata)
        nonuniform["campaign_label"] = np.array([0, 0, 1, 0, 1, 1, 1, 1, 1, 1])
        with self.assertRaisesRegex(GateError, "uniform campaign metadata"):
            first_event_detection_metrics(labels, predicted, nonuniform)
        tied = dict(metadata)
        tied["arrival_timestamp"] = np.array([0.0, 1.0, 2.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        with self.assertRaisesRegex(GateError, "unique first attack event"):
            first_event_detection_metrics(labels, predicted, tied)
        benign_with_attack = dict(metadata)
        benign_with_attack["campaign_label"] = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
        with self.assertRaisesRegex(GateError, "benign campaign"):
            first_event_detection_metrics(labels, predicted, benign_with_attack)
        no_start = dict(metadata)
        no_start["attack_start_timestamp"] = np.array([-1.0, -1.0, -1.0, -1.0, 5.0, 5.0, 5.0, 6.5, 6.5, 6.5])
        with self.assertRaisesRegex(GateError, "finite attack start"):
            first_event_detection_metrics(labels, predicted, no_start)

    def test_first_event_recall_on_dense_event_target_view(self):
        # rivet: verifies REQ-001
        # rivet: verifies REQ-024
        config = load_config(PHASE_C_CONFIG)
        dataset = load_dataset(config, ROOT)
        split = dataset.splits["test"]
        metadata = _target_position_metadata(split)
        # Independent re-derivation of the declared attack campaigns from the fixture.
        declared = sorted({int(c) for c in metadata["campaign_id"][metadata["campaign_label"] == 1]})
        all_detected = first_event_detection_metrics(split.y, np.ones(len(split.y), dtype=bool), metadata)
        none_detected = first_event_detection_metrics(split.y, np.zeros(len(split.y), dtype=bool), metadata)
        for result in (all_detected, none_detected):
            self.assertEqual(len(declared), result["attack_campaigns"])
            self.assertEqual(
                result["attack_campaigns"],
                result["first_events_scorable"] + result["first_events_not_scorable"],
            )
        self.assertEqual(all_detected["first_events_scorable"], all_detected["first_events_detected"])
        self.assertEqual(1.0, all_detected["first_event_recall"])
        self.assertEqual(0, none_detected["first_events_detected"])
        self.assertEqual(0.0, none_detected["first_event_recall"])
        # The pinned EXP-005 fixture (data_sha256-stable) has four declared attack
        # campaigns in the test target view; exactly one has its first attack event in
        # a context-only stream position and is therefore not scorable.
        self.assertEqual(4, all_detected["attack_campaigns"])
        self.assertEqual(3, all_detected["first_events_scorable"])
        self.assertEqual(1, all_detected["first_events_not_scorable"])
        not_scorable = [c for c in all_detected["campaigns"] if not c["first_event_scorable"]]
        self.assertEqual(1, len(not_scorable))
        campaign = not_scorable[0]
        indices = np.flatnonzero(metadata["campaign_id"] == campaign["campaign_id"])
        attack_rows = indices[split.y[indices] == 1]
        # Precise limitation: the declared first attack event predates every scored
        # attack row of that campaign (it sits in a context-only stream position).
        self.assertLess(campaign["attack_start_timestamp"], float(np.min(metadata["arrival_timestamp"][attack_rows])))

    def test_campaign_evaluation_aggregates_across_seeds(self):
        # rivet: verifies REQ-001
        # rivet: verifies REQ-019
        # rivet: verifies REQ-024
        records = [
            _campaign_seed_record(42, 1, 4, 1.0 / 3.0, 3, 0.502),
            _campaign_seed_record(43, 2, 4, 2.0 / 3.0, 3, 0.471),
            _campaign_seed_record(44, 3, 4, 1.0, 3, 0.567),
        ]
        evaluation = {
            "threshold_source": "calibration",
            "target_fpr": 0.05,
            "min_validation_recall": 0.05,
            "threshold_source_overrides": {},
        }
        result = aggregate_campaign_evaluation(records, evaluation)
        self.assertTrue(result["separate_evaluator"])
        self.assertIn("PR-AUC", result["never_inferred_from"])
        self.assertEqual("test", result["split"])
        budget = result["budget"]
        self.assertEqual("calibration", budget["threshold_source"])
        self.assertEqual(0.05, budget["target_fpr"])
        self.assertEqual(0.05, budget["min_validation_recall"])
        self.assertTrue(budget["frozen_before_test_evaluation"])
        arm = result["arms"]["causal_dense_event_jepa"]
        self.assertEqual([42, 43, 44], arm["seeds"])
        self.assertEqual(3, len(arm["per_seed"]))
        self.assertEqual("calibration", arm["per_seed"][0]["threshold_source"])
        self.assertEqual(0.502, arm["per_seed"][0]["threshold"])
        rate = arm["campaign_detection_rate"]
        self.assertEqual([0.25, 0.5, 0.75], rate["values"])
        self.assertAlmostEqual(0.5, rate["mean"])
        self.assertEqual(0.25, rate["min"])
        self.assertEqual(0.75, rate["max"])
        self.assertEqual(3, rate["seed_count"])
        recall = arm["first_event_recall"]
        self.assertEqual([1.0 / 3.0, 2.0 / 3.0, 1.0], recall["values"])
        self.assertAlmostEqual(2.0 / 3.0, recall["mean"])
        self.assertAlmostEqual(1.0 / 3.0, recall["min"])
        self.assertEqual(1.0, recall["max"])
        # Fail closed: never fall back to per-event scores when campaign blocks are absent.
        with self.assertRaisesRegex(GateError, "at least one arm/seed record"):
            aggregate_campaign_evaluation([], evaluation)
        with self.assertRaisesRegex(GateError, "refusing to infer"):
            aggregate_campaign_evaluation([{"arm": "a", "seed": 1, "threshold_selection": {}}], evaluation)
        incomplete = _campaign_seed_record(42, 1, 4, 1.0, 3, 0.5)
        del incomplete["first_event_metrics"]["test"]["first_event_recall"]
        with self.assertRaisesRegex(GateError, "missing keys"):
            aggregate_campaign_evaluation([incomplete], evaluation)

    def test_per_position_metrics_fail_closed_without_labels(self):
        # rivet: verifies REQ-016
        with self.assertRaisesRegex(GateError, "target \\(last\\) window position only"):
            per_position_dense_event_metrics(None, None, 0.5)
        with self.assertRaisesRegex(GateError, "per-position scores"):
            per_position_dense_event_metrics(np.zeros((2, 3), dtype=np.int64), None, 0.5)
        with self.assertRaisesRegex(GateError, "2D"):
            per_position_dense_event_metrics(np.zeros(4, dtype=np.int64), np.zeros(4), 0.5)
        # Genuine per-position labels (a future data contract) compute per position;
        # nothing is broadcast from the target position.
        labels = np.array([[0, 1, 1], [1, 0, 0], [0, 1, 1], [1, 0, 0]])
        scores = np.array([[0.1, 0.9, 0.8], [0.7, 0.2, 0.6], [0.3, 0.8, 0.4], [0.9, 0.1, 0.2]])
        result = per_position_dense_event_metrics(labels, scores, 0.5)
        self.assertEqual(3, result["positions"])
        self.assertEqual("last", result["target_position"])
        self.assertEqual(1.0, result["per_position"]["position_0"]["recall"])
        self.assertEqual(1.0, result["per_position"]["position_1"]["recall"])
        self.assertEqual(0.5, result["per_position"]["position_2"]["recall"])
        self.assertEqual({"tp": 1, "fp": 1, "tn": 1, "fn": 1}, result["per_position"]["position_2"]["confusion"])

    def test_existing_event_and_window_metrics_unchanged(self):
        # rivet: verifies REQ-024
        # Legacy key sets are pinned exactly: the Phase C slice adds new blocks only.
        self.assertEqual(
            {
                "arrival_timestamp", "event_type", "source_group", "destination_group",
                "campaign_id", "campaign_label", "attack_start_timestamp",
            },
            EVENT_METADATA_FIELDS,
        )
        labels = np.array([0, 1, 0, 1])
        predicted = np.array([False, True, False, True])
        event_result = event_detection_metrics(
            labels,
            predicted,
            {"arrival_timestamp": np.array([0.0, 1.0, 2.0, 3.0]), "campaign_id": np.array([1, 1, 2, 2])},
        )
        self.assertEqual(
            {
                "arrival_unit", "scoring_unit", "buffering_delay_seconds", "streaming_status",
                "attack_campaigns", "detected_campaigns", "campaign_detection_rate",
                "detection_delay_seconds", "false_positives_before_first_true_positive",
                "false_positives_in_undetected_campaigns", "undetected_campaign_ids",
                "campaigns", "event_to_alert_latency_seconds", "event_to_alert_latency_reason",
                "caution",
            },
            set(event_result),
        )
        self.assertEqual(2, event_result["attack_campaigns"])
        self.assertEqual(2, event_result["detected_campaigns"])
        classification = classification_metrics(labels, np.array([0.1, 0.9, 0.2, 0.8]), 0.5)
        self.assertEqual(
            {
                "threshold", "support", "confusion", "accuracy", "precision", "recall",
                "false_positive_rate", "false_positives_per_10k_benign", "recall_wilson95",
                "false_positive_rate_wilson95", "f1", "pr_auc_average_precision", "roc_auc",
                "brier_score", "expected_calibration_error", "calibration_bins",
                "false_alerts_per_day", "detection_delay_seconds", "unavailable_metrics",
                "uncertainty_caution", "operational_rate_caution",
            },
            set(classification),
        )
        # A unit=event run gains NO Phase C blocks: identical record/metrics shape.
        event_config = load_config(ROOT / "configs" / "event-controls.json")
        event_config["seed"] = 7
        event_config["seeds"] = [7]
        event_config["arms"] = ["supervised_linear"]
        event_config["data"].update({
            "train_sequences": 48,
            "validation_sequences": 16,
            "calibration_sequences": 16,
            "test_sequences": 16,
        })
        event_config["model"].update({
            "hidden_dim": 8,
            "latent_dim": 4,
            "pretrain_epochs": 1,
            "detector_epochs": 1,
            "baseline_epochs": 1,
            "batch_size": 8,
        })
        event_config["controls"]["grouped_folds"] = 0
        validate_config(event_config)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            run_training(event_config, ROOT, output, device_override="cpu")
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertNotIn("campaign_evaluation", metrics)
            record = metrics["records"][0]
            self.assertNotIn("first_event_metrics", record)
            self.assertIn("event_metrics", record)
            self.assertEqual("event", record["test"]["scoring_unit"])
            self.assertIn("latency_ms_per_event", record["test"])
            self.assertNotIn("latency_ms_per_target_event", record["test"])
            self.assertEqual("PASS", verify_run(output)["result"])
        # A unit=window run likewise gains no Phase C blocks.
        window_config = load_config(ROOT / "configs" / "smoke.json")
        window_config["seed"] = 7
        window_config["seeds"] = [7]
        window_config["arms"] = ["supervised_mlp"]
        window_config["data"].update({
            "features": 6,
            "sequence_length": 3,
            "train_sequences": 24,
            "validation_sequences": 12,
            "test_sequences": 12,
            "max_sequences_per_split": 24,
        })
        window_config["model"].update({
            "hidden_dim": 8,
            "latent_dim": 4,
            "pretrain_epochs": 1,
            "detector_epochs": 1,
            "baseline_epochs": 1,
            "batch_size": 8,
        })
        validate_config(window_config)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            run_training(window_config, ROOT, output, device_override="cpu")
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertNotIn("campaign_evaluation", metrics)
            record = metrics["records"][0]
            self.assertNotIn("first_event_metrics", record)
            self.assertNotIn("event_metrics", record)
            self.assertNotIn("scoring_unit", record["test"])
            self.assertEqual("PASS", verify_run(output)["result"])


class CausalDenseEventJepaModelTests(unittest.TestCase):
    """Phase C model + runner-dispatch slices: the causal_dense_event_jepa contract.

    The runner dispatch slice is implemented (runner.py): the arm trains end-to-end
    through the model's read-only temporal-path aliases, and
    test_causal_model_runner_training_end_to_end pins the operative contract on the
    draft EXP-005 config (it consciously replaces the foundation-era fail-closed pin).
    """

    def build_causal(self, features=8, window=4, hidden=8, latent=4):
        return build_model(
            "causal_dense_event_jepa",
            features,
            window,
            {"hidden_dim": hidden, "latent_dim": latent},
        )

    def build_temporal(self, features=8, window=4, hidden=8, latent=4):
        return build_model(
            "temporal_jepa",
            features,
            window,
            {"hidden_dim": hidden, "latent_dim": latent},
        )

    def test_causal_model_has_distinct_class_and_state_dict_namespace(self):
        # rivet: verifies REQ-020
        import torch
        torch.manual_seed(0)
        model = self.build_causal()
        temporal = self.build_temporal()
        self.assertEqual("CausalDenseEventJEPA", type(model).__name__)
        self.assertEqual("TemporalJEPA", type(temporal).__name__)
        self.assertIsNot(type(model), type(temporal))
        causal_keys = set(model.state_dict())
        self.assertTrue(causal_keys)
        # No key collisions with the TemporalJEPA state-dict namespace.
        self.assertEqual(set(), causal_keys & set(temporal.state_dict()))
        # W (the past-context window) comes from data.sequence_length at build time.
        self.assertEqual(4, model.context_window)
        self.assertEqual(8, model.feature_count)
        # Learned values are nn.Parameters, never buffers.
        self.assertEqual([], list(model.buffers()))
        named = dict(model.named_parameters())
        self.assertIsInstance(named["null_context_logit"], torch.nn.Parameter)
        for key in (
            "context_encoder.0.weight",
            "target_context_encoder.0.weight",
            "latent_predictor.0.weight",
            "score_detector.weight",
            "null_context_logit",
        ):
            self.assertIn(key, named)
        # The model consumes values only; event metadata is never required.
        self.assertFalse(model.requires_event_metadata)

    def test_causal_model_scores_every_position_with_documented_null_prior(self):
        # rivet: verifies REQ-002
        import torch
        torch.manual_seed(0)
        model = self.build_causal()
        values = torch.randn(5, 4, 8)
        with torch.no_grad():
            dense = model.forward_dense(values)
            row_logits = model(values)
        # DENSE per-position outputs: one logit for EVERY position in the window.
        self.assertEqual((5, 4), tuple(dense.shape))
        self.assertTrue(torch.isfinite(dense).all())
        # forward returns one logit per row: the target (last) position score.
        self.assertEqual((5,), tuple(row_logits.shape))
        np.testing.assert_allclose(row_logits.numpy(), dense[:, -1].numpy(), rtol=0, atol=1e-6)
        # Null/prior policy: position 0 has no in-window past context and receives the
        # learned prior logit (initialized to 0.0, i.e. a sigmoid prior of 0.5) — never
        # future data.
        self.assertEqual(0.0, float(model.null_context_logit.detach()))
        self.assertEqual(0.5, float(torch.sigmoid(model.null_context_logit.detach())))
        np.testing.assert_allclose(dense[:, 0].numpy(), np.zeros(5), rtol=0, atol=1e-6)

    def test_causal_model_scores_are_invariant_to_future_positions(self):
        # rivet: verifies REQ-002
        import torch
        torch.manual_seed(0)
        model = self.build_causal()
        values = torch.randn(6, 4, 8)
        with torch.no_grad():
            baseline = model.forward_dense(values)
            for position in range(4):
                permuted = values.clone()
                if position + 1 < 4:
                    permuted[:, position + 1:, :] = values[:, position + 1:, :].flip(dims=[1])
                scores = model.forward_dense(permuted)
                # Positions <= t never see positions > t: no future leakage.
                np.testing.assert_allclose(
                    scores[:, :position + 1].numpy(),
                    baseline[:, :position + 1].numpy(),
                    rtol=0,
                    atol=1e-5,
                    err_msg=f"score at position {position} changed when future positions were permuted",
                )
            # Negative controls: the past context and the scored event's own features DO
            # influence its score (a constant model would vacuously pass the invariance
            # above), while later positions still cannot move earlier scores.
            shifted = values.clone()
            shifted[:, 0, :] += 5.0
            self.assertFalse(torch.allclose(model.forward_dense(shifted)[:, -1], baseline[:, -1]))
            own = values.clone()
            own[:, 2, :] += 5.0
            scores = model.forward_dense(own)
            self.assertFalse(torch.allclose(scores[:, 2], baseline[:, 2]))
            np.testing.assert_allclose(scores[:, 1].numpy(), baseline[:, 1].numpy(), rtol=0, atol=1e-5)

    def test_causal_model_pretext_loss_is_stop_gradient_latent_prediction(self):
        # rivet: verifies REQ-020
        # rivet: verifies REQ-016
        import torch
        torch.manual_seed(0)
        model = self.build_causal()
        values = torch.randn(7, 4, 8)
        loss = model.pretext_loss(values, "latent")
        self.assertEqual((), tuple(loss.shape))
        self.assertTrue(torch.isfinite(loss.detach()))
        loss.backward()
        # Gradients flow to the context encoder and the predictor only.
        for parameter in model.context_encoder.parameters():
            self.assertIsNotNone(parameter.grad)
        for parameter in model.latent_predictor.parameters():
            self.assertIsNotNone(parameter.grad)
        # Stop-gradient target encoder (DD-001): frozen and gradient-free.
        for parameter in model.target_context_encoder.parameters():
            self.assertIsNone(parameter.grad)
            self.assertFalse(parameter.requires_grad)
        # DD-001: reconstruction-style objectives fail closed.
        for objective in ("value", "hybrid", "supervised_bce"):
            with self.assertRaisesRegex(GateError, "latent objective"):
                model.pretext_loss(values, objective)
            with self.assertRaisesRegex(GateError, "latent objective"):
                model.diagnostic_outputs(values, objective)
        # Temporal-path interface shapes (the runner dispatch slice may reuse
        # _train_temporal_jepa via the encoder/predictor/detector aliases).
        with torch.no_grad():
            encoded = model.encode(values)
            self.assertEqual((7, 4), tuple(encoded.shape))
            self.assertEqual((7,), tuple(model.detector(encoded).squeeze(-1).shape))
            target, predicted = model.diagnostic_outputs(values, "latent")
            self.assertEqual((7, 4), tuple(target.shape))
            self.assertEqual((7, 4), tuple(predicted.shape))
        # Momentum target-encoder update moves target weights toward the encoder.
        before = [parameter.detach().clone() for parameter in model.target_context_encoder.parameters()]
        source = [parameter.detach().clone() for parameter in model.context_encoder.parameters()]
        model.update_target_encoder(momentum=0.5)
        for old, new, src in zip(before, model.target_context_encoder.parameters(), source):
            np.testing.assert_allclose(new.detach().numpy(), (0.5 * old + 0.5 * src).numpy(), rtol=1e-5, atol=1e-6)

    def test_causal_model_checkpoint_roundtrip_and_cross_load_fail_closed(self):
        # rivet: verifies REQ-020
        # rivet: verifies REQ-016
        import torch
        torch.manual_seed(0)
        model = self.build_causal()
        values = torch.randn(3, 4, 8)
        with torch.no_grad():
            expected = model(values).numpy()
        state = state_dict_json(model)
        self.assertIn("null_context_logit", state)
        restored = self.build_causal()
        load_state_dict_json(restored, state)
        with torch.no_grad():
            np.testing.assert_allclose(restored(values).numpy(), expected, rtol=0, atol=1e-6)
        # Total vs trainable parameters: the stop-gradient target encoder is frozen.
        total = parameter_count(model)
        trainable = trainable_parameter_count(model)
        self.assertGreater(total, trainable)
        frozen = sum(parameter.numel() for parameter in model.target_context_encoder.parameters())
        self.assertEqual(total - frozen, trainable)
        # Distinct namespace: TemporalJEPA checkpoints do not load into this model and
        # vice versa (legacy reload contracts stay intact on both sides).
        temporal = self.build_temporal()
        with self.assertRaisesRegex(GateError, "state keys do not match"):
            load_state_dict_json(model, state_dict_json(temporal))
        with self.assertRaisesRegex(GateError, "state keys do not match"):
            load_state_dict_json(temporal, state)

    def test_causal_model_rejects_invalid_inputs_and_metadata(self):
        # rivet: verifies REQ-016
        import torch
        torch.manual_seed(0)
        model = self.build_causal()
        values = torch.randn(2, 4, 8)
        metadata = {"campaign_label": np.zeros(2, dtype=np.int64)}
        # Evaluation-only metadata must never reach the model (inference-safe allowlist
        # is empty: values only).
        with self.assertRaisesRegex(GateError, "must never be passed"):
            model(values, metadata)
        with self.assertRaisesRegex(GateError, "must never be passed"):
            model.forward_dense(values, metadata)
        with self.assertRaisesRegex(GateError, "context window"):
            model(torch.randn(2, 3, 8))
        with self.assertRaisesRegex(GateError, "context window"):
            model.pretext_loss(torch.randn(2, 5, 8), "latent")
        with self.assertRaisesRegex(GateError, "feature count"):
            model(torch.randn(2, 4, 6))
        with self.assertRaisesRegex(GateError, "shape"):
            model(torch.randn(2, 8))
        with self.assertRaisesRegex(GateError, "shape"):
            model(np.zeros((2, 4, 8), dtype=np.float32))

    def test_causal_model_runner_training_end_to_end(self):
        # rivet: verifies REQ-020
        # rivet: verifies REQ-002
        """Runner dispatch slice: the arm trains end-to-end on CPU.

        Consciously replaces the foundation-era pin that asserted "Unsupported
        training arm" (the dispatch branch now exists). Runs the draft EXP-005 config
        itself — a shrunk 1-epoch variant cannot satisfy the config's
        min_validation_recall 0.05 floor, so shrinking epochs would tune the test
        rather than exercise the real training path. Asserts the operative contract:
        latent objective, calibration-only threshold selection (REQ-002: the final
        test split never tunes the threshold), target-position metadata views in
        predictions.csv, event metrics recomputed from those views, a verify_run
        PASS, and a checkpoint that reloads and reproduces the saved scores
        (REQ-020). The conscious dense-training limitations are asserted as recorded
        facts, not silent behavior.
        """
        import torch
        config = load_config(PHASE_C_CONFIG)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            manifest = run_training(config, ROOT, output, device_override="cpu")
            self.assertEqual("jepa-ids-run-manifest-v1", manifest["format"])
            self.assertTrue(manifest["run_id"])
            self.assertEqual("cpu", manifest["hardware"]["device"])
            self.assertFalse(manifest["hardware"]["mps_tested"])
            dataset = load_dataset(config, ROOT)
            self.assertEqual(dataset.data_sha256, manifest["data_sha256"])

            verification = verify_run(output)
            self.assertEqual("PASS", verification["result"])
            self.assertEqual(manifest["run_id"], verification["run_id"])
            self.assertEqual(len(config["seeds"]), verification["records_checked"])

            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(len(config["seeds"]), len(metrics["records"]))
            for record in metrics["records"]:
                self.assertEqual("causal_dense_event_jepa", record["arm"])
                self.assertEqual("causal_dense_event_jepa", record["base_arm"])
                self.assertEqual("latent", record["objective"])
                self.assertEqual("latent", record["losses"]["pretrain"]["objective"])
                # The reused detector stage, recorded consciously.
                self.assertEqual(
                    "supervised_bce_on_frozen_latent", record["losses"]["detector"]["objective"]
                )
                # REQ-002: the threshold is selected on the calibration split only.
                self.assertEqual("calibration", record["threshold_selection"]["selection_split"])
                self.assertEqual({"validation", "calibration", "test"}, set(record["event_metrics"]))
                # Conscious dense-training limitations, recorded in the run record by
                # the dispatch slice (runner.py) — asserted here so they cannot go silent.
                note = record["losses"]["dense_event_training"]
                self.assertIn("target (last) position", note["detector_scope"])
                self.assertIn("null_context_logit", note)
                # Phase C metrics slice: the per-position metrics limitation is
                # documented next to the dense-training record (fail-closed surface).
                self.assertEqual("blocked_data_contract", note["per_position_metrics"]["status"])
                self.assertIn("target (last) window position only", note["per_position_metrics"]["reason"])
                # Phase C metrics slice: first-event recall on every saved split, and
                # the dense_event-appropriate scoring-unit label (not "event").
                self.assertEqual({"validation", "calibration", "test"}, set(record["first_event_metrics"]))
                first_event = record["first_event_metrics"]["test"]
                self.assertEqual(
                    first_event["attack_campaigns"],
                    first_event["first_events_scorable"] + first_event["first_events_not_scorable"],
                )
                self.assertEqual("dense_event_target_position", record["test"]["scoring_unit"])
                self.assertIn("latency_ms_per_target_event", record["test"])
                self.assertNotIn("latency_ms_per_event", record["test"])
                # Frozen target encoder plus frozen encoder/predictor after training:
                # trainable < total (REQ-020 parameter semantics).
                self.assertLess(record["trainable_parameter_count"], record["parameter_count"])

            # Phase C metrics slice: campaign-level evaluator aggregated across seeds
            # at the frozen calibration-selected budget — a separate evaluator, never
            # inferred from per-event PR-AUC.
            campaign_evaluation = metrics["campaign_evaluation"]
            self.assertTrue(campaign_evaluation["separate_evaluator"])
            self.assertIn("PR-AUC", campaign_evaluation["never_inferred_from"])
            budget = campaign_evaluation["budget"]
            self.assertEqual("calibration", budget["threshold_source"])
            self.assertEqual(0.05, budget["target_fpr"])
            self.assertTrue(budget["frozen_before_test_evaluation"])
            arm_summary = campaign_evaluation["arms"]["causal_dense_event_jepa"]
            self.assertEqual(config["seeds"], arm_summary["seeds"])
            self.assertEqual(len(config["seeds"]), len(arm_summary["per_seed"]))
            by_seed = {entry["seed"]: entry for entry in arm_summary["per_seed"]}
            rates = []
            recalls = []
            for record in metrics["records"]:
                entry = by_seed[record["seed"]]
                self.assertEqual("calibration", entry["threshold_source"])
                self.assertIsNotNone(entry["threshold"])
                # Per-seed campaign values come from the record's saved event metrics.
                self.assertEqual(record["event_metrics"]["test"]["detected_campaigns"], entry["detected_campaigns"])
                self.assertEqual(record["event_metrics"]["test"]["attack_campaigns"], entry["attack_campaigns"])
                self.assertEqual(
                    record["first_event_metrics"]["test"]["first_event_recall"], entry["first_event_recall"]
                )
                rates.append(entry["campaign_detection_rate"])
                recalls.append(entry["first_event_recall"])
            self.assertTrue(all(rate is not None for rate in rates))
            self.assertTrue(all(recall is not None for recall in recalls))
            rate_aggregate = arm_summary["campaign_detection_rate"]
            self.assertEqual(rates, rate_aggregate["values"])
            self.assertAlmostEqual(sum(rates) / len(rates), rate_aggregate["mean"])
            self.assertEqual(min(rates), rate_aggregate["min"])
            self.assertEqual(max(rates), rate_aggregate["max"])
            recall_aggregate = arm_summary["first_event_recall"]
            self.assertEqual(recalls, recall_aggregate["values"])
            self.assertAlmostEqual(sum(recalls) / len(recalls), recall_aggregate["mean"])
            self.assertEqual(min(recalls), recall_aggregate["min"])

            with (output / "predictions.csv").open(newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertTrue(EVENT_METADATA_FIELDS.issubset(set(reader.fieldnames)))
                rows = list(reader)
            per_seed = sum(
                len(dataset.splits[name].y) for name in ("validation", "calibration", "test")
            )
            self.assertEqual(per_seed * len(config["seeds"]), len(rows))
            float_fields = {"arrival_timestamp", "attack_start_timestamp"}
            for row in rows:
                self.assertIn(row["split"], {"validation", "calibration", "test"})
                for key in EVENT_METADATA_FIELDS:
                    # Scalar cells only: a raw 2D per-position cell would not parse.
                    float(row[key]) if key in float_fields else int(row[key])
                # Target-position view: each CSV metadata cell equals the target
                # (last) position of the row's window, consistent with the row label.
                split = dataset.splits[row["split"]]
                index = int(np.flatnonzero(split.row_ids == int(row["row_id"]))[0])
                self.assertEqual(int(row["label"]), int(split.y[index]))
                for key in EVENT_METADATA_FIELDS:
                    expected = float(np.asarray(split.metadata[key])[index, -1])
                    actual = float(row[key]) if key in float_fields else int(row[key])
                    if key in float_fields:
                        self.assertAlmostEqual(expected, float(actual), places=9, msg=key)
                    else:
                        self.assertEqual(int(expected), int(actual), key)

            # Checkpoint reload (REQ-020): the saved state reproduces the saved scores.
            record = metrics["records"][0]
            checkpoint = json.loads((output / record["checkpoint"]["path"]).read_text())
            self.assertEqual("latent", checkpoint["objective"])
            self.assertIn("null_context_logit", checkpoint["state_dict"])
            model = build_model(
                record["arm"],
                len(checkpoint["feature_names"]),
                checkpoint["data_config"]["sequence_length"],
                checkpoint["model_config"],
                checkpoint["data_config"]["event"],
            )
            load_state_dict_json(model, checkpoint["state_dict"])
            test = dataset.splits["test"]
            model.eval()
            scores = []
            with torch.no_grad():
                for start in range(0, len(test.y), config["model"]["batch_size"]):
                    batch = torch.from_numpy(test.x[start:start + config["model"]["batch_size"]])
                    scores.extend(torch.sigmoid(model(batch)).numpy().tolist())
            csv_scores = [
                float(row["score"])
                for row in rows
                if row["seed"] == str(record["seed"]) and row["split"] == "test"
            ]
            np.testing.assert_allclose(np.asarray(scores), np.asarray(csv_scores), rtol=0, atol=1e-6)
            # Conscious caveat (b), pinned: null_context_logit is not part of
            # model.detector.parameters(), so the reused detector stage never optimizes
            # it and it stays at its initialized prior. A future dense-aware slice must
            # update this assertion consciously.
            self.assertEqual(
                0.0, float(checkpoint["state_dict"]["null_context_logit"]["values"][0])
            )
            # Conscious caveat (a) counter-check: the detector stage DID train
            # score_detector on target-position errors — the weights moved from init.
            torch.manual_seed(record["seed"])
            fresh = build_model(
                record["arm"],
                len(checkpoint["feature_names"]),
                checkpoint["data_config"]["sequence_length"],
                checkpoint["model_config"],
                checkpoint["data_config"]["event"],
            )
            saved = checkpoint["state_dict"]["score_detector.weight"]
            trained_weight = np.asarray(saved["values"]).reshape(saved["shape"])
            fresh_weight = fresh.state_dict()["score_detector.weight"].detach().numpy()
            self.assertFalse(np.allclose(trained_weight, fresh_weight))


if __name__ == "__main__":
    unittest.main()
