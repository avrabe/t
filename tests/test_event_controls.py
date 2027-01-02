import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa_ids.config import load_config, validate_config, sha256_file
from jepa_ids.controls import oversample_minority
from jepa_ids.data import SplitData, _cap_split, load_dataset, split_manifest
from jepa_ids.errors import GateError
from jepa_ids.event import EVENT_METADATA_FIELDS, event_detection_metrics, validate_event_metadata
from jepa_ids.evidence import verify_run
from jepa_ids.models import build_model, load_state_dict_json, parameter_count, state_dict_json, trainable_parameter_count
from jepa_ids.runner import _metadata_batch_tensor, run_training


class EventControlTests(unittest.TestCase):
    def focused_config(self):
        config = load_config(ROOT / "configs" / "event-controls.json")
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

    def test_event_metadata_propagation_and_legacy_hash(self):
        # rivet: verifies REQ-024
        config = self.focused_config()
        dataset = load_dataset(config, ROOT)
        for name, split in dataset.splits.items():
            self.assertEqual((len(split.y), 1, config["data"]["features"]), split.x.shape)
            self.assertEqual(EVENT_METADATA_FIELDS, set(split.metadata))
            self.assertEqual("event", validate_event_metadata(split)["unit"])
            self.assertIn("event_metadata", split_manifest(dataset)[name])
        legacy = load_config(ROOT / "configs" / "smoke.json")
        self.assertEqual(
            "349c0a26b36066b9ec165c17a5dacb1d3dedb853ea52ee6ff0c548e4a4c04278",
            load_dataset(legacy, ROOT).data_sha256,
        )
        metadata = {
            key: np.arange(6, dtype=np.int64)
            for key in EVENT_METADATA_FIELDS
        }
        metadata["arrival_timestamp"] = np.arange(6, dtype=np.float64)
        metadata["attack_start_timestamp"] = np.full(6, -1.0)
        split = SplitData(
            "train",
            np.zeros((6, 1, 2), dtype=np.float32),
            np.asarray([0, 0, 0, 0, 1, 1]),
            np.asarray(["benign"] * 4 + ["attack"] * 2),
            np.asarray(["capture"] * 6),
            np.arange(6),
            metadata,
        )
        capped = _cap_split(split, 3)
        self.assertEqual(3, len(capped.metadata["campaign_id"]))
        self.assertEqual(capped.row_ids.tolist(), capped.metadata["campaign_id"].tolist())
        resampled, _ = oversample_minority(split, 7)
        self.assertEqual(8, len(resampled.metadata["campaign_id"]))
        self.assertEqual(6, len(split.metadata["campaign_id"]))

    def test_event_metadata_device_boundary_dtype_policy(self):
        # rivet: verifies REQ-024
        import torch

        float_array = np.arange(6, dtype=np.float64)
        int_array = np.arange(6, dtype=np.int64)
        cpu_float = _metadata_batch_tensor(torch, float_array, torch.device("cpu"))
        self.assertEqual(torch.float64, cpu_float.dtype)
        self.assertEqual(float_array.tolist(), cpu_float.tolist())
        cpu_int = _metadata_batch_tensor(torch, int_array, torch.device("cpu"))
        self.assertEqual(torch.int64, cpu_int.dtype)
        self.assertEqual(int_array.tolist(), cpu_int.tolist())
        if not torch.backends.mps.is_available():
            self.skipTest("MPS backend unavailable; MPS dtype policy runs on Apple Silicon hosts only")
        mps_float = _metadata_batch_tensor(torch, float_array, torch.device("mps"))
        self.assertEqual(torch.float32, mps_float.dtype)
        self.assertEqual("mps", mps_float.device.type)
        self.assertEqual(float_array.tolist(), mps_float.cpu().tolist())
        mps_int = _metadata_batch_tensor(torch, int_array, torch.device("mps"))
        self.assertEqual(torch.int64, mps_int.dtype)
        self.assertEqual(int_array.tolist(), mps_int.cpu().tolist())

    def test_frequency_shortcut_is_training_only_and_reloadable(self):
        # rivet: verifies REQ-024
        config = self.focused_config()
        event_config = {"event_types": 2, "source_groups": 2, "destination_groups": 2, "campaign_size": 2}
        model = build_model("frequency_control", 2, 1, config["model"], event_config)
        train_metadata = {
            "event_type": np.asarray([0] * 8 + [1]),
            "source_group": np.asarray([0] * 8 + [1]),
            "destination_group": np.asarray([0] * 8 + [1]),
        }
        model.fit(np.zeros((9, 1, 2), dtype=np.float32), train_metadata)
        test_metadata = {
            "event_type": np.asarray([0, 1]),
            "source_group": np.asarray([0, 1]),
            "destination_group": np.asarray([0, 1]),
        }
        import torch
        with torch.no_grad():
            scores = model(torch.zeros((2, 1, 2)), test_metadata).numpy()
        self.assertGreater(scores[1], scores[0])
        self.assertEqual(9.0, float(model.total))
        self.assertTrue(model.requires_event_metadata)
        self.assertEqual(0, parameter_count(model))
        self.assertEqual(0, trainable_parameter_count(model))
        restored = build_model("frequency_control", 2, 1, config["model"], event_config)
        load_state_dict_json(restored, state_dict_json(model))
        with torch.no_grad():
            restored_scores = restored(torch.zeros((2, 1, 2)), test_metadata).numpy()
        np.testing.assert_allclose(scores, restored_scores)

    def test_pca_and_dependency_controls_fit_training_only(self):
        # rivet: verifies REQ-024
        config = self.focused_config()
        pca_config = dict(config["model"], pca_components=1)
        pca = build_model("pca_control", 2, 1, pca_config)
        train = np.asarray([[[0.0, 0.0]], [[1.0, 1.0]], [[2.0, 2.0]], [[3.0, 3.0]]], dtype=np.float32)
        pca.fit(train)
        import torch
        with torch.no_grad():
            pca_scores = pca(torch.tensor([[[1.0, 1.0]], [[10.0, -10.0]]])).numpy()
        self.assertGreater(pca_scores[1], pca_scores[0])
        self.assertEqual(0, parameter_count(pca))
        dependency_config = dict(config["model"], dependency_threshold=0.5)
        dependency = build_model("dependency_control", 2, 1, dependency_config)
        dependency.fit(np.asarray([[[0.0, 0.0]], [[1.0, 2.0]], [[2.0, 4.0]], [[3.0, 6.0]]], dtype=np.float32))
        with torch.no_grad():
            dependency_scores = dependency(torch.tensor([[[1.0, 2.0]], [[1.0, 10.0]]])).numpy()
        self.assertGreater(dependency_scores[1], dependency_scores[0])
        self.assertEqual(0, trainable_parameter_count(dependency))
        restored = build_model("dependency_control", 2, 1, dependency_config)
        load_state_dict_json(restored, state_dict_json(dependency))
        with torch.no_grad():
            restored_scores = restored(torch.tensor([[[1.0, 2.0]], [[1.0, 10.0]]])).numpy()
        np.testing.assert_allclose(dependency_scores, restored_scores)

    def test_invalid_event_configs_fail_closed(self):
        # rivet: verifies REQ-024
        config = self.focused_config()
        invalid = json.loads(json.dumps(config))
        invalid["arms"] = ["temporal_jepa"]
        with self.assertRaisesRegex(GateError, "event-compatible"):
            validate_config(invalid)
        invalid = json.loads(json.dumps(config))
        invalid["data"]["sequence_length"] = 2
        with self.assertRaisesRegex(GateError, "must be 1"):
            validate_config(invalid)
        invalid = json.loads(json.dumps(config))
        invalid["data"]["unit"] = "window"
        with self.assertRaisesRegex(GateError, "require data.unit"):
            validate_config(invalid)
        invalid = json.loads(json.dumps(config))
        invalid["model"]["pca_components"] = 99
        with self.assertRaisesRegex(GateError, "flattened feature"):
            validate_config(invalid)
        invalid = json.loads(json.dumps(config))
        invalid["data"]["event"]["campaign_size"] = 1
        with self.assertRaisesRegex(GateError, "at least 2"):
            validate_config(invalid)

    def test_known_answer_campaign_metrics_are_not_streaming_latency(self):
        # rivet: verifies REQ-024
        labels = np.asarray([0, 1, 0, 0, 1, 0])
        predicted = np.asarray([True, True, False, False, False, False])
        metadata = {
            "arrival_timestamp": np.asarray([0.0, 0.25, 0.5, 0.75, 1.0, 1.25]),
            "campaign_id": np.asarray([0, 0, 0, 1, 1, 1]),
        }
        result = event_detection_metrics(labels, predicted, metadata)
        self.assertEqual(2, result["attack_campaigns"])
        self.assertEqual(1, result["detected_campaigns"])
        self.assertEqual(0.5, result["campaign_detection_rate"])
        self.assertEqual([1], result["undetected_campaign_ids"])
        self.assertEqual(1, result["false_positives_before_first_true_positive"])
        self.assertIsNone(result["event_to_alert_latency_seconds"])
        self.assertIn("Offline batch", result["event_to_alert_latency_reason"])
        with self.assertRaisesRegex(GateError, "equally sized"):
            event_detection_metrics(labels[:-1], predicted, metadata)

    def test_event_end_to_end_checkpoint_and_evidence_tamper_detection(self):
        # rivet: verifies REQ-024
        config = self.focused_config()
        config["controls"]["grouped_folds"] = 3
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            run_training(config, ROOT, output, device_override="cpu")
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(6, len(metrics["records"]))
            for record in metrics["records"]:
                if record["arm"] in {"frequency_control", "pca_control", "dependency_control"}:
                    self.assertEqual(0, record["parameter_count"])
                    self.assertEqual(0, record["trainable_parameter_count"])
                self.assertIn("test", record["event_metrics"])
                checkpoint = json.loads((output / record["checkpoint"]["path"]).read_text())
                model = build_model(
                    record["arm"],
                    len(checkpoint["feature_names"]),
                    checkpoint["data_config"]["sequence_length"],
                    checkpoint["model_config"],
                    checkpoint["data_config"]["event"],
                )
                load_state_dict_json(model, checkpoint["state_dict"])
            with (output / "predictions.csv").open(newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertTrue(EVENT_METADATA_FIELDS.issubset(set(reader.fieldnames)))
                rows = list(reader)
            self.assertEqual(288, len(rows))
            self.assertEqual(6, verify_run(output)["records_checked"])
            grouped = json.loads((output / "grouped-folds.json").read_text())
            self.assertIn("event_campaign_caution", grouped)
            self.assertTrue(all("campaign_overlap" in fold for fold in grouped["folds"]))
            self.assertTrue(any(fold["campaign_overlap"] > 0 for fold in grouped["folds"]))
            metrics["records"][0]["event_metrics"]["test"]["campaign_detection_rate"] = 0.123
            (output / "metrics.json").write_text(json.dumps(metrics))
            manifest_path = output / "run-manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["artifacts"]["metrics.json"] = {
                "sha256": sha256_file(output / "metrics.json"),
                "bytes": (output / "metrics.json").stat().st_size,
            }
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(GateError, "event metric"):
                verify_run(output)


if __name__ == "__main__":
    unittest.main()
