import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa_ids.config import config_digest, load_config, validate_config
from jepa_ids.data import load_dataset, split_manifest
from jepa_ids.errors import GateError
from jepa_ids.evidence import compare_runs, verify_run
from jepa_ids.hardware import hardware_report
from jepa_ids.metrics import classification_metrics, select_validation_threshold
from jepa_ids.models import build_model, load_state_dict_json
from jepa_ids.reference import prepare_reference
from jepa_ids.runner import run_training


class TrainingPrototypeTests(unittest.TestCase):
    def small_config(self):
        config = load_config(ROOT / "configs" / "smoke.json")
        config["seed"] = 7
        config["seeds"] = [7]
        config["data"].update({
            "features": 6,
            "sequence_length": 3,
            "train_sequences": 24,
            "validation_sequences": 12,
            "test_sequences": 12,
            "max_sequences_per_split": 24,
        })
        config["model"].update({
            "hidden_dim": 8,
            "latent_dim": 4,
            "pretrain_epochs": 1,
            "detector_epochs": 1,
            "baseline_epochs": 1,
            "batch_size": 8,
        })
        validate_config(config)
        return config

    def test_hardware_report_and_device_gate(self):
        # rivet: verifies REQ-013
        # rivet: verifies REQ-016
        report = hardware_report("cpu")
        self.assertEqual("cpu", report["device"])
        self.assertFalse(report["mps_tested"])
        self.assertIn("torch", report)
        with self.assertRaises(GateError):
            hardware_report("not-a-device")
        if not report["mps_available"]:
            with self.assertRaises(GateError):
                hardware_report("mps")

    def test_synthetic_smoke_trains_both_arms(self):
        # rivet: verifies REQ-014
        config = self.small_config()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            manifest = run_training(config, ROOT, output, device_override="cpu")
            self.assertEqual("software_smoke_only", manifest["claim_level"])
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual({"supervised_mlp", "temporal_jepa"}, {record["arm"] for record in metrics["records"]})
            self.assertEqual(2, len(metrics["records"]))
            for record in metrics["records"]:
                self.assertEqual("validation", record["threshold_selection"]["selection_split"])
                self.assertGreater(record["training_seconds"], 0)
                self.assertGreater(record["parameter_count"], 0)
                self.assertTrue((output / record["checkpoint"]["path"]).is_file())
                self.assertIsNone(record["test"]["false_alerts_per_day"])
                self.assertIsNone(record["test"]["detection_delay_seconds"])
            verification = verify_run(output)
            self.assertEqual("PASS", verification["result"])
            self.assertEqual(2, verification["records_checked"])
            comparison = compare_runs([output])
            self.assertIn("Descriptive smoke-run comparison only", comparison["markdown"])

            for record in metrics["records"]:
                checkpoint = json.loads((output / record["checkpoint"]["path"]).read_text())
                model = build_model(record["arm"], 6, 3, config["model"])
                load_state_dict_json(model, checkpoint["state_dict"])
                self.assertEqual(record["arm"], checkpoint["arm"])

    def test_run_evidence_and_comparison_audit(self):
        # rivet: verifies REQ-015
        config = self.small_config()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            run_training(config, ROOT, output, device_override="cpu")
            manifest_path = output / "run-manifest.json"
            manifest = json.loads(manifest_path.read_text())
            effective_config = json.loads((output / "config.json").read_text())
            self.assertEqual("cpu", effective_config["device"])
            self.assertEqual("auto", config["device"])
            self.assertEqual(config_digest(effective_config), manifest["config_sha256"])
            self.assertTrue(manifest["artifacts"])
            self.assertFalse(manifest["code"]["dirty"] is None)
            metrics_path = output / "metrics.json"
            original_metrics = metrics_path.read_bytes()
            metrics = json.loads(original_metrics)
            metrics["records"][0]["checkpoint"]["path"] = "../outside.json"
            metrics_path.write_text(json.dumps(metrics))
            with self.assertRaisesRegex(GateError, "unsafe checkpoint path"):
                verify_run(output)
            metrics_path.write_bytes(original_metrics)
            predictions = output / "predictions.csv"
            original = predictions.read_bytes()
            predictions.write_bytes(original + b"tampered\n")
            with self.assertRaises(GateError):
                verify_run(output)

    def test_real_data_and_device_gates_fail_closed(self):
        # rivet: verifies REQ-016
        config = load_config(ROOT / "configs" / "reference-smoke.json")
        with tempfile.TemporaryDirectory() as temporary:
            temporary = Path(temporary)
            missing = temporary / "missing.csv"
            with self.assertRaisesRegex(GateError, "approve-real-data"):
                load_dataset(config, ROOT, missing, approve_real_data=False)
            bad_hash = temporary / "bad.csv"
            bad_hash.write_text("not the pinned CSV\n")
            with self.assertRaisesRegex(GateError, "SHA-256 mismatch"):
                load_dataset(config, ROOT, bad_hash, approve_real_data=True)

            manifest = json.loads((ROOT / "references" / "cic-ids2017-smoke.json").read_text())
            manifest["features"] = ["a", "b", "c"]
            manifest["subset"]["sha256"] = ""
            malformed = temporary / "malformed.csv"
            malformed.write_text("a,b,c,label,source_file\n1,2,3,unknown,Monday-WorkingHours.pcap_ISCX.csv\n")
            digest = hashlib.sha256(malformed.read_bytes()).hexdigest()
            manifest["subset"]["sha256"] = digest
            manifest_path = temporary / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            malformed_config = copy.deepcopy(config)
            malformed_config["data"].update({
                "features": 3,
                "manifest_path": str(manifest_path),
                "reference_path": str(malformed),
                "reference_sha256": digest,
            })
            with self.assertRaisesRegex(GateError, "Unknown reference label"):
                load_dataset(malformed_config, temporary, malformed, approve_real_data=True)

            source = temporary / "source.csv"
            source.write_text("a,b\n1,2\n")
            with self.assertRaisesRegex(GateError, "must differ"):
                prepare_reference(ROOT / "references" / "cic-ids2017-smoke.json", source, source)

    def test_reference_loader_caps_and_audits_windows(self):
        # rivet: verifies REQ-014
        # rivet: verifies REQ-015
        # rivet: verifies REQ-016
        with tempfile.TemporaryDirectory() as temporary:
            temporary = Path(temporary)
            rows = ["a,b,c,label,source_file"]
            for source in ("train-source", "validation-source", "test-source"):
                for index in range(8):
                    first = "inf" if source == "train-source" and index == 1 else str(index + 1)
                    second = "bad" if source == "train-source" and index == 2 else str(index % 3 + 1)
                    label = "benign" if index % 2 == 0 else "attack"
                    rows.append(f"{first},{second},{index * 0.5},{label},{source}")
            reference = temporary / "fixture.csv"
            reference.write_text("\n".join(rows) + "\n")
            digest = hashlib.sha256(reference.read_bytes()).hexdigest()
            manifest = {
                "approval_required": True,
                "features": ["a", "b", "c"],
                "label_mapping": {"benign": 0, "attack": 1},
                "source_splits": {
                    "train": ["train-source"],
                    "validation": ["validation-source"],
                    "test": ["test-source"],
                },
                "subset": {"sha256": digest, "selection": "self-contained test fixture"},
            }
            manifest_path = temporary / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            config = load_config(ROOT / "configs" / "reference-smoke.json")
            config["data"].update({
                "features": 3,
                "sequence_length": 3,
                "max_sequences_per_split": 4,
                "manifest_path": str(manifest_path),
                "reference_path": str(reference),
                "reference_sha256": digest,
            })
            validate_config(config)
            dataset = load_dataset(config, temporary, reference, approve_real_data=True)
            splits = split_manifest(dataset)
            for name in ("train", "validation", "test"):
                self.assertEqual(4, len(dataset.splits[name].y))
                self.assertEqual(4, splits[name]["sequences"])
                self.assertEqual(
                    {"source_windows_before_cap": 6, "sequences_after_cap": 4},
                    dataset.audit["window_construction"][name],
                )
            self.assertEqual(2, dataset.audit["nonfinite_values"]["train"])
            self.assertEqual(1, dataset.audit["invalid_numeric_values"]["train"])

    def test_deterministic_data_and_validation_threshold(self):
        # rivet: verifies REQ-014
        # rivet: verifies REQ-015
        config = self.small_config()
        first = load_dataset(config, ROOT)
        second = load_dataset(config, ROOT)
        self.assertEqual(first.data_sha256, second.data_sha256)
        self.assertEqual(split_manifest(first), split_manifest(second))
        changed = copy.deepcopy(config)
        changed["seed"] = 8
        changed["seeds"] = [8]
        self.assertNotEqual(first.data_sha256, load_dataset(changed, ROOT).data_sha256)

        labels = [0, 0, 0, 0, 1, 1, 1, 1]
        scores = [0.01, 0.02, 0.03, 0.8, 0.1, 0.4, 0.7, 0.9]
        selection = select_validation_threshold(labels, scores, 0.25)
        self.assertEqual("validation", selection["selection_split"])
        self.assertLessEqual(selection["validation_metrics"]["false_positive_rate"], 0.25)
        test_metrics = classification_metrics([0, 0, 1, 1], [0.01, 0.9, 0.8, 0.7], selection["threshold"])
        self.assertEqual(4, test_metrics["support"])

    def test_config_rejects_nonfinite_and_duplicate_seeds(self):
        # rivet: verifies REQ-013
        config = self.small_config()
        config["model"]["learning_rate"] = float("nan")
        with self.assertRaises(GateError):
            validate_config(config)
        config = self.small_config()
        config["seeds"] = [7, 7]
        with self.assertRaises(GateError):
            validate_config(config)

    def test_cli_help_and_unknown_flag(self):
        # rivet: verifies REQ-013
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT / "src")
        help_result = subprocess.run(
            [sys.executable, "-m", "jepa_ids", "--help"],
            cwd=ROOT, env=environment, text=True, capture_output=True,
        )
        self.assertEqual(0, help_result.returncode)
        self.assertIn("train", help_result.stdout)
        unknown = subprocess.run(
            [sys.executable, "-m", "jepa_ids", "--not-a-flag"],
            cwd=ROOT, env=environment, text=True, capture_output=True,
        )
        self.assertEqual(2, unknown.returncode)

    def test_cli_check_hashes_effective_device(self):
        # rivet: verifies REQ-013
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT / "src")
        result = subprocess.run(
            [
                sys.executable, "-m", "jepa_ids", "check",
                "--config", str(ROOT / "configs" / "smoke.json"), "--device", "cpu",
            ],
            cwd=ROOT, env=environment, text=True, capture_output=True,
        )
        self.assertEqual(0, result.returncode, result.stderr)
        report = json.loads(result.stdout)
        effective = load_config(ROOT / "configs" / "smoke.json")
        effective["device"] = "cpu"
        self.assertEqual(config_digest(effective), report["config_sha256"])
        self.assertEqual("cpu", report["hardware"]["device"])
        self.assertFalse(report["training_executed"])


if __name__ == "__main__":
    unittest.main()
