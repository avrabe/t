import copy
import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa_ids.config import load_config, validate_config
from jepa_ids.data import load_dataset
from jepa_ids.errors import GateError
from jepa_ids.evidence import verify_run
from jepa_ids.models import build_model, load_state_dict_json, parameter_count
from jepa_ids.representation import build_representation_audit, check_representation_audit, measure_representation_audit, write_representation_audit
from jepa_ids.runner import run_training
from jepa_ids.shift import build_shift_report, embedding_drift, perturb_split


class RepresentationControlTests(unittest.TestCase):
    def focused_config(self):
        config = load_config(ROOT / "configs" / "representation-controls.json")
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
            "latent_dim": 8,
            "pretrain_epochs": 2,
            "plateau_patience": 2,
            "detector_epochs": 1,
            "baseline_epochs": 1,
            "batch_size": 8,
        })
        validate_config(config)
        return config

    def test_shift_audit_dedup_granularity_and_concept_gate(self):
        # rivet: verifies REQ-025
        # rivet: verifies REQ-002
        config = self.focused_config()
        dataset = load_dataset(config, ROOT)
        settings = config["controls"]["representation"]
        report = build_shift_report(dataset, settings)
        self.assertEqual("pass", report["deduplication"]["status"])
        self.assertEqual("not_evaluated", report["concept"]["status"])
        self.assertFalse(report["confirmatory"])
        self.assertEqual("overlap_not_entity_disjoint", report["covariate"]["evaluations"]["test"]["status"])
        fine = report["label"]["levels"]["fine"]["evaluations"]["test"]
        coarse = report["label"]["levels"]["coarse"]["evaluations"]["test"]
        self.assertEqual([], fine["shared_attack_families_with_train"])
        self.assertEqual(["attack_test"], fine["evaluation_only_attack_families"])
        self.assertEqual(["attack"], coarse["shared_attack_families_with_train"])
        duplicated = copy.deepcopy(dataset)
        duplicated.splits["validation"].x[0] = duplicated.splits["train"].x[0]
        duplicated.splits["validation"].y[0] = duplicated.splits["train"].y[0]
        duplicate_report = build_shift_report(duplicated, settings)
        self.assertEqual("blocked", duplicate_report["deduplication"]["status"])
        self.assertGreaterEqual(
            duplicate_report["deduplication"]["pretraining_to_evaluation"]["train->validation"]["right_rows_with_overlap"],
            1,
        )
        invalid = copy.deepcopy(settings)
        del invalid["family_granularities"]["fine"]["benign"]
        with self.assertRaisesRegex(GateError, "missing mappings"):
            build_shift_report(dataset, invalid)

    def test_objective_and_target_layer_controls_share_checkpoint_keys(self):
        # rivet: verifies REQ-025
        # rivet: verifies REQ-023
        import torch

        config = self.focused_config()
        dataset = load_dataset(config, ROOT)
        arms = [
            "temporal_value_only",
            "temporal_jepa",
            "temporal_hybrid",
            "temporal_target_intermediate",
            "temporal_target_multidepth",
        ]
        models = {
            arm: build_model(arm, len(dataset.feature_names), config["data"]["sequence_length"], config["model"])
            for arm in arms
        }
        key_sets = [set(model.state_dict()) for model in models.values()]
        self.assertTrue(all(keys == key_sets[0] for keys in key_sets[1:]))
        self.assertEqual(1, len({parameter_count(model) for model in models.values()}))
        values = torch.from_numpy(dataset.splits["train"].x[:4])
        objectives = {
            "temporal_value_only": "value",
            "temporal_jepa": "latent",
            "temporal_hybrid": "hybrid",
            "temporal_target_intermediate": "latent",
            "temporal_target_multidepth": "latent",
        }
        for arm, model in models.items():
            loss = model.pretext_loss(values, objectives[arm])
            self.assertTrue(torch.isfinite(loss))
        hybrid = models["temporal_hybrid"]
        target, predicted = hybrid.diagnostic_outputs(values, "latent")
        value_target = values[:, :, :hybrid.latent_dim].mean(dim=1)
        variance = torch.relu(1.0 - predicted.std(dim=0, unbiased=False)).mean()
        expected = (predicted - target).square().mean()
        expected = expected + hybrid.hybrid_value_weight * (predicted - value_target).square().mean()
        expected = expected + hybrid.variance_weight * variance
        torch.testing.assert_close(hybrid.pretext_loss(values, "hybrid"), expected)
        intermediate = models["temporal_target_intermediate"]
        target, _ = intermediate.diagnostic_outputs(values, "latent")
        expected_target, _ = intermediate._target_states(values[:, -1, :])
        torch.testing.assert_close(target, expected_target)
        multidepth = models["temporal_target_multidepth"]
        target, predicted = multidepth.diagnostic_outputs(values, "latent")
        intermediate_target, _ = multidepth._target_states(values[:, -1, :])
        variance = torch.relu(1.0 - predicted.std(dim=0, unbiased=False)).mean()
        expected = 0.5 * ((predicted - target).square().mean() + (predicted - intermediate_target).square().mean())
        expected = expected + multidepth.variance_weight * variance
        torch.testing.assert_close(multidepth.pretext_loss(values, "latent"), expected)
        checkpoint = json.loads((ROOT / "evidence" / "synthetic-comparison" / "checkpoints" / "temporal_jepa-seed42.json").read_text())
        legacy = build_model(
            "temporal_jepa",
            len(checkpoint["feature_names"]),
            checkpoint["data_config"]["sequence_length"],
            checkpoint["model_config"],
        )
        load_state_dict_json(legacy, checkpoint["state_dict"])
        self.assertEqual(set(legacy.state_dict()), set(models["temporal_hybrid"].state_dict()))

    def test_perturbations_are_deterministic_and_do_not_mutate_training(self):
        # rivet: verifies REQ-025
        # rivet: verifies REQ-010
        config = self.focused_config()
        dataset = load_dataset(config, ROOT)
        test = dataset.splits["test"]
        train = dataset.splits["train"]
        original_train = train.x.copy()
        first = perturb_split(test, train, "noise", 0.15, 99)
        second = perturb_split(test, train, "noise", 0.15, 99)
        different = perturb_split(test, train, "noise", 0.15, 100)
        np.testing.assert_array_equal(first.x, second.x)
        self.assertFalse(np.allclose(first.x, different.x))
        drift = perturb_split(test, train, "covariate_drift", 0.5, 99)
        np.testing.assert_array_equal(drift.x[:, :, :-1], test.x[:, :, :-1])
        np.testing.assert_allclose(drift.x[:, :, -1], test.x[:, :, -1] + 0.5)
        suppressed = perturb_split(test, train, "signal_suppression", 0.5, 99)
        centroid = train.x[train.y == 0].mean(axis=0, keepdims=True)
        attack = test.y == 1
        expected = 0.5 * test.x[attack] + 0.5 * centroid
        np.testing.assert_allclose(suppressed.x[attack], expected)
        np.testing.assert_array_equal(suppressed.x[~attack], test.x[~attack])
        np.testing.assert_array_equal(train.x, original_train)
        embeddings = np.arange(24, dtype=np.float64).reshape(3, 8)
        self.assertEqual(1.0, embedding_drift(embeddings, embeddings)["mean_cosine"])
        self.assertEqual(1.0, embedding_drift(np.zeros((2, 3)), np.zeros((2, 3)))["mean_cosine"])

    def test_invalid_representation_configs_fail_closed(self):
        # rivet: verifies REQ-025
        # rivet: verifies REQ-016
        config = self.focused_config()
        invalid = copy.deepcopy(config)
        invalid["model"]["hidden_dim"] = 16
        with self.assertRaisesRegex(GateError, "hidden_dim == latent_dim"):
            validate_config(invalid)
        invalid = copy.deepcopy(config)
        invalid["model"]["arm_overrides"]["supervised_temporal"] = {}
        with self.assertRaisesRegex(GateError, "restricted to controlled temporal arms"):
            validate_config(invalid)
        invalid = copy.deepcopy(config)
        invalid["controls"]["representation"]["conditions"]["noise"]["severity"] = 0
        with self.assertRaisesRegex(GateError, "finite positive severity"):
            validate_config(invalid)
        invalid = copy.deepcopy(config)
        invalid["data"]["unit"] = "event"
        with self.assertRaisesRegex(GateError, "event-unit configs"):
            validate_config(invalid)

    def test_representation_end_to_end_and_tamper_detection(self):
        # rivet: verifies REQ-025
        # rivet: verifies REQ-015
        config = self.focused_config()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            run_training(config, ROOT, output, device_override="cpu")
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(8, len(metrics["records"]))
            by_arm = {record["arm"]: record for record in metrics["records"]}
            temporal_arms = [
                "temporal_latent_zero",
                "temporal_value_only",
                "temporal_jepa",
                "temporal_hybrid",
                "temporal_target_intermediate",
                "temporal_target_multidepth",
            ]
            self.assertEqual(1, len({by_arm[arm]["parameter_count"] for arm in temporal_arms}))
            self.assertIn("skipped-pretext", by_arm["temporal_latent_zero"]["control_metadata"]["matching"])
            self.assertIn("same-architecture", by_arm["temporal_hybrid"]["control_metadata"]["matching"])
            self.assertIn("context arm", by_arm["supervised_temporal"]["control_metadata"]["matching"])
            self.assertEqual("final", by_arm["temporal_hybrid"]["representation_diagnostics"]["target_layer"])
            self.assertEqual("intermediate", by_arm["temporal_target_intermediate"]["representation_diagnostics"]["target_layer"])
            self.assertEqual("multidepth", by_arm["temporal_target_multidepth"]["representation_diagnostics"]["target_layer"])
            self.assertNotIn("temporal_latent_zero", metrics["comparison_protocol"]["controlled_arms"])
            self.assertIn("temporal_latent_zero", metrics["comparison_protocol"]["skipped_pretext_controls"])
            self.assertEqual("not_evaluated", metrics["shift_audit"]["concept"]["status"])
            verification = verify_run(output)
            self.assertEqual(8, verification["records_checked"])
            self.assertEqual(288, verification["predictions_checked"])
            for record in metrics["records"]:
                checkpoint = json.loads((output / record["checkpoint"]["path"]).read_text())
                model = build_model(record["arm"], 8, 4, config["model"])
                load_state_dict_json(model, checkpoint["state_dict"])
            written = write_representation_audit(output, ROOT)
            self.assertEqual(8, written["records_checked"])
            self.assertEqual(32, written["conditions_checked"])
            self.assertEqual(384, written["predictions_checked"])
            checked = check_representation_audit(output, ROOT)
            self.assertEqual("PASS", checked["result"])
            audit = json.loads((output / "representation-audit.json").read_text())
            for record in audit["records"]:
                self.assertEqual(["clean", "covariate_drift", "noise", "signal_suppression"], list(record["conditions"]))
                for condition in record["conditions"].values():
                    self.assertEqual(12, condition["embedding_drift"]["rows"])
                    self.assertIn("by_family", condition)
            prediction_path = output / "representation-predictions.csv"
            with prediction_path.open(newline="") as handle:
                reader = csv.DictReader(handle)
                fields = reader.fieldnames
                rows = list(reader)
            rows[0]["score"] = str(float(rows[0]["score"]) + 0.25)
            with prediction_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(GateError, "predictions differ"):
                check_representation_audit(output, ROOT)


    def test_measurement_collects_errors_and_preserves_default_gate(self):
        # rivet: verifies REQ-025
        # rivet: verifies REQ-015
        config = self.focused_config()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            run_training(config, ROOT, output, device_override="cpu")
            write_representation_audit(output, ROOT)
            baseline = measure_representation_audit(output, ROOT)
            self.assertEqual("MEASURED", baseline["result"])
            self.assertTrue(baseline["processor"]["model"])
            self.assertTrue(baseline["processor"]["cpu_capability"])
            self.assertEqual(8, baseline["records_checked"])
            self.assertEqual(32, baseline["conditions_checked"])
            self.assertEqual(384, baseline["prediction_rows_compared"])
            self.assertEqual([], baseline["clean_error_records"])
            self.assertEqual([], baseline["comparison_errors"])
            self.assertEqual(0.0, baseline["maxima"]["score"]["value"])

            metrics_path = output / "metrics.json"
            metrics = json.loads(metrics_path.read_text())
            record = metrics["records"][0]
            checkpoint_path = output / record["checkpoint"]["path"]
            checkpoint = json.loads(checkpoint_path.read_text())
            state_key = sorted(checkpoint["state_dict"])[0]
            checkpoint["state_dict"][state_key]["values"][0] += 0.25
            checkpoint_path.write_text(json.dumps(checkpoint, indent=2, sort_keys=True, allow_nan=False) + "\n")
            record["checkpoint"]["sha256"] = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
            record["checkpoint"]["bytes"] = checkpoint_path.stat().st_size
            metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n")

            manifest_path = output / "run-manifest.json"
            manifest = json.loads(manifest_path.read_text())
            for relative in (record["checkpoint"]["path"], "metrics.json"):
                artifact = output / relative
                manifest["artifacts"][relative] = {
                    "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                    "bytes": artifact.stat().st_size,
                }
            manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
            self.assertEqual(8, verify_run(output)["records_checked"])
            with self.assertRaisesRegex(GateError, "Checkpoint reload changed clean evidence"):
                build_representation_audit(output, ROOT)

            measured = measure_representation_audit(output, ROOT)
            self.assertEqual("MEASURED", measured["result"], json.dumps(measured["comparison_errors"], indent=2))
            self.assertGreaterEqual(len(measured["clean_error_records"]), 1)
            for clean_record in measured["clean_error_records"]:
                self.assertEqual(sorted(clean_record["errors"]), clean_record["errors"])
            self.assertTrue(measured["value_differences"])
            self.assertGreater(measured["maxima"]["score"]["value"], 0.0)
            self.assertEqual(384, measured["prediction_rows_compared"])
            self.assertEqual(32, measured["conditions_checked"])
            self.assertEqual([], measured["comparison_errors"])


if __name__ == "__main__":
    unittest.main()
