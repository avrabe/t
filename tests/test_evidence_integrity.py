import csv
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

from jepa_ids.config import load_config, validate_config
from jepa_ids.errors import GateError
from jepa_ids.evidence import verify_run
from jepa_ids.metrics import classification_metrics, family_classification_metrics
from jepa_ids.runner import run_training


def small_config():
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


class EvidenceIntegrityTests(unittest.TestCase):
    def train_run(self, temporary):
        output = Path(temporary) / "run"
        run_training(small_config(), ROOT, output, device_override="cpu")
        return output

    def test_dropped_rows_with_rewritten_metrics_and_hashes_fail_verification(self):
        # rivet: verifies REQ-008
        # rivet: verifies REQ-015
        # Negative control for chief issue #19: an editor drops the badly scored
        # test rows of one arm, recomputes that record's metrics from the
        # remaining rows, and rewrites the artifact hashes in run-manifest.json.
        # Verification must reject the run.
        with tempfile.TemporaryDirectory() as temporary:
            output = self.train_run(temporary)
            metrics_path = output / "metrics.json"
            predictions_path = output / "predictions.csv"
            manifest_path = output / "run-manifest.json"
            metrics = json.loads(metrics_path.read_text())
            manifest = json.loads(manifest_path.read_text())
            with predictions_path.open(newline="") as handle:
                reader = csv.DictReader(handle)
                fieldnames = reader.fieldnames
                rows = list(reader)
            record = metrics["records"][0]
            arm = record["arm"]
            seed = str(record["seed"])
            threshold = float(record["threshold_selection"]["threshold"])
            arm_test = [row for row in rows if row["arm"] == arm and row["seed"] == seed and row["split"] == "test"]
            self.assertGreater(len(arm_test), 2)
            by_score = sorted(arm_test, key=lambda row: float(row["score"]))
            dropped_ids = {id(row) for row in by_score[: max(1, len(by_score) // 2)]}
            kept = [row for row in rows if id(row) not in dropped_ids]
            dropped = len(rows) - len(kept)
            self.assertGreater(dropped, 0)
            remaining = [row for row in kept if row["arm"] == arm and row["seed"] == seed and row["split"] == "test"]
            self.assertTrue(remaining)
            labels = [int(row["label"]) for row in remaining]
            scores = [float(row["score"]) for row in remaining]
            families = [row["family"] for row in remaining]
            recomputed_test = classification_metrics(labels, scores, threshold)
            for key, value in record["test"].items():
                recomputed_test.setdefault(key, value)
            record["test"] = recomputed_test
            if "test_by_family" in record:
                record["test_by_family"] = family_classification_metrics(labels, families, scores, threshold)
            with predictions_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
                writer.writeheader()
                writer.writerows(kept)
            metrics_path.write_text(json.dumps(metrics))
            for name in ("predictions.csv", "metrics.json"):
                path = output / name
                manifest["artifacts"][name] = {
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "bytes": path.stat().st_size,
                }
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(GateError):
                verify_run(output)

    def test_run_manifest_hash_pinned_outside_the_run_directory(self):
        # rivet: verifies REQ-008
        # rivet: verifies REQ-015
        # The run-manifest hash recorded outside the protected directory must
        # catch an edit that rewrites only files inside the run directory.
        with tempfile.TemporaryDirectory() as temporary:
            output = self.train_run(temporary)
            manifest_path = output / "run-manifest.json"
            pinned = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            result = verify_run(output, expected_manifest_sha256=pinned)
            self.assertEqual(pinned, result["run_manifest_sha256"])
            manifest = json.loads(manifest_path.read_text())
            manifest["claim_level"] = "attacker-controlled-claim"
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(GateError):
                verify_run(output, expected_manifest_sha256=pinned)

    def test_audit_reference_script_without_approval_note_exits_nonzero(self):
        # rivet: verifies REQ-016
        # Negative control for chief issue #19: the approval flag without an
        # approval note must stop the script; no default note may be recorded.
        with tempfile.TemporaryDirectory() as temporary:
            env = dict(os.environ)
            env["JEPA_IDS_APPROVE_REAL_DATA"] = "1"
            env.pop("JEPA_IDS_APPROVAL_NOTE", None)
            env["JEPA_IDS_PYTHON"] = sys.executable
            result = subprocess.run(
                ["bash", "scripts/audit-reference.sh", str(Path(temporary) / "missing.csv")],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(0, result.returncode)
            self.assertIn("JEPA_IDS_APPROVAL_NOTE", result.stderr)

    def test_reference_smoke_script_without_approval_note_exits_nonzero(self):
        # rivet: verifies REQ-016
        # A stub python keeps this hermetic: with the unpatched script every
        # python invocation succeeds, so only the script's own note gate can
        # make it exit non-zero.
        with tempfile.TemporaryDirectory() as temporary:
            stub = Path(temporary) / "python-stub"
            stub.write_text("#!/bin/sh\nexit 0\n")
            stub.chmod(0o755)
            env = dict(os.environ)
            env["JEPA_IDS_APPROVE_REAL_DATA"] = "1"
            env.pop("JEPA_IDS_APPROVAL_NOTE", None)
            env["JEPA_IDS_PYTHON"] = str(stub)
            result = subprocess.run(
                ["bash", "scripts/reference-smoke.sh", str(Path(temporary) / "work"), str(Path(temporary) / "out")],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(0, result.returncode)
            self.assertIn("JEPA_IDS_APPROVAL_NOTE", result.stderr)


if __name__ == "__main__":
    unittest.main()
