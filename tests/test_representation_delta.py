import contextlib
import copy
import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from jepa_ids.config import sha256_file
from jepa_ids.metrics import classification_metrics

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("representation_delta", ROOT / "tools" / "representation_delta.py")
delta = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(delta)


class RepresentationDeltaTests(unittest.TestCase):
    def test_metric_delta_preserves_actual_expected_and_errors(self):
        # rivet: verifies REQ-025
        actual = classification_metrics(
            np.asarray([0, 1, 0, 1]),
            np.asarray([0.1, 0.8, 0.3, 0.9]),
            0.5,
        )
        expected = copy.deepcopy(actual)
        expected["brier_score"] += 1e-6
        result = delta.compare_metrics(actual, expected, "synthetic")
        self.assertTrue(any("brier_score differs" in error for error in result["audit_errors"]))
        field = result["fields"]["brier_score"]
        self.assertEqual(actual["brier_score"], field["actual"])
        self.assertEqual(expected["brier_score"], field["expected"])
        self.assertAlmostEqual(1e-6, field["absolute_delta"])
        self.assertFalse(field["within_tolerance"])

    def test_committed_report_is_read_only_and_compact(self):
        # rivet: verifies REQ-013
        # rivet: verifies REQ-027
        # rivet: verifies REQ-008
        run_dir = ROOT / "evidence" / "representation-controls"
        before = {
            path.relative_to(run_dir): sha256_file(path)
            for path in run_dir.rglob("*") if path.is_file()
        }
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "delta.json"
            result = delta.main([
                "--run-dir", str(run_dir),
                "--repo-root", str(ROOT),
                "--output", str(output),
                "--quiet",
            ])
            self.assertEqual(0, result)
            report = json.loads(output.read_text())
        self.assertEqual("jepa-ids-representation-delta-v1", report["format"])
        self.assertTrue(report["diagnostic_only"])
        self.assertFalse(report["gate_changed"])
        self.assertEqual(24, report["summary"]["records_checked"])
        self.assertEqual(216, report["summary"]["comparisons_checked"])
        self.assertEqual(0, report["summary"]["saved_to_expected_error_count"])
        self.assertEqual(0, report["summary"]["recomputed_to_expected_error_count"])
        self.assertEqual(0, report["summary"]["recomputed_to_saved_error_count"])
        self.assertEqual(0.0, report["summary"]["max_abs_score_delta"])
        self.assertEqual([], delta.compact_report(report)["records"])
        self.assertIn("torch_config", report["environment"])
        self.assertIn("numpy_config", report["environment"])
        after = {
            path.relative_to(run_dir): sha256_file(path)
            for path in run_dir.rglob("*") if path.is_file()
        }
        self.assertEqual(before, after)

    def test_cli_rejects_evidence_output_and_tamper(self):
        # rivet: verifies REQ-008
        run_dir = ROOT / "evidence" / "representation-controls"
        with contextlib.redirect_stderr(io.StringIO()):
            inside = delta.main([
                "--run-dir", str(run_dir),
                "--repo-root", str(ROOT),
                "--output", str(run_dir / "delta.json"),
                "--quiet",
            ])
        self.assertEqual(2, inside)
        self.assertFalse((run_dir / "delta.json").exists())
        with tempfile.TemporaryDirectory() as temporary:
            copied = Path(temporary) / "run"
            shutil.copytree(run_dir, copied)
            metrics_path = copied / "metrics.json"
            metrics = json.loads(metrics_path.read_text())
            metrics["records"][0]["test"]["brier_score"] += 1e-6
            metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
            output = Path(temporary) / "delta.json"
            with contextlib.redirect_stderr(io.StringIO()):
                result = delta.main([
                    "--run-dir", str(copied),
                    "--repo-root", str(ROOT),
                    "--output", str(output),
                    "--quiet",
                ])
            self.assertEqual(2, result)
            self.assertFalse(output.exists())

    def test_workflow_collects_delta_and_allows_manual_rerun(self):
        # rivet: verifies REQ-027
        workflow = (ROOT / ".github" / "workflows" / "verify.yml").read_text()
        self.assertIn("workflow_dispatch:", workflow)
        self.assertIn("tools/representation_delta.py", workflow)
        self.assertIn("representation-delta.json", workflow)


if __name__ == "__main__":
    unittest.main()
