import contextlib
import copy
import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

    def _run_committed_report(self):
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
        after = {
            path.relative_to(run_dir): sha256_file(path)
            for path in run_dir.rglob("*") if path.is_file()
        }
        self.assertEqual(before, after)
        return report

    def _assert_committed_report_contract(self, report):
        self.assertEqual("jepa-ids-representation-delta-v1", report["format"])
        self.assertTrue(report["diagnostic_only"])
        self.assertFalse(report["gate_changed"])
        self.assertEqual(24, report["summary"]["records_checked"])
        self.assertEqual(216, report["summary"]["comparisons_checked"])
        self.assertIn("torch_config", report["environment"])
        self.assertIn("numpy_config", report["environment"])
        compact = delta.compact_report(report)
        self.assertEqual(report["summary"], compact["summary"])
        self.assertEqual(report["environment"], compact["environment"])
        self.assertLessEqual(len(compact["records"]), len(report["records"]))

    def test_committed_report_is_read_only_and_compact(self):
        # rivet: verifies REQ-013
        # rivet: verifies REQ-027
        # rivet: verifies REQ-008
        report = self._run_committed_report()
        self._assert_committed_report_contract(report)
        drifted = copy.deepcopy(report)
        for key in (
            "saved_to_expected_error_count",
            "recomputed_to_expected_error_count",
            "recomputed_to_saved_error_count",
            "changed_prediction_count",
        ):
            drifted["summary"][key] += 1
        drifted["summary"]["max_abs_score_delta"] = max(
            drifted["summary"]["max_abs_score_delta"], 1e-7
        )
        drifted["records"][0]["max_abs_score_delta"] = 1e-7
        drifted["records"][0]["changed_prediction_count"] += 1
        with mock.patch.object(delta, "build_delta_report", return_value=drifted):
            drifted_report = self._run_committed_report()
        self.assertEqual(drifted["summary"], drifted_report["summary"])
        self._assert_committed_report_contract(drifted_report)
        compact = delta.compact_report(drifted_report)
        self.assertEqual(drifted["records"][0]["arm"], compact["records"][0]["arm"])
        self.assertEqual(1e-7, compact["records"][0]["max_abs_score_delta"])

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
        check = (ROOT / "scripts" / "check.sh").read_text()
        self.assertIn("workflow_dispatch:", workflow)
        self.assertIn("tools/representation_delta.py", workflow)
        self.assertIn("representation-delta.json", workflow)
        check_lines = check.splitlines()
        diagnostic_index = next(
            index for index, line in enumerate(check_lines)
            if "tools/representation_delta.py" in line
        )
        audit_index = next(
            index for index, line in enumerate(check_lines)
            if "-m jepa_ids representation-audit" in line and "--check" in line
        )
        self.assertLess(diagnostic_index, audit_index)
        diagnostic_step = workflow.index("name: Collect representation delta diagnostic")
        check_step = workflow.index("name: Run config, tests, and Rivet oracles")
        evidence_step = workflow.index("name: Verify committed measured evidence")
        self.assertLess(diagnostic_step, check_step)
        self.assertLess(check_step, evidence_step)


if __name__ == "__main__":
    unittest.main()
