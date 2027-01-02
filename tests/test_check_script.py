"""One red check must not hide the result of another (issue #32).

The real scripts/check.sh runs here with a stand-in for Python and Rivet that
records each call and fails on request. Standard library only.
"""

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = ["config", "tests", "evidence", "audit", "compare", "rivet"]
STAND_IN = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$CALLS"
[[ -z "$FAIL_ON" || "$*" != *"$FAIL_ON"* ]]
"""


class CheckScriptTests(unittest.TestCase):
    def run_check(self, fail_on="", parts=()):
        with tempfile.TemporaryDirectory() as temporary:
            tool = Path(temporary) / "tool"
            tool.write_text(STAND_IN)
            tool.chmod(0o755)
            calls = Path(temporary) / "calls"
            calls.touch()
            environment = {
                **os.environ,
                "JEPA_IDS_PYTHON": str(tool),
                "RIVET": str(tool),
                "CALLS": str(calls),
                "FAIL_ON": fail_on,
                "TMPDIR": temporary,
            }
            result = subprocess.run(
                ["bash", str(ROOT / "scripts" / "check.sh"), *parts],
                env=environment, text=True, capture_output=True, check=False,
            )
            # The temporary path differs per run.
            return result, calls.read_text().replace(temporary, "TMP").splitlines()

    def results(self, result):
        return re.findall(r"^check\.sh (\w+): (PASS|FAIL)$", result.stdout, re.MULTILINE)

    def test_green_run_reports_every_part(self):
        result, calls = self.run_check()
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual([(part, "PASS") for part in PARTS], self.results(result))
        self.assertEqual(18, len(calls))

    def test_each_red_part_is_named_and_hides_nothing(self):
        _, all_calls = self.run_check()
        planted = {
            "config": "configs/smoke.json",
            "tests": "unittest",
            "evidence": "evaluate --run-dir evidence/synthetic-smoke",
            "audit": "representation-audit",
            "compare": "jepa_ids compare",
            "rivet": "validate",
        }
        self.assertEqual(PARTS, list(planted))
        for red, fail_on in planted.items():
            with self.subTest(part=red):
                result, calls = self.run_check(fail_on)
                self.assertEqual(1, result.returncode)
                expected = [(part, "FAIL" if part == red else "PASS") for part in PARTS]
                self.assertEqual(expected, self.results(result))
                self.assertEqual(all_calls, calls)

    def test_selected_parts_only(self):
        result, calls = self.run_check("representation-audit", ["audit", "compare"])
        self.assertEqual(1, result.returncode)
        self.assertEqual([("audit", "FAIL"), ("compare", "PASS")], self.results(result))
        self.assertEqual(3, len(calls))
        result, calls = self.run_check(parts=["audit", "no-such-part"])
        self.assertEqual(2, result.returncode)
        self.assertEqual([], calls)

    def test_workflow_runs_every_part_and_no_check_waits_for_another(self):
        workflow = (ROOT / ".github" / "workflows" / "verify.yml").read_text()
        self.assertNotIn("continue-on-error", workflow)
        setup, checks = workflow.split("      - name: Check configs\n")
        self.assertIn("        id: python\n", setup)
        steps = ("      - name: Check configs\n" + checks).split("      - name: ")[1:]
        self.assertEqual(16, len(steps))
        for step in steps:
            self.assertRegex(step, r"\n        if: \$\{\{ !cancelled\(\)", step.splitlines()[0])
        for part in PARTS:
            self.assertRegex(checks if part != "config" else workflow, rf"scripts/check\.sh {part}\n")


if __name__ == "__main__":
    unittest.main()
