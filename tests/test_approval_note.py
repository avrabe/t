"""An approval note is written by a person; nothing fills it in (issue #19)."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from jepa_ids.audit import audit_reference_file
from jepa_ids.config import load_config
from jepa_ids.data import load_dataset
from jepa_ids.errors import GateError

ROOT = Path(__file__).resolve().parents[1]


class ApprovalNoteTests(unittest.TestCase):
    def test_scripts_stop_without_an_approval_note(self):
        # rivet: verifies REQ-016
        with tempfile.TemporaryDirectory() as temporary:
            for script in ("reference-smoke.sh", "audit-reference.sh"):
                for note in (None, "", "  "):
                    environment = {**os.environ, "JEPA_IDS_APPROVE_REAL_DATA": "1", "JEPA_IDS_PYTHON": "/usr/bin/false", "TMPDIR": temporary}
                    environment.pop("JEPA_IDS_APPROVAL_NOTE", None)
                    if note is not None:
                        environment["JEPA_IDS_APPROVAL_NOTE"] = note
                    result = subprocess.run(["bash", ROOT / "scripts" / script, "unused"], env=environment, cwd=temporary, capture_output=True, text=True)
                    self.assertEqual(2, result.returncode, f"{script} {note!r}")
                    self.assertIn("JEPA_IDS_APPROVAL_NOTE", result.stderr)

    def test_python_refuses_an_empty_note(self):
        # rivet: verifies REQ-016
        config = load_config(ROOT / "configs" / "reference-smoke.json")
        for note in ("", "  "):
            with self.assertRaisesRegex(GateError, "approval-note"):
                load_dataset(config, ROOT, "missing.csv", approve_real_data=True, approval_note=note)
            with self.assertRaisesRegex(GateError, "approval-note"):
                audit_reference_file(ROOT / config["data"]["manifest_path"], "missing.csv", True, note)


if __name__ == "__main__":
    unittest.main()
