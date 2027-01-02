"""The hash of every committed run manifest is also kept outside the run folder (issue #19).

A changed run then shows up in two places. Whoever can change this repository can change both,
but not without both showing in the diff. Standard library only.
"""

import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = "references/run-manifests.sha256"


def problems(root):
    lines = [line.split("  ", 1) for line in (root / PINS).read_text().splitlines()]
    pins = {path: digest for digest, path in lines}
    runs = {path.relative_to(root).as_posix(): path for path in (root / "evidence").rglob("run-manifest.json")}
    found = [f"run without a pin: {path}" for path in runs.keys() - pins.keys()]
    found += [f"pin without a run: {path}" for path in pins.keys() - runs.keys()]
    found += [
        f"changed: {path}" for path in runs.keys() & pins.keys()
        if hashlib.sha256(runs[path].read_bytes()).hexdigest() != pins[path]
    ]
    if len(pins) != len(lines):
        found.append("the same run is pinned twice")
    return sorted(found)


class RunManifestPinTests(unittest.TestCase):
    def test_every_committed_run_matches_its_pin(self):
        # rivet: verifies REQ-008
        self.assertEqual([], problems(ROOT), f"if a run was added or removed on purpose, change {PINS} with it")
        self.assertTrue((ROOT / PINS).read_text())

    def test_each_problem_is_found(self):
        run = "evidence/synthetic-smoke/run-manifest.json"
        pin = next(line for line in (ROOT / PINS).read_text().splitlines() if line.endswith(run))
        for expected, manifest, text in (
            ([], True, pin),
            ([f"changed: {run}"], b"{}", pin),
            ([f"run without a pin: {run}"], True, ""),
            ([f"pin without a run: {run}"], False, pin),
            (["the same run is pinned twice"], True, f"{pin}\n{pin}"),
        ):
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                for path in (run, PINS):
                    (root / path).parent.mkdir(parents=True)
                (root / PINS).write_text(text)
                if manifest:
                    shutil.copy2(ROOT / run, root / run)
                if isinstance(manifest, bytes):
                    (root / run).write_bytes(manifest)
                self.assertEqual(expected, problems(root))


if __name__ == "__main__":
    unittest.main()
