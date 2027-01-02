"""CI goes red when a model stops learning (issue #13). Standard library only."""

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "learning-check.sh"
GOOD = {"supervised_linear": 1.0, "supervised_mlp": 1.0, "supervised_temporal": 1.0, "random_temporal": 0.54}


class LearningCheckTests(unittest.TestCase):
    def check(self, folder):
        return subprocess.run(
            ["bash", str(SCRIPT), str(folder)], env={**os.environ, "JEPA_IDS_PYTHON": sys.executable},
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )

    def test_committed_run_passes(self):
        # rivet: verifies REQ-020
        result = self.check(ROOT / "evidence" / "synthetic-comparison")
        self.assertEqual(0, result.returncode, result.stdout)
        self.assertEqual(4, len(re.findall("^ok ", result.stdout, re.MULTILINE)))

    def test_wrong_or_missing_results_are_red(self):
        cases = [({}, 0), ({"random_temporal": 0.75}, 1), ({"temporal_jepa": 0.1}, 0)]
        for arm in GOOD:
            cases += [({arm: None}, 2), ({arm: math.nan}, 2)]
            if arm != "random_temporal":
                cases.append(({arm: 0.7499}, 1))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metrics.json"
            for change, code in cases:
                with self.subTest(change=change):
                    path.write_text(json.dumps({"records": [
                        {"arm": arm, "seed": 42, "test": {"pr_auc_average_precision": value}}
                        for arm, value in {**GOOD, **change}.items() if value is not None
                    ]}))
                    result = self.check(temporary)
                    self.assertEqual(code, result.returncode, result.stdout)
            for content in ("", "[]", '{"records": [1]}'):
                path.write_text(content)
                self.assertEqual(2, self.check(temporary).returncode, content)
            path.unlink()
            self.assertEqual(2, self.check(temporary).returncode)

    def test_ci_checks_the_freshly_trained_models(self):
        workflow = (ROOT / ".github" / "workflows" / "verify.yml").read_text()
        steps = re.split(r"\n      - ", workflow)
        train = next(i for i, step in enumerate(steps) if "train --config configs/comparison.json" in step)
        self.assertIn("id: comparison", steps[train])
        self.assertIn('evaluate --run-dir "$RUNNER_TEMP/synthetic-comparison"', steps[train])
        self.assertIn("if: ${{ !cancelled() && steps.comparison.outcome == 'success' }}", steps[train + 1])
        self.assertIn('scripts/learning-check.sh "$RUNNER_TEMP/synthetic-comparison"', steps[train + 1])


if __name__ == "__main__":
    unittest.main()
