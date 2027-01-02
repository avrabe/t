import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class RepoBasicsTests(unittest.TestCase):
    def ignored(self, path):
        return subprocess.run(
            ["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT
        ).returncode == 0

    def test_data_and_run_output_are_ignored_but_evidence_is_not(self):
        for path in (
            "scratch/a.pcap", "scratch/a.pcapng", "scratch/a.parquet", "scratch/a.npz",
            "jepa-ids-smoke-output/metrics.json",
            "jepa-ids-representation-controls-output/metrics.json",
            "jepa-ids-reference-work/a.json", "jepa-ids-reference-audit.json",
        ):
            self.assertTrue(self.ignored(path), path)
        for path in ("evidence/new-run/predictions.csv", "evidence/new-run/a.npz", "src/jepa_ids/new.py"):
            self.assertFalse(self.ignored(path), path)

    def test_licence_field_matches_licence_file(self):
        self.assertIn('license = "Apache-2.0"', (ROOT / "pyproject.toml").read_text())
        self.assertIn("Apache License", (ROOT / "LICENSE").read_text())

    def test_readme_links_exist_and_it_stays_short(self):
        readme = (ROOT / "README.md").read_text()
        for target in re.findall(r"\]\(([^)]+)\)", readme):
            if not target.startswith("https://"):
                self.assertTrue((ROOT / target).is_file(), target)
        self.assertLessEqual(len(readme.split()), 400)


if __name__ == "__main__":
    unittest.main()
