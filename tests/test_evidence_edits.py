"""`evaluate` must notice a saved run that was edited and made consistent again (issue #19)."""

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from jepa_ids.config import sha256_file
from jepa_ids.errors import GateError
from jepa_ids.evidence import verify_run
from jepa_ids.metrics import classification_metrics, family_classification_metrics

ROOT = Path(__file__).resolve().parents[1]


def wrongly_scored(row):
    return row["split"] == "test" and (row["predicted"] == "True") != (row["label"] == "1")


class EvidenceEditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run_dir = Path(temporary.name) / "run"

    def read(self, name):
        return json.loads((self.run_dir / name).read_text())

    def write(self, name, value):
        (self.run_dir / name).write_text(json.dumps(value))

    def edit(self, name, change, keep_arm=lambda arm: True):
        """Copy a committed run, change its rows, then recompute metrics and hashes as a forger would."""
        shutil.rmtree(self.run_dir, ignore_errors=True)
        shutil.copytree(ROOT / "evidence" / name, self.run_dir)
        with (self.run_dir / "predictions.csv").open(newline="") as handle:
            rows = [row for row in map(change, csv.DictReader(handle)) if row and keep_arm(row["arm"])]
        with (self.run_dir / "predictions.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        metrics, manifest = self.read("metrics.json"), self.read("run-manifest.json")
        metrics["records"] = [record for record in metrics["records"] if keep_arm(record["arm"])]
        for record in metrics["records"]:
            test = [row for row in rows if (row["arm"], row["seed"], row["split"]) == (record["arm"], str(record["seed"]), "test")]
            labels, scores = [int(row["label"]) for row in test], [float(row["score"]) for row in test]
            threshold = record["threshold_selection"]["threshold"]
            record["test"].update(classification_metrics(labels, scores, threshold))
            if "test_by_family" in record:
                record["test_by_family"] = family_classification_metrics(labels, [row["family"] for row in test], scores, threshold)
        self.write("metrics.json", metrics)
        for artifact in manifest["artifacts"]:
            path = self.run_dir / artifact
            manifest["artifacts"][artifact] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
        self.write("run-manifest.json", manifest)

    def assert_red(self, pattern):
        with self.assertRaisesRegex(GateError, pattern):
            verify_run(self.run_dir)

    def test_the_forger_alone_changes_nothing(self):
        for name in ("synthetic-comparison", "reference-smoke"):
            self.edit(name, lambda row: row)
            self.assertEqual("PASS", verify_run(self.run_dir)["result"])

    def test_removed_bad_rows_are_noticed(self):
        for name in ("synthetic-comparison", "reference-smoke"):
            with self.subTest(name):
                self.edit(name, lambda row: None if wrongly_scored(row) else row)
                self.assert_red("rows differ from the split manifest")

    def test_a_changed_label_is_noticed(self):
        self.edit("reference-smoke", lambda row: {**row, "label": "1" if row["predicted"] == "True" else "0"} if wrongly_scored(row) else row)
        self.assert_red("labels differ from the split manifest")

    def test_changed_families_sources_and_event_data_are_noticed(self):
        for name, column, value, pattern in (
            ("reference-smoke", "family", "other", "family counts differ"),
            ("reference-smoke", "source", "other", "source counts differ"),
            ("event-controls", "destination_group", "7", "event metadata differ"),
        ):
            with self.subTest(column):
                self.edit(name, lambda row: {**row, column: value} if wrongly_scored(row) else row)
                self.assert_red(pattern)

    def test_a_removed_arm_is_noticed(self):
        self.edit("synthetic-comparison", lambda row: row, keep_arm=lambda arm: arm != "random_temporal")
        self.assert_red("arms, seeds and splits differ from the config")

    def test_a_changed_decision_is_noticed(self):
        self.edit("reference-smoke", lambda row: {**row, "predicted": "False"})
        self.assert_red("decisions or thresholds")
