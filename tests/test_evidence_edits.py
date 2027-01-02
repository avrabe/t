"""`evaluate` must notice a saved run that was edited and made consistent again (issue #19)."""

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from jepa_ids.config import canonical_json, config_digest, sha256_bytes, sha256_file
from jepa_ids.errors import GateError
from jepa_ids.evidence import compare_runs, verify_run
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

    def edit(self, name, change, keep_arm=lambda arm: True, alter=lambda saved: None):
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
        names = ["config.json", "split-manifest.json", "data-audit.json", *(record["checkpoint"]["path"] for record in metrics["records"])]
        saved = {"metrics.json": metrics, "run-manifest.json": manifest, **{name: self.read(name) for name in names}}
        alter(saved)
        for value in (manifest, metrics, saved["data-audit.json"]):
            value["split_manifest_sha256"] = sha256_bytes(canonical_json(saved["split-manifest.json"]))
        manifest["config_sha256"] = metrics["config_sha256"] = config_digest(saved["config.json"])
        for name in names:
            self.write(name, saved[name])
        for record in metrics["records"]:
            path = self.run_dir / record["checkpoint"]["path"]
            record["checkpoint"].update(sha256=sha256_file(path), bytes=path.stat().st_size)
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
            self.assertIn(verify_run(self.run_dir)["result"], ("PASS", "PARTIAL"))

    def test_removed_bad_rows_are_noticed(self):
        # rivet: verifies REQ-015
        for name in ("synthetic-comparison", "reference-smoke"):
            with self.subTest(name):
                self.edit(name, lambda row: None if wrongly_scored(row) else row)
                self.assert_red("rows differ from the split manifest")

    def test_a_changed_label_is_noticed(self):
        # rivet: verifies REQ-015
        self.edit("reference-smoke", lambda row: {**row, "label": "1" if row["predicted"] == "True" else "0"} if wrongly_scored(row) else row)
        self.assert_red("labels differ from the split manifest")

    def test_changed_families_sources_and_event_data_are_noticed(self):
        # rivet: verifies REQ-015
        for name, column, value, pattern in (
            ("reference-smoke", "family", "other", "family counts differ"),
            ("reference-smoke", "source", "other", "source counts differ"),
            ("event-controls", "destination_group", "7", "event metadata differ"),
        ):
            with self.subTest(column):
                self.edit(name, lambda row: {**row, column: value} if wrongly_scored(row) else row)
                self.assert_red(pattern)

    def test_a_removed_arm_is_noticed(self):
        # rivet: verifies REQ-015
        self.edit("synthetic-comparison", lambda row: row, keep_arm=lambda arm: arm != "random_temporal")
        self.assert_red("arms, seeds and splits differ from the config")

    def test_a_changed_decision_is_noticed(self):
        # rivet: verifies REQ-015
        self.edit("reference-smoke", lambda row: {**row, "predicted": "False"})
        self.assert_red("decisions or thresholds")

    def test_better_scores_are_noticed(self):
        # rivet: verifies REQ-015
        improve = lambda row: {**row, "score": row["label"], "predicted": str(row["label"] == "1")} if wrongly_scored(row) else row
        self.edit("synthetic-comparison", improve)
        self.assert_red("saved scores differ from the checkpoint")
        self.edit("reference-smoke", improve)  # the limit the docs name
        self.assertEqual("PARTIAL", verify_run(self.run_dir)["result"])

    def test_swapped_families_and_sources_are_noticed(self):
        # rivet: verifies REQ-015
        for column, pair in (("family", ("benign", "synthetic_attack_test")), ("source", ("capture_00", "capture_01"))):
            with self.subTest(column):
                other = dict([pair, pair[::-1]])
                self.edit("p0-controls", lambda row: {**row, column: other.get(row[column], row[column])} if row["split"] == "test" else row)
                self.assert_red(f"{column} differs from the data made again")

    def test_other_data_hashes_are_noticed(self):
        # rivet: verifies REQ-015
        self.edit("synthetic-comparison", lambda row: row, alter=lambda saved: saved["split-manifest.json"]["test"]["features"].update(sha256="0" * 64))
        self.assert_red("can't be made again from the config")

    def test_another_device_cannot_switch_the_scoring_off_unseen(self):
        # rivet: verifies REQ-015
        def device(saved, files):
            for name in files:
                saved[name]["hardware"]["device"] = "mps"

        self.edit("synthetic-smoke", lambda row: row, alter=lambda saved: device(saved, ["run-manifest.json"]))
        self.assert_red("hardware in the run manifest, metrics and checkpoints differs")
        self.edit("synthetic-smoke", lambda row: row, alter=lambda saved: device(saved, [name for name in saved if "hardware" in saved[name]]))
        result = verify_run(self.run_dir)
        self.assertEqual("PARTIAL", result["result"])
        self.assertIn("made on mps", result["not_checked"])

    def test_another_data_kind_cannot_switch_the_scoring_off(self):
        # rivet: verifies REQ-015
        def kind(saved, value):
            saved["config.json"]["data"].update(kind=value, reference_sha256=saved["run-manifest.json"]["data_sha256"], manifest_path="references/cic-ids2017-smoke.json", reference_path="x.csv")
            counts = saved["run-manifest.json"]["split_counts"]
            saved["data-audit.json"].update(kind=value, window_construction={name: {"sequences_after_cap": count} for name, count in counts.items()})

        for value, pattern in (("other", "data.kind must be"), ("reference", "isn't the pinned reference subset")):
            with self.subTest(value):
                self.edit("synthetic-smoke", lambda row: row, alter=lambda saved: kind(saved, value))
                self.assert_red(pattern)

    def test_only_the_reference_run_is_partly_checked(self):
        # rivet: verifies REQ-015
        names = ("synthetic-smoke", "synthetic-comparison", "reference-smoke", "p0-controls", "event-controls", "representation-controls")
        results = {name: verify_run(ROOT / "evidence" / name) for name in names}
        self.assertEqual(["reference-smoke"], [name for name in names if results[name]["result"] != "PASS"])
        compared = compare_runs([ROOT / "evidence" / name for name in names])
        run = results["reference-smoke"]
        self.assertEqual({run["run_id"]: run["not_checked"]}, compared["partly_checked"])
        self.assertEqual(1, compared["markdown"].count("**Partly checked:** " + run["run_id"]))
