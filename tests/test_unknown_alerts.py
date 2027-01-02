"""A detector that can't judge is "unknown", not "no alert" (issue #14, offline part)."""

import json
import tempfile
import unittest
from pathlib import Path

from jepa_ids.config import load_config
from jepa_ids.errors import GateError
from jepa_ids.evidence import compare_runs, verify_run
from jepa_ids.metrics import alert_report
from jepa_ids.runner import run_training

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "evidence" / "event-controls"


def rows(scores, arm="a", threshold=0.9, split="test"):
    return [{"arm": arm, "seed": 1, "split": split, "score": score, "threshold": threshold} for score in scores]


class UnknownAlertsTests(unittest.TestCase):
    def report(self, scores, **options):
        return alert_report(rows(scores, **options), [("a", 1)])["a seed 1"]

    def test_a_constant_score_is_unknown_on_either_side_of_the_threshold(self):
        for score in (0.5, 0.95):
            self.assertEqual({"scored": 3, "alerts": "unknown", "reason": "every row got the same score"}, self.report([score] * 3))

    def test_an_empty_input_is_unknown(self):
        expected = {"scored": 0, "alerts": "unknown", "reason": "no row was scored"}
        self.assertEqual(expected, self.report([]))
        self.assertEqual(expected, self.report([0.1, 0.95], split="validation"))

    def test_a_score_that_is_no_number_is_unknown(self):
        self.assertEqual("unknown", self.report([0.1, float("nan"), 0.95])["alerts"])

    def test_a_working_detector_on_quiet_traffic_is_not_unknown(self):
        self.assertEqual({"scored": 4, "alerts": 0}, self.report([0.1, 0.2, 0.15, 0.3]))
        self.assertEqual({"scored": 3, "alerts": 2}, self.report([0.1, 0.9, 0.95]))

    def test_evaluate_and_compare_say_unknown_for_committed_evidence(self):
        # rivet: verifies REQ-015
        alerts = verify_run(EVENTS)["alerts"]
        unknown = {name for name, value in alerts.items() if value["alerts"] == "unknown"}
        self.assertEqual({f"frequency_control seed {seed}" for seed in (42, 43, 44)}, unknown)
        self.assertEqual(18, len(alerts))
        table = [line for line in compare_runs([EVENTS])["markdown"].splitlines() if line.startswith("| ea8f")]
        self.assertEqual(unknown, {"{} seed {}".format(*line.split(" | ")[2:4]) for line in table if line.endswith("| unknown | unknown |")})

    def test_a_new_run_says_it_and_evaluate_checks_it(self):
        # rivet: verifies REQ-015
        config = load_config(ROOT / "configs" / "event-controls.json")
        config.update(device="cpu", seeds=[42], arms=["frequency_control", "quantile_control"])
        with tempfile.TemporaryDirectory() as temporary:
            run_training(config, ROOT, temporary)
            path = Path(temporary) / "metrics.json"
            metrics = json.loads(path.read_text())
            self.assertEqual("unknown", metrics["alerts"]["frequency_control seed 42"]["alerts"])
            self.assertIsInstance(metrics["alerts"]["quantile_control seed 42"]["alerts"], int)
            page = (Path(temporary) / "comparison.md").read_text()
            self.assertRegex(page, r"\| frequency_control \| 42 \| [0-9.]+ \| unknown \| unknown \|")
            self.assertNotRegex(page, r"\| quantile_control .*unknown")
            metrics["alerts"]["frequency_control seed 42"] = {"scored": 32, "alerts": 0}
            path.write_text(json.dumps(metrics))
            with self.assertRaisesRegex(GateError, "saved alerts differ"):
                verify_run(temporary)


if __name__ == "__main__":
    unittest.main()
