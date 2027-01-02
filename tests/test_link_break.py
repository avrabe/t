"""The link-break fixture and its validity checks (issue #33)."""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from jepa_ids import data, pattern, pattern_check
from jepa_ids.config import load_config, validate_config
from jepa_ids.errors import GateError

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "link-break.json"
GOOD = {
    "seed": 1, "best": 0.96, "equal_labels": False,
    "roc": {"supervised_mlp": 0.95, "last_event_mlp": 0.5, "shuffled_past_mlp": 0.88, "one_value_threshold": 0.5},
    "pr": {"supervised_mlp": 0.9, "one_value_threshold": 0.2, "answer_canary_mlp": 1.0},
}


def small_config(**model):
    config = load_config(CONFIG)
    config["data"].update(train_sequences=3000, validation_sequences=400, calibration_sequences=400, test_sequences=1000)
    config["model"].update({"baseline_epochs": 10, **model})
    config["seeds"] = [42]
    return config


class LinkBreakTests(unittest.TestCase):
    def check(self, config):
        printed = io.StringIO()
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(printed):
            code = pattern_check.run_pattern_check(config, ROOT, temporary)
        return code, [line for line in printed.getvalue().splitlines() if line.startswith("INVALID")]

    def test_the_config_keeps_to_the_rules_of_issue_33(self):
        config = load_config(CONFIG)
        sizes = [config["data"][f"{name}_sequences"] for name in ("train", "validation", "calibration", "test")]
        self.assertEqual([16000, 2000, 2000, 4000], sizes)
        self.assertEqual(0.2, config["data"]["attack_share"])
        self.assertEqual([42, 43, 44, 45, 46], config["seeds"])
        model = config["model"]
        self.assertEqual((64, 0.003, 128, 40, None), tuple(model[key] for key in (
            "hidden_dim", "learning_rate", "batch_size", "baseline_epochs", "plateau_patience")))
        self.assertEqual(pattern_check.ARMS, config["arms"])

    def test_an_attack_changes_only_the_link(self):
        settings = {"link": 0.85, "attack_share": 0.5, "sequence_length": 4, "features": 4}
        x, y = pattern.link_break_windows(np.random.default_rng(0), 200_000, settings)
        linked = {}
        for label in (0, 1):
            last, before = x[y == label, -1], x[y == label, -2]
            np.testing.assert_allclose(np.cov(last, rowvar=False), np.eye(4), atol=0.02)
            np.testing.assert_allclose(last.mean(axis=0), 0, atol=0.02)
            linked[label] = np.mean(last * np.roll(before, 1, axis=1))
        self.assertAlmostEqual(0.85, linked[0], delta=0.01)
        self.assertAlmostEqual(0.0, linked[1], delta=0.01)

    def test_labels_are_drawn_per_split_and_per_seed(self):
        config = small_config()
        splits = data.load_dataset(config, ROOT).splits
        self.assertFalse(np.array_equal(splits["validation"].y, splits["calibration"].y))
        other = data.load_dataset({**config, "seed": 43}, ROOT).splits
        self.assertFalse(np.array_equal(splits["test"].y, other["test"].y))

    def test_views_show_what_they_say(self):
        dataset = data.load_dataset(small_config(), ROOT)
        full = dataset.splits["test"]
        views = {arm: pattern.arm_view(arm, dataset).splits["test"].x for arm in pattern_check.ARMS}
        self.assertIs(full.x, views["supervised_mlp"])
        np.testing.assert_array_equal(full.x[:, -1:], views["last_event_mlp"])
        np.testing.assert_array_equal(full.y, views["answer_canary_mlp"][:, 0, -1])
        shuffled = views["shuffled_past_mlp"]
        np.testing.assert_array_equal(full.x[:, -1], shuffled[:, -1])
        np.testing.assert_array_equal(np.sort(full.x[:, :-1], axis=1), np.sort(shuffled[:, :-1], axis=1))
        moved = np.mean(np.any(full.x[:, -2] != shuffled[:, -2], axis=1))
        self.assertAlmostEqual(2 / 3, moved, delta=0.06)

    def test_each_rule_can_fail(self):
        self.assertEqual(([], []), pattern_check.judge([GOOD]))
        faults = [
            ("roc", "last_event_mlp", 0.55, "rule 1"), ("roc", "last_event_mlp", 0.45, "rule 1"),
            ("roc", "supervised_mlp", 0.79, "rule 2"), ("pr", "supervised_mlp", 0.49, "rule 2"),
            ("roc", "shuffled_past_mlp", 0.91, "rule 3"),
            ("best", None, 0.89, "rule 4"), ("best", None, 0.995, "rule 4"),
            ("roc", "one_value_threshold", 0.55, "rule 5"),
            ("equal_labels", None, True, "rule 6"),
            ("pr", "one_value_threshold", 0.9, "one-value"),
            ("pr", "answer_canary_mlp", 0.98, "canary"),
        ]
        for field, arm, value, expected in faults:
            with self.subTest(field=field, arm=arm, value=value):
                run = copy.deepcopy(GOOD)
                if arm:
                    run[field][arm] = value
                else:
                    run[field] = value
                self.assertTrue(any(expected in line for part in pattern_check.judge([run]) for line in part))
        drift = copy.deepcopy(GOOD)
        drift["roc"]["last_event_mlp"] = 0.53
        self.assertEqual(([], ["mean over the seeds: rule 1 last event near chance"]), pattern_check.judge([drift]))

    def test_a_run_marks_itself_invalid(self):
        self.assertEqual([], self.check(small_config())[1])
        with self.subTest("a shift in one value and a model that hardly trains"):
            original = data.link_break_windows

            def shifted(rng, count, settings):
                x, y = original(rng, count, settings)
                x[y == 1, -1, 1] += 3.0
                return x, y

            with mock.patch.object(data, "link_break_windows", shifted):
                code, invalid = self.check(small_config(baseline_epochs=1, learning_rate=1e-7))
                self.assertEqual(2, code)
                self.assertIn("INVALID seed 42: supervised_mlp isn't above the one-value threshold", invalid)
        with self.subTest("a canary that gets no answer"):
            original_view = pattern._view

            def blind(arm, split, seed):
                view = original_view(arm, split, seed)
                if arm == "answer_canary_mlp":
                    view.x[:, :, -1] = 0
                return view

            with mock.patch.object(pattern, "_view", blind):
                self.assertEqual((2, ["INVALID seed 42: the canary doesn't use the answer"]), self.check(small_config()))

    def test_the_new_arms_need_the_fixture(self):
        config = json.loads(json.dumps(load_config(CONFIG)))
        validate_config(config)
        for key, value in (("fixture", None), ("fixture", "other"), ("link", 1.0), ("sequence_length", 2)):
            with self.subTest(key=key, value=value), self.assertRaises(GateError):
                validate_config({**config, "data": {**config["data"], key: value}})


if __name__ == "__main__":
    unittest.main()
