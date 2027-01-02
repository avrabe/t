"""The second JEPA comparison of issue #33: verdict, arms and choice of settings."""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from jepa_ids import few_labels, noise_comparison, noise_verdict
from jepa_ids.errors import GateError
from jepa_ids.metrics import roc_auc

WOBBLE = np.resize([-0.01, 0.01], 20)
STRONG = {"jepa": 0.7, "values": 0.4, "pca_values": 0.3, "values_rule": 0.5, "plain_mlp": 0.3, "linear_rule": 0.57,
          "jepa_constant_past": 0.2, "jepa_shuffled_past": 0.5}
SETTINGS = {strength: {
    "jepa": {"learning_rate": 0.003, "collapse_weight": 3}, "values": {"learning_rate": 0.01, "weight_decay": 0.01},
    "values_rule": {"learning_rate": 0.001, "weight_decay": 0.1}, "pca_values": {"learning_rate": 0.01, "components": 8}, "plain_mlp": {"learning_rate": 0.01, "weight_decay": 0},
} for strength in ("none", "strong")}


def made_up(none=None, roc=None, canary=1.0, causes=0.95, **strong):
    """Two seed sets that pass all three rules, unless told otherwise."""
    strong, none = {**STRONG, **strong}, {"jepa": 0.7, "values": 0.7, **(none or {})}
    roc = {"jepa": 0.85, "values": 0.7, "jepa_constant_past": 0.5, **(roc or {})}
    rows = [{
        "strong": {arm: {"pr": pr + (WOBBLE[index] if arm == "jepa" else 0), "roc": roc.get(arm, 0.5)} for arm, pr in strong.items()},
        "none": {arm: {"pr": pr, "roc": 0.8} for arm, pr in none.items()},
        "validity": {"canary": {"pr": canary}, "true_causes": {"roc": causes}} if index < 3 else {},
    } for index in range(20)]
    return [rows, copy.deepcopy(rows)]


class VerdictTests(unittest.TestCase):
    def check(self, against_values, noise, useful, sets=None, reason=None, **numbers):
        result = noise_verdict.verdict(sets or made_up(**numbers))
        self.assertEqual((against_values, noise, useful), (result["jepa_against_values"], result["noise_is_the_reason"], result["useful"]), result["reasons"])
        self.assertEqual(useful, result["recommendation"].startswith("go on"))
        self.assertEqual(reason is not None, bool(result["reasons"]))
        if reason:
            self.assertTrue(any(reason in line for line in result["reasons"]), result["reasons"])
        return result

    def test_first_rule_better_worse_and_cant_tell(self):
        self.check("better", True, True)
        self.check("worse", False, False, jepa=0.3, jepa_shuffled_past=0.2)
        self.check("can't tell", False, False, jepa=0.44, jepa_shuffled_past=0.2)
        self.check("can't tell", False, False, sets=[made_up()[0], made_up(jepa=0.3)[0]])

    def test_second_rule_noise_isnt_the_reason(self):
        self.check("better", False, True, none={"jepa": 1.0, "values": 0.7})
        self.check("better", False, True, none={"jepa": 0.96, "values": 0.7})
        self.check("better", False, True, sets=[made_up()[0], made_up(none={"jepa": 1.0})[0]])

    def test_third_rule_each_opponent_can_make_it_useless(self):
        for arm in ("pca_values", "values_rule", "plain_mlp", "linear_rule"):
            with self.subTest(arm=arm):
                result = self.check("better", True, False, **{arm: 0.66})
                self.assertEqual([arm], [name for name, good in result["sets"][0]["beats"].items() if not good])
                self.assertEqual("stop using JEPA for this", result["recommendation"])
        self.check("better", True, False, sets=[made_up()[0], made_up(linear_rule=0.66)[0]])

    def test_a_large_but_unsteady_lead_doesnt_count(self):
        sets = made_up()
        for rows in sets:
            for row, sign in zip(rows, WOBBLE * 100):
                row["strong"]["jepa"]["pr"] += 0.75 * sign
        self.check("can't tell", False, False, sets=sets)

    def test_each_kill_test_can_fail(self):
        self.check("can't tell", True, False, reason="near chance", roc={"jepa_constant_past": 0.53})
        self.check("can't tell", True, False, reason="lead below 0.05", jepa_constant_past=0.46)
        self.check("can't tell", True, False, reason="at least 0.05 worse", jepa_shuffled_past=0.66)
        for arm, name in (("jepa_constant_past", "worse in 18"), ("jepa_shuffled_past", "worse in 15")):
            sets = made_up()
            for row in sets[1][:6]:
                row["strong"][arm]["pr"] = 0.72
            self.check("can't tell", True, False, reason=name, sets=sets)

    def test_invalid_no_room_and_too_hard(self):
        self.check("invalid", False, False, reason="canary", canary=0.98)
        self.check("invalid", False, False, reason="true causes", causes=0.79)
        self.check("can't tell", False, False, reason="no room", jepa=0.95, values=0.86, none={"jepa": 0.9})
        self.check("can't tell", True, False, reason="too hard", roc={"jepa": 0.54, "values": 0.54})


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data = noise_comparison.NoisySeed(9, "strong")

    def test_network_arms_have_the_same_size_start_and_training(self):
        seen = []

        def note(network, kind, *rest):
            seen.append((kind, copy.deepcopy(network.state_dict()), rest[-1]))
            return {"at_maximum": False}

        with mock.patch.object(noise_comparison, "pretrain", note), mock.patch.dict(few_labels.LABELLED, max_epochs=1):
            for arm in ("jepa", "values", "pca_values", "jepa_constant_past", "jepa_shuffled_past"):
                network, _, _ = self.data.network(arm, {"learning_rate": 0.01, "components": 8})
                self.assertEqual(13297, sum(value.numel() for value in network.parameters()))
                self.assertEqual({"detector"}, {name.split(".")[0] for name, value in network.named_parameters() if value.requires_grad})
                for name, value in network.state_dict().items():
                    self.assertEqual(not name.startswith("detector"), torch.equal(seen[-1][1][name], value), name)
        self.assertEqual(["hidden", "values", "values", "hidden", "hidden"], [kind for kind, _, _ in seen])
        self.assertEqual({200}, {epochs for _, _, epochs in seen})
        for name, value in seen[0][1].items():
            self.assertTrue(all(torch.equal(value, start[name]) for _, start, _ in seen))

    def test_the_values_rule_has_its_own_setting(self):
        seen = []

        def note(network, kind, windows, validation, seed, rate, collapse_weight, decay, epochs):
            seen.append((kind, rate, decay))
            return {"at_maximum": False}

        with mock.patch.object(noise_comparison, "pretrain", note), mock.patch.dict(few_labels.LABELLED, max_epochs=1), \
                mock.patch.object(noise_comparison, "NOISE", {"none": 0.0}):
            result, _ = noise_comparison.run_seed(9, SETTINGS)
        self.assertEqual([("hidden", 0.003, 0), ("values", 0.01, 0.01), ("values", 0.001, 0.1), ("values", 0.01, 0)], seen)
        self.assertNotIn("epochs", result["none"]["values_rule"])  # no labels

    def test_a_fixed_number_of_epochs_ignores_the_old_rule(self):
        network = few_labels.start_network(5, 24)
        with mock.patch.object(few_labels, "has_settled", lambda losses: True):
            record = few_labels.pretrain(network, "values", self.data.x["train"][:256], self.data.x["validation"][:64], 5, 0.001, None, 0.1, 3)
        self.assertEqual((3, 6), (record["epochs"], record["steps"]))

    def test_a_later_event_cant_change_a_prediction(self):
        network, x = few_labels.start_network(5, 24), self.data.x["test"][:50]
        changed = x.clone()
        changed[:, -1] += 1.0
        torch.testing.assert_close(network.predictions(x), network.predictions(changed), rtol=0, atol=0)

    def test_rules_without_labels(self):
        splits = self.data.data.splits
        linear = noise_comparison.linear_rule(splits["train"].x, splits["test"].x)
        self.assertGreater(roc_auc(splits["test"].y, linear), 0.75)
        mixture = np.random.default_rng(1).normal(size=(24, 24))
        mixed = noise_comparison.linear_rule(splits["train"].x @ mixture, splits["test"].x @ mixture)
        np.testing.assert_allclose(linear, mixed, rtol=1e-3, atol=0.05)
        broken = splits["test"].x.copy()
        broken[:, :-1] = broken[::-1, :-1]
        self.assertAlmostEqual(0.5, roc_auc(splits["test"].y, noise_comparison.linear_rule(splits["train"].x, broken)), delta=0.05)

        class Linear:  # a network that predicts as the linear rule does must score as it does
            def __init__(self, x):
                past = np.column_stack([x[:, :-1].reshape(len(x), -1).astype(np.float64), np.ones(len(x))])
                self.weights = np.linalg.lstsq(past, x[:, -1], rcond=None)[0]

            def predictions(self, x):
                past = np.column_stack([x[:, :-1].numpy().reshape(len(x), -1).astype(np.float64), np.ones(len(x))])
                return torch.from_numpy(past @ self.weights)[:, None]

        same = noise_comparison.network_rule(Linear(splits["train"].x), "values", self.data.x["train"], self.data.x["test"])
        np.testing.assert_allclose(linear, same, rtol=1e-3, atol=0.05)

    def test_reduced_windows_keep_only_the_main_directions(self):
        reduced = noise_comparison.reduce_windows(self.data.x, 4)["train"][:, 0].numpy()
        self.assertEqual(4, np.linalg.matrix_rank(reduced, tol=0.1))
        whole = noise_comparison.reduce_windows(self.data.x, 24)["test"]
        torch.testing.assert_close(whole, self.data.x["test"], rtol=0, atol=1e-4)

    def test_choice_of_settings(self):
        def rows(*quality):
            return [{"setting": {"learning_rate": rate, "collapse_weight": 3}, **({"lost": "ran away"} if pr is None else {"validation_pr": pr})}
                    for rate, pr in zip((0.0003, 0.001, 0.003), quality)]
        seeds = {31: rows(0.1, 0.5, 0.9), 32: rows(0.1, 0.5, None), 33: rows(0.1, 0.5, 0.9)}
        settings, edges = noise_comparison.choose({("strong", "jepa"): seeds})
        self.assertEqual({"strong": {"jepa": {"learning_rate": 0.001, "collapse_weight": 3}}}, settings)
        self.assertEqual([], edges)
        seeds[32] = rows(0.9, 0.1, 0.1)
        seeds[31] = rows(0.9, 0.1, 0.1)
        self.assertEqual(["strong, jepa: learning_rate 0.0003"], noise_comparison.choose({("strong", "jepa"): seeds})[1])
        del seeds[33]
        with self.assertRaises(GateError):
            noise_comparison.choose({("strong", "jepa"): seeds})

    def test_short_development_and_run_end_to_end(self):
        printed = io.StringIO()
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed), \
                mock.patch.object(noise_comparison, "EPOCHS", 1), mock.patch.dict(few_labels.LABELLED, max_epochs=1), \
                mock.patch.object(noise_comparison, "RATES", (0.003,)), mock.patch.object(noise_comparison, "CHECKED_SEEDS", (9,)):
            output = Path(temporary)
            for _ in range(2):
                self.assertEqual(0, noise_comparison.main(["develop", "--output", temporary, "--seeds", "31", "--strengths", "strong", "--arms", "pca_values", "plain_mlp", "values_rule"]))
            self.assertEqual(2, noise_comparison.main(["settings", "--output", temporary]))
            part = json.loads((output / "development-strong-31-pca_values.json").read_text())
            few_labels.run([9, 9], SETTINGS, output, noise_comparison.run_seed)
            result = json.loads((output / "seed-9.json").read_text())
            self.assertEqual(2, noise_comparison.main(["verdict", "--output", temporary]))
        self.assertEqual([4, 8, 16], [row["setting"]["components"] for row in part["rows"]])
        arms = {"jepa", "values", "pca_values", "plain_mlp", "jepa_rule", "values_rule", "linear_rule", "best_possible"}
        self.assertEqual(arms, set(result["none"]))
        self.assertEqual(arms | {"jepa_constant_past", "jepa_shuffled_past"}, set(result["strong"]))
        self.assertEqual({"canary", "true_causes"}, set(result["validity"]))
        self.assertEqual(result["none"]["best_possible"], result["strong"]["best_possible"])
        self.assertRegex(printed.getvalue(), r"^strong 31 pca_values: finished in \d+ s\nstrong 31 plain_mlp: finished in \d+ s\nstrong 31 values_rule: finished in \d+ s\nerror: .*isn't complete\n"
                                             r"seed 9: finished in \d+ s\nseed 9: already finished\nerror: the seed sets aren't complete\n$")


if __name__ == "__main__":
    unittest.main()
