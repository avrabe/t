"""The few-labels comparison of issue #33: network, training and verdict."""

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

from jepa_ids import few_labels, few_labels_verdict
from jepa_ids.errors import GateError

SETTINGS = {"label_learning_rate": 0.003, "values_learning_rate": 0.003, "collapse_weight": 0.1}
NOISE = np.resize([-0.01, 0.01], 20)


def made_up(pr=None, roc=0.5, full_roc=0.95, canary=1.0, at_maximum=(), pretraining=()):
    """Two seed sets. JEPA leads by 0.2, and both kill tests pass, unless told otherwise."""
    level = {"jepa": 0.7, "labels_only": 0.5, "jepa_constant_past": 0.2, "jepa_shuffled_past": 0.6, **(pr or {})}
    rows = []
    for index in range(20):
        labels = {arm: {"pr": value + (NOISE[index] if arm == "jepa" else 0), "roc": roc, "at_maximum": (arm, index) in at_maximum}
                  for arm, value in level.items()}
        rows.append({
            "labels": {"300": labels},
            "pretraining": {"jepa": {"at_maximum": index in pretraining}},
            "full": {"labels_only": {"roc": full_roc}, "answer_canary_mlp": {"pr": canary}} if index < 3 else {},
        })
    return [rows, copy.deepcopy(rows)]


class VerdictTests(unittest.TestCase):
    def check(self, expected, reason=None, sets=None, **numbers):
        result = few_labels_verdict.verdict(sets or made_up(**numbers))
        self.assertEqual(expected, result["verdict"], result["reasons"])
        if reason:
            self.assertTrue(any(reason in line for line in result["reasons"]), result["reasons"])
        else:
            self.assertEqual([], result["reasons"])

    def test_better_worse_and_cant_tell(self):
        self.check("better")
        self.check("worse", pr={"jepa": 0.3})
        self.check("can't tell", "no difference that counts", pr={"jepa": 0.51})
        self.check("can't tell", pr={"jepa": 0.549})
        noisy = made_up(pr={"jepa": 0.56, "jepa_shuffled_past": 0.4})
        for rows in noisy:
            for row, sign in zip(rows, NOISE * 100):
                row["labels"]["300"]["jepa"]["pr"] += 0.3 * sign
        self.check("can't tell", sets=noisy)

    def test_both_seed_sets_must_agree(self):
        self.check("can't tell", sets=[made_up()[0], made_up(pr={"jepa": 0.3})[0]])

    def test_each_kill_test_can_fail(self):
        self.check("can't tell", "near chance", roc=0.53)
        self.check("can't tell", "near chance", roc=0.47)
        self.check("can't tell", "lead below 0.05", pr={"jepa_constant_past": 0.56})
        self.check("can't tell", "at least 0.05 worse", pr={"jepa_shuffled_past": 0.66})
        for arm, name in (("jepa_constant_past", "worse in 18"), ("jepa_shuffled_past", "worse in 15")):
            sets = made_up()
            for row in sets[1][:6]:
                row["labels"]["300"][arm]["pr"] = 0.72
            self.check("can't tell", name, sets=sets)

    def test_a_failed_kill_test_doesnt_change_worse(self):
        self.check("worse", pr={"jepa": 0.3, "jepa_shuffled_past": 0.3})

    def test_unsettled_training_no_room_and_invalid_runs(self):
        self.check("better", at_maximum={("jepa", 0)}, pretraining=(1,))
        self.check("can't tell", "jepa reached a maximum in 3", at_maximum={("jepa", 0)}, pretraining=(1, 2))
        self.check("can't tell", "labels_only reached", at_maximum={("labels_only", i) for i in range(3)})
        self.check("can't tell", "no room", pr={"jepa": 0.95, "labels_only": 0.86})
        self.check("invalid", "ROC-AUC 0.80", full_roc=0.79)
        self.check("invalid", "canary", canary=0.98)


class NetworkTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.x = torch.randn(64, 4, 4, generator=torch.Generator().manual_seed(1))

    def test_a_later_event_cant_change_a_prediction(self):
        network = few_labels.start_network(5)
        before = network.predictions(self.x)
        for event in range(4):
            changed = self.x.clone()
            changed[:, event] += 1.0
            moved = (network.predictions(changed) != before).flatten(2).any(dim=2).any(dim=0).tolist()
            # Predictions 0, 1, 2 are for events 1, 2, 3.
            self.assertEqual([target > event for target in (1, 2, 3)], moved)

    def test_the_network_scores_with_its_last_prediction(self):
        network = few_labels.start_network(5)
        seen = {}
        network.detector.register_forward_pre_hook(lambda _, inputs: seen.update(value=inputs[0]))
        network(self.x)
        torch.testing.assert_close(network.predictions(self.x)[:, -1], seen["value"][:, :4])

    def test_the_jepa_target_gets_no_gradient(self):
        network = few_labels.start_network(5)
        target = copy.deepcopy(network.encoder)  # gradients allowed here, so only the loss can stop them
        few_labels.pretext_loss(network, target, self.x, 0.1).backward()
        self.assertTrue(all(value.grad is None for value in target.parameters()))
        for part in (network.encoder, network.predictor):
            self.assertTrue(all(value.grad.abs().sum() > 0 for value in part.parameters()))

    def test_every_network_arm_has_the_same_size_and_start(self):
        kept = []
        with mock.patch.object(few_labels, "pretrain", lambda network, *_: kept.append(network) or {}):
            data = few_labels.Seed(7, SETTINGS)
            starts = [data.prepared(arm)[0] for arm in few_labels.NETWORK_ARMS]
        self.assertEqual(5, len(kept))
        for network in starts:
            self.assertEqual(2377, sum(value.numel() for value in network.parameters()))
            for name, value in network.state_dict().items():
                self.assertTrue(torch.equal(starts[0].state_dict()[name], value))
        other = few_labels.start_network(8).state_dict()
        self.assertFalse(torch.equal(starts[0].state_dict()["encoder.0.weight"], other["encoder.0.weight"]))

    def test_stopping_rules(self):
        self.assertFalse(few_labels.has_settled([1.0] * 19))
        self.assertTrue(few_labels.has_settled([1.0] * 20))
        self.assertTrue(few_labels.has_settled([1.0] * 10 + [1.009] * 10))
        self.assertFalse(few_labels.has_settled([1.0] * 10 + [0.98] * 10))
        # Labels without any link to the windows: the held-back loss soon stops falling.
        labels = (torch.arange(64) % 7 < 3).float()
        network = few_labels.start_network(5)
        record = few_labels.train_with_labels(network, self.x, labels, 5, 0.01)
        self.assertFalse(record["at_maximum"])
        self.assertEqual(record["best_epoch"] + 50, record["epochs"])
        held = torch.arange(64) % 5 == 4
        with torch.no_grad():
            loss = torch.nn.functional.binary_cross_entropy_with_logits(network(self.x[held]), labels[held])
        self.assertAlmostEqual(min(record["loss"]), float(loss), places=6)

    def test_development_keeps_the_best_finished_value(self):
        quality = {0.001: 0.3, 0.003: 0.4, 0.01: 0.6, 0.03: 0.5, 0.1: 0.9}

        class FakeSeed:
            y = {"validation": np.array([0, 1])}

            def __init__(self, seed, settings):
                self.seed, self.rate = seed, settings.get("label_learning_rate")

            def prepared(self, arm):
                return None, None

            def windows(self, kind):
                return {"validation": None}

            def fit(self, arm, start, x, count):
                if self.rate == 0.1 and self.seed == 32:
                    raise few_labels.LossNotFinite("ran away")
                return quality[self.rate], {"epochs": 1, "at_maximum": False}

        with mock.patch.object(few_labels, "Seed", FakeSeed), mock.patch.object(few_labels, "scores", lambda model, x: model), \
                mock.patch.object(few_labels, "average_precision", lambda y, score: score), contextlib.redirect_stdout(io.StringIO()):
            result = few_labels.develop()
        self.assertEqual(0.01, result["settings"]["label_learning_rate"])
        self.assertEqual("ran away", result["tried"]["label_learning_rate"]["0.1"][1]["lost"])

    def test_a_short_run_end_to_end(self):
        short = [mock.patch.dict(few_labels.PRETRAIN, max_epochs=1), mock.patch.dict(few_labels.LABELLED, max_epochs=2),
                 mock.patch.object(few_labels, "LABEL_COUNTS", (100,)), mock.patch.object(few_labels, "FULL_LABEL_SEEDS", ())]
        printed = io.StringIO()
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            for patch in short:
                patch.start()
                self.addCleanup(patch.stop)
            output = Path(temporary)
            few_labels.run([7, 7], SETTINGS, output)
            result = json.loads((output / "seed-7.json").read_text())
            with np.load(output / "seed-7-test-scores.npz") as saved:
                self.assertEqual(12, len(saved.files))
            with self.assertRaises(GateError):
                few_labels.run([7], {**SETTINGS, "collapse_weight": 1.0}, output)
            self.assertEqual(2, few_labels.main(["verdict", "--output", temporary]))
        self.assertEqual(12, len(result["labels"]["100"]))
        self.assertEqual({"jepa", "values", "jepa_frozen", "jepa_constant_past", "jepa_shuffled_past"}, set(result["pretraining"]))
        self.assertEqual(result["pretraining"]["jepa"]["loss"], result["pretraining"]["jepa_frozen"]["loss"])
        self.assertRegex(printed.getvalue(), r"^seed 7: finished in \d+ s\nseed 7: already finished\nerror: The set from seed 101 to 120 isn't complete\n$")


if __name__ == "__main__":
    unittest.main()
