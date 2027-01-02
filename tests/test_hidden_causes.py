"""Data of the second JEPA comparison (issue #33)."""

import copy
import unittest

import numpy as np

from jepa_ids import hidden_causes
from jepa_ids.hidden_causes import HiddenCauses

GOOD = [{"seed": 1, "strength": strength, "last_event_roc": 0.5, "one_value_roc": 0.5, "best_roc": 0.96, "equal_labels": False}
        for strength in ("none", "strong")]


class HiddenCausesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.none, cls.strong = HiddenCauses(9, "none"), HiddenCauses(9, "strong")

    def test_only_the_noise_differs_between_the_strengths(self):
        for name, split in self.none.splits.items():
            np.testing.assert_array_equal(self.none.causes[name], self.strong.causes[name])
            np.testing.assert_array_equal(split.y, self.strong.splits[name].y)
            self.assertEqual((hidden_causes.SIZES[name], 4, 24), split.x.shape)
        # Without noise, 24 values hold 8 directions; with noise all 24.
        self.assertEqual([8, 24], [np.linalg.matrix_rank(data.splits["train"].x[:, 0], tol=0.01) for data in (self.none, self.strong)])

    def test_an_attack_changes_only_the_link(self):
        causes, labels = hidden_causes._causes(np.random.default_rng(0), 200_000)
        linked = []
        for label in (0, 1):
            last, before = causes[labels == label, -1], causes[labels == label, -2]
            np.testing.assert_allclose(np.cov(last, rowvar=False), np.eye(3), atol=0.03)
            linked.append(np.mean(last * np.roll(before, 1, axis=1)))
        np.testing.assert_allclose([0.9, 0.0], linked, atol=0.01)

    def test_each_seed_has_its_own_labels_and_mixture(self):
        other = HiddenCauses(10, "none")
        self.assertFalse(np.array_equal(self.none.splits["test"].y, other.splits["test"].y))
        angle = [np.linalg.svd(data.splits["train"].x[:, 0], full_matrices=False)[2][:8] for data in (self.none, other)]
        self.assertLess(np.linalg.svd(angle[0] @ angle[1].T)[1].min(), 0.9)

    def test_shuffled_past_keeps_the_last_event(self):
        x, shuffled = self.none.splits["test"].x, self.none.shuffled_past("test")
        np.testing.assert_array_equal(x[:, -1], shuffled[:, -1])
        self.assertFalse(np.array_equal(x, shuffled))

    def test_each_rule_of_the_data_check_can_fail(self):
        self.assertEqual([], hidden_causes.broken_rules(GOOD))
        for key, value in (("last_event_roc", 0.55), ("one_value_roc", 0.45), ("best_roc", 0.995), ("equal_labels", True)):
            with self.subTest(key=key):
                rows = copy.deepcopy(GOOD)
                rows[1][key] = value
                self.assertTrue(hidden_causes.broken_rules(rows))
        self.assertEqual(["mean, strong: last_event_roc near chance"],
                         hidden_causes.broken_rules([GOOD[0], {**GOOD[1], "last_event_roc": 0.53}]))


if __name__ == "__main__":
    unittest.main()
