"""Training stops with an error if a phase leaves its parameters unchanged (issue #13)."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from jepa_ids import runner
from jepa_ids.config import load_config
from jepa_ids.errors import GateError


def adam_without_step(broken):
    """Adam whose n-th instance (n in broken) never changes a parameter."""
    created = []

    class Adam(torch.optim.Adam):
        def __init__(self, *arguments, **options):
            super().__init__(*arguments, **options)
            self.number = len(created)
            created.append(self)

        def step(self, closure=None):
            return None if self.number in broken else super().step(closure)

    return Adam


class TrainingChangesModelsTests(unittest.TestCase):
    def train(self, *arms):
        config = load_config(ROOT / "configs" / "comparison.json")
        config["arms"] = list(arms)
        config["model"].update(pretrain_epochs=1, detector_epochs=1, baseline_epochs=1)
        with tempfile.TemporaryDirectory() as temporary:
            runner.run_training(config, ROOT, Path(temporary) / "run", device_override="cpu")

    def assert_stopped(self, arm, parts):
        with self.assertRaisesRegex(GateError, f"Training didn't change {arm} seed 42") as caught:
            self.train(arm)
        names = str(caught.exception).split(": ")[1].split(", ")
        self.assertEqual(parts, {name.split(".")[0] for name in names})

    def test_trained_and_deliberately_untrained_arms_pass(self):
        # rivet: verifies REQ-020
        self.train(
            "supervised_linear", "supervised_mlp", "supervised_temporal",
            "random_temporal", "temporal_latent_zero", "temporal_jepa", "temporal_value_only",
        )

    def test_missing_optimizer_step_is_found_in_every_phase(self):
        # rivet: verifies REQ-020
        for arm, number, parts in (
            ("supervised_linear", 0, {"network"}),
            ("supervised_mlp", 0, {"network"}),
            ("supervised_temporal", 0, {"encoder", "detector"}),
            ("random_temporal", 0, {"detector"}),
            ("temporal_latent_zero", 0, {"detector"}),
            ("temporal_jepa", 0, {"encoder", "predictor"}),
            ("temporal_jepa", 1, {"detector"}),
        ):
            with self.subTest(arm=arm, optimizer=number):
                with mock.patch.object(torch.optim, "Adam", adam_without_step({number})):
                    self.assert_stopped(arm, parts)

    def test_skipped_pretraining_is_found(self):
        # rivet: verifies REQ-020
        original = runner._train_temporal_jepa

        def skip(*arguments, **options):
            return original(*arguments, **{**options, "skip_pretext": True})

        with mock.patch.object(runner, "_train_temporal_jepa", skip):
            self.assert_stopped("temporal_jepa", {"encoder", "predictor"})


if __name__ == "__main__":
    unittest.main()
