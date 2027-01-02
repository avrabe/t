"""Data of the second JEPA comparison (issue #33): a link between hidden causes, under noise.

Three causes per event follow from the event before, as in pattern.py. Eight values are
sine curves of weighted sums of them, 16 more are noise, and a random rotation spreads all
of it over 24 values. In an attack the last event's causes are drawn fresh. Causes, labels
and mixture don't depend on the strength of the noise, nor does the best possible score.
"""

from itertools import combinations

import numpy as np
import torch

from .config import load_config
from .data import SplitData, _fit_preprocessor, _transform_preprocessor
from .metrics import average_precision, roc_auc
from .models import build_model
from .pattern import _view
from .pattern_check import BEST_POSSIBLE, NEAR_CHANCE, NEAR_CHANCE_MEAN
from .runner import _predict, _seed_everything, _train_baseline

CAUSES, BENT, VALUES, EVENTS = 3, 8, 24, 4
LINK, BEND, ATTACK_SHARE = 0.9, 2.0, 0.2
NOISE = {"none": 0.0, "strong": 2.0}
SIZES = {"train": 16000, "validation": 2000, "calibration": 2000, "test": 4000}


def _causes(rng, count):
    labels = (rng.random(count) < ATTACK_SHARE).astype(np.int64)
    causes = rng.normal(size=(count, EVENTS, CAUSES))
    fresh = causes[:, -1].copy()
    for event in range(1, EVENTS):
        causes[:, event] = LINK * np.roll(causes[:, event - 1], 1, axis=1) + np.sqrt(1 - LINK**2) * causes[:, event]
    causes[labels == 1, -1] = fresh[labels == 1]
    return causes, labels


class HiddenCauses:
    """All splits of one seed at one strength of noise. Values are scaled by the training split."""

    def __init__(self, seed, strength):
        rng = np.random.default_rng([seed, 0])
        weights = rng.normal(size=(CAUSES, BENT))
        weights = BEND * weights / np.linalg.norm(weights, axis=0)
        shift = rng.uniform(0, 2 * np.pi, BENT)
        rotation = np.linalg.qr(rng.normal(size=(VALUES, VALUES)))[0]
        self.seed, self.causes, self.splits, raw = seed, {}, {}, {}
        for number, (name, count) in enumerate(SIZES.items(), 1):
            causes, labels = _causes(np.random.default_rng([seed, number]), count)
            noise = np.random.default_rng([seed, number, 1]).normal(size=(count, EVENTS, VALUES - BENT))
            bent = np.sqrt(2) * np.sin(causes @ weights + shift)
            raw[name] = np.concatenate([bent, NOISE[strength] * noise], axis=2) @ rotation
            self.causes[name] = causes.astype(np.float32)
            self.splits[name] = SplitData(name, raw[name], labels, labels, labels, np.arange(count))
        scaling = _fit_preprocessor(raw["train"].reshape(-1, VALUES))
        for split in self.splits.values():
            split.x = _transform_preprocessor(split.x, scaling)

    def best_possible_scores(self, name):
        """Log-likelihood ratio from the causes. No model that sees only the values can rank better."""
        causes = self.causes[name]
        surprise = causes[:, -1] - LINK * np.roll(causes[:, -2], 1, axis=1)
        return (surprise**2).sum(axis=1) / (1 - LINK**2) - (causes[:, -1] ** 2).sum(axis=1)

    def shuffled_past(self, name):
        return _view("shuffled_past_mlp", self.splits[name], self.seed).x


def measure(seed, strength):
    """What the pattern check needs: last event alone, best single value, best possible score."""
    data = HiddenCauses(seed, strength)
    config = load_config("configs/link-break.json")
    train, test = (_view("last_event_mlp", data.splits[name], seed) for name in ("train", "test"))
    _seed_everything(seed)
    model = build_model("last_event_mlp", VALUES, 1, config["model"])
    _train_baseline(model, train, config, seed, torch.device("cpu"))
    single = build_model("one_value_threshold", VALUES, EVENTS, config["model"]).fit(data.splits["train"].x, train.y)
    labels = [split.y for split in data.splits.values()]
    return {
        "seed": seed, "strength": strength,
        "last_event_roc": float(roc_auc(test.y, _predict(model, test, torch.device("cpu"))[0])),
        "one_value_roc": float(roc_auc(test.y, _predict(single, data.splits["test"], torch.device("cpu"))[0])),
        "best_roc": float(roc_auc(test.y, data.best_possible_scores("test"))),
        "best_pr": float(average_precision(test.y, data.best_possible_scores("test"))),
        "equal_labels": any(np.array_equal(a[:min(len(a), len(b))], b[:min(len(a), len(b))]) for a, b in combinations(labels, 2)),
    }


def broken_rules(rows):
    """The limits of pattern_check.py that apply to this data."""
    broken = []
    for row in rows:
        rules = {
            "last event near chance": NEAR_CHANCE[0] <= row["last_event_roc"] <= NEAR_CHANCE[1],
            "one value near chance": NEAR_CHANCE[0] <= row["one_value_roc"] <= NEAR_CHANCE[1],
            "best possible score in range": BEST_POSSIBLE[0] <= row["best_roc"] <= BEST_POSSIBLE[1],
            "labels differ between splits": not row["equal_labels"],
        }
        broken += [f"seed {row['seed']}, {row['strength']}: {name}" for name, good in rules.items() if not good]
    for key in ("last_event_roc", "one_value_roc"):
        for strength in NOISE:
            mean = np.mean([row[key] for row in rows if row["strength"] == strength])
            if not NEAR_CHANCE_MEAN[0] <= mean <= NEAR_CHANCE_MEAN[1]:
                broken.append(f"mean, {strength}: {key} near chance")
    return broken


if __name__ == "__main__":
    torch.set_num_threads(1)
    ROWS = [measure(seed, strength) for strength in NOISE for seed in range(42, 47)]
    for ROW in ROWS:
        print(" ".join(f"{key}={value:.3f}" if isinstance(value, float) else f"{key}={value}" for key, value in ROW.items()))
    BROKEN = broken_rules(ROWS)
    print("\n".join(BROKEN) or "data check: PASS")
    raise SystemExit(1 if BROKEN else 0)
