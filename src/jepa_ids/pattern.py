"""The link-break fixture (issue #33): only the link between events shows an attack.

Each event follows from the one before it: feature i takes the previous value of
feature i - 1 times `link`, plus noise. Every event has mean 0 and variance 1. In an
attack window the last event is drawn fresh from that same distribution. So neither
the last event alone nor the earlier events alone say anything about the label.
"""

from dataclasses import replace

import numpy as np

from .arms import VIEW_ARMS


def link_break_windows(rng, count, data_config):
    link, length, features = data_config["link"], data_config["sequence_length"], data_config["features"]
    labels = (rng.random(count) < data_config["attack_share"]).astype(np.int64)
    x = rng.normal(size=(count, length, features))
    fresh = x[:, -1].copy()
    for event in range(1, length):
        x[:, event] = link * np.roll(x[:, event - 1], 1, axis=1) + np.sqrt(1 - link**2) * x[:, event]
    x[labels == 1, -1] = fresh[labels == 1]
    return x.astype(np.float32), labels


def best_possible_scores(split, preprocessing, link):
    """Log-likelihood ratio from the formula that made the data. No model can rank better."""
    x = split.x * preprocessing["scale"] + preprocessing["mean"]
    surprise = x[:, -1] - link * np.roll(x[:, -2], 1, axis=1)
    return (surprise**2).sum(axis=1) / (1 - link**2) - (x[:, -1] ** 2).sum(axis=1)


def _view(arm, split, seed):
    if arm == "last_event_mlp":
        return replace(split, x=split.x[:, -1:])
    if arm == "answer_canary_mlp":
        answer = np.broadcast_to(split.y[:, None, None], (*split.x.shape[:2], 1))
        return replace(split, x=np.concatenate([split.x, answer], axis=2).astype(np.float32))
    rng = np.random.default_rng([seed, *split.name.encode()])
    past = split.x.shape[1] - 1
    order = rng.permuted(np.tile(np.arange(past), (len(split.y), 1)), axis=1)
    shuffled = np.take_along_axis(split.x[:, :past], order[:, :, None], axis=1)
    return replace(split, x=np.concatenate([shuffled, split.x[:, past:]], axis=1))


def arm_view(arm, dataset):
    """The data as `arm` sees it. Every other arm gets the data set itself."""
    if arm not in VIEW_ARMS:
        return dataset
    names = dataset.feature_names + (["label"] if arm == "answer_canary_mlp" else [])
    splits = {name: _view(arm, split, dataset.audit["seed"]) for name, split in dataset.splits.items()}
    return replace(dataset, feature_names=names, splits=splits)
