"""Does pre-training on its own hidden states help a network that gets few labels?

The rules were posted in issue #33 before any run; this module and few_labels_verdict.py
follow them. It isn't EXP-005. Every N arm is the same network with the same start.

python3 -m jepa_ids.few_labels develop --output DIR          choose the settings, seeds 31 to 33
python3 -m jepa_ids.few_labels run --settings FILE --output DIR --seeds 101 102
python3 -m jepa_ids.few_labels verdict --output DIR          refuses an incomplete seed set

`run` skips finished seeds and prints no score.
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import canonical_json, load_config, sha256_bytes
from .data import load_dataset
from .errors import GateError
from .few_labels_verdict import FULL_LABEL_SEEDS, SEED_SETS, verdict
from .metrics import average_precision, roc_auc
from .models import build_model
from .pattern import arm_view
from .runner import _git_info, _require_trained, _trainable_values

ROOT = Path(__file__).resolve().parents[2]
EVENTS, FEATURES = 4, 4
LABEL_COUNTS = (100, 300, 1000)
PRETRAIN = {"batch": 128, "max_epochs": 300, "window": 10, "change": 0.01}
LABELLED = {"batch": 32, "max_epochs": 1000, "patience": 50}
DEVELOPMENT_SEEDS = (31, 32, 33)
LEARNING_RATES = (0.001, 0.003, 0.01, 0.03, 0.1)
COLLAPSE_WEIGHTS = (0.01, 0.1, 1.0, 3.0, 10.0)
JEPA_LEARNING_RATE = 0.003
TARGET_MOMENTUM = 0.95
# arm: (what it predicts before the labels, which windows it sees, what the labels train)
NETWORK_ARMS = {
    "jepa": ("hidden", "normal", "all"),
    "labels_only": (None, "normal", "all"),
    "values": ("values", "normal", "all"),
    "jepa_frozen": ("hidden", "normal", "detector"),
    "never_trained": (None, "normal", "detector"),
    "jepa_constant_past": ("hidden", "constant", "all"),
    "jepa_shuffled_past": ("hidden", "shuffled", "all"),
}
FIXTURE_ARMS = ("supervised_mlp", "last_event_mlp", "shuffled_past_mlp", "one_value_threshold", "answer_canary_mlp")


class LossNotFinite(GateError):
    """Training ran away. In development this loses the value that was tried."""


def _layers(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, outputs))


class LinkNetwork(nn.Module):
    """Compares the last event with a prediction made from the earlier events, in order."""

    def __init__(self, size=FEATURES):
        """`size` is the number of values per event, and of hidden values as well."""
        super().__init__()
        self.encoder = _layers(size, 64, size)
        self.predictor = _layers((EVENTS - 1) * size, 64, size)
        self.detector = _layers(5 * size, 32, 1)

    def predictions(self, x):
        """Predictions for events 2 to 4, each from the events before it. Missing ones are 0."""
        past = EVENTS - 1
        padded = torch.cat([x.new_zeros(len(x), past, x.shape[2]), self.encoder(x)], dim=1)
        return self.predictor(torch.stack([padded[:, t:t + past].flatten(1) for t in range(1, EVENTS)], dim=1))

    def forward(self, x):
        hidden, last = self.encoder(x), x[:, -1]
        predicted = self.predictor(hidden[:, :-1].flatten(1))
        seen = hidden[:, -1]
        return self.detector(torch.cat(
            [predicted, seen, (predicted - seen) ** 2, last, (predicted - last) ** 2], dim=1)).squeeze(-1)


def start_network(seed, size=FEATURES):
    torch.manual_seed(seed)
    return LinkNetwork(size)


def pretext_loss(network, target_encoder, x, collapse_weight):
    """Predict the next event's hidden state, or its values if there is no target encoder."""
    predicted = network.predictions(x)
    if target_encoder is None:
        return ((predicted - x[:, 1:]) ** 2).mean()
    with torch.no_grad():
        target = target_encoder(x[:, 1:])
    spread = predicted.std(dim=0, unbiased=False)
    return ((predicted - target) ** 2).mean() + collapse_weight * torch.relu(1.0 - spread).mean()


def has_settled(losses):
    """The mean of the last 10 epochs is within 1 % of the 10 before."""
    size = PRETRAIN["window"]
    if len(losses) < 2 * size:
        return False
    before, now = np.mean(losses[-2 * size:-size]), np.mean(losses[-size:])
    return bool(abs(now - before) <= PRETRAIN["change"] * abs(before))


def _epoch(rng, count, batch):
    return torch.from_numpy(rng.permutation(count)).split(batch)


def _optimizer(parameters, learning_rate, weight_decay):
    if weight_decay:
        return torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)
    return torch.optim.Adam(parameters, lr=learning_rate)


def pretrain(network, kind, windows, validation, seed, learning_rate, collapse_weight, weight_decay=0, fixed_epochs=None):
    """Train encoder and predictor without labels. Keeps the last weights."""
    target = None
    if kind == "hidden":
        target = copy.deepcopy(network.encoder).requires_grad_(False)
    parameters = [*network.encoder.parameters(), *network.predictor.parameters()]
    optimizer = _optimizer(parameters, learning_rate, weight_decay)
    rng, losses, steps = np.random.default_rng([seed, 1]), [], 0
    while len(losses) < (fixed_epochs or PRETRAIN["max_epochs"]) and (fixed_epochs or not has_settled(losses)):
        for index in _epoch(rng, len(windows), PRETRAIN["batch"]):
            optimizer.zero_grad()
            pretext_loss(network, target, windows[index], collapse_weight).backward()
            optimizer.step()
            steps += 1
            if target is not None:
                with torch.no_grad():
                    for old, new in zip(target.parameters(), network.encoder.parameters()):
                        old.mul_(TARGET_MOMENTUM).add_(new, alpha=1 - TARGET_MOMENTUM)
        with torch.no_grad():
            losses.append(float(pretext_loss(network, target, validation, collapse_weight)))
        if not np.isfinite(losses[-1]):
            raise LossNotFinite(f"Pre-training on {kind} seed {seed} gave a loss that isn't finite")
    with torch.no_grad():
        spread = network.encoder(validation).std(dim=(0, 1)).tolist()
    return {"epochs": len(losses), "steps": steps, "at_maximum": not has_settled(losses), "loss": losses, "hidden_spread": spread}


def train_with_labels(network, x, y, seed, learning_rate, weight_decay=0):
    """Every fifth window is held back for stopping. Keeps the weights with the lowest loss there."""
    held = torch.arange(len(y)) % 5 == 4
    train_x, train_y, held_x, held_y = x[~held], y[~held], x[held], y[held]
    optimizer = _optimizer([p for p in network.parameters() if p.requires_grad], learning_rate, weight_decay)
    loss_function = nn.BCEWithLogitsLoss()
    rng, losses, steps, best, kept = np.random.default_rng([seed, 2]), [], 0, 0, None
    while len(losses) < LABELLED["max_epochs"] and len(losses) - best < LABELLED["patience"]:
        for index in _epoch(rng, len(train_y), LABELLED["batch"]):
            optimizer.zero_grad()
            loss_function(network(train_x[index]), train_y[index]).backward()
            optimizer.step()
            steps += 1
        with torch.no_grad():
            losses.append(float(loss_function(network(held_x), held_y)))
        if not np.isfinite(losses[-1]):
            raise LossNotFinite(f"Training with labels, seed {seed}, gave a loss that isn't finite")
        if kept is None or losses[-1] < losses[best - 1]:
            best, kept = len(losses), copy.deepcopy(network.state_dict())
    network.load_state_dict(kept)
    return {"epochs": len(losses), "best_epoch": best, "steps": steps, "loss": losses,
            "at_maximum": len(losses) - best < LABELLED["patience"]}


def seen_windows(x, shuffled, windows):
    if windows == "constant":
        x = x.clone()
        x[:, :-1] = 0  # the training mean of every value
        return x
    return shuffled if windows == "shuffled" else x


class Seed:
    """Data and starting weights of one seed."""

    def __init__(self, seed, settings):
        self.seed, self.settings = seed, settings
        config = load_config(ROOT / "configs" / "link-break.json")
        self.dataset = load_dataset({**config, "seed": seed, "seeds": [seed]}, ROOT)
        self.model_config = config["model"]
        self.y = {name: split.y for name, split in self.dataset.splits.items()}
        self.labels = torch.from_numpy(self.y["train"].astype(np.float32))
        self.normal = self.tensors("supervised_mlp")
        self.shuffled = self.tensors("shuffled_past_mlp")

    def tensors(self, arm):
        return {name: torch.from_numpy(split.x) for name, split in arm_view(arm, self.dataset).splits.items()}

    def windows(self, kind):
        return {name: seen_windows(x, self.shuffled[name], kind) for name, x in self.normal.items()}

    def prepared(self, arm):
        """The network of `arm` before it sees labels, and the record of its pre-training."""
        network, (kind, windows, trained) = start_network(self.seed), NETWORK_ARMS[arm]
        record = None
        if kind:
            x = self.windows(windows)
            rate = JEPA_LEARNING_RATE if kind == "hidden" else self.settings["values_learning_rate"]
            record = pretrain(network, kind, x["train"], x["validation"], self.seed, rate, self.settings["collapse_weight"])
        if trained == "detector":
            network.encoder.requires_grad_(False)
            network.predictor.requires_grad_(False)
        return network, record

    def fit(self, arm, start, x, count):
        """Train a copy of `start` with the first `count` labels."""
        model = copy.deepcopy(start)
        if arm == "one_value_threshold":
            return model.fit(x["train"][:count].numpy(), self.y["train"][:count]), {}
        before = _trainable_values(model)
        record = train_with_labels(model, x["train"][:count], self.labels[:count], self.seed, self.settings["label_learning_rate"])
        _require_trained(model, before, arm, self.seed)
        return model, record


def scores(model, x):
    with torch.no_grad():
        return model(x).numpy()


def numbers(y, score):
    benign = np.sort(score[y == 0])[::-1]
    limit = benign[int(0.05 * len(benign))]
    return {"pr": float(average_precision(y, score)), "roc": float(roc_auc(y, score)),
            "recall_at_5_percent": float(np.mean(score[y == 1] > limit))}


def develop():
    """Choose each setting by mean validation PR-AUC with 300 labels. Never opens the test split."""
    def tried(arm, name, values, settings):
        table = {}
        for value in values:
            table[value] = []
            for seed in DEVELOPMENT_SEEDS:
                data = Seed(seed, {**settings, name: value})
                x = data.windows(NETWORK_ARMS[arm][1])
                try:
                    start, before = data.prepared(arm)
                    model, record = data.fit(arm, start, x, 300)
                except LossNotFinite as error:
                    table[value].append({"seed": seed, "lost": str(error)})
                    print(name, value, error, flush=True)
                    continue
                result = {"seed": seed, "validation_pr": float(average_precision(data.y["validation"], scores(model, x["validation"]))),
                          "epochs": record["epochs"], "at_maximum": record["at_maximum"]}
                if before:
                    result["pretraining"] = {key: before[key] for key in ("epochs", "at_maximum", "hidden_spread")}
                table[value].append(result)
                print(name, value, json.dumps(result), flush=True)
        finished = [value for value in values if not any("lost" in row for row in table[value])]
        if not finished:
            raise GateError(f"No value of {name} gave a finite loss")
        best = max(finished, key=lambda value: (np.mean([row["validation_pr"] for row in table[value]]), -value))
        return best, {str(value): rows for value, rows in table.items()}

    settings, tables = {"values_learning_rate": 0.003, "collapse_weight": 0.01}, {}
    for arm, name, values in (
        ("labels_only", "label_learning_rate", LEARNING_RATES),
        ("values", "values_learning_rate", LEARNING_RATES),
        ("jepa", "collapse_weight", COLLAPSE_WEIGHTS),
    ):
        settings[name], tables[name] = tried(arm, name, values, settings)
    return {"settings": settings, "tried": tables, "code": _git_info(ROOT)}


def run_seed(seed, settings):
    data = Seed(seed, settings)
    result = {"seed": seed, "settings": settings, "code": _git_info(ROOT), "pretraining": {}, "labels": {}, "full": {}}
    saved, prepared = {}, {}

    def evaluate(arm, start, x, count):
        model, record = data.fit(arm, start, x, count)
        score = scores(model, x["test"])
        saved[f"{arm}-{count}"] = score.astype(np.float32)
        return {**numbers(data.y["test"], score), **record}

    for arm, (kind, windows, _) in NETWORK_ARMS.items():
        network, record = data.prepared(arm)
        prepared[arm] = (network, data.windows(windows))
        if kind:
            result["pretraining"][arm] = record
    for arm in FIXTURE_ARMS:
        view = arm_view(arm, data.dataset)
        torch.manual_seed(seed)
        prepared[arm] = (build_model(arm, len(view.feature_names), view.splits["train"].x.shape[1], data.model_config), data.tensors(arm))
    for count in LABEL_COUNTS:
        result["labels"][str(count)] = {arm: evaluate(arm, *start, count) for arm, start in prepared.items()}
    if seed in FULL_LABEL_SEEDS:
        everything = len(data.labels)
        result["full"] = {arm: evaluate(arm, *prepared[arm], everything) for arm in ("labels_only", "answer_canary_mlp")}
    return result, saved


def run(seeds, settings, output, work=run_seed):
    for seed in seeds:
        path = output / f"seed-{seed}.json"
        if path.is_file():
            if json.loads(path.read_text())["settings"] != settings:
                raise GateError(f"{path} was made with other settings")
            print(f"seed {seed}: already finished", flush=True)
            continue
        started = time.perf_counter()
        result, saved = work(seed, settings)
        result["seconds"] = time.perf_counter() - started
        np.savez_compressed(output / f"seed-{seed}-test-scores.npz", **saved)
        partial = path.with_suffix(".partial")
        partial.write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
        partial.replace(path)
        print(f"seed {seed}: finished in {result['seconds']:.0f} s", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m jepa_ids.few_labels", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["develop", "run", "verdict"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        if args.command == "develop":
            result = develop()
            (args.output / "development.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            (args.output / "settings.json").write_text(json.dumps(result["settings"], indent=2) + "\n")
            print(json.dumps(result["settings"]))
        elif args.command == "run":
            if not args.settings or not args.seeds:
                raise GateError("run needs --settings and --seeds")
            run(args.seeds, json.loads(args.settings.read_text()), args.output)
        else:
            sets = []
            for seeds in SEED_SETS:
                paths = [args.output / f"seed-{seed}.json" for seed in seeds]
                if not all(path.is_file() for path in paths):
                    raise GateError(f"The set from seed {seeds[0]} to {seeds[-1]} isn't complete")
                sets.append([json.loads(path.read_text()) for path in paths])
            runs = [row for rows in sets for row in rows]
            if len({sha256_bytes(canonical_json([row["settings"], row["code"]])) for row in runs}) != 1:
                raise GateError("The seeds weren't all made with the same settings and code")
            print(json.dumps(verdict(sets), indent=2))
    except GateError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
