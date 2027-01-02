"""Do frozen hidden-state predictions beat frozen value predictions when values are noisy?

Second JEPA comparison. The rules were posted in issue #33 before any network saw the data.
It isn't EXP-005. Network, training and the run loop come from few_labels.py.

python3 -m jepa_ids.noise_comparison develop --output DIR [--seeds 31] [--strengths none] [--arms jepa]
python3 -m jepa_ids.noise_comparison settings --output DIR     refuses an incomplete development
python3 -m jepa_ids.noise_comparison run --settings FILE --output DIR --seeds 201 202
python3 -m jepa_ids.noise_comparison verdict --output DIR      refuses incomplete seed sets

`develop` and `run` skip what is finished. `develop` never scores the test split; `run` prints no score.
"""

import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import canonical_json, sha256_bytes
from .errors import GateError
from .few_labels import DEVELOPMENT_SEEDS, ROOT, LossNotFinite, _layers, numbers, pretrain, run, scores, seen_windows, start_network, train_with_labels
from .hidden_causes import EVENTS, NOISE, VALUES, HiddenCauses
from .metrics import average_precision
from .noise_verdict import CHECKED_SEEDS, SEED_SETS, verdict
from .runner import _git_info, _require_trained, _trainable_values

LABELS, EPOCHS, DETECTOR_RATE = 300, 200, 0.01
RATES = (0.0003, 0.001, 0.003, 0.01, 0.03)
DECAYS = (0, 0.01, 0.1)
# arm: the second setting and its values. Every arm gets 5 x 3 tries.
TRIED = {
    "jepa": ("collapse_weight", (1, 3, 10)),
    "values": ("weight_decay", DECAYS),
    "values_rule": ("weight_decay", DECAYS),  # the same tries, chosen by the rule's own score
    "pca_values": ("components", (4, 8, 16)),
    "plain_mlp": ("weight_decay", DECAYS),
}
NEGLIGIBLE = 1e-5  # directions without spread; the values hold only 8 directions without noise


class PlainMLP(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.layers = _layers(EVENTS * size, 64, 1)

    def forward(self, x):
        return self.layers(x.flatten(1)).squeeze(-1)


def spread_rule(errors, last, new_errors, new_last):
    """Errors weighed by their usual spread, minus how unusual the last event is by itself.

    `errors` and `last` come from the training windows without labels.
    """
    def unusual(usual, rows):
        centred = rows - usual.mean(axis=0)
        return np.einsum("ij,jk,ik->i", centred, np.linalg.pinv(np.cov(usual, rowvar=False), rcond=NEGLIGIBLE**2, hermitian=True), centred)
    return unusual(errors.astype(np.float64), new_errors) - unusual(last.astype(np.float64), new_last)


def linear_rule(train, new):
    """Predict the last event linearly from the earlier ones, then apply the spread rule."""
    def past(x):
        return np.column_stack([x[:, :-1].reshape(len(x), -1).astype(np.float64), np.ones(len(x))])
    weights = np.linalg.lstsq(past(train), train[:, -1].astype(np.float64), rcond=NEGLIGIBLE)[0]
    return spread_rule(train[:, -1] - past(train) @ weights, train[:, -1], new[:, -1] - past(new) @ weights, new[:, -1])


def network_rule(network, kind, train, new):
    """The spread rule on a pre-trained network's own prediction errors."""
    def parts(x):
        with torch.no_grad():
            last = network.encoder(x[:, -1]) if kind == "hidden" else x[:, -1]
            return (last - network.predictions(x)[:, -1]).numpy(), last.numpy()
    return spread_rule(*parts(train), *parts(new))


def reduce_windows(x, components):
    """Project every event on the main components of the training events, and back."""
    events = x["train"].reshape(-1, VALUES).double()
    main = torch.linalg.eigh(torch.cov(events.T))[1][:, -components:]
    return {name: (part.double() @ main @ main.T).float() for name, part in x.items()}


class NoisySeed:
    """Data of one seed at one strength, and the arms on it."""

    def __init__(self, seed, strength):
        self.seed, self.data = seed, HiddenCauses(seed, strength)
        self.y = {name: split.y for name, split in self.data.splits.items()}
        self.labels = torch.from_numpy(self.y["train"].astype(np.float32))
        self.x = {name: torch.from_numpy(split.x) for name, split in self.data.splits.items()}

    def windows(self, arm, setting):
        if arm == "pca_values":
            return reduce_windows(self.x, setting["components"])
        if arm == "jepa_constant_past":
            return {name: seen_windows(x, None, "constant") for name, x in self.x.items()}
        if arm == "jepa_shuffled_past":
            return {name: torch.from_numpy(self.data.shuffled_past(name)) for name in self.x}
        return self.x

    def fit(self, model, x, count, rate, decay, arm):
        before = _trainable_values(model)
        record = train_with_labels(model, x["train"][:count], self.labels[:count], self.seed, rate, decay)
        _require_trained(model, before, arm, self.seed)
        return record

    def mlp(self, x, count, setting):
        torch.manual_seed(self.seed)
        model = PlainMLP(x["train"].shape[2])
        return model, self.fit(model, x, count, setting["learning_rate"], setting["weight_decay"], "plain_mlp")

    def network(self, arm, setting):
        """Pre-train, freeze, and train the detector with the labels."""
        x, network = self.windows(arm, setting), start_network(self.seed, VALUES)
        kind = "hidden" if arm.startswith("jepa") else "values"
        before = pretrain(network, kind, x["train"], x["validation"], self.seed, setting["learning_rate"],
                          setting.get("collapse_weight"), setting.get("weight_decay", 0), EPOCHS)
        if arm == "values_rule":
            return network, x, {"pretraining": before}
        network.encoder.requires_grad_(False)
        network.predictor.requires_grad_(False)
        return network, x, {"pretraining": before, **self.fit(network, x, LABELS, DETECTOR_RATE, 0, arm)}

    def arm(self, arm, setting):
        if arm == "plain_mlp":
            model, record = self.mlp(self.x, LABELS, setting)
            return model, self.x, record
        return self.network(arm, setting)


def arm_scores(arm, model, x, split):
    return network_rule(model, "values", x["train"], x[split]) if arm == "values_rule" else scores(model, x[split])


def develop(seeds, strengths, arms, output):
    """Try all 15 settings of each arm. Scores the validation split only."""
    for strength, seed, arm in product(strengths, seeds, arms):
        path = output / f"development-{strength}-{seed}-{arm}.json"
        if path.is_file():
            continue
        started, data, rows = time.perf_counter(), NoisySeed(seed, strength), []
        name, others = TRIED[arm]
        for rate, other in product(RATES, others):
            setting = {"learning_rate": rate, name: other}
            try:
                model, x, record = data.arm(arm, setting)
            except LossNotFinite as error:
                rows.append({"setting": setting, "lost": str(error)})
                continue
            before = record.get("pretraining")
            rows.append({
                "setting": setting, "validation_pr": float(average_precision(data.y["validation"], arm_scores(arm, model, x, "validation"))),
                **({"epochs": record["epochs"], "at_maximum": record["at_maximum"]} if "epochs" in record else {}),
                **({"loss": before["loss"][::20] + before["loss"][-1:], "settled": not before["at_maximum"],
                    "smallest_spread": min(before["hidden_spread"])} if before else {}),
            })
        write(path, {"strength": strength, "seed": seed, "arm": arm, "rows": rows, "code": _git_info(ROOT), "seconds": time.perf_counter() - started})
        print(f"{strength} {seed} {arm}: finished in {time.perf_counter() - started:.0f} s", flush=True)


def write(path, value):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    partial.replace(path)


def choose(tables):
    """The setting with the best mean over the development seeds, and whether a value is at the edge of its range."""
    settings, edges = {}, []
    for (strength, arm), seeds in tables.items():
        if sorted(seeds) != sorted(DEVELOPMENT_SEEDS):
            raise GateError(f"development of {arm} at {strength} isn't complete")
        means = []
        for tries in zip(*seeds.values()):
            if any(row["setting"] != tries[0]["setting"] for row in tries):
                raise GateError(f"the seeds of {arm} at {strength} tried different settings")
            if not any("lost" in row for row in tries):
                means.append((np.mean([row["validation_pr"] for row in tries]), tries[0]["setting"]))
        if not means:
            raise GateError(f"no setting of {arm} at {strength} gave a finite loss")
        best = max(means, key=lambda pair: pair[0])[1]
        settings.setdefault(strength, {})[arm] = best
        for name, values in (("learning_rate", RATES), TRIED[arm]):
            if best[name] in (values[0], values[-1]):
                edges.append(f"{strength}, {arm}: {name} {best[name]}")
    return settings, edges


def run_seed(seed, settings):
    result = {"seed": seed, "settings": settings, "code": _git_info(ROOT), "validity": {}}
    saved = {}
    for strength in NOISE:
        data, chosen, result[strength] = NoisySeed(seed, strength), settings[strength], {}

        def keep(arm, score, record):
            saved[f"{strength}-{arm}"] = score.astype(np.float32)
            return {**numbers(data.y["test"], score), **record}

        arms = {arm: chosen[arm] for arm in TRIED}
        if strength == "strong":  # the kill test is about the verdict, which is at this strength
            arms.update(jepa_constant_past=chosen["jepa"], jepa_shuffled_past=chosen["jepa"])
        for arm, setting in arms.items():
            model, x, record = data.arm(arm, setting)
            result[strength][arm] = keep(arm, arm_scores(arm, model, x, "test"), record)
            if arm == "jepa":  # reported without a verdict
                result[strength]["jepa_rule"] = keep("jepa_rule", network_rule(model, "hidden", x["train"], x["test"]), {})
        splits = data.data.splits
        result[strength]["linear_rule"] = keep("linear_rule", linear_rule(splits["train"].x, splits["test"].x), {})
        result[strength]["best_possible"] = keep("best_possible", data.data.best_possible_scores("test"), {})
        if strength == "strong" and seed in CHECKED_SEEDS:
            answer = {name: torch.cat([x, torch.from_numpy(data.y[name]).float()[:, None, None].expand(-1, EVENTS, 1)], dim=2) for name, x in data.x.items()}
            causes = {name: torch.from_numpy(part) for name, part in data.data.causes.items()}
            for name, x in (("canary", answer), ("true_causes", causes)):
                model, record = data.mlp(x, len(data.labels), chosen["plain_mlp"])
                result["validity"][name] = keep(name, scores(model, x["test"]), record)
    return result, saved


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m jepa_ids.noise_comparison", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["develop", "settings", "run", "verdict"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--strengths", nargs="+", choices=list(NOISE), default=list(NOISE))
    parser.add_argument("--arms", nargs="+", choices=list(TRIED), default=list(TRIED))
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        if args.command == "develop":
            develop(args.seeds or DEVELOPMENT_SEEDS, args.strengths, args.arms, args.output)
        elif args.command == "settings":
            tables = {(strength, arm): {} for strength in NOISE for arm in TRIED}
            for path in args.output.glob("development-*.json"):
                part = json.loads(path.read_text())
                tables[part["strength"], part["arm"]][part["seed"]] = part["rows"]
            settings, edges = choose(tables)
            (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
            print(json.dumps({"settings": settings, "at_the_edge": edges}, indent=2))
        elif args.command == "run":
            if not args.settings or not args.seeds:
                raise GateError("run needs --settings and --seeds")
            run(args.seeds, json.loads(args.settings.read_text()), args.output, run_seed)
        else:
            paths = [[args.output / f"seed-{seed}.json" for seed in seeds] for seeds in SEED_SETS]
            if not all(path.is_file() for part in paths for path in part):
                raise GateError("the seed sets aren't complete")
            sets = [[json.loads(path.read_text()) for path in part] for part in paths]
            if len({sha256_bytes(canonical_json([row["settings"], row["code"]])) for rows in sets for row in rows}) != 1:
                raise GateError("the seeds weren't all made with the same settings and code")
            print(json.dumps(verdict(sets), indent=2))
    except GateError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
