"""Rules for the link-break fixture, fixed in issue #33 before the first run.

If a rule fails, change the fixture, never a limit. No JEPA arm takes part.
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .data import load_dataset
from .errors import GateError
from .evidence import verify_run
from .metrics import roc_auc
from .pattern import best_possible_scores
from .runner import run_training

ARMS = ["supervised_mlp", "last_event_mlp", "shuffled_past_mlp", "one_value_threshold", "answer_canary_mlp"]
NEAR_CHANCE = (0.46, 0.54)
NEAR_CHANCE_MEAN = (0.48, 0.52)
ORDERED_ROC_AUC = 0.80
ORDERED_PR_AUC = 0.50
ORDER_GAIN = 0.05
BEST_POSSIBLE = (0.90, 0.99)
CANARY_PR_AUC = 0.99


def measure(run_dir):
    """The numbers the rules need, from one finished run with one data seed."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    records = {record["arm"]: record["test"] for record in metrics["records"]}
    if config["data"].get("fixture") != "link_break" or len(metrics["records"]) != len(ARMS) or set(records) != set(ARMS):
        raise GateError(f"{run_dir} isn't a link-break run with one seed and the arms {ARMS}")
    dataset = load_dataset(config, run_dir)
    if dataset.data_sha256 != metrics["data_sha256"]:
        raise GateError(f"{run_dir}: the config no longer makes the data of this run")
    test = dataset.splits["test"]
    labels = [split.y for split in dataset.splits.values()]
    return {
        "seed": config["seed"],
        "roc": {arm: float(record["roc_auc"]) for arm, record in records.items()},
        "pr": {arm: float(record["pr_auc_average_precision"]) for arm, record in records.items()},
        "best": float(roc_auc(test.y, best_possible_scores(test, dataset.preprocessing, config["data"]["link"]))),
        "attack_share": float(test.y.mean()),
        "equal_labels": any(
            np.array_equal(a[:min(len(a), len(b))], b[:min(len(a), len(b))]) for a, b in combinations(labels, 2)
        ),
    }


def judge(runs):
    """Return the broken validity checks and the broken rules."""
    invalid, broken = [], []
    for run in runs:
        roc, pr, seed = run["roc"], run["pr"], run["seed"]
        if not pr["supervised_mlp"] > pr["one_value_threshold"]:
            invalid.append(f"seed {seed}: supervised_mlp isn't above the one-value threshold")
        if not pr["answer_canary_mlp"] >= CANARY_PR_AUC:
            invalid.append(f"seed {seed}: the canary doesn't use the answer")
        rules = {
            "1 last event near chance": NEAR_CHANCE[0] <= roc["last_event_mlp"] <= NEAR_CHANCE[1],
            "2 ordered window works": roc["supervised_mlp"] >= ORDERED_ROC_AUC and pr["supervised_mlp"] >= ORDERED_PR_AUC,
            "3 order matters": roc["supervised_mlp"] - roc["shuffled_past_mlp"] >= ORDER_GAIN,
            "4 best possible score in range": BEST_POSSIBLE[0] <= run["best"] <= BEST_POSSIBLE[1],
            "5 one value near chance": NEAR_CHANCE[0] <= roc["one_value_threshold"] <= NEAR_CHANCE[1],
            "6 labels differ between splits": not run["equal_labels"],
        }
        broken.extend(f"seed {seed}: rule {name}" for name, good in rules.items() if not good)
    for rule, arm in (("1 last event", "last_event_mlp"), ("5 one value", "one_value_threshold")):
        if not NEAR_CHANCE_MEAN[0] <= np.mean([run["roc"][arm] for run in runs]) <= NEAR_CHANCE_MEAN[1]:
            broken.append(f"mean over the seeds: rule {rule} near chance")
    return invalid, broken


def run_pattern_check(config, root, output, seeds=None):
    """Exit codes: 0 pass, 1 a rule is broken, 2 the run is invalid and says nothing."""
    runs = []
    for seed in seeds or config["seeds"]:
        run_dir = Path(output) / f"seed-{seed}"
        # One run per data seed: the seed draws the data as well as the weights (#17).
        run_training({**config, "seed": seed, "seeds": [seed]}, root, run_dir)
        verify_run(run_dir)
        runs.append(measure(run_dir))
    print("| Data seed | Attacks | Best possible ROC-AUC | " + " | ".join(f"{arm} ROC / PR" for arm in ARMS) + " |")
    print("| ---: | ---: | ---: |" + " ---: |" * len(ARMS))
    for run in runs:
        cells = [f"{run['roc'][arm]:.3f} / {run['pr'][arm]:.3f}" for arm in ARMS]
        print(f"| {run['seed']} | {run['attack_share']:.3f} | {run['best']:.3f} | " + " | ".join(cells) + " |")
    invalid, broken = judge(runs)
    for line in [f"INVALID {line}" for line in invalid] + [f"FAIL {line}" for line in broken]:
        print(line)
    print("pattern-check: " + ("INVALID" if invalid else "FAIL" if broken else "PASS"))
    return 2 if invalid else 1 if broken else 0
