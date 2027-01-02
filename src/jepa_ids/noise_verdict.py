"""The verdict of the second JEPA comparison, as posted in issue #33 before any run."""

import numpy as np

from .few_labels_verdict import CONSTANT_PAST_ROC, CONSTANT_PAST_WORSE, DIFFERENCE, NO_ROOM, SHUFFLED_PAST_WORSE, paired

SEED_SETS = (tuple(range(201, 221)), tuple(range(221, 241)))
CHECKED_SEEDS = tuple(seed for seeds in SEED_SETS for seed in seeds[:3])
OPPONENTS = ("pca_values", "values_rule", "plain_mlp", "linear_rule")
TOO_HARD = 0.55


def counts(difference):
    return bool(difference["mean"] >= DIFFERENCE and difference["low"] > 0)


def judge_set(rows):
    """One seed set: the three rules, and every reason why it can't count."""
    def values(arm, strength="strong", metric="pr"):
        return np.array([row[strength][arm][metric] for row in rows])

    jepa, plain = values("jepa"), values("values")
    constant, shuffled = values("jepa_constant_past"), values("jepa_shuffled_past")
    constant_roc = float(values("jepa_constant_past", metric="roc").mean())
    lead = paired(jepa, plain)
    noise_gain = paired(jepa - plain, values("jepa", "none") - values("values", "none"))
    against = {arm: paired(jepa, values(arm)) for arm in OPPONENTS}
    checks = [row["validity"] for row in rows if row["validity"]]
    invalid = []
    if len(checks) != 3 or any(check["canary"]["pr"] < 0.99 for check in checks):
        invalid.append("the canary is below PR-AUC 0.99")
    if len(checks) != 3 or any(check["true_causes"]["roc"] < 0.80 for check in checks):
        invalid.append("the plain MLP with the true causes is below ROC-AUC 0.80")
    undecided = []
    if plain.mean() > NO_ROOM:
        undecided.append("no room: values is already above 0.85")
    if max(values("jepa", metric="roc").mean(), values("values", metric="roc").mean()) < TOO_HARD:
        undecided.append("too hard: JEPA and values are both below ROC-AUC 0.55")
    outcome = "can't tell"
    if counts(lead):
        outcome = "better"
    elif lead["mean"] <= -DIFFERENCE and lead["high"] < 0:
        outcome = "worse"
    return {
        "outcome": outcome, "jepa_minus_values": lead, "invalid": invalid, "undecided": undecided,
        "kill_test": {
            "constant past: near chance": CONSTANT_PAST_ROC[0] <= constant_roc <= CONSTANT_PAST_ROC[1],
            "constant past: lead below 0.05": bool((constant - plain).mean() < DIFFERENCE),
            "constant past: worse in 18 seeds": bool((constant < jepa).sum() >= CONSTANT_PAST_WORSE),
            "shuffled past: at least 0.05 worse": bool((jepa - shuffled).mean() >= DIFFERENCE),
            "shuffled past: worse in 15 seeds": bool((shuffled < jepa).sum() >= SHUFFLED_PAST_WORSE),
        },
        "constant_past_roc": constant_roc, "constant_past_lead": float((constant - plain).mean()),
        "shuffled_past_cost": float((jepa - shuffled).mean()),
        "gain_from_noise": noise_gain, "noise_is_the_reason": counts(noise_gain),
        "jepa_minus_opponents": against, "beats": {arm: counts(difference) for arm, difference in against.items()},
    }


def verdict(sets):
    results = [judge_set(rows) for rows in sets]
    invalid = [reason for result in results for reason in result["invalid"]]
    reasons = [reason for result in results for reason in result["undecided"]]
    final = results[0]["outcome"] if results[0]["outcome"] == results[1]["outcome"] else "can't tell"
    if final == "better":
        reasons += [f"kill test failed, {name}" for result in results for name, good in result["kill_test"].items() if not good]
    if reasons:
        final = "can't tell"
    if invalid:
        final, reasons = "invalid", invalid
    useful = final == "better" and all(all(result["beats"].values()) for result in results)
    return {
        "jepa_against_values": final, "reasons": reasons,
        "noise_is_the_reason": not invalid and all(result["noise_is_the_reason"] for result in results),
        "useful": useful,
        "recommendation": "none, the run is invalid" if invalid else
        "go on to a small real data set" if useful else "stop using JEPA for this",
        "sets": results,
    }
