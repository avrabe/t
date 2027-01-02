"""The verdict of the few-labels comparison, as posted in issue #33 before any run."""

import numpy as np

SEED_SETS = (tuple(range(101, 121)), tuple(range(121, 141)))
FULL_LABEL_SEEDS = tuple(seed for seeds in SEED_SETS for seed in seeds[:3])
DIFFERENCE = 0.05
T_95 = 2.0930  # 20 seeds, 19 degrees of freedom
MOST_AT_MAXIMUM = 2
NO_ROOM = 0.85
CONSTANT_PAST_ROC = (0.48, 0.52)
CONSTANT_PAST_WORSE = 18
SHUFFLED_PAST_WORSE = 15


def paired(first, second):
    """Mean of first minus second over the seeds, with its 95 % t-interval."""
    difference = np.asarray(first) - np.asarray(second)
    if len(difference) != 20:
        raise ValueError("the interval is for 20 seeds")
    half = T_95 * difference.std(ddof=1) / np.sqrt(20)
    return {"mean": float(difference.mean()), "low": float(difference.mean() - half), "high": float(difference.mean() + half)}


def judge_set(rows):
    """One seed set: its numbers, and every reason why it can't count."""
    def values(arm, metric="pr"):
        return np.array([row["labels"]["300"][arm][metric] for row in rows])

    def at_maximum(arm):
        return sum(row["labels"]["300"][arm]["at_maximum"] or row["pretraining"].get(arm, {}).get("at_maximum", False) for row in rows)

    jepa, labels_only = values("jepa"), values("labels_only")
    constant, shuffled = values("jepa_constant_past"), values("jepa_shuffled_past")
    constant_roc = float(values("jepa_constant_past", "roc").mean())
    lead = paired(jepa, labels_only)
    full = [row["full"] for row in rows if row["full"]]
    invalid = []
    if len(full) != 3 or any(row["labels_only"]["roc"] < 0.80 for row in full):
        invalid.append("labels-only with all labels is below ROC-AUC 0.80")
    if len(full) != 3 or any(row["answer_canary_mlp"]["pr"] < 0.99 for row in full):
        invalid.append("the canary with all labels is below PR-AUC 0.99")
    undecided = [f"{arm} reached a maximum in {at_maximum(arm)} of 20 seeds"
                 for arm in ("jepa", "labels_only") if at_maximum(arm) > MOST_AT_MAXIMUM]
    if labels_only.mean() > NO_ROOM:
        undecided.append("no room: labels-only is already above 0.85")
    kill = {
        "constant past: near chance": CONSTANT_PAST_ROC[0] <= constant_roc <= CONSTANT_PAST_ROC[1],
        "constant past: lead below 0.05": bool((constant - labels_only).mean() < DIFFERENCE),
        "constant past: worse in 18 seeds": bool((constant < jepa).sum() >= CONSTANT_PAST_WORSE),
        "shuffled past: at least 0.05 worse": bool((jepa - shuffled).mean() >= DIFFERENCE),
        "shuffled past: worse in 15 seeds": bool((shuffled < jepa).sum() >= SHUFFLED_PAST_WORSE),
    }
    outcome = "can't tell"
    if lead["mean"] >= DIFFERENCE and lead["low"] > 0:
        outcome = "better"
    elif lead["mean"] <= -DIFFERENCE and lead["high"] < 0:
        outcome = "worse"
    return {
        "outcome": outcome, "lead": lead, "kill_test": kill, "invalid": invalid, "undecided": undecided,
        "constant_past_roc": constant_roc, "constant_past_lead": float((constant - labels_only).mean()),
        "shuffled_past_cost": float((jepa - shuffled).mean()),
        "small": bool(-DIFFERENCE < lead["low"] and lead["high"] < DIFFERENCE),
    }


def verdict(sets):
    results = [judge_set(rows) for rows in sets]
    reasons = [reason for result in results for reason in result["undecided"]]
    final = results[0]["outcome"] if results[0]["outcome"] == results[1]["outcome"] else "can't tell"
    if final == "better":
        reasons += [f"kill test failed, {name}" for result in results for name, good in result["kill_test"].items() if not good]
    if reasons:
        final = "can't tell"
    elif final == "can't tell" and all(result["small"] for result in results):
        reasons.append("no difference that counts")
    invalid = [reason for result in results for reason in result["invalid"]]
    return {"verdict": "invalid" if invalid else final, "reasons": invalid or reasons, "sets": results}
