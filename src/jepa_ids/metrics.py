import math

import numpy as np

from .errors import GateError


UNAVAILABLE_OPERATIONAL_METRICS = {
    "false_alerts_per_day": "No timestamps or observation-window duration are available in the smoke data.",
    "detection_delay_seconds": "No event timestamps or attack-start annotations are available in the smoke data.",
}


def _finite(value):
    return float(value) if value is not None and math.isfinite(float(value)) else None


def wilson_interval(successes, total, z=1.96):
    if not total:
        return None
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return [center - margin, center + margin]


def binary_confusion(y, scores, threshold):
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    predicted = scores >= threshold
    positive = y == 1
    negative = y == 0
    tp = int(np.sum(predicted & positive))
    fp = int(np.sum(predicted & negative))
    tn = int(np.sum(~predicted & negative))
    fn = int(np.sum(~predicted & positive))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def average_precision(y, scores):
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(np.sum(y == 1))
    if positives == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    sorted_y = y[order]
    sorted_scores = scores[order]
    distinct = np.where(np.diff(sorted_scores))[0]
    threshold_indices = np.r_[distinct, len(y) - 1]
    tp = np.cumsum(sorted_y)[threshold_indices]
    fp = (threshold_indices + 1) - tp
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / positives
    return float(np.sum((recall - np.r_[0, recall[:-1]]) * precision))


def roc_auc(y, scores):
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(y), dtype=np.float64)
    start = 0
    while start < len(y):
        end = start + 1
        while end < len(y) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    rank_sum = float(np.sum(ranks[y == 1]))
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def calibration_metrics(y, scores, bins=10):
    y = np.asarray(y, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    brier = float(np.mean((scores - y) ** 2))
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for index in range(bins):
        lower = edges[index]
        upper = edges[index + 1]
        mask = (scores >= lower) & (scores < upper if index < bins - 1 else scores <= upper)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(scores[mask])) - float(np.mean(y[mask])))
    return {"brier_score": brier, "expected_calibration_error": float(ece), "calibration_bins": bins}


def constant_score_arms(rows):
    """Arm and seed pairs that give every test row the same score, so their metrics say nothing."""
    scores = {}
    for row in rows:
        if row["split"] == "test":
            scores.setdefault(f"{row['arm']} seed {row['seed']}", set()).add(float(row["score"]))
    return sorted(name for name, values in scores.items() if len(values) == 1)


def classification_metrics(y, scores, threshold):
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if len(y) == 0 or len(y) != len(scores):
        raise GateError("Metrics require equally sized, non-empty labels and scores")
    confusion = binary_confusion(y, scores, threshold)
    tp, fp, tn, fn = (confusion[key] for key in ("tp", "fp", "tn", "fn"))
    recall = tp / (tp + fn) if tp + fn else None
    fpr = fp / (fp + tn) if fp + tn else None
    precision = tp / (tp + fp) if tp + fp else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    result = {
        "threshold": float(threshold),
        "support": int(len(y)),
        "confusion": confusion,
        "accuracy": float((tp + tn) / len(y)),
        "precision": _finite(precision),
        "recall": _finite(recall),
        "false_positive_rate": _finite(fpr),
        "false_positives_per_10k_benign": _finite(fpr * 10000 if fpr is not None else None),
        "recall_wilson95": wilson_interval(tp, tp + fn),
        "false_positive_rate_wilson95": wilson_interval(fp, fp + tn),
        "f1": _finite(f1),
        "pr_auc_average_precision": _finite(average_precision(y, scores)),
        "roc_auc": _finite(roc_auc(y, scores)),
        **calibration_metrics(y, scores),
        "false_alerts_per_day": None,
        "detection_delay_seconds": None,
        "unavailable_metrics": dict(UNAVAILABLE_OPERATIONAL_METRICS),
        "uncertainty_caution": "Wilson intervals treat rows as independent; overlapping windows and grouped captures require group-aware intervals",
        "operational_rate_caution": "False positives per 10k benign is measured at the saved evaluation prior and is not an operational forecast",
    }
    return result


def family_classification_metrics(y, families, scores, threshold):
    y = np.asarray(y, dtype=np.int64)
    families = np.asarray(families).astype(str)
    scores = np.asarray(scores, dtype=np.float64)
    if len(y) == 0 or len(y) != len(scores) or len(y) != len(families):
        raise GateError("Family metrics require equally sized, non-empty labels, families, and scores")
    result = {}
    for family in sorted(set(families.tolist())):
        mask = families == family
        result[family] = classification_metrics(y[mask], scores[mask], threshold)
    return result


def select_validation_threshold(y, scores, target_fpr, min_recall=0.0, selection_split="validation"):
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if len(y) == 0 or set(y.tolist()) != {0, 1}:
        raise GateError("Threshold selection requires both binary classes")
    if not math.isfinite(min_recall) or not 0 <= min_recall <= 1:
        raise GateError("min_recall must be finite and between 0 and 1")
    if selection_split not in {"training", "validation", "calibration"}:
        raise GateError("selection_split must be training, validation, or calibration")
    candidates = np.unique(scores)
    candidates = np.r_[candidates, np.nextafter(float(np.max(scores)), float("inf"))]
    best = None
    for threshold in candidates:
        metrics = classification_metrics(y, scores, float(threshold))
        fpr = metrics["false_positive_rate"]
        recall = metrics["recall"]
        if fpr is None or recall is None or fpr > target_fpr + 1e-12 or recall + 1e-12 < min_recall:
            continue
        key = (recall, -fpr, float(threshold))
        if best is None or key > best[0]:
            best = (key, float(threshold), metrics)
    if best is None:
        raise GateError(
            f"No {selection_split} threshold satisfies target FPR {target_fpr} and minimum recall {min_recall}"
        )
    return {
        "threshold": best[1],
        "target_fpr": float(target_fpr),
        "min_recall": float(min_recall),
        "selection_split": selection_split,
        "selection_metrics": best[2],
        "validation_metrics": best[2],
    }


def aggregate_seed_metrics(records):
    if not records:
        raise GateError("Cannot aggregate an empty seed record set")
    keys = (
        "pr_auc_average_precision",
        "roc_auc",
        "recall",
        "false_positive_rate",
        "false_positives_per_10k_benign",
        "precision",
        "f1",
        "brier_score",
        "expected_calibration_error",
        "latency_ms_per_sequence",
        "throughput_sequences_per_second",
    )
    aggregate = {
        "seed_count": len(records),
        "confidence_interval_method": "normal approximation across seeds only; grouped split intervals are still required",
    }
    for key in keys:
        values = [float(record["test"][key]) for record in records if record["test"].get(key) is not None]
        if not values:
            aggregate[key] = None
            continue
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        margin = 1.96 * std / math.sqrt(len(values)) if len(values) > 1 else None
        aggregate[key] = {
            "mean": mean,
            "std": std,
            "ci95_normal": [mean - margin, mean + margin] if margin is not None else None,
            "ci95_reason": None if margin is not None else "At least two independent seeds are required; this is not grouped split uncertainty",
            "values": values,
        }
    return aggregate


def alert_report(rows, arms):
    """How many alerts each arm and seed raised on the test rows, or "unknown" if the scores can't tell."""
    report = {}
    for arm, seed in arms:
        own = [row for row in rows if row["split"] == "test" and (row["arm"], str(row["seed"])) == (arm, str(seed))]
        scores = [float(row["score"]) for row in own]
        reason = None
        if not scores:
            reason = "no row was scored"
        elif not all(map(math.isfinite, scores)):
            reason = "a score isn't a finite number"
        elif len(set(scores)) == 1:
            reason = "every row got the same score"
        if reason:
            value = {"scored": len(own), "alerts": "unknown", "reason": reason}
        else:
            value = {"scored": len(own), "alerts": sum(score >= float(row["threshold"]) for score, row in zip(scores, own))}
        report[f"{arm} seed {seed}"] = value
    return report


def alert_step_warnings(rows, evaluation):
    """One sentence per selection split that is too small for the false-alert target to allow even one alert."""
    target = evaluation["target_fpr"]
    overrides = evaluation.get("threshold_source_overrides", {})
    benign = {}
    for row in rows:
        split = row["split"]
        if split == overrides.get(row["arm"], evaluation["threshold_source"]):
            counts = benign.setdefault(split, {})
            model = (row["arm"], str(row["seed"]))
            counts[model] = counts.get(model, 0) + (int(row["label"]) == 0)
    return [
        f"{split} has {count} benign rows, so one false alert is already {100 / count:.3g} %; "
        f"the target of {100 * target:.3g} % means no false alert at all"
        for split, counts in sorted(benign.items())
        for count in sorted(set(counts.values()))
        if count and 0 < target < 1 / count - 1e-12  # the same margin as in select_validation_threshold
    ]


def alert_cells(test, alerts):
    """Recall and false-positive rate for a table. Both count alerts, so they are unknown if the alerts are."""
    if alerts["alerts"] == "unknown":
        return "unknown | unknown"
    return f"{test['recall']:.6f} | {test['false_positive_rate']:.6f}"
