import math

import numpy as np

from .errors import GateError


UNAVAILABLE_OPERATIONAL_METRICS = {
    "false_alerts_per_day": "No timestamps or observation-window duration are available in the smoke data.",
    "detection_delay_seconds": "No event timestamps or attack-start annotations are available in the smoke data.",
}


def _finite(value):
    return float(value) if value is not None and math.isfinite(float(value)) else None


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
        "f1": _finite(f1),
        "pr_auc_average_precision": _finite(average_precision(y, scores)),
        "roc_auc": _finite(roc_auc(y, scores)),
        **calibration_metrics(y, scores),
        "false_alerts_per_day": None,
        "detection_delay_seconds": None,
        "unavailable_metrics": dict(UNAVAILABLE_OPERATIONAL_METRICS),
    }
    return result


def select_validation_threshold(y, scores, target_fpr):
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if len(y) == 0 or set(y.tolist()) != {0, 1}:
        raise GateError("Validation threshold selection requires both binary classes")
    candidates = np.unique(scores)
    candidates = np.r_[candidates, np.nextafter(float(np.max(scores)), float("inf"))]
    best = None
    for threshold in candidates:
        metrics = classification_metrics(y, scores, float(threshold))
        fpr = metrics["false_positive_rate"]
        recall = metrics["recall"]
        if fpr is None or recall is None or fpr > target_fpr + 1e-12:
            continue
        key = (recall, -fpr, float(threshold))
        if best is None or key > best[0]:
            best = (key, float(threshold), metrics)
    if best is None:
        raise GateError("No validation threshold satisfies the requested false-positive rate")
    return {
        "threshold": best[1],
        "target_fpr": float(target_fpr),
        "selection_split": "validation",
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
        "precision",
        "f1",
        "brier_score",
        "expected_calibration_error",
        "latency_ms_per_sequence",
        "throughput_sequences_per_second",
    )
    aggregate = {"seed_count": len(records), "confidence_interval_method": "normal approximation; exploratory with small seed counts"}
    for key in keys:
        values = [float(record["test"][key]) for record in records if record["test"].get(key) is not None]
        if not values:
            aggregate[key] = None
            continue
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        margin = 1.96 * std / math.sqrt(len(values)) if len(values) > 1 else 0.0
        aggregate[key] = {
            "mean": mean,
            "std": std,
            "ci95_normal": [mean - margin, mean + margin],
            "values": values,
        }
    return aggregate
