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


def per_position_dense_event_metrics(labels_per_position, scores_per_position, threshold):
    """Per-position dense-event metrics — fail closed without genuine per-position labels.

    Phase C metrics slice. The current dense_event data contract exposes row labels
    for the TARGET (last) window position only (data.py `_dense_event_split`;
    runner.py `_target_position_metadata`); context-position labels do not exist.
    Per-position metrics must therefore never be fabricated by broadcasting the
    target label to context positions. This function is the single request surface:
    it raises GateError with the precise data-contract reason when per-position
    labels are absent, and only computes when a future data slice supplies genuine
    per-position labels.
    """
    if labels_per_position is None:
        raise GateError(
            "Per-position dense-event metrics require per-position labels, but the "
            "dense_event data contract exposes row labels for the target (last) window "
            "position only; context-position labels do not exist and must not be "
            "fabricated from the target label (data-slice follow-up)"
        )
    if scores_per_position is None:
        raise GateError("Per-position dense-event metrics require per-position scores as well as labels")
    labels = np.asarray(labels_per_position, dtype=np.int64)
    scores = np.asarray(scores_per_position, dtype=np.float64)
    if labels.ndim != 2 or scores.shape != labels.shape or not labels.shape[0]:
        raise GateError("Per-position metrics require equally shaped, non-empty 2D (rows, positions) labels and scores")
    return {
        "positions": int(labels.shape[1]),
        "target_position": "last",
        "per_position": {
            f"position_{position}": classification_metrics(labels[:, position], scores[:, position], threshold)
            for position in range(labels.shape[1])
        },
        "caution": "Computed only from genuine per-position labels supplied by the caller; the current dense_event data contract does not provide them for context positions.",
    }


def _seed_value_aggregate(values):
    present = [float(value) for value in values if value is not None]
    if not present:
        return {
            "mean": None,
            "min": None,
            "max": None,
            "values": [],
            "seed_count": 0,
            "reason": "No seed produced a defined value for this metric",
        }
    return {
        "mean": float(np.mean(present)),
        "min": float(np.min(present)),
        "max": float(np.max(present)),
        "values": present,
        "seed_count": len(present),
        "reason": None,
    }


def aggregate_campaign_evaluation(records, evaluation, split="test"):
    """Campaign-level evaluator aggregated across seeds (Phase C metrics slice).

    A SEPARATE evaluator: per-seed campaign detection and first-event recall come from
    each record's saved event_metrics / first_event_metrics — predicted labels at that
    record's frozen, calibration-selected threshold — and are never inferred from
    per-event PR-AUC or any per-event classification metric. Missing campaign blocks
    fail closed rather than falling back to per-event scores.
    """
    if not records:
        raise GateError("Campaign evaluation requires at least one arm/seed record")
    required_event = ("attack_campaigns", "detected_campaigns", "campaign_detection_rate")
    required_first = (
        "attack_campaigns",
        "first_events_scorable",
        "first_events_not_scorable",
        "first_events_detected",
        "first_event_recall",
    )
    per_arm = {}
    for record in records:
        arm = record.get("arm")
        seed = record.get("seed")
        event = (record.get("event_metrics") or {}).get(split)
        first = (record.get("first_event_metrics") or {}).get(split)
        if event is None or first is None:
            raise GateError(
                f"Campaign evaluation requires saved event_metrics and first_event_metrics for {arm} seed {seed} "
                f"split {split}; refusing to infer campaign metrics from per-event scores"
            )
        missing = [key for key in required_event if key not in event] + [key for key in required_first if key not in first]
        if missing:
            raise GateError(f"Campaign evaluation for {arm} seed {seed} split {split} is missing keys: {missing}")
        selection = record.get("threshold_selection") or {}
        per_arm.setdefault(arm, []).append({
            "seed": seed,
            "threshold": selection.get("threshold"),
            "threshold_source": selection.get("selection_split"),
            "attack_campaigns": event["attack_campaigns"],
            "detected_campaigns": event["detected_campaigns"],
            "campaign_detection_rate": event["campaign_detection_rate"],
            "first_event_attack_campaigns": first["attack_campaigns"],
            "first_events_scorable": first["first_events_scorable"],
            "first_events_not_scorable": first["first_events_not_scorable"],
            "first_events_detected": first["first_events_detected"],
            "first_event_recall": first["first_event_recall"],
        })
    arms = {}
    for arm, entries in per_arm.items():
        entries.sort(key=lambda entry: entry["seed"])
        arms[arm] = {
            "seeds": [entry["seed"] for entry in entries],
            "per_seed": entries,
            "campaign_detection_rate": _seed_value_aggregate([entry["campaign_detection_rate"] for entry in entries]),
            "first_event_recall": _seed_value_aggregate([entry["first_event_recall"] for entry in entries]),
        }
    return {
        "evaluation_level": "campaign detection and first-event recall",
        "separate_evaluator": True,
        "never_inferred_from": "per-event PR-AUC or per-event classification metrics; per-seed values are computed from saved predicted labels at each record's frozen threshold",
        "split": split,
        "budget": {
            "threshold_source": evaluation.get("threshold_source"),
            "target_fpr": evaluation.get("target_fpr"),
            "min_validation_recall": evaluation.get("min_validation_recall"),
            "threshold_source_overrides": evaluation.get("threshold_source_overrides", {}),
            "frozen_before_test_evaluation": True,
            "caution": "The target FPR is a smoke configuration, not a pre-registered operational budget; the selection-split FPR does not guarantee the test FPR under shift; thresholds were selected without test-set tuning.",
        },
        "arms": arms,
        "aggregation_caution": "Mean/min/max across seeds only; this is not grouped-split uncertainty. Campaign correlation is evaluated separately from per-event classification and is never inferred from per-event PR-AUC.",
    }
