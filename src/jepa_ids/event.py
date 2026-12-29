import numpy as np

from .errors import GateError


EVENT_METADATA_FIELDS = {
    "arrival_timestamp",
    "event_type",
    "source_group",
    "destination_group",
    "campaign_id",
    "campaign_label",
    "attack_start_timestamp",
}


def synthetic_event_labels(count, sources, event_config):
    campaign_size = event_config["campaign_size"]
    local_campaigns = np.arange(count, dtype=np.int64) // campaign_size
    labels = np.zeros(count, dtype=np.int64)
    for campaign in np.unique(local_campaigns):
        if campaign % 3 == 0:
            continue
        indices = np.flatnonzero(local_campaigns == campaign)
        first = int(campaign % len(indices))
        second = int((campaign + 1) % len(indices))
        labels[indices[first]] = 1
        labels[indices[second]] = 1
    for source in np.unique(sources):
        indices = np.flatnonzero(sources == source)
        if len(np.unique(labels[indices])) == 1:
            labels[indices[0]] = 1 - labels[indices[0]]
    if len(np.unique(labels)) == 1:
        labels[0] = 1 - labels[0]
    return labels


def build_event_metadata(config, count, labels, row_offset, campaign_offset, sources=None):
    event_config = config["data"]["event"]
    campaign_size = event_config["campaign_size"]
    local_campaigns = np.arange(count, dtype=np.int64) // campaign_size
    campaign_ids = campaign_offset + local_campaigns
    arrival = row_offset * 0.25 + np.arange(count, dtype=np.float64) * 0.25
    campaign_labels = np.zeros(len(np.unique(local_campaigns)), dtype=np.int64)
    attack_starts = np.full(len(np.unique(local_campaigns)), -1.0, dtype=np.float64)
    for local_campaign in np.unique(local_campaigns):
        indices = np.flatnonzero(local_campaigns == local_campaign)
        attack_indices = indices[labels[indices] == 1]
        campaign_labels[local_campaign] = int(len(attack_indices) > 0)
        if len(attack_indices):
            attack_starts[local_campaign] = float(np.min(arrival[attack_indices]))
    source_groups = event_config["source_groups"]
    if sources is None:
        sources = np.arange(count, dtype=np.int64) % source_groups
    sources = np.asarray(sources, dtype=np.int64)
    if sources.shape != (count,) or np.any(sources < 0) or np.any(sources >= source_groups):
        raise GateError("Event source groups must match the configured cardinality")
    return {
        "arrival_timestamp": arrival,
        "event_type": np.arange(count, dtype=np.int64) % event_config["event_types"],
        "source_group": sources,
        "destination_group": (np.arange(count, dtype=np.int64) // source_groups) % event_config["destination_groups"],
        "campaign_id": campaign_ids,
        "campaign_label": campaign_labels[local_campaigns],
        "attack_start_timestamp": attack_starts[local_campaigns],
    }


def validate_event_metadata(split):
    metadata = split.metadata
    if metadata is None:
        raise GateError(f"Event split {split.name} has no event metadata")
    missing = EVENT_METADATA_FIELDS - set(metadata)
    if missing:
        raise GateError(f"Event split {split.name} is missing metadata: {sorted(missing)}")
    count = len(split.y)
    for key in EVENT_METADATA_FIELDS:
        if len(metadata[key]) != count:
            raise GateError(f"Event metadata {key} has inconsistent length in {split.name}")
    arrival = np.asarray(metadata["arrival_timestamp"], dtype=np.float64)
    if not np.isfinite(arrival).all() or np.any(np.diff(arrival) < 0):
        raise GateError(f"Event split {split.name} requires finite, nondecreasing arrival timestamps")
    campaign_ids = np.asarray(metadata["campaign_id"], dtype=np.int64)
    campaign_labels = np.asarray(metadata["campaign_label"], dtype=np.int64)
    attack_starts = np.asarray(metadata["attack_start_timestamp"], dtype=np.float64)
    labels = np.asarray(split.y, dtype=np.int64)
    attack_campaigns = 0
    for campaign in np.unique(campaign_ids):
        indices = np.flatnonzero(campaign_ids == campaign)
        expected_label = int(np.any(labels[indices] == 1))
        if np.any(campaign_labels[indices] != expected_label):
            raise GateError(f"Campaign label mismatch in {split.name} campaign {campaign}")
        expected_start = float(np.min(arrival[indices][labels[indices] == 1])) if expected_label else -1.0
        if np.any(attack_starts[indices] != expected_start):
            raise GateError(f"Attack-start mismatch in {split.name} campaign {campaign}")
        attack_campaigns += expected_label
    return {
        "unit": "event",
        "arrival_unit": "event",
        "scoring_unit": "event",
        "events": int(count),
        "campaigns": int(len(np.unique(campaign_ids))),
        "attack_campaigns": int(attack_campaigns),
        "observation_duration_seconds": float(arrival[-1] - arrival[0]) if count else 0.0,
        "roles": {
            "arrival_timestamp": "temporal-order and delay audit only",
            "event_type": "frequency-shortcut audit only",
            "source_group": "frequency-shortcut audit and grouping only",
            "destination_group": "frequency-shortcut audit and grouping only",
            "campaign_id": "campaign evaluation grouping only",
            "campaign_label": "campaign evaluation only",
            "attack_start_timestamp": "delay evaluation only",
        },
        "caution": "Synthetic event metadata tests software and metric semantics only; it is not verified operational telemetry",
    }


def event_detection_metrics(labels, predicted, metadata):
    missing = {"arrival_timestamp", "campaign_id"} - set(metadata)
    if missing:
        raise GateError(f"Event metrics are missing metadata: {sorted(missing)}")
    labels = np.asarray(labels, dtype=np.int64)
    predicted = np.asarray(predicted, dtype=bool)
    arrival = np.asarray(metadata["arrival_timestamp"], dtype=np.float64)
    campaign_ids = np.asarray(metadata["campaign_id"], dtype=np.int64)
    arrays = (labels, predicted, arrival, campaign_ids)
    if any(array.ndim != 1 for array in arrays) or not len(labels) or any(len(array) != len(labels) for array in arrays[1:]):
        raise GateError("Event metrics require equally sized, non-empty 1D labels, predictions, and metadata")
    if not np.isfinite(arrival).all():
        raise GateError("Event metrics require finite arrival timestamps")
    campaigns = []
    for campaign in np.unique(campaign_ids):
        indices = np.flatnonzero(campaign_ids == campaign)
        attack_indices = indices[labels[indices] == 1]
        if not len(attack_indices):
            continue
        attack_start = float(np.min(arrival[attack_indices]))
        true_alerts = indices[(labels[indices] == 1) & predicted[indices] & (arrival[indices] >= attack_start)]
        detected = bool(len(true_alerts))
        first_true_time = float(np.min(arrival[true_alerts])) if detected else None
        benign_alerts = indices[(labels[indices] == 0) & predicted[indices]]
        false_before = int(np.sum(arrival[benign_alerts] < first_true_time)) if detected else None
        campaigns.append({
            "campaign_id": int(campaign),
            "attack_start_timestamp": attack_start,
            "detected": detected,
            "first_true_alert_timestamp": first_true_time,
            "detection_delay_seconds": first_true_time - attack_start if detected else None,
            "false_positives_before_first_true_positive": false_before,
            "false_positives_total": int(len(benign_alerts)),
        })
    detected_campaigns = [campaign for campaign in campaigns if campaign["detected"]]
    delays = [campaign["detection_delay_seconds"] for campaign in detected_campaigns]
    return {
        "arrival_unit": "event",
        "scoring_unit": "event",
        "buffering_delay_seconds": 0.0,
        "streaming_status": "synthetic_offline_fixture_not_streaming_proof",
        "attack_campaigns": len(campaigns),
        "detected_campaigns": len(detected_campaigns),
        "campaign_detection_rate": len(detected_campaigns) / len(campaigns) if campaigns else None,
        "detection_delay_seconds": {
            "mean": float(np.mean(delays)) if delays else None,
            "median": float(np.median(delays)) if delays else None,
            "max": float(np.max(delays)) if delays else None,
        },
        "false_positives_before_first_true_positive": int(sum(campaign["false_positives_before_first_true_positive"] for campaign in detected_campaigns)),
        "false_positives_in_undetected_campaigns": int(sum(campaign["false_positives_total"] for campaign in campaigns if not campaign["detected"])),
        "undetected_campaign_ids": [campaign["campaign_id"] for campaign in campaigns if not campaign["detected"]],
        "campaigns": campaigns,
        "event_to_alert_latency_seconds": None,
        "event_to_alert_latency_reason": "Offline batch scoring does not measure streaming inference or alert-delivery latency",
        "caution": "Detection delays are synthetic timestamp differences to the first predicted attack event, not operational detection-delay measurements",
    }


def first_event_detection_metrics(labels, predicted, metadata):
    """First-event recall over the FIRST attack event of each declared attack campaign.

    Phase C metrics slice (draft EXP-005 primary metric, together with campaign
    detection rate). The first attack event of a campaign is identified by the
    fixture's own attack_start_timestamp — the earliest arrival among the campaign's
    attack-labeled events — never by row order, family name, or score. A campaign's
    first event is scorable only when that event is itself one of the scored rows:
    unit=event scores every event, while dense_event scores target (last) window
    positions only, so a first attack event that falls in a context-only stream
    position (before the first window target) or was removed by row capping has no
    score. Such campaigns are reported as not_scorable and excluded from the recall
    denominator — never counted as misses and never guessed. Inconsistent campaign
    metadata fails closed.
    """
    required = {"arrival_timestamp", "campaign_id", "campaign_label", "attack_start_timestamp"}
    missing = required - set(metadata)
    if missing:
        raise GateError(f"First-event metrics are missing metadata: {sorted(missing)}")
    labels = np.asarray(labels, dtype=np.int64)
    predicted = np.asarray(predicted, dtype=bool)
    arrival = np.asarray(metadata["arrival_timestamp"], dtype=np.float64)
    campaign_ids = np.asarray(metadata["campaign_id"], dtype=np.int64)
    campaign_labels = np.asarray(metadata["campaign_label"], dtype=np.int64)
    attack_starts = np.asarray(metadata["attack_start_timestamp"], dtype=np.float64)
    arrays = (labels, predicted, arrival, campaign_ids, campaign_labels, attack_starts)
    if any(array.ndim != 1 for array in arrays) or not len(labels) or any(len(array) != len(labels) for array in arrays[1:]):
        raise GateError("First-event metrics require equally sized, non-empty 1D labels, predictions, and metadata")
    if not np.isfinite(arrival).all():
        raise GateError("First-event metrics require finite arrival timestamps")
    campaigns = []
    for campaign in np.unique(campaign_ids):
        indices = np.flatnonzero(campaign_ids == campaign)
        campaign_label = int(campaign_labels[indices][0])
        attack_start = float(attack_starts[indices][0])
        if np.any(campaign_labels[indices] != campaign_label) or np.any(attack_starts[indices] != attack_start):
            raise GateError(f"First-event metrics require uniform campaign metadata in campaign {campaign}")
        attack_indices = indices[labels[indices] == 1]
        if campaign_label == 0:
            if len(attack_indices) or attack_start != -1.0:
                raise GateError(f"First-event metrics found attack rows or an attack start in benign campaign {campaign}")
            continue
        if not np.isfinite(attack_start) or attack_start == -1.0:
            raise GateError(f"First-event metrics require a finite attack start for attack campaign {campaign}")
        if len(attack_indices) and float(np.min(arrival[attack_indices])) < attack_start:
            raise GateError(f"First-event metrics found an attack row before the declared attack start in campaign {campaign}")
        first_rows = attack_indices[arrival[attack_indices] == attack_start]
        if len(first_rows) > 1:
            raise GateError(f"First-event metrics cannot identify a unique first attack event in campaign {campaign} (tied attack-start arrivals)")
        scorable = bool(len(first_rows))
        campaigns.append({
            "campaign_id": int(campaign),
            "attack_start_timestamp": attack_start,
            "first_event_scorable": scorable,
            "first_event_arrival_timestamp": float(arrival[first_rows[0]]) if scorable else None,
            "detected": bool(predicted[first_rows[0]]) if scorable else None,
        })
    scorable_campaigns = [campaign for campaign in campaigns if campaign["first_event_scorable"]]
    detected_campaigns = [campaign for campaign in scorable_campaigns if campaign["detected"]]
    return {
        "metric": "first_event_recall",
        "definition": "Recall over the first attack-labeled event of each declared attack campaign (campaign_label == 1), identified by the fixture's attack_start_timestamp; never inferred from row order, family names, or per-event PR-AUC.",
        "attack_campaigns": len(campaigns),
        "first_events_scorable": len(scorable_campaigns),
        "first_events_not_scorable": len(campaigns) - len(scorable_campaigns),
        "not_scorable_reason": "The first attack event is not one of the scored rows (dense_event scores target window positions only, so a first attack event in a context-only stream position before the first window target, or a row removed by capping, has no score); not-scorable campaigns are excluded from the recall denominator and are not counted as misses.",
        "first_events_detected": len(detected_campaigns),
        "first_event_recall": len(detected_campaigns) / len(scorable_campaigns) if scorable_campaigns else None,
        "campaigns": campaigns,
        "caution": "Synthetic fixture metadata tests metric semantics only; it is not verified operational telemetry. Campaigns with no scored rows at all are not visible to this evaluator.",
    }
