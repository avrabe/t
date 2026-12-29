import hashlib
import json
import math
from pathlib import Path

from .arms import (
    CONTROLLED_TEMPORAL_ARMS,
    DENSE_EVENT_UNIT_ARMS,
    EVENT_UNIT_ARMS,
    SUPPORTED_BASE_ARMS,
    TEMPORAL_OBJECTIVE_ARMS,
    base_arm_name,
    control_kind,
)
from .errors import GateError


DEFAULT_CONFIG = {
    "seed": 42,
    "seeds": [42],
    "device": "auto",
    "data": {
        "kind": "synthetic",
        "unit": "window",
        "features": 8,
        "sequence_length": 4,
        "train_sequences": None,
        "validation_sequences": None,
        "calibration_sequences": None,
        "test_sequences": None,
        "window_label_policy": "mixed",
        "quality_gate": "research",
        "reference_path": None,
        "reference_sha256": None,
        "max_rows_per_source_label": 32,
        "max_sequences_per_split": None,
        "capture_groups": 1,
        "event": {
            "event_types": 4,
            "source_groups": 6,
            "destination_groups": 4,
            "campaign_size": 8,
        },
    },
    "model": {
        "hidden_dim": 16,
        "latent_dim": 8,
        "learning_rate": 0.01,
        "pretrain_epochs": 2,
        "detector_epochs": 3,
        "baseline_epochs": 4,
        "batch_size": 16,
        "plateau_patience": None,
        "plateau_min_delta": 0.0,
        "pca_components": 4,
        "dependency_threshold": 0.5,
        "frequency_smoothing": 1.0,
    },
    "evaluation": {
        "target_fpr": 0.05,
        "min_validation_recall": 0.05,
        "threshold_source": "validation",
        "threshold_source_overrides": {},
    },
    "controls": {
        "grouped_folds": 0,
    },
    "arms": ["supervised_mlp", "temporal_jepa"],
}


def _merge(base, override):
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path):
    config_path = Path(path)
    if not config_path.is_file():
        raise GateError(f"Config file does not exist: {config_path}")
    try:
        raw = json.loads(config_path.read_text())
    except json.JSONDecodeError as error:
        raise GateError(f"Invalid JSON config {config_path}: {error}") from error
    if not isinstance(raw, dict):
        raise GateError("Config root must be a JSON object")
    config = _merge(DEFAULT_CONFIG, raw)
    validate_config(config)
    return config


def validate_config(config):
    if config.get("device") not in {"auto", "cpu", "cuda", "mps"}:
        raise GateError("device must be one of auto, cpu, cuda, or mps")
    seed = config.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise GateError("seed must be a non-negative integer")
    seeds = config.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(
        not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 for seed in seeds
    ) or len(set(seeds)) != len(seeds):
        raise GateError("seeds must be a non-empty list of unique non-negative integers")
    arms = config.get("arms")
    if not isinstance(arms, list) or not arms or any(
        not isinstance(arm, str) or base_arm_name(arm) not in SUPPORTED_BASE_ARMS for arm in arms
    ):
        raise GateError("arms contain an unsupported model")
    if len(set(arms)) != len(arms):
        raise GateError("arms must not contain duplicates")
    for arm in arms:
        kind = control_kind(arm)
        if kind is not None and base_arm_name(arm) != "supervised_linear":
            raise GateError(f"Control suffixes are restricted to supervised_linear: {arm}")
    data = config.get("data", {})
    if data.get("kind") not in {"synthetic", "reference"}:
        raise GateError("data.kind must be synthetic or reference")
    unit = data.get("unit", "window")
    if unit not in {"window", "event", "dense_event"}:
        raise GateError("data.unit must be window, event, or dense_event")
    if unit == "event":
        if data["kind"] != "synthetic":
            raise GateError("event-unit loading currently requires an approved synthetic event fixture")
        if any(base_arm_name(arm) not in EVENT_UNIT_ARMS for arm in arms):
            raise GateError("event-unit configs support only event-compatible control arms")
    if unit == "dense_event":
        if data["kind"] != "synthetic":
            raise GateError("dense_event-unit loading currently requires an approved synthetic event fixture")
        if any(base_arm_name(arm) not in DENSE_EVENT_UNIT_ARMS for arm in arms):
            raise GateError("dense_event-unit configs support only dense-event-compatible arms")
    # CONSCIOUS RULE EXTENSION (Phase C controls slice; see arms.py DENSE_EVENT_UNIT_ARMS):
    # frequency/PCA/dependency controls are allowed for unit in {"event", "dense_event"}.
    # dense_event carries per-position event metadata, and the runner feeds
    # metadata-consuming controls the target-position row view
    # (runner._target_position_metadata — the same view predictions.csv writes), so
    # their metadata needs are well-defined on the identical Phase C data. The
    # alternative (separate target-position event-unit views) was rejected: it would
    # generate DIFFERENT data (different data_sha256), breaking the matched-control
    # requirement (plan sections 9/12). unit=window still fails closed: it has no
    # event metadata at all.
    if any(base_arm_name(arm) in {"frequency_control", "pca_control", "dependency_control"} for arm in arms) and unit not in {"event", "dense_event"}:
        raise GateError("frequency, PCA, and dependency controls require data.unit: event or dense_event")
    for key in ("features", "sequence_length", "max_rows_per_source_label"):
        value = data.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise GateError(f"data.{key} must be a positive integer")
    if data["kind"] == "synthetic":
        for key in ("train_sequences", "validation_sequences", "test_sequences"):
            value = data.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise GateError(f"data.{key} must be a positive integer for synthetic data")
        calibration_sequences = data.get("calibration_sequences")
        if calibration_sequences is not None and (
            not isinstance(calibration_sequences, int) or isinstance(calibration_sequences, bool) or calibration_sequences <= 0
        ):
            raise GateError("data.calibration_sequences must be null or a positive integer for synthetic data")
    if data.get("window_label_policy") not in {"mixed", "binary_homogeneous", "family_homogeneous"}:
        raise GateError("data.window_label_policy must be mixed, binary_homogeneous, or family_homogeneous")
    if data.get("quality_gate") not in {"smoke", "research"}:
        raise GateError("data.quality_gate must be smoke or research")
    if data["features"] < 3:
        raise GateError("data.features must be at least 3 for the synthetic smoke signal")
    if unit == "window" and data["sequence_length"] < 2:
        raise GateError("data.sequence_length must be at least 2 for window data")
    if unit == "event" and data["sequence_length"] != 1:
        raise GateError("data.sequence_length must be 1 for single-event data")
    if unit == "dense_event" and data["sequence_length"] < 2:
        raise GateError("data.sequence_length must be at least 2 for dense_event data (past-context window W)")
    event_config = data.get("event", {})
    for key in ("event_types", "source_groups", "destination_groups", "campaign_size"):
        value = event_config.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise GateError(f"data.event.{key} must be a positive integer")
    if event_config["campaign_size"] < 2:
        raise GateError("data.event.campaign_size must be at least 2")
    max_sequences = data.get("max_sequences_per_split")
    if max_sequences is not None and (not isinstance(max_sequences, int) or isinstance(max_sequences, bool) or max_sequences <= 0):
        raise GateError("data.max_sequences_per_split must be null or a positive integer")
    capture_groups = data.get("capture_groups", 1)
    if not isinstance(capture_groups, int) or isinstance(capture_groups, bool) or capture_groups <= 0:
        raise GateError("data.capture_groups must be a positive integer")
    if unit in {"event", "dense_event"} and capture_groups > event_config["source_groups"]:
        raise GateError("data.capture_groups cannot exceed data.event.source_groups for event data")
    if capture_groups > 1:
        if data["kind"] != "synthetic":
            raise GateError("data.capture_groups greater than 1 is supported only for synthetic fixtures")
        for key in ("train_sequences", "validation_sequences", "test_sequences"):
            if data.get(key) < 2 * capture_groups:
                raise GateError(f"data.{key} must provide at least two rows per capture group")
        calibration = data.get("calibration_sequences")
        if calibration is not None and calibration < 2 * capture_groups:
            raise GateError("data.calibration_sequences must provide at least two rows per capture group")
    controls = config.get("controls", {})
    grouped_folds = controls.get("grouped_folds", 0)
    if not isinstance(grouped_folds, int) or isinstance(grouped_folds, bool) or grouped_folds < 0:
        raise GateError("controls.grouped_folds must be a non-negative integer")
    if grouped_folds and (data["kind"] != "synthetic" or capture_groups < grouped_folds + 3):
        raise GateError("grouped folds require synthetic data and at least grouped_folds + 3 capture groups")
    representation = controls.get("representation", {})
    if not isinstance(representation, dict):
        raise GateError("controls.representation must be an object")
    if set(representation) - {"enabled", "family_granularities", "conditions", "seed"}:
        raise GateError("controls.representation contains unsupported fields")
    enabled = representation.get("enabled", False)
    if not isinstance(enabled, bool):
        raise GateError("controls.representation.enabled must be boolean")
    if enabled:
        if data["kind"] != "synthetic" or unit != "window":
            raise GateError("representation controls require synthetic window data")
        if not any(base_arm_name(arm) in TEMPORAL_OBJECTIVE_ARMS for arm in arms):
            raise GateError("representation controls require a temporal objective arm")
        granularities = representation.get("family_granularities")
        if not isinstance(granularities, dict) or not granularities:
            raise GateError("representation controls require family_granularities")
        for level, mapping in granularities.items():
            if not isinstance(level, str) or not level or not isinstance(mapping, dict) or not mapping:
                raise GateError("family granularity levels must be non-empty objects")
            if any(not isinstance(key, str) or not isinstance(value, str) or not key or not value for key, value in mapping.items()):
                raise GateError("family granularity mappings must contain non-empty strings")
        conditions = representation.get("conditions")
        if not isinstance(conditions, dict) or not conditions:
            raise GateError("representation controls require at least one robustness condition")
        if set(conditions) - {"noise", "covariate_drift", "signal_suppression"}:
            raise GateError("representation controls contain an unsupported robustness condition")
        for name, options in conditions.items():
            if not isinstance(options, dict) or set(options) != {"severity"}:
                raise GateError(f"robustness condition {name} requires only severity")
            severity = options["severity"]
            if not isinstance(severity, (int, float)) or isinstance(severity, bool) or not math.isfinite(severity) or severity <= 0:
                raise GateError(f"robustness condition {name} requires finite positive severity")
            if name == "signal_suppression" and severity > 1:
                raise GateError("signal_suppression severity must not exceed 1")
        audit_seed = representation.get("seed", 0)
        if not isinstance(audit_seed, int) or isinstance(audit_seed, bool) or audit_seed < 0:
            raise GateError("controls.representation.seed must be a non-negative integer")
    if data["kind"] == "reference":
        if not data.get("reference_path"):
            raise GateError("reference data requires data.reference_path")
        digest = data.get("reference_sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise GateError("reference data requires a lowercase SHA-256 data.reference_sha256")
    model = config.get("model", {})
    for key in ("hidden_dim", "latent_dim", "pretrain_epochs", "detector_epochs", "baseline_epochs", "batch_size"):
        value = model.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise GateError(f"model.{key} must be a positive integer")
    if not isinstance(model.get("learning_rate"), (int, float)) or isinstance(model.get("learning_rate"), bool) or not math.isfinite(model["learning_rate"]) or model["learning_rate"] <= 0:
        raise GateError("model.learning_rate must be finite and positive")
    plateau_patience = model.get("plateau_patience")
    if plateau_patience is not None and (
        not isinstance(plateau_patience, int) or isinstance(plateau_patience, bool) or plateau_patience <= 0
    ):
        raise GateError("model.plateau_patience must be null or a positive integer")
    plateau_min_delta = model.get("plateau_min_delta", 0.0)
    if not isinstance(plateau_min_delta, (int, float)) or isinstance(plateau_min_delta, bool) or not math.isfinite(plateau_min_delta) or plateau_min_delta < 0:
        raise GateError("model.plateau_min_delta must be finite and non-negative")
    overrides = model.get("arm_overrides", {})
    if not isinstance(overrides, dict) or any(arm not in arms for arm in overrides):
        raise GateError("model.arm_overrides must be an object keyed by configured arms")
    for arm, options in overrides.items():
        if arm not in CONTROLLED_TEMPORAL_ARMS or not isinstance(options, dict):
            raise GateError("model.arm_overrides are restricted to controlled temporal arms")
        if set(options) - {"target_layer", "hybrid_value_weight", "variance_weight"}:
            raise GateError(f"unsupported arm override for {arm}")
        target_layer = options.get("target_layer", "final")
        if target_layer not in {"final", "intermediate", "multidepth"}:
            raise GateError(f"invalid target layer for {arm}")
        if arm == "temporal_hybrid" and target_layer != "final":
            raise GateError("temporal_hybrid requires the final target layer")
        if target_layer != "final" and model["hidden_dim"] != model["latent_dim"]:
            raise GateError("intermediate and multi-depth targets require hidden_dim == latent_dim")
        for key in ("hybrid_value_weight", "variance_weight"):
            if key in options and (
                not isinstance(options[key], (int, float)) or isinstance(options[key], bool)
                or not math.isfinite(options[key]) or options[key] < 0
            ):
                raise GateError(f"{key} must be finite and non-negative")
    if "temporal_hybrid" in arms and model["latent_dim"] > data["features"]:
        raise GateError("temporal_hybrid requires model.latent_dim <= data.features")
    for arm in ("temporal_target_intermediate", "temporal_target_multidepth"):
        if arm in arms and model["hidden_dim"] != model["latent_dim"]:
            raise GateError(f"{arm} requires hidden_dim == latent_dim")
    pca_components = model.get("pca_components", 4)
    if not isinstance(pca_components, int) or isinstance(pca_components, bool) or pca_components <= 0:
        raise GateError("model.pca_components must be a positive integer")
    if pca_components > data["features"] * data["sequence_length"]:
        raise GateError("model.pca_components cannot exceed the flattened feature count")
    dependency_threshold = model.get("dependency_threshold", 0.5)
    if not isinstance(dependency_threshold, (int, float)) or isinstance(dependency_threshold, bool) or not math.isfinite(dependency_threshold) or not 0 <= dependency_threshold <= 1:
        raise GateError("model.dependency_threshold must be finite and between 0 and 1")
    frequency_smoothing = model.get("frequency_smoothing", 1.0)
    if not isinstance(frequency_smoothing, (int, float)) or isinstance(frequency_smoothing, bool) or not math.isfinite(frequency_smoothing) or frequency_smoothing <= 0:
        raise GateError("model.frequency_smoothing must be finite and positive")
    if "temporal_value_only" in arms and model["latent_dim"] > data["features"]:
        raise GateError("temporal_value_only requires model.latent_dim <= data.features")
    evaluation = config.get("evaluation", {})
    target_fpr = evaluation.get("target_fpr")
    if not isinstance(target_fpr, (int, float)) or isinstance(target_fpr, bool) or not math.isfinite(target_fpr) or not 0 <= target_fpr <= 1:
        raise GateError("evaluation.target_fpr must be finite and between 0 and 1")
    threshold_sources = {"training", "validation", "calibration"}
    if evaluation.get("threshold_source") not in threshold_sources:
        raise GateError("evaluation.threshold_source must be training, validation, or calibration")
    overrides = evaluation.get("threshold_source_overrides", {})
    if not isinstance(overrides, dict) or any(arm not in arms for arm in overrides):
        raise GateError("evaluation.threshold_source_overrides must be an object keyed by configured arms")
    if any(value not in threshold_sources for value in overrides.values()):
        raise GateError("threshold source overrides must be training, validation, or calibration")
    for arm in arms:
        kind = control_kind(arm)
        source = overrides.get(arm, evaluation["threshold_source"])
        if kind == "train_threshold" and overrides.get(arm) != "training":
            raise GateError(f"{arm} requires an explicit training threshold-source override")
        if kind != "train_threshold" and overrides.get(arm) == "training":
            raise GateError(f"training threshold override is restricted to train-threshold controls: {arm}")
    min_recall = evaluation.get("min_validation_recall")
    if not isinstance(min_recall, (int, float)) or isinstance(min_recall, bool) or not math.isfinite(min_recall) or not 0 <= min_recall <= 1:
        raise GateError("evaluation.min_validation_recall must be finite and between 0 and 1")
    selected_sources = {overrides.get(arm, evaluation["threshold_source"]) for arm in arms}
    if "calibration" in selected_sources and data["kind"] == "synthetic" and data.get("calibration_sequences") is None:
        raise GateError("calibration threshold selection requires data.calibration_sequences for synthetic data")


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def config_digest(config):
    return sha256_bytes(canonical_json(config))
