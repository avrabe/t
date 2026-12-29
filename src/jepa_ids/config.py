import hashlib
import json
import math
from pathlib import Path

from .errors import GateError


DEFAULT_CONFIG = {
    "seed": 42,
    "seeds": [42],
    "device": "auto",
    "data": {
        "kind": "synthetic",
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
    },
    "model": {
        "hidden_dim": 16,
        "latent_dim": 8,
        "learning_rate": 0.01,
        "pretrain_epochs": 2,
        "detector_epochs": 3,
        "baseline_epochs": 4,
        "batch_size": 16,
    },
    "evaluation": {
        "target_fpr": 0.05,
        "min_validation_recall": 0.05,
        "threshold_source": "validation",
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
        arm not in {"supervised_mlp", "supervised_linear", "supervised_temporal", "random_temporal", "temporal_jepa"} for arm in arms
    ):
        raise GateError("arms contain an unsupported model")
    if len(set(arms)) != len(arms):
        raise GateError("arms must not contain duplicates")
    data = config.get("data", {})
    if data.get("kind") not in {"synthetic", "reference"}:
        raise GateError("data.kind must be synthetic or reference")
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
    if data["sequence_length"] < 2:
        raise GateError("data.sequence_length must be at least 2")
    max_sequences = data.get("max_sequences_per_split")
    if max_sequences is not None and (not isinstance(max_sequences, int) or isinstance(max_sequences, bool) or max_sequences <= 0):
        raise GateError("data.max_sequences_per_split must be null or a positive integer")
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
    evaluation = config.get("evaluation", {})
    target_fpr = evaluation.get("target_fpr")
    if not isinstance(target_fpr, (int, float)) or isinstance(target_fpr, bool) or not math.isfinite(target_fpr) or not 0 <= target_fpr <= 1:
        raise GateError("evaluation.target_fpr must be finite and between 0 and 1")
    if evaluation.get("threshold_source") not in {"validation", "calibration"}:
        raise GateError("evaluation.threshold_source must be validation or calibration")
    min_recall = evaluation.get("min_validation_recall")
    if not isinstance(min_recall, (int, float)) or isinstance(min_recall, bool) or not math.isfinite(min_recall) or not 0 <= min_recall <= 1:
        raise GateError("evaluation.min_validation_recall must be finite and between 0 and 1")
    if evaluation["threshold_source"] == "calibration" and data["kind"] == "synthetic" and data.get("calibration_sequences") is None:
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
