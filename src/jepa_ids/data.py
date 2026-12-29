import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audit import audit_feature_vectors, audit_window_context, validate_source_splits
from .config import canonical_json, sha256_bytes, sha256_file
from .errors import GateError
from .event import build_event_metadata, synthetic_event_labels, validate_event_metadata


@dataclass
class SplitData:
    name: str
    x: np.ndarray
    y: np.ndarray
    families: np.ndarray
    sources: np.ndarray
    row_ids: np.ndarray
    metadata: dict[str, np.ndarray] | None = None


def metadata_subset(metadata, indices):
    if metadata is None:
        return None
    return {key: np.asarray(value)[indices] for key, value in metadata.items()}


@dataclass
class Dataset:
    feature_names: list[str]
    splits: dict[str, SplitData]
    audit: dict
    data_sha256: str
    source_manifest: dict | None
    preprocessing: dict


def _counts(values):
    result = {}
    for value in values:
        key = str(value)
        result[key] = result.get(key, 0) + 1
    return dict(sorted(result.items()))


def _array_hash(value):
    array = np.ascontiguousarray(value)
    return {
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        "shape": list(array.shape),
        "dtype": str(array.dtype),
    }


def split_manifest(dataset):
    result = {}
    for name, split in dataset.splits.items():
        result[name] = {
            "sequences": int(len(split.y)),
            "class_counts": _counts(split.y.tolist()),
            "family_counts": _counts(split.families.tolist()),
            "source_counts": _counts(split.sources.tolist()),
            "row_ids": _array_hash(split.row_ids),
            "features": _array_hash(split.x),
            "labels": _array_hash(split.y),
        }
        if split.metadata is not None:
            result[name]["event_metadata"] = {
                key: _array_hash(value) for key, value in sorted(split.metadata.items())
            }
            if split.x.shape[1] > 1:
                # dense_event carries per-position metadata over a past-context window
                # (W >= 2); unit=event keeps sequence_length 1 and unit=window has no
                # metadata, so existing units' manifest output is unchanged.
                result[name]["dense_event"] = {
                    "context_window": int(split.x.shape[1]),
                    "target_position": "last",
                    "metadata_per_position": True,
                }
    return result


def _fit_preprocessor(train):
    train = np.asarray(train, dtype=np.float64)
    if train.ndim != 2 or train.shape[0] == 0:
        raise GateError("Training preprocessing input must be a non-empty 2D array")
    median = np.zeros(train.shape[1], dtype=np.float64)
    for column in range(train.shape[1]):
        finite = train[np.isfinite(train[:, column]), column]
        if not len(finite):
            raise GateError(f"Feature column {column} has no finite training values")
        median[column] = float(np.median(finite))
    imputed = np.where(np.isfinite(train), train, median)
    mean = imputed.mean(axis=0)
    scale = imputed.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return {
        "median": median,
        "mean": mean,
        "scale": scale,
        "fit_split": "train",
        "nonfinite_policy": "median imputation using training rows only",
        "scaling_policy": "training mean/std; zero variance scale set to 1; clipped to [-10, 10]",
    }


def _transform_preprocessor(values, preprocessing):
    values = np.asarray(values, dtype=np.float64)
    median = preprocessing["median"]
    imputed = np.where(np.isfinite(values), values, median)
    transformed = (imputed - preprocessing["mean"]) / preprocessing["scale"]
    return np.clip(transformed, -10.0, 10.0).astype(np.float32)


def _cap_positions(length, maximum):
    if maximum is None or length <= maximum:
        return np.arange(length, dtype=np.int64)
    return np.linspace(0, length - 1, maximum, dtype=np.int64)


def _cap_split(split, maximum):
    positions = _cap_positions(len(split.y), maximum)
    if len(positions) == len(split.y):
        return split
    return SplitData(
        split.name,
        split.x[positions],
        split.y[positions],
        split.families[positions],
        split.sources[positions],
        split.row_ids[positions],
        metadata_subset(split.metadata, positions),
    )


def _validate_splits(splits):
    for name, split in splits.items():
        if len(split.y) < 2:
            raise GateError(f"Split {name} has fewer than two sequences")
        if split.x.ndim != 3:
            raise GateError(f"Split {name} features must have shape [sequences, time, features]")
        classes = set(int(value) for value in split.y)
        if classes != {0, 1}:
            raise GateError(f"Split {name} must contain both binary classes; found {sorted(classes)}")
        if not np.isfinite(split.x).all():
            raise GateError(f"Split {name} contains non-finite transformed features")


def _dense_event_split(config, split_name, count, row_offset, campaign_offset, capture_groups, rng):
    """Build one split of past-context windows over a consecutive synthetic event stream.

    The stream holds count + W - 1 events (W = data.sequence_length) so that exactly
    `count` sliding windows exist; window i covers stream events [i, i + W) and its
    prediction target is the LAST event (stream position i + W - 1). Earlier positions
    are context only. Per-position metadata keeps the unit=event field semantics (built
    with build_event_metadata) with shape (count, W); row-level labels, families,
    sources, and row_ids describe the target event. Returns the raw split tuple, the
    stream-level event audit, the stream length, and the stream campaign count.
    """
    data_config = config["data"]
    features = data_config["features"]
    window = data_config["sequence_length"]
    stream_count = count + window - 1
    stream_source_indices = np.arange(stream_count, dtype=np.int64) % capture_groups
    stream_labels = synthetic_event_labels(stream_count, stream_source_indices, data_config["event"])
    if len(np.unique(stream_labels[window - 1:])) == 1:
        # Splits must contain both classes among the window targets; flip the first
        # target deterministically before metadata is derived from the stream labels.
        stream_labels[window - 1] = 1 - stream_labels[window - 1]
    stream_metadata = build_event_metadata(
        config,
        stream_count,
        stream_labels,
        row_offset,
        campaign_offset,
        sources=stream_source_indices,
    )
    stream_families = np.array([
        "benign" if label == 0 else f"synthetic_attack_{split_name}"
        for label in stream_labels
    ])
    if capture_groups == 1:
        stream_sources = np.array([f"synthetic_{split_name}"] * stream_count)
    else:
        stream_sources = np.array([f"capture_{index:02d}" for index in stream_source_indices])
    stream_row_ids = row_offset + np.arange(stream_count, dtype=np.int64)
    stream_x = rng.normal(0, 0.25, size=(stream_count, features)).astype(np.float32)
    time = np.linspace(0, 1, stream_count, dtype=np.float32)
    stream_x[:, 0] += time * 0.35
    attack = stream_labels == 1
    family_offset = {"train": 0.0, "validation": 0.15, "calibration": 0.2, "test": 0.3}[split_name]
    stream_x[attack, 1] += 1.1 + family_offset
    stream_x[attack, 2 % features] += time[attack] * (0.8 + family_offset)
    stream_x[attack, -1] += 0.35
    # Fail closed on the unit=event metadata semantics before windowing: the consecutive
    # stream is validated with the existing validator, then sliced into per-position windows.
    stream_audit = validate_event_metadata(SplitData(
        split_name,
        stream_x.reshape(stream_count, 1, features),
        stream_labels,
        stream_families,
        stream_sources,
        stream_row_ids,
        stream_metadata,
    ))
    stream_audit.update({
        "unit": "dense_event",
        "context_window": int(window),
        "target_position": "last",
        "context_positions": "input only; never scored",
        "windows": int(count),
        "audit_scope": "consecutive event stream before windowing and any row capping",
    })
    positions = [slice(index, index + window) for index in range(count)]
    x = np.stack([stream_x[position] for position in positions])
    metadata = {
        key: np.stack([value[position] for position in positions])
        for key, value in stream_metadata.items()
    }
    target = slice(window - 1, stream_count)
    raw = (
        x,
        stream_labels[target],
        stream_families[target],
        stream_sources[target],
        stream_row_ids[target],
        metadata,
    )
    campaigns = int(len(np.unique(stream_metadata["campaign_id"])))
    return raw, stream_audit, stream_count, campaigns


def _synthetic_dataset(config):
    data_config = config["data"]
    unit = data_config.get("unit", "window")
    rng = np.random.default_rng(config["seed"])
    features = data_config["features"]
    sequence_length = data_config["sequence_length"]
    feature_names = [f"synthetic_{index}" for index in range(features)]
    splits = {}
    raw_splits = {}
    dense_audits = {}
    split_specs = [("train", "train_sequences"), ("validation", "validation_sequences")]
    if data_config.get("calibration_sequences") is not None:
        split_specs.append(("calibration", "calibration_sequences"))
    split_specs.append(("test", "test_sequences"))
    capture_groups = data_config.get("capture_groups", 1)
    row_offset = 0
    campaign_offset = 0
    for split_name, count_key in split_specs:
        count = data_config[count_key]
        if unit == "dense_event":
            raw, stream_audit, stream_count, stream_campaigns = _dense_event_split(
                config, split_name, count, row_offset, campaign_offset, capture_groups, rng,
            )
            dense_audits[split_name] = stream_audit
            raw_splits[split_name] = raw
            row_offset += stream_count
            campaign_offset += stream_campaigns
            continue
        labels = np.arange(count, dtype=np.int64) % 2
        if capture_groups == 1:
            rng.shuffle(labels)
            sources = np.array([f"synthetic_{split_name}"] * count)
            row_ids = np.arange(count, dtype=np.int64)
        else:
            sources = np.array([f"capture_{index % capture_groups:02d}" for index in range(count)])
            for group in range(capture_groups):
                indices = np.flatnonzero(sources == f"capture_{group:02d}")
                group_labels = labels[indices]
                rng.shuffle(group_labels)
                labels[indices] = group_labels
            row_ids = row_offset + np.arange(count, dtype=np.int64)
        source_indices = np.arange(count, dtype=np.int64) % capture_groups
        if unit == "event":
            labels = synthetic_event_labels(count, source_indices, data_config["event"])
        x = rng.normal(0, 0.25, size=(count, sequence_length, features)).astype(np.float32)
        time = np.linspace(0, 1, sequence_length, dtype=np.float32)
        x[:, :, 0] += time[None, :] * 0.35
        attack = labels == 1
        family_offset = {"train": 0.0, "validation": 0.15, "calibration": 0.2, "test": 0.3}[split_name]
        x[attack, :, 1] += 1.1 + family_offset
        x[attack, :, 2 % features] += time[None, :] * (0.8 + family_offset)
        x[attack, :, -1] += 0.35
        families = np.array([
            "benign" if label == 0 else f"synthetic_attack_{split_name}"
            for label in labels
        ])
        metadata = None
        if unit == "event":
            metadata = build_event_metadata(
                config,
                count,
                labels,
                row_offset,
                campaign_offset,
                sources=source_indices,
            )
            campaign_offset += len(np.unique(metadata["campaign_id"]))
        raw_splits[split_name] = (x, labels, families, sources, row_ids, metadata)
        row_offset += count
    preprocessing = _fit_preprocessor(raw_splits["train"][0].reshape(-1, features))
    event_splits = {}
    for split_name, (x, labels, families, sources, row_ids, metadata) in raw_splits.items():
        transformed = _transform_preprocessor(x, preprocessing)
        split = SplitData(split_name, transformed, labels, families, sources, row_ids, metadata)
        split = _cap_split(split, data_config.get("max_sequences_per_split"))
        if split.metadata is not None:
            if unit == "dense_event":
                # Per-position metadata is 2D (count, W); the consecutive stream was
                # already validated with the unit=event validator before windowing.
                event_splits[split_name] = dense_audits[split_name]
            else:
                event_splits[split_name] = validate_event_metadata(split)
        splits[split_name] = split
    _validate_splits(splits)
    dataset = Dataset(
        feature_names=feature_names,
        splits=splits,
        audit={
            "kind": "synthetic",
            "synthetic": True,
            "seed": config["seed"],
            "rows": {name: int(len(split.y)) for name, split in splits.items()},
            "nonfinite_values": 0,
            "window_construction": (
                f"sliding past-context windows (W={sequence_length}) over a consecutive synthetic event stream; target is the last event of each window; earlier positions are context only"
                if unit == "dense_event"
                else "independent synthetic sequences"
            ),
            "capture_groups": capture_groups,
            **({"event_splits": event_splits} if event_splits else {}),
            "limitations": [
                "Synthetic data tests software execution only and is not IDS evidence.",
                "Attack-family names are labels for audit output, not real attack observations.",
            ] + ([
                "Capture names are synthetic grouping fixtures, not verified hosts, captures, or timestamps; rolling folds reuse the final fixture holdout across origins and are not confirmatory evidence.",
            ] if capture_groups > 1 else []),
        },
        data_sha256="",
        source_manifest=None,
        preprocessing=preprocessing,
    )
    dataset.data_sha256 = sha256_bytes(canonical_json(split_manifest(dataset)))
    dataset.audit["data_sha256"] = dataset.data_sha256
    dataset.audit["split_manifest_sha256"] = dataset.data_sha256
    return dataset


def _read_manifest(config, root):
    manifest_path = config["data"].get("manifest_path")
    if not manifest_path:
        raise GateError("Reference data requires data.manifest_path")
    path = Path(manifest_path)
    if not path.is_absolute():
        path = root / path
    if not path.is_file():
        raise GateError(f"Reference manifest does not exist: {path}")
    try:
        manifest = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise GateError(f"Invalid reference manifest JSON: {error}") from error
    if manifest.get("approval_required") is not True:
        raise GateError("Reference manifest must declare approval_required: true")
    return manifest, path


def _window_allowed(values, selected, policy):
    if policy == "mixed":
        return True
    if policy == "binary_homogeneous":
        return len(set(int(value) for value in values["y"][selected])) == 1
    return len(set(str(value) for value in values["families"][selected])) == 1


def _reference_dataset(config, root, data_path, approve_real_data, approval_note):
    if not approve_real_data:
        raise GateError("Reference-data training requires explicit --approve-real-data approval")
    manifest, manifest_path = _read_manifest(config, root)
    path = Path(data_path or config["data"].get("reference_path") or "")
    if not path.is_absolute():
        path = root / path
    if not path.is_file():
        raise GateError(f"Reference CSV does not exist: {path}")
    actual_hash = sha256_file(path)
    expected_hash = config["data"].get("reference_sha256")
    manifest_hash = manifest.get("subset", {}).get("sha256")
    if actual_hash != expected_hash or actual_hash != manifest_hash:
        raise GateError(
            "Reference CSV SHA-256 mismatch; use the pinned prepare-reference output "
            f"(expected {expected_hash}, got {actual_hash})"
        )
    feature_names = manifest.get("features")
    if not isinstance(feature_names, list) or not feature_names:
        raise GateError("Reference manifest features must be a non-empty list")
    if len(feature_names) != config["data"]["features"]:
        raise GateError("Configured feature count does not match the reference manifest")
    label_mapping = manifest.get("label_mapping")
    if not isinstance(label_mapping, dict) or label_mapping.get("benign") != 0:
        raise GateError("Reference manifest must map benign to binary label 0")
    if set(label_mapping.values()) != {0, 1}:
        raise GateError("Reference label_mapping must contain binary labels 0 and 1")
    source_to_split, split_names = validate_source_splits(manifest.get("source_splits"))
    source_splits = manifest["source_splits"]
    rows = []
    audit_records = []
    nonfinite = {name: 0 for name in split_names}
    invalid_numeric = {name: 0 for name in split_names}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [name for name in feature_names + ["label", "source_file"] if name not in fieldnames]
        if missing:
            raise GateError("Reference CSV is missing required columns: " + ", ".join(missing))
        for row_id, row in enumerate(reader):
            label = row.get("label", "")
            source = row.get("source_file", "")
            if label not in label_mapping:
                raise GateError(f"Unknown reference label at row {row_id}: {label!r}")
            if source not in source_to_split:
                raise GateError(f"Unknown reference source_file at row {row_id}: {source!r}")
            split_name = source_to_split[source]
            values = []
            for feature in feature_names:
                try:
                    value = float(row[feature])
                except (TypeError, ValueError):
                    value = float("nan")
                    invalid_numeric[split_name] += 1
                if not math.isfinite(value):
                    nonfinite[split_name] += 1
                values.append(value)
            rows.append((split_name, row_id, values, int(label_mapping[label]), label, source))
            audit_records.append({
                "split": split_name,
                "label": label,
                "vector": tuple(row[name] for name in feature_names),
            })
    if not rows:
        raise GateError("Reference CSV contains no rows")
    data_quality = audit_feature_vectors(audit_records)
    gate = data_quality["research_gate"]
    timestamp_columns = [
        name for name in fieldnames
        if any(token in name.lower() for token in ("timestamp", "datetime", "date"))
    ]
    if not timestamp_columns:
        gate["review_reasons"].append("No timestamp columns detected; temporal ordering and detection delay are not validated")
        if config["data"]["quality_gate"] == "research":
            gate["blocking_reasons"].append("Research window loading requires verified timestamp ordering")
            gate["status"] = "blocked"
    gate["review_reasons"].append("Subset selection and evaluation priors require review before research use")
    if gate["review_reasons"] and gate["status"] == "pass":
        gate["status"] = "review_required"
    if config["data"]["quality_gate"] == "research" and gate["status"] == "blocked":
        raise GateError("Reference data quality gate blocked loading: " + "; ".join(gate["blocking_reasons"]))
    raw = {}
    for split_name in split_names:
        selected = [row for row in rows if row[0] == split_name]
        if not selected:
            raise GateError(f"Reference split {split_name} has no rows")
        raw[split_name] = {
            "x": np.asarray([row[2] for row in selected], dtype=np.float64),
            "y": np.asarray([row[3] for row in selected], dtype=np.int64),
            "families": np.asarray([row[4] for row in selected]),
            "sources": np.asarray([row[5] for row in selected]),
            "row_ids": np.asarray([row[1] for row in selected], dtype=np.int64),
        }
    preprocessing = _fit_preprocessor(raw["train"]["x"])
    sequence_length = config["data"]["sequence_length"]
    max_sequences = config["data"].get("max_sequences_per_split")
    label_policy = config["data"]["window_label_policy"]
    splits = {}
    construction = {}
    for split_name, values in raw.items():
        transformed = _transform_preprocessor(values["x"], preprocessing)
        windows = []
        targets = []
        window_records = []
        candidate_count = 0
        for source in source_splits[split_name]:
            indices = np.flatnonzero(values["sources"] == source)
            for start in range(0, max(0, len(indices) - sequence_length + 1)):
                selected = indices[start:start + sequence_length]
                candidate_count += 1
                if not _window_allowed(values, selected, label_policy):
                    continue
                windows.append(transformed[selected])
                targets.append(int(selected[-1]))
                window_records.append([
                    {"binary": int(values["y"][index]), "label": str(values["families"][index])}
                    for index in selected
                ])
        if not windows:
            raise GateError(f"Reference split {split_name} cannot construct sequence windows with policy {label_policy}")
        x = np.asarray(windows, dtype=np.float32)
        target_indices = np.asarray(targets, dtype=np.int64)
        y = values["y"][target_indices]
        families = values["families"][target_indices]
        sources = values["sources"][target_indices]
        row_ids = values["row_ids"][target_indices]
        split = SplitData(split_name, x, y, families, sources, row_ids)
        splits[split_name] = _cap_split(split, max_sequences)
        positions = _cap_positions(len(windows), max_sequences)
        construction[split_name] = {
            "source_windows_before_cap": len(windows),
            "sequences_after_cap": int(len(splits[split_name].y)),
            "candidate_windows_before_filter": candidate_count,
            "excluded_by_label_policy": candidate_count - len(windows),
            "window_label_policy": label_policy,
            "policy_caution": "Homogeneous windows remove transitions and can make context labels perfectly predictive; do not use them for onset evaluation" if label_policy != "mixed" else "Mixed windows preserve transitions but require verified temporal ordering and transition audits",
            "context_before_cap": audit_window_context(window_records),
            "context_after_cap": audit_window_context([window_records[index] for index in positions]),
        }
    _validate_splits(splits)
    manifest_digest = sha256_file(manifest_path)
    dataset = Dataset(
        feature_names=feature_names,
        splits=splits,
        audit={
            "kind": "reference",
            "synthetic": False,
            "reference_manifest": str(manifest_path.relative_to(root)) if manifest_path.is_relative_to(root) else manifest_path.name,
            "reference_manifest_sha256": manifest_digest,
            "reference_file": path.name,
            "data_sha256": actual_hash,
            "raw_rows": {name: int(len(values["y"])) for name, values in raw.items()},
            "nonfinite_values": nonfinite,
            "invalid_numeric_values": invalid_numeric,
            "source_splits": source_splits,
            "data_quality": data_quality,
            "quality_gate": config["data"]["quality_gate"],
            "loading_gate": "smoke_allowed_not_research_evidence" if config["data"]["quality_gate"] == "smoke" else "research_checks_passed",
            "window_construction": construction,
            "window_policy": f"contiguous row-order windows within source_file; label policy {label_policy}; target is final row; not validated temporal data",
            "subset_selection": manifest.get("subset", {}).get("selection"),
            "approval": {"provided": True, "note": approval_note or "explicit CLI flag"},
            "limitations": [
                "The pinned subset is label-stratified for software smoke coverage and is not representative benchmark sampling.",
                "Source-file periods are a proxy holdout, not a validated timestamp-based temporal split.",
                "No timestamps or observation window are available for false-alerts/day or detection-delay metrics.",
                "Data-quality and window-context audits do not make smoke data representative or leakage-free.",
                "Upstream CIC-IDS2017 rights and citation terms must be reviewed before redistribution or production use.",
            ],
        },
        data_sha256=actual_hash,
        source_manifest=manifest,
        preprocessing=preprocessing,
    )
    dataset.audit["split_manifest_sha256"] = sha256_bytes(canonical_json(split_manifest(dataset)))
    return dataset


def load_dataset(config, root, data_path=None, approve_real_data=False, approval_note=""):
    root = Path(root).resolve()
    if config["data"]["kind"] == "synthetic":
        dataset = _synthetic_dataset(config)
    else:
        dataset = _reference_dataset(config, root, data_path, approve_real_data, approval_note)
    evaluation = config["evaluation"]
    overrides = evaluation.get("threshold_source_overrides", {})
    selected_sources = {overrides.get(arm, evaluation["threshold_source"]) for arm in config["arms"]}
    if "calibration" in selected_sources and "calibration" not in dataset.splits:
        raise GateError("calibration threshold selection requires a calibration split")
    return dataset


def preprocessing_json(preprocessing):
    return {
        "fit_split": preprocessing["fit_split"],
        "nonfinite_policy": preprocessing["nonfinite_policy"],
        "scaling_policy": preprocessing["scaling_policy"],
        "median": preprocessing["median"].tolist(),
        "mean": preprocessing["mean"].tolist(),
        "scale": preprocessing["scale"].tolist(),
    }
