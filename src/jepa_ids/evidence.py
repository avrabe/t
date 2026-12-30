import csv
import json
from pathlib import Path

import numpy as np

from .arms import base_arm_name, control_kind
from .config import canonical_json, config_digest, sha256_bytes, sha256_file
from .data import _array_hash, load_dataset
from .errors import GateError
from .event import EVENT_METADATA_FIELDS, event_detection_metrics
from .hardware import resolve_device
from .metrics import classification_metrics, family_classification_metrics, select_validation_threshold
from .models import build_model, load_state_dict_json
from .runner import _predict, _torch


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise GateError(f"Cannot read JSON evidence {path}: {error}") from error


def _compare_classification(actual, expected, label, errors):
    required = (
        "accuracy", "precision", "recall", "false_positive_rate", "f1",
        "pr_auc_average_precision", "roc_auc", "brier_score", "expected_calibration_error",
    )
    optional = ("false_positives_per_10k_benign",)
    for key in required + optional:
        if key not in expected:
            if key in required:
                errors.append(f"missing {label} {key}")
            continue
        if actual[key] is None or expected[key] is None:
            if actual[key] != expected[key]:
                errors.append(f"{label} {key} differs")
        elif abs(actual[key] - expected[key]) > 1e-9:
            errors.append(f"{label} {key} differs")
    for key in ("support", "confusion", "threshold"):
        if key not in expected:
            errors.append(f"missing {label} {key}")
        elif actual[key] != expected[key]:
            if key != "threshold" or abs(actual[key] - expected[key]) > 1e-12:
                errors.append(f"{label} {key} differs")
    for key in ("recall_wilson95", "false_positive_rate_wilson95"):
        if key not in expected:
            continue
        actual_interval = actual[key]
        expected_interval = expected[key]
        if actual_interval is None or expected_interval is None:
            if actual_interval != expected_interval:
                errors.append(f"{label} {key} differs")
        elif len(actual_interval) != len(expected_interval) or any(
            abs(left - right) > 1e-9 for left, right in zip(actual_interval, expected_interval)
        ):
            errors.append(f"{label} {key} differs")


def _verify_family_metrics(record, prediction_rows, arm, seed, split, threshold, errors):
    field = f"{split}_by_family"
    if field not in record:
        return
    rows = [row for row in prediction_rows if row["arm"] == arm and row["seed"] == seed and row["split"] == split]
    if not rows:
        errors.append(f"missing {split} predictions for family metrics for {arm} seed {seed}")
        return
    labels = [int(row["label"]) for row in rows]
    families = [row["family"] for row in rows]
    scores = [float(row["score"]) for row in rows]
    actual = family_classification_metrics(labels, families, scores, threshold)
    expected = record[field]
    if set(actual) != set(expected):
        errors.append(f"{split} family set differs for {arm} seed {seed}")
    for family in set(actual) & set(expected):
        _compare_classification(actual[family], expected[family], f"{split} family {family} metric for {arm} seed {seed}", errors)


def _verify_checkpoint(record, root, arm, seed, selection_split, threshold, errors):
    checkpoint = record.get("checkpoint", {})
    checkpoint_relative = Path(checkpoint.get("path", ""))
    checkpoint_path = (root / checkpoint_relative).resolve()
    if checkpoint_relative.is_absolute() or not checkpoint_path.is_relative_to(root):
        errors.append(f"unsafe checkpoint path for {arm} seed {seed}")
        return
    if not checkpoint_path.is_file():
        errors.append(f"missing checkpoint for {arm} seed {seed}")
        return
    if sha256_file(checkpoint_path) != checkpoint.get("sha256"):
        errors.append(f"checkpoint hash does not match metrics for {arm} seed {seed}")
    if checkpoint_path.stat().st_size != checkpoint.get("bytes"):
        errors.append(f"checkpoint byte count does not match metrics for {arm} seed {seed}")
    saved = _read_json(checkpoint_path)
    if saved.get("threshold_selection") != selection_split:
        errors.append(f"checkpoint threshold split does not match metrics for {arm} seed {seed}")
    if saved.get("threshold") != threshold:
        errors.append(f"checkpoint threshold does not match metrics for {arm} seed {seed}")
    if saved.get("arm") != arm:
        errors.append(f"checkpoint arm does not match metrics for {arm} seed {seed}")
    if "base_arm" in record:
        if saved.get("base_arm") != record["base_arm"] or record["base_arm"] != base_arm_name(arm):
            errors.append(f"checkpoint base arm does not match metrics for {arm} seed {seed}")
        if saved.get("control_kind") != record.get("control_kind") or record.get("control_kind") != control_kind(arm):
            errors.append(f"checkpoint control kind does not match metrics for {arm} seed {seed}")
        for field in ("objective", "control_report", "plateau", "representation_diagnostics", "control_metadata"):
            if saved.get(field) != record.get(field):
                errors.append(f"checkpoint {field} does not match metrics for {arm} seed {seed}")
        diagnostics = record.get("representation_diagnostics")
        if diagnostics is not None and diagnostics.get("split") != "validation":
            errors.append(f"representation diagnostics are not validation-only for {arm} seed {seed}")


def _event_metadata_from_rows(rows, label, errors):
    metadata = {}
    float_fields = {"arrival_timestamp", "attack_start_timestamp"}
    for key in sorted(EVENT_METADATA_FIELDS):
        if not rows or key not in rows[0]:
            errors.append(f"missing event metadata {key} for {label}")
            continue
        try:
            values = [float(row[key]) if key in float_fields else int(row[key]) for row in rows]
        except (TypeError, ValueError) as error:
            errors.append(f"invalid event metadata {key} for {label}: {error}")
            continue
        metadata[key] = np.asarray(values, dtype=np.float64 if key in float_fields else np.int64)
    return metadata if len(metadata) == len(EVENT_METADATA_FIELDS) else None


def _compare_event_value(actual, expected, label, errors):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            errors.append(f"{label} keys differ")
            return
        for key in expected:
            _compare_event_value(actual[key], expected[key], f"{label}.{key}", errors)
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            errors.append(f"{label} list differs")
            return
        for index, (left, right) in enumerate(zip(actual, expected)):
            _compare_event_value(left, right, f"{label}[{index}]", errors)
        return
    if expected is None or isinstance(expected, (str, bool)):
        if actual != expected:
            errors.append(f"{label} differs")
        return
    if isinstance(expected, (int, float)):
        if actual is None or isinstance(actual, bool) or not np.isfinite(float(actual)) or abs(float(actual) - float(expected)) > 1e-9:
            errors.append(f"{label} differs")
        return
    if actual != expected:
        errors.append(f"{label} differs")


def _prediction_groups(prediction_rows):
    groups = {}
    for row in prediction_rows:
        key = (row.get("arm"), row.get("seed"), row.get("split"))
        groups.setdefault(key, []).append(row)
    return groups


def _sorted_group_keys(groups):
    return sorted(groups, key=lambda key: tuple(str(part) for part in key))


def _check_prediction_groups(groups, splits, errors):
    checked = 0
    for key in _sorted_group_keys(groups):
        arm, seed, split_name = key
        rows = groups[key]
        manifest_name = "train" if split_name == "training" else split_name
        expected = splits.get(manifest_name)
        if expected is None:
            errors.append(f"predictions reference unknown split {split_name} for {arm} seed {seed}")
            continue
        if len(rows) != expected.get("sequences"):
            errors.append(f"prediction row count does not match the split manifest for {arm} seed {seed} {split_name}")
        try:
            arrays = {
                "row_ids": np.asarray([int(row["row_id"]) for row in rows], dtype=np.int64),
                "labels": np.asarray([int(row["label"]) for row in rows], dtype=np.int64),
            }
        except (KeyError, TypeError, ValueError) as error:
            errors.append(f"unparseable prediction rows for {arm} seed {seed} {split_name}: {error}")
            continue
        for field, values in arrays.items():
            if _array_hash(values) != expected.get(field):
                errors.append(f"prediction {field} do not match the split manifest for {arm} seed {seed} {split_name}")
        checked += 1
    return checked


def _rescore_checkpoints(root, config, records, groups, errors):
    _torch()
    dataset = load_dataset(config, root)
    device, _ = resolve_device("cpu")
    batch_size = config["model"]["batch_size"]
    rescored = 0
    for record in records:
        arm = record["arm"]
        seed = str(record["seed"])
        checkpoint_relative = Path(record.get("checkpoint", {}).get("path", ""))
        checkpoint_path = (root / checkpoint_relative).resolve()
        if checkpoint_relative.is_absolute() or not checkpoint_path.is_relative_to(root) or not checkpoint_path.is_file():
            continue
        checkpoint = _read_json(checkpoint_path)
        try:
            model = build_model(
                arm,
                len(dataset.feature_names),
                config["data"]["sequence_length"],
                config["model"],
                config["data"].get("event"),
            )
            load_state_dict_json(model, checkpoint["state_dict"])
        except Exception as error:
            errors.append(f"checkpoint cannot be reloaded for re-scoring for {arm} seed {seed}: {error}")
            continue
        compared = 0
        for key in _sorted_group_keys(groups):
            group_arm, group_seed, split_name = key
            if group_arm != arm or group_seed != seed:
                continue
            manifest_name = "train" if split_name == "training" else split_name
            split = dataset.splits.get(manifest_name)
            rows = groups[key]
            if split is None or len(rows) != len(split.y):
                continue
            try:
                saved = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
            except (KeyError, TypeError, ValueError) as error:
                errors.append(f"unparseable prediction scores for {arm} seed {seed} {split_name}: {error}")
                continue
            scores, _ = _predict(model, split, device, batch_size)
            compared += 1
            if scores.shape != saved.shape or float(np.max(np.abs(scores - saved), initial=0.0)) > 1e-6:
                errors.append(f"re-scored checkpoint predictions do not match saved scores for {arm} seed {seed} {split_name}")
        if compared:
            rescored += 1
    return rescored


def verify_run(run_dir, expected_manifest_sha256=None):
    root = Path(run_dir).resolve()
    manifest = _read_json(root / "run-manifest.json")
    if expected_manifest_sha256 is not None and sha256_file(root / "run-manifest.json") != expected_manifest_sha256:
        raise GateError("Run manifest hash does not match the externally recorded manifest hash")
    required = {"format", "run_id", "config_sha256", "data_sha256", "split_manifest_sha256", "seeds", "split_counts", "software", "resource_usage", "artifacts", "claim_level"}
    missing = sorted(required - set(manifest))
    if missing:
        raise GateError("Run manifest is missing required fields: " + ", ".join(missing))
    if manifest["format"] != "jepa-ids-run-manifest-v1":
        raise GateError("Unsupported run manifest format")
    if not manifest["artifacts"]:
        raise GateError("Run manifest contains no artifact hashes")
    errors = []
    for relative, expected in manifest["artifacts"].items():
        relative_path = Path(relative)
        path = (root / relative_path).resolve()
        if relative_path.is_absolute() or not path.is_relative_to(root):
            errors.append(f"unsafe artifact path: {relative}")
            continue
        if not path.is_file():
            errors.append(f"missing artifact: {relative}")
            continue
        if sha256_file(path) != expected.get("sha256"):
            errors.append(f"hash mismatch: {relative}")
        if path.stat().st_size != expected.get("bytes"):
            errors.append(f"byte count mismatch: {relative}")
    metrics = _read_json(root / "metrics.json")
    config = _read_json(root / "config.json")
    splits = _read_json(root / "split-manifest.json")
    audit = _read_json(root / "data-audit.json")
    if config_digest(config) != manifest["config_sha256"]:
        errors.append("saved config hash does not match manifest")
    if sha256_bytes(canonical_json(splits)) != manifest["split_manifest_sha256"]:
        errors.append("saved split manifest hash does not match manifest")
    if metrics.get("config_sha256") != manifest["config_sha256"]:
        errors.append("metrics config hash does not match manifest")
    if metrics.get("data_sha256") != manifest["data_sha256"]:
        errors.append("metrics data hash does not match manifest")
    if metrics.get("split_manifest_sha256") != manifest["split_manifest_sha256"]:
        errors.append("metrics split hash does not match manifest")
    if manifest["seeds"] != metrics.get("seeds"):
        errors.append("manifest seeds do not match metrics")
    split_counts = {name: value.get("sequences") for name, value in splits.items()}
    if manifest["split_counts"] != split_counts:
        errors.append("manifest split counts do not match the split manifest")
    if audit.get("kind") != config.get("data", {}).get("kind"):
        errors.append("data audit kind does not match the saved config")
    if audit.get("data_sha256") != manifest["data_sha256"]:
        errors.append("data audit hash does not match manifest")
    if audit.get("split_manifest_sha256") != manifest["split_manifest_sha256"]:
        errors.append("data audit split hash does not match manifest")
    event_unit = config.get("data", {}).get("unit") == "event"
    if event_unit:
        event_splits = audit.get("event_splits", {})
        for name in split_counts:
            if "event_metadata" not in splits.get(name, {}):
                errors.append(f"split manifest lacks event metadata for {name}")
            if name not in event_splits:
                errors.append(f"data audit lacks event schema for {name}")
    construction = audit.get("window_construction", {})
    if audit.get("kind") == "reference":
        for name, count in split_counts.items():
            split_audit = construction.get(name, {})
            if split_audit.get("sequences_after_cap") != count:
                errors.append(f"data audit capped sequence count does not match split {name}")
            context = split_audit.get("context_after_cap")
            if context is not None:
                if context.get("sequences") != count:
                    errors.append(f"window context count does not match split {name}")
                confusion = context.get("oracle_context_rule", {}).get("confusion", {})
                if sum(confusion.get(key, 0) for key in ("tp", "fp", "tn", "fn")) != count:
                    errors.append(f"oracle context confusion count does not match split {name}")
        quality = audit.get("data_quality")
        if quality is not None:
            for name, raw_count in audit.get("raw_rows", {}).items():
                if quality.get("splits", {}).get(name, {}).get("rows") != raw_count:
                    errors.append(f"data-quality row count does not match raw split {name}")
            if audit.get("quality_gate") == "research" and quality.get("research_gate", {}).get("status") == "blocked":
                errors.append("research run contains a blocked data-quality gate")
    grouped_fold_count = config.get("controls", {}).get("grouped_folds", 0)
    grouped_path = root / "grouped-folds.json"
    if grouped_fold_count:
        if not grouped_path.is_file():
            errors.append("missing artifact: grouped-folds.json")
        else:
            grouped = _read_json(grouped_path)
            if grouped.get("format") != "jepa-ids-grouped-folds-v1":
                errors.append("unsupported grouped-fold fixture format")
            if grouped.get("fold_count") != grouped_fold_count or len(grouped.get("folds", [])) != grouped_fold_count:
                errors.append("grouped-fold count does not match config")
            for fold in grouped.get("folds", []):
                if fold.get("group_overlap") != 0 or fold.get("row_id_overlap") != 0:
                    errors.append(f"grouped fold {fold.get('origin')} contains capture-group or row overlap")
                if event_unit and not isinstance(fold.get("campaign_overlap"), int):
                    errors.append(f"event grouped fold {fold.get('origin')} lacks campaign-overlap accounting")
                partitions = fold.get("partitions", {})
                if set(partitions) != {"train", "validation", "calibration", "holdout"}:
                    errors.append(f"grouped fold {fold.get('origin')} has incomplete partitions")
        if event_unit and "event_campaign_caution" not in grouped:
            errors.append("event grouped folds lack the campaign-disjointness caution")
    representation_enabled = config.get("controls", {}).get("representation", {}).get("enabled", False)
    if representation_enabled:
        shift_path = root / "shift-audit.json"
        if not shift_path.is_file():
            errors.append("missing artifact: shift-audit.json")
        else:
            shift = _read_json(shift_path)
            if shift != metrics.get("shift_audit"):
                errors.append("shift audit does not match metrics")
            if shift.get("format") != "jepa-ids-shift-audit-v1" or shift.get("confirmatory") is not False:
                errors.append("shift audit has an invalid format or confirmatory claim")
    if manifest["software"] != metrics.get("software") or manifest["resource_usage"] != metrics.get("resource_usage"):
        errors.append("manifest software or resource usage does not match metrics")
    if not metrics.get("records"):
        errors.append("metrics contain no arm/seed records")
    prediction_path = root / "predictions.csv"
    if not prediction_path.is_file():
        errors.append("missing artifact: predictions.csv")
        prediction_rows = []
    else:
        with prediction_path.open(newline="") as handle:
            prediction_rows = list(csv.DictReader(handle))
    if not prediction_rows:
        errors.append("predictions.csv contains no rows")
    groups = _prediction_groups(prediction_rows)
    prediction_groups_checked = _check_prediction_groups(groups, splits, errors)
    recomputed = []
    evaluation_config = config.get("evaluation", {})
    expected_source = evaluation_config.get("threshold_source", "validation")
    source_overrides = evaluation_config.get("threshold_source_overrides", {})
    minimum_recall = evaluation_config.get("min_validation_recall", 0.0)
    for record in metrics.get("records", []):
        arm = record["arm"]
        arm_source = source_overrides.get(arm, expected_source)
        seed = str(record["seed"])

        def rows_for(split):
            return [row for row in prediction_rows if row["arm"] == arm and row["seed"] == seed and row["split"] == split]

        def values(rows):
            return [int(row["label"]) for row in rows], [float(row["score"]) for row in rows]

        rows = rows_for("test")
        if not rows:
            errors.append(f"missing test predictions for {arm} seed {seed}")
            continue
        labels, scores = values(rows)
        selection = record["threshold_selection"]
        threshold = float(selection["threshold"])
        selection_split = selection.get("selection_split")
        if selection_split != arm_source:
            errors.append(f"threshold split does not match config for {arm} seed {seed}")
        selection_metrics = selection.get("selection_metrics", selection.get("validation_metrics", {}))
        selected_recall = selection_metrics.get("recall")
        if selected_recall is not None and selected_recall + 1e-12 < minimum_recall:
            errors.append(f"threshold violates minimum recall for {arm} seed {seed}")
        actual = classification_metrics(labels, scores, threshold)
        _compare_classification(actual, record["test"], f"test metric for {arm} seed {seed}", errors)
        for split in ("training", "validation", "calibration"):
            if split not in record:
                continue
            split_rows = rows_for(split)
            if not split_rows:
                errors.append(f"missing {split} predictions for {arm} seed {seed}")
                continue
            split_labels, split_scores = values(split_rows)
            split_actual = classification_metrics(split_labels, split_scores, threshold)
            _compare_classification(split_actual, record[split], f"{split} metric for {arm} seed {seed}", errors)
        selection_rows = rows_for(selection_split)
        if not selection_rows:
            errors.append(f"missing {selection_split} threshold-selection predictions for {arm} seed {seed}")
        else:
            selection_labels, selection_scores = values(selection_rows)
            try:
                expected_selection = select_validation_threshold(
                    selection_labels,
                    selection_scores,
                    config["evaluation"]["target_fpr"],
                    minimum_recall,
                    selection_split,
                )
            except GateError as error:
                errors.append(f"threshold selection cannot be recomputed for {arm} seed {seed}: {error}")
            else:
                if abs(expected_selection["threshold"] - threshold) > 1e-12:
                    errors.append(f"threshold is not the configured selection-split optimum for {arm} seed {seed}")
                selection_actual = classification_metrics(selection_labels, selection_scores, threshold)
                _compare_classification(selection_actual, selection_metrics, f"threshold-selection metric for {arm} seed {seed}", errors)
        for split in ("training", "validation", "calibration", "test"):
            _verify_family_metrics(record, prediction_rows, arm, seed, split, threshold, errors)
        if event_unit and not record.get("event_metrics"):
            errors.append(f"missing event metrics for {arm} seed {seed}")
        if event_unit:
            for required_split in ("validation", "test"):
                if required_split not in record.get("event_metrics", {}):
                    errors.append(f"missing {required_split} event metrics for {arm} seed {seed}")
        for split, expected in record.get("event_metrics", {}).items():
            event_rows = rows_for(split)
            if not event_rows:
                errors.append(f"missing {split} predictions for event metrics for {arm} seed {seed}")
                continue
            metadata = _event_metadata_from_rows(event_rows, f"{arm} seed {seed} {split}", errors)
            if metadata is None:
                continue
            event_labels, event_scores = values(event_rows)
            actual = event_detection_metrics(
                event_labels,
                np.asarray(event_scores, dtype=np.float64) >= threshold,
                metadata,
            )
            _compare_event_value(actual, expected, f"event metric {split} for {arm} seed {seed}", errors)
        _verify_checkpoint(record, root, arm, seed, selection_split, threshold, errors)
        recomputed.append({"arm": arm, "seed": record["seed"], "test_rows": len(rows)})
    checkpoints_rescored = 0
    if config.get("data", {}).get("kind") == "synthetic" and metrics.get("records"):
        try:
            checkpoints_rescored = _rescore_checkpoints(root, config, metrics["records"], groups, errors)
        except GateError as error:
            errors.append(f"checkpoint re-scoring could not run: {error}")
    if errors:
        raise GateError("Evidence verification failed: " + "; ".join(errors))
    if config.get("data", {}).get("kind") == "synthetic":
        note = (
            "Artifact hashes, split-manifest row/id/label identity, saved-prediction metrics, and CPU checkpoint re-scores verified; "
            "this is not independent model training or a research verdict."
        )
    else:
        note = (
            "Artifact hashes, split-manifest row/id/label identity, and saved-prediction metrics verified; checkpoints are hash-checked only "
            "because the source data is not part of the run directory; this is not independent model training or a research verdict."
        )
    return {
        "result": "PASS",
        "run_id": manifest["run_id"],
        "artifacts_checked": len(manifest["artifacts"]),
        "records_checked": len(recomputed),
        "predictions_checked": len(prediction_rows),
        "prediction_groups_checked": prediction_groups_checked,
        "checkpoints_rescored": checkpoints_rescored,
        "run_manifest_sha256": sha256_file(root / "run-manifest.json"),
        "claim_level": manifest["claim_level"],
        "note": note,
    }


def compare_runs(run_dirs):
    runs = []
    for run_dir in run_dirs:
        root = Path(run_dir)
        verify_run(root)
        manifest = _read_json(root / "run-manifest.json")
        metrics = _read_json(root / "metrics.json")
        runs.append({"manifest": manifest, "metrics": metrics, "path": str(root)})
    if not runs:
        raise GateError("At least one run is required for comparison")
    lines = [
        "# Run comparison",
        "",
        "Descriptive smoke-run comparison only; no judge, acceptance decision, or research verdict is produced.",
        "",
        "| Run | Data SHA-256 | Arm | Seed | Test PR-AUC | Test recall | Test FPR |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for run in runs:
        for record in run["metrics"]["records"]:
            test = record["test"]
            lines.append(
                f"| {run['manifest']['run_id']} | {run['manifest']['data_sha256'][:12]}… | {record['arm']} | {record['seed']} | "
                f"{test['pr_auc_average_precision']:.6f} | {test['recall']:.6f} | {test['false_positive_rate']:.6f} |"
            )
    lines.extend(["", "Different data hashes are not scientifically comparable; the table is an inventory, not a controlled cross-dataset benchmark.", ""])
    return {"runs": [run["manifest"]["run_id"] for run in runs], "markdown": "\n".join(lines)}
