import csv
import hashlib
import io
import json
import platform
from pathlib import Path

import numpy as np

from .config import canonical_json, sha256_file
from .data import load_dataset
from .errors import GateError
from .evidence import _compare_classification, verify_run
from .hardware import resolve_device
from .metrics import classification_metrics, family_classification_metrics
from .models import build_model, load_state_dict_json
from .runner import _predict, _torch
from .shift import build_shift_report, embedding_drift, perturb_split


AUDIT_FORMAT = "jepa-ids-representation-audit-v1"
MANIFEST_FORMAT = "jepa-ids-representation-manifest-v1"
PREDICTION_FIELDS = ["arm", "seed", "condition", "row_id", "source", "family", "label", "score", "predicted", "threshold"]


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise GateError(f"Cannot read representation evidence {path}: {error}") from error


def _json_text(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _write_json(path, value):
    Path(path).write_text(_json_text(value))


def _prediction_text(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=PREDICTION_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def _embed(model, split, device, batch_size):
    torch = _torch()
    if not hasattr(model, "encode"):
        raise GateError("Representation audit requires models with an encode method")
    model.to(device)
    model.eval()
    values = torch.from_numpy(split.x).to(device)
    matrices = []
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            encoded = model.encode(values[start:start + batch_size])
            matrices.append(encoded.detach().cpu().numpy())
    return np.concatenate(matrices).astype(np.float64)


def _prediction_rows(record, condition, split, scores, threshold):
    rows = []
    predicted = scores >= threshold
    for index, (row_id, source, family, label, score, call) in enumerate(zip(
        split.row_ids, split.sources, split.families, split.y, scores, predicted
    )):
        rows.append({
            "arm": record["arm"],
            "seed": str(record["seed"]),
            "condition": condition,
            "row_id": int(row_id),
            "source": str(source),
            "family": str(family),
            "label": int(label),
            "score": float(score),
            "predicted": bool(call),
            "threshold": float(threshold),
        })
    return rows


def build_representation_audit(run_dir, repo_root, clean_error_records=None):
    root = Path(run_dir).resolve()
    repo_root = Path(repo_root).resolve()
    verify_run(root)
    manifest = _read_json(root / "run-manifest.json")
    metrics = _read_json(root / "metrics.json")
    config = _read_json(root / "config.json")
    settings = config.get("controls", {}).get("representation", {})
    if not settings.get("enabled", False):
        raise GateError("Representation audit requires controls.representation.enabled")
    if config.get("data", {}).get("kind") != "synthetic" or config.get("data", {}).get("unit") != "window":
        raise GateError("Representation audit is restricted to synthetic window fixtures")
    dataset = load_dataset(config, repo_root)
    expected_shift = build_shift_report(dataset, settings)
    saved_shift = _read_json(root / "shift-audit.json")
    if canonical_json(expected_shift) != canonical_json(saved_shift):
        raise GateError("Saved shift audit cannot be reproduced from the synthetic dataset")
    device, _ = resolve_device("cpu")
    condition_names = ["clean", *settings["conditions"].keys()]
    audit_records = []
    prediction_rows = []
    embedding_records = []
    for record in metrics["records"]:
        checkpoint = _read_json(root / record["checkpoint"]["path"])
        model = build_model(
            record["arm"],
            len(dataset.feature_names),
            config["data"]["sequence_length"],
            config["model"],
            config["data"].get("event"),
        )
        load_state_dict_json(model, checkpoint["state_dict"])
        threshold = float(record["threshold_selection"]["threshold"])
        clean_split = dataset.splits["test"]
        clean_scores, _ = _predict(model, clean_split, device, config["model"]["batch_size"])
        clean_metrics = classification_metrics(clean_split.y, clean_scores, threshold)
        errors = []
        _compare_classification(clean_metrics, record["test"], f"reloaded clean metric for {record['arm']} seed {record['seed']}", errors)
        clean_families = family_classification_metrics(clean_split.y, clean_split.families, clean_scores, threshold)
        for family in set(clean_families) | set(record.get("test_by_family", {})):
            if family not in clean_families or family not in record.get("test_by_family", {}):
                errors.append(f"reloaded clean family set differs for {record['arm']} seed {record['seed']}")
                continue
            _compare_classification(clean_families[family], record["test_by_family"][family], f"reloaded clean family {family} for {record['arm']} seed {record['seed']}", errors)
        if errors:
            if clean_error_records is None:
                raise GateError("Checkpoint reload changed clean evidence: " + "; ".join(errors))
            clean_error_records.append({
                "arm": record["arm"],
                "seed": int(record["seed"]),
                "errors": sorted(errors),
            })
        clean_embeddings = _embed(model, clean_split, device, config["model"]["batch_size"])
        condition_results = {}
        for condition_index, condition in enumerate(condition_names):
            if condition == "clean":
                split = clean_split
                scores = clean_scores
                embeddings = clean_embeddings
            else:
                options = settings["conditions"][condition]
                split = perturb_split(
                    clean_split,
                    dataset.splits["train"],
                    condition,
                    float(options["severity"]),
                    int(settings.get("seed", 0)) + int(record["seed"]) + 1009 * condition_index,
                )
                scores, _ = _predict(model, split, device, config["model"]["batch_size"])
                embeddings = _embed(model, split, device, config["model"]["batch_size"])
            condition_metrics = classification_metrics(split.y, scores, threshold)
            condition_families = family_classification_metrics(split.y, split.families, scores, threshold)
            drift = embedding_drift(clean_embeddings, embeddings)
            condition_results[condition] = {
                "metrics": condition_metrics,
                "by_family": condition_families,
                "embedding_drift": drift,
            }
            prediction_rows.extend(_prediction_rows(record, condition, split, scores, threshold))
            embedding_records.append({
                "arm": record["arm"],
                "seed": int(record["seed"]),
                "condition": condition,
                "values": embeddings.tolist(),
            })
        audit_records.append({
            "arm": record["arm"],
            "seed": int(record["seed"]),
            "threshold": threshold,
            "conditions": condition_results,
        })
    audit = {
        "format": AUDIT_FORMAT,
        "source_run_id": manifest["run_id"],
        "config_sha256": manifest["config_sha256"],
        "data_sha256": manifest["data_sha256"],
        "split_manifest_sha256": manifest["split_manifest_sha256"],
        "shift_audit_sha256": sha256_file(root / "shift-audit.json"),
        "device": "cpu",
        "condition_names": condition_names,
        "condition_settings": settings["conditions"],
        "comparison_protocol": metrics.get("comparison_protocol"),
        "records": audit_records,
        "limitations": [
            "Synthetic offline software controls only; this is not EXP-002, EXP-003, EXP-005, Phase C, or an operational robustness verdict.",
            "Temporal objective arms are architecture- and optimizer-step-matched; exact wall-clock and FLOP matching are not claimed.",
            "Thresholds remain frozen from the source run's configured selection split; perturbed test results are never used for selection.",
            "signal_suppression uses test attack labels only to construct an offline stress fixture, never as model inputs; it does not establish packet- or problem-space attacker realizability.",
            "Embedding drift and detection metrics are reported separately; cosine stability alone does not establish detection robustness.",
        ],
    }
    return {
        "audit": audit,
        "prediction_rows": prediction_rows,
        "embedding_records": embedding_records,
    }



def _measurement_max(maxima, key, value, location):
    value = abs(float(value))
    if value > maxima[key]["value"]:
        maxima[key] = {"value": value, "location": location}


def _measurement_walk(left, right, path, maxima, errors, value_differences):
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            errors.append(f"structure differs at {path}")
            return
        for key in sorted(left):
            _measurement_walk(left[key], right[key], f"{path}.{key}", maxima, errors, value_differences)
        return
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            errors.append(f"length differs at {path}")
            return
        for index, (left_value, right_value) in enumerate(zip(left, right)):
            _measurement_walk(left_value, right_value, f"{path}[{index}]", maxima, errors, value_differences)
        return
    numeric = (int, float)
    if isinstance(left, numeric) and not isinstance(left, bool) and isinstance(right, numeric) and not isinstance(right, bool):
        leaf = path.rsplit(".", 1)[-1]
        if leaf in {"brier_score", "expected_calibration_error"}:
            category = leaf
        elif "embedding_drift" in path:
            category = "embedding_drift"
        else:
            category = "other_metric"
        _measurement_max(maxima, category, left - right, path)
        return
    if left != right:
        value_differences.append({"path": path, "recomputed": left, "saved": right})


def _prediction_key(row):
    return str(row["arm"]), str(row["seed"]), str(row["condition"]), int(row["row_id"])


def _processor_model():
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except (OSError, UnicodeError):
        lines = []
    for line in lines:
        if line.startswith("model name") and ":" in line:
            value = line.split(":", 1)[1].strip()
            if value:
                return value
    return platform.processor() or platform.machine() or "unknown"


def representation_processor_metadata():
    torch = _torch()
    try:
        capability = torch.backends.cpu.get_cpu_capability()
    except Exception as error:
        capability = f"unavailable: {type(error).__name__}: {error}"
    return {
        "machine": platform.machine(),
        "processor": platform.processor(),
        "model": _processor_model(),
        "cpu_capability": capability,
    }


def measure_representation_audit(run_dir, repo_root):
    root = Path(run_dir).resolve()
    clean_error_records = []
    built = build_representation_audit(root, repo_root, clean_error_records)
    saved_audit = _read_json(root / "representation-audit.json")
    saved_embeddings = _read_json(root / "representation-embeddings.json")
    with (root / "representation-predictions.csv").open(newline="") as handle:
        saved_prediction_rows = list(csv.DictReader(handle))
    errors = []
    value_differences = []
    maxima = {
        key: {"value": 0.0, "location": None}
        for key in ("score", "embedding", "brier_score", "expected_calibration_error", "embedding_drift", "other_metric")
    }
    built_predictions = {_prediction_key(row): row for row in built["prediction_rows"]}
    saved_predictions = {_prediction_key(row): row for row in saved_prediction_rows}
    if len(built_predictions) != len(built["prediction_rows"]) or len(saved_predictions) != len(saved_prediction_rows):
        errors.append("duplicate prediction keys")
    if set(built_predictions) != set(saved_predictions):
        errors.append("prediction key sets differ")
    non_score_mismatches = []
    decision_changes = []
    ranking_groups = {}
    for key in sorted(set(built_predictions) & set(saved_predictions)):
        built_row = built_predictions[key]
        saved_row = saved_predictions[key]
        for field in PREDICTION_FIELDS:
            if field == "score":
                continue
            if field in {"row_id", "label"}:
                equal = int(saved_row[field]) == built_row[field]
            elif field == "threshold":
                equal = float(saved_row[field]) == built_row[field]
            elif field == "predicted":
                equal = saved_row[field] in {"True", "False"} and (saved_row[field] == "True") == built_row[field]
            else:
                equal = saved_row[field] == str(built_row[field])
            if not equal:
                non_score_mismatches.append({"key": key, "field": field, "recomputed": built_row[field], "saved": saved_row[field]})
        built_score = float(built_row["score"])
        saved_score = float(saved_row["score"])
        _measurement_max(maxima, "score", built_score - saved_score, key)
        built_decision = bool(built_row["predicted"])
        saved_decision = saved_row["predicted"] == "True"
        saved_computed_decision = saved_score >= float(saved_row["threshold"])
        if built_decision != saved_decision or built_decision != saved_computed_decision:
            decision_changes.append({"key": key, "recomputed": built_decision, "saved": saved_decision, "saved_computed": saved_computed_decision})
        ranking_groups.setdefault(key[:3], []).append((int(key[3]), built_score, saved_score))
    ranking_changes = []
    for key, rows in sorted(ranking_groups.items()):
        built_order = [row_id for row_id, _, _ in sorted(rows, key=lambda row: (-row[1], row[0]))]
        saved_order = [row_id for row_id, _, _ in sorted(rows, key=lambda row: (-row[2], row[0]))]
        if built_order != saved_order:
            ranking_changes.append({"key": key, "recomputed_order": built_order, "saved_order": saved_order})
    predicted_rows_compared = len(set(built_predictions) & set(saved_predictions))
    if not predicted_rows_compared:
        errors.append("no prediction rows compared")

    saved_audit_records = {(record["arm"], int(record["seed"])): record for record in saved_audit["records"]}
    for record in built["audit"]["records"]:
        key = (record["arm"], int(record["seed"]))
        if key not in saved_audit_records:
            errors.append(f"missing saved audit record {key}")
            continue
        saved_conditions = saved_audit_records[key]["conditions"]
        for condition, recomputed in record["conditions"].items():
            if condition not in saved_conditions:
                errors.append(f"missing saved condition {key} {condition}")
                continue
            _measurement_walk(recomputed, saved_conditions[condition], f"{key}.{condition}", maxima, errors, value_differences)

    built_embedding_records = {(record["arm"], int(record["seed"]), record["condition"]): record for record in built["embedding_records"]}
    saved_embedding_records = {(record["arm"], int(record["seed"]), record["condition"]): record for record in saved_embeddings}
    if set(built_embedding_records) != set(saved_embedding_records):
        errors.append("embedding key sets differ")
    embedding_values_compared = 0
    for key in sorted(set(built_embedding_records) & set(saved_embedding_records)):
        recomputed = np.asarray(built_embedding_records[key]["values"], dtype=np.float64)
        saved = np.asarray(saved_embedding_records[key]["values"], dtype=np.float64)
        if recomputed.shape != saved.shape:
            errors.append(f"embedding shape differs at {key}")
            continue
        if not recomputed.size:
            errors.append(f"empty embedding at {key}")
            continue
        delta = np.abs(recomputed - saved)
        _measurement_max(maxima, "embedding", float(np.max(delta)), key)
        embedding_values_compared += int(recomputed.size)
    if not embedding_values_compared:
        errors.append("no embedding values compared")

    return {
        "result": "ERROR" if errors else "MEASURED",
        "result_meaning": "MEASURED means the diagnostic completed; it is not an audit PASS",
        "run_id": built["audit"]["source_run_id"],
        "processor": representation_processor_metadata(),
        "records_checked": len(built["audit"]["records"]),
        "conditions_checked": sum(len(record["conditions"]) for record in built["audit"]["records"]),
        "prediction_rows_compared": predicted_rows_compared,
        "embedding_records_compared": len(set(built_embedding_records) & set(saved_embedding_records)),
        "embedding_values_compared": embedding_values_compared,
        "clean_error_records": clean_error_records,
        "maxima": maxima,
        "non_score_prediction_mismatches": non_score_mismatches,
        "value_differences": value_differences,
        "decision_changes": decision_changes,
        "ranking_changes": ranking_changes,
        "comparison_errors": errors,
        "scope": "Measurement only; no files written and no audit limit or gate changed",
    }


def _artifact_manifest(root, built):
    artifacts = {
        "representation-audit.json": _json_text(built["audit"]).encode("utf-8"),
        "representation-predictions.csv": _prediction_text(built["prediction_rows"]).encode("utf-8"),
        "representation-embeddings.json": _json_text(built["embedding_records"]).encode("utf-8"),
    }
    source_manifest = _read_json(root / "run-manifest.json")
    return {
        "format": MANIFEST_FORMAT,
        "source_run_id": source_manifest["run_id"],
        "source_run_manifest_sha256": sha256_file(root / "run-manifest.json"),
        "config_sha256": source_manifest["config_sha256"],
        "data_sha256": source_manifest["data_sha256"],
        "artifacts": {
            name: {
                "sha256": hashlib.sha256(content).hexdigest(),
                "bytes": len(content),
            }
            for name, content in artifacts.items()
        },
    }


def write_representation_audit(run_dir, repo_root):
    root = Path(run_dir).resolve()
    built = build_representation_audit(root, repo_root)
    (root / "representation-audit.json").write_text(_json_text(built["audit"]))
    (root / "representation-predictions.csv").write_text(_prediction_text(built["prediction_rows"]))
    (root / "representation-embeddings.json").write_text(_json_text(built["embedding_records"]))
    manifest = _artifact_manifest(root, built)
    _write_json(root / "representation-manifest.json", manifest)
    return {
        "result": "PASS",
        "run_id": manifest["source_run_id"],
        "records_checked": len(built["audit"]["records"]),
        "conditions_checked": sum(len(record["conditions"]) for record in built["audit"]["records"]),
        "predictions_checked": len(built["prediction_rows"]),
        "artifacts_checked": len(manifest["artifacts"]),
    }


def check_representation_audit(run_dir, repo_root):
    root = Path(run_dir).resolve()
    built = build_representation_audit(root, repo_root)
    expected_manifest = _artifact_manifest(root, built)
    saved_manifest = _read_json(root / "representation-manifest.json")
    if saved_manifest != expected_manifest:
        raise GateError("Representation manifest does not match recomputed evidence")
    if _read_json(root / "representation-audit.json") != built["audit"]:
        raise GateError("Representation audit content differs from checkpoint recomputation")
    if _read_json(root / "representation-embeddings.json") != built["embedding_records"]:
        raise GateError("Representation embeddings differ from checkpoint recomputation")
    try:
        saved_predictions = (root / "representation-predictions.csv").read_text()
    except OSError as error:
        raise GateError(f"Cannot read representation predictions: {error}") from error
    if saved_predictions != _prediction_text(built["prediction_rows"]):
        raise GateError("Representation predictions differ from checkpoint recomputation")
    return {
        "result": "PASS",
        "run_id": expected_manifest["source_run_id"],
        "records_checked": len(built["audit"]["records"]),
        "conditions_checked": sum(len(record["conditions"]) for record in built["audit"]["records"]),
        "predictions_checked": len(built["prediction_rows"]),
        "artifacts_checked": len(expected_manifest["artifacts"]),
    }
