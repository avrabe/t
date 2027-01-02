import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from .config import canonical_json, sha256_file
from .data import load_dataset
from .errors import GateError
from .evidence import verify_run
from .hardware import resolve_device
from .metrics import classification_metrics, family_classification_metrics
from .models import build_model, load_state_dict_json
from .runner import _predict, _torch
from .shift import build_shift_report, embedding_drift, perturb_split


AUDIT_FORMAT = "jepa-ids-representation-audit-v1"
MANIFEST_FORMAT = "jepa-ids-representation-manifest-v1"
PREDICTION_FIELDS = ["arm", "seed", "condition", "row_id", "source", "family", "label", "score", "predicted", "threshold"]
ARTIFACT_NAMES = ("representation-audit.json", "representation-embeddings.json", "representation-predictions.csv")

# Limits for recomputed against saved values. The measured maxima are the largest
# differences over all arms, seeds and conditions in the "measure" jobs of issue #31
# (table in PR #35): AMD legs of runs 53000138062 and 53001829409; Intel legs: 0.0.
LIMITS = {
    # Measured 1.1920928955078125e-07, rounded up from four times that. Less than half
    # of the closest pair of committed scores (1.07e-06), so no ranking can change.
    "score": 5e-7,
    # Brier score and calibration error. Measured 8.356549674459757e-09 and
    # 1.490116116609208e-08. They follow the scores (shifting all scores by 1.2e-07
    # moves them by up to 1.5e-07), so they share the score limit.
    "calibration": 5e-7,
    # Four times the measured 4.76837158203125e-07.
    "embedding": 4 * 4.76837158203125e-07,
    # Four times the measured 9.175901374836037e-08.
    "drift": 4 * 9.175901374836037e-08,
    # Every other metric depends only on decisions and rankings; limit as in evidence.py.
    "other": 1e-9,
    # Saved files against each other: no model is run, so the processor has no part in it.
    "saved": 1e-9,
}
KIND_BY_KEY = {"brier_score": "calibration", "expected_calibration_error": "calibration", "embedding_drift": "drift"}


class _Comparison:
    """Collects the largest difference per kind and every problem per model."""

    def __init__(self):
        self.largest = {kind: 0.0 for kind in LIMITS}
        self.problems = {}

    def fail(self, model, message):
        self.problems.setdefault(model, []).append(message)

    def number(self, model, actual, expected, label, kind):
        try:
            difference = abs(float(actual) - float(expected))
        except (TypeError, ValueError):
            difference = math.inf
        if not math.isfinite(difference):
            difference = math.inf
        self.largest[kind] = max(self.largest[kind], difference)
        if difference > LIMITS[kind]:
            self.fail(model, f"{label} differs by {difference:.3g} ({kind} limit {LIMITS[kind]:.3g})")

    def values(self, model, actual, expected, label, kind="other"):
        if isinstance(actual, dict) and isinstance(expected, dict):
            if set(actual) != set(expected):
                self.fail(model, f"{label} keys differ")
                return
            for key in sorted(actual):
                child = kind if kind == "saved" else KIND_BY_KEY.get(key, kind)
                self.values(model, actual[key], expected[key], f"{label} {key}", child)
        elif isinstance(actual, list) and isinstance(expected, list):
            if len(actual) != len(expected):
                self.fail(model, f"{label} length differs")
                return
            for index, (left, right) in enumerate(zip(actual, expected)):
                self.values(model, left, right, f"{label}[{index}]", kind)
        elif isinstance(actual, float) and isinstance(expected, float):
            self.number(model, actual, expected, label, kind)
        elif type(actual) is not type(expected) or actual != expected:
            self.fail(model, f"{label} differs")

    def raise_problems(self, title):
        if not self.problems:
            return
        models = []
        for model, messages in self.problems.items():
            more = f" (+{len(messages) - 3} more)" if len(messages) > 3 else ""
            models.append(f"{model}: " + ", ".join(messages[:3]) + more)
        raise GateError(f"{title}: " + "; ".join(models) + f"; largest differences {self.largest}")


def _model_name(record):
    return f"{record['arm']} seed {record['seed']}"


def _compare_clean(source_records, audit_records, comparison, label, kind="other"):
    for source, record in zip(source_records, audit_records):
        clean = record["conditions"]["clean"]
        # The source run also stores timing and threshold-selection fields beside the metrics.
        test = {key: value for key, value in source["test"].items() if key in clean["metrics"]}
        comparison.values(_model_name(source), clean["metrics"], test, f"{label} clean metric", kind)
        comparison.values(_model_name(source), clean["by_family"], source.get("test_by_family", {}), f"{label} clean family", kind)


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


def build_representation_audit(run_dir, repo_root):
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


def _artifact_manifest(root):
    source_manifest = _read_json(root / "run-manifest.json")
    artifacts = {}
    for name in ARTIFACT_NAMES:
        try:
            content = (root / name).read_bytes()
        except OSError as error:
            raise GateError(f"Cannot read representation evidence {name}: {error}") from error
        artifacts[name] = {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
    return {
        "format": MANIFEST_FORMAT,
        "source_run_id": source_manifest["run_id"],
        "source_run_manifest_sha256": sha256_file(root / "run-manifest.json"),
        "config_sha256": source_manifest["config_sha256"],
        "data_sha256": source_manifest["data_sha256"],
        "artifacts": artifacts,
    }


def write_representation_audit(run_dir, repo_root):
    root = Path(run_dir).resolve()
    built = build_representation_audit(root, repo_root)
    comparison = _Comparison()
    _compare_clean(_read_json(root / "metrics.json")["records"], built["audit"]["records"], comparison, "reloaded")
    comparison.raise_problems("Checkpoint reload changed clean evidence")
    (root / "representation-audit.json").write_text(_json_text(built["audit"]))
    (root / "representation-predictions.csv").write_text(_prediction_text(built["prediction_rows"]))
    (root / "representation-embeddings.json").write_text(_json_text(built["embedding_records"]))
    manifest = _artifact_manifest(root)
    _write_json(root / "representation-manifest.json", manifest)
    return {
        "result": "PASS",
        "run_id": manifest["source_run_id"],
        "records_checked": len(built["audit"]["records"]),
        "conditions_checked": sum(len(record["conditions"]) for record in built["audit"]["records"]),
        "predictions_checked": len(built["prediction_rows"]),
        "artifacts_checked": len(manifest["artifacts"]),
    }


def _read_predictions(path):
    try:
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise GateError(f"Cannot read representation predictions: {error}") from error
    if reader.fieldnames != PREDICTION_FIELDS or any(None in row or None in row.values() for row in rows):
        raise GateError("Representation predictions have unexpected columns")
    return rows


def _group_rows(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["arm"], row["seed"], row["condition"]), []).append(row)
    return groups


def _ranks(scores):
    position = {score: index for index, score in enumerate(sorted(set(scores)))}
    return [position[score] for score in scores]


def _compare_predictions(built_rows, saved_rows, comparison):
    # Every row is a test row. Calibration rows must not be added here: the threshold is
    # itself a calibration score, so its own decision can flip with the last digit.
    if len(built_rows) != len(saved_rows):
        raise GateError("Representation predictions differ: number of rows")
    for built, saved in zip(built_rows, saved_rows):
        label = f"prediction {built['condition']} row {built['row_id']}"
        for field in PREDICTION_FIELDS:
            if field != "score" and saved[field] != str(built[field]):
                comparison.fail(_model_name(built), f"{label} {field} differs")
        comparison.number(_model_name(built), built["score"], saved["score"], f"{label} score", "score")
    if comparison.problems:
        return
    built_groups = _group_rows(built_rows)
    for key, rows in _group_rows(saved_rows).items():
        model = f"{key[0]} seed {key[1]}"
        scores = [float(row["score"]) for row in rows]
        if any(row["predicted"] != str(score >= float(row["threshold"])) for row, score in zip(rows, scores)):
            comparison.fail(model, f"saved {key[2]} decisions do not follow from saved scores")
        if _ranks(scores) != _ranks([row["score"] for row in built_groups[key]]):
            comparison.fail(model, f"prediction {key[2]} ranking differs")


def _compare_audit(built, saved, comparison):
    if not isinstance(saved, dict) or set(saved) != set(built):
        raise GateError("Representation audit content differs: keys")
    for key in built:
        if key != "records" and saved[key] != built[key]:
            raise GateError(f"Representation audit content differs: {key}")
    if len(saved["records"]) != len(built["records"]):
        raise GateError("Representation audit content differs: number of records")
    for built_record, saved_record in zip(built["records"], saved["records"]):
        comparison.values(_model_name(built_record), built_record, saved_record, "audit")


def _compare_embeddings(built, saved, comparison):
    if not isinstance(saved, list) or len(saved) != len(built):
        raise GateError("Representation embeddings differ: number of records")
    for built_record, saved_record in zip(built, saved):
        label = f"embedding {built_record['condition']}"
        comparison.values(_model_name(built_record), built_record, saved_record, label, "embedding")


def _compare_saved_files(source_records, audit, rows, embeddings, comparison):
    groups = _group_rows(rows)
    matrices = {(record["arm"], record["seed"], record["condition"]): record["values"] for record in embeddings}
    _compare_clean(source_records, audit["records"], comparison, "saved", "saved")
    for record in audit["records"]:
        model = _model_name(record)
        arm, seed = record["arm"], record["seed"]
        for condition, saved in record["conditions"].items():
            selected = groups[(arm, str(seed), condition)]
            labels = [int(row["label"]) for row in selected]
            families = [row["family"] for row in selected]
            scores = [float(row["score"]) for row in selected]
            recomputed = {
                "metrics": classification_metrics(labels, scores, record["threshold"]),
                "by_family": family_classification_metrics(labels, families, scores, record["threshold"]),
                "embedding_drift": embedding_drift(matrices[(arm, seed, "clean")], matrices[(arm, seed, condition)]),
            }
            comparison.values(model, recomputed, saved, f"saved {condition}", "saved")


def check_representation_audit(run_dir, repo_root):
    root = Path(run_dir).resolve()
    expected_manifest = _artifact_manifest(root)
    saved_manifest = _read_json(root / "representation-manifest.json")
    if not isinstance(saved_manifest, dict) or saved_manifest.get("artifacts") != expected_manifest["artifacts"]:
        raise GateError("Saved representation files do not match their manifest")
    if saved_manifest != expected_manifest:
        raise GateError("Representation manifest header does not match the source run")
    built = build_representation_audit(root, repo_root)
    comparison = _Comparison()
    source_records = _read_json(root / "metrics.json")["records"]
    saved_rows = _read_predictions(root / "representation-predictions.csv")
    saved_audit = _read_json(root / "representation-audit.json")
    saved_embeddings = _read_json(root / "representation-embeddings.json")
    _compare_predictions(built["prediction_rows"], saved_rows, comparison)
    _compare_clean(source_records, built["audit"]["records"], comparison, "reloaded")
    _compare_audit(built["audit"], saved_audit, comparison)
    _compare_embeddings(built["embedding_records"], saved_embeddings, comparison)
    comparison.raise_problems("Representation evidence differs from checkpoint recomputation")
    _compare_saved_files(source_records, saved_audit, saved_rows, saved_embeddings, comparison)
    comparison.raise_problems("Saved representation files contradict each other")
    return {
        "result": "PASS",
        "run_id": expected_manifest["source_run_id"],
        "records_checked": len(built["audit"]["records"]),
        "conditions_checked": sum(len(record["conditions"]) for record in built["audit"]["records"]),
        "predictions_checked": len(built["prediction_rows"]),
        "artifacts_checked": len(expected_manifest["artifacts"]),
        "largest_differences": comparison.largest,
        "limits": LIMITS,
        "failing_models": [],
    }
