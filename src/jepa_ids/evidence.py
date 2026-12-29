import csv
import json
from pathlib import Path

from .config import canonical_json, config_digest, sha256_bytes, sha256_file
from .errors import GateError
from .metrics import classification_metrics


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise GateError(f"Cannot read JSON evidence {path}: {error}") from error


def verify_run(run_dir):
    root = Path(run_dir).resolve()
    manifest_path = root / "run-manifest.json"
    manifest = _read_json(manifest_path)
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
        actual = sha256_file(path)
        if actual != expected.get("sha256"):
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
    construction = audit.get("window_construction", {})
    if audit.get("kind") == "reference":
        for name, count in split_counts.items():
            if construction.get(name, {}).get("sequences_after_cap") != count:
                errors.append(f"data audit capped sequence count does not match split {name}")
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
    recomputed = []
    for record in metrics.get("records", []):
        arm = record["arm"]
        seed = str(record["seed"])
        rows = [row for row in prediction_rows if row["arm"] == arm and row["seed"] == seed and row["split"] == "test"]
        if not rows:
            errors.append(f"missing test predictions for {arm} seed {seed}")
            continue
        labels = [int(row["label"]) for row in rows]
        scores = [float(row["score"]) for row in rows]
        threshold = float(record["threshold_selection"]["threshold"])
        actual = classification_metrics(labels, scores, threshold)
        expected = record["test"]
        for key in (
            "accuracy", "precision", "recall", "false_positive_rate", "f1",
            "pr_auc_average_precision", "roc_auc", "brier_score", "expected_calibration_error",
        ):
            if actual[key] is None or expected.get(key) is None:
                if actual[key] != expected.get(key):
                    errors.append(f"metric {key} differs for {arm} seed {seed}")
            elif abs(actual[key] - expected[key]) > 1e-9:
                errors.append(f"metric {key} differs for {arm} seed {seed}")
        for key in ("support", "confusion"):
            if actual[key] != expected.get(key):
                errors.append(f"metric {key} differs for {arm} seed {seed}")
        if "threshold" not in expected or abs(actual["threshold"] - expected["threshold"]) > 1e-12:
            errors.append(f"metric threshold differs for {arm} seed {seed}")
        if record["threshold_selection"].get("selection_split") != "validation":
            errors.append(f"threshold was not validation-selected for {arm} seed {seed}")
        checkpoint = record.get("checkpoint", {})
        checkpoint_relative = Path(checkpoint.get("path", ""))
        checkpoint_path = (root / checkpoint_relative).resolve()
        if checkpoint_relative.is_absolute() or not checkpoint_path.is_relative_to(root):
            errors.append(f"unsafe checkpoint path for {arm} seed {seed}")
        elif not checkpoint_path.is_file():
            errors.append(f"missing checkpoint for {arm} seed {seed}")
        else:
            if sha256_file(checkpoint_path) != checkpoint.get("sha256"):
                errors.append(f"checkpoint hash does not match metrics for {arm} seed {seed}")
            if checkpoint_path.stat().st_size != checkpoint.get("bytes"):
                errors.append(f"checkpoint byte count does not match metrics for {arm} seed {seed}")
        recomputed.append({"arm": arm, "seed": record["seed"], "test_rows": len(rows)})
    if errors:
        raise GateError("Evidence verification failed: " + "; ".join(errors))
    return {
        "result": "PASS",
        "run_id": manifest["run_id"],
        "artifacts_checked": len(manifest["artifacts"]),
        "records_checked": len(recomputed),
        "predictions_checked": len(prediction_rows),
        "claim_level": manifest["claim_level"],
        "note": "Hashes and saved-prediction metrics verified; this is not independent model training or a research verdict.",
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
