#!/usr/bin/env python3
import argparse
import contextlib
import csv
import io
import json
import os
import platform
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from jepa_ids.config import canonical_json, sha256_bytes
from jepa_ids.data import load_dataset, split_manifest
from jepa_ids.errors import GateError
from jepa_ids.evidence import _compare_classification, verify_run
from jepa_ids.hardware import resolve_device
from jepa_ids.metrics import classification_metrics, family_classification_metrics
from jepa_ids.models import build_model, load_state_dict_json
from jepa_ids.representation import _read_json
from jepa_ids.runner import _predict, _torch
from jepa_ids.shift import build_shift_report

FORMAT = "jepa-ids-representation-delta-v1"
NUMERIC_FIELDS = (
    "accuracy",
    "precision",
    "recall",
    "false_positive_rate",
    "false_positives_per_10k_benign",
    "f1",
    "pr_auc_average_precision",
    "roc_auc",
    "brier_score",
    "expected_calibration_error",
    "threshold",
)
INTERVAL_FIELDS = ("recall_wilson95", "false_positive_rate_wilson95")


def _number_delta(actual, expected, tolerance=1e-9):
    if actual is None or expected is None:
        return {
            "actual": actual,
            "expected": expected,
            "absolute_delta": None,
            "signed_delta": None,
            "relative_delta": None,
            "within_tolerance": actual == expected,
        }
    signed = float(actual) - float(expected)
    absolute = abs(signed)
    return {
        "actual": float(actual),
        "expected": float(expected),
        "absolute_delta": absolute,
        "signed_delta": signed,
        "relative_delta": absolute / abs(float(expected)) if expected else None,
        "within_tolerance": absolute <= tolerance,
    }


def compare_metrics(actual, expected, label):
    errors = []
    _compare_classification(actual, expected, label, errors)
    fields = {}
    for key in NUMERIC_FIELDS:
        if key not in expected:
            fields[key] = {"missing_expected": True}
            continue
        tolerance = 1e-12 if key == "threshold" else 1e-9
        fields[key] = _number_delta(actual.get(key), expected[key], tolerance)
    for key in INTERVAL_FIELDS:
        if key not in expected:
            continue
        actual_interval = actual.get(key)
        expected_interval = expected[key]
        if actual_interval is None or expected_interval is None:
            fields[key] = _number_delta(actual_interval, expected_interval)
            continue
        fields[key] = {
            "actual": actual_interval,
            "expected": expected_interval,
            "points": [
                _number_delta(left, right)
                for left, right in zip(actual_interval, expected_interval)
            ],
            "same_length": len(actual_interval) == len(expected_interval),
        }
    for key in ("support", "confusion"):
        if key in expected:
            fields[key] = {
                "actual": actual.get(key),
                "expected": expected[key],
                "exact_match": actual.get(key) == expected[key],
            }
    return {"label": label, "audit_errors": errors, "fields": fields}


def _command_output(arguments):
    try:
        result = subprocess.run(arguments, text=True, capture_output=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def environment_report():
    torch = _torch()
    numpy_config = io.StringIO()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Install `pyyaml` for better output", category=UserWarning)
        with contextlib.redirect_stdout(numpy_config):
            np.show_config()
    cpu_capability = None
    if hasattr(torch.backends, "cpu") and hasattr(torch.backends.cpu, "get_cpu_capability"):
        try:
            cpu_capability = torch.backends.cpu.get_cpu_capability()
        except RuntimeError as error:
            cpu_capability = f"unavailable: {error}"
    brand = None
    flags = None
    if platform.system() == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            lines = cpuinfo.read_text().splitlines()
            brand = next((line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")), None)
            flags = next((line.split(":", 1)[1].strip() for line in lines if line.startswith("flags")), None)
    elif platform.system() == "Darwin":
        brand = _command_output(["sysctl", "-n", "machdep.cpu.brand_string"])
        flags = _command_output(["sysctl", "-n", "hw.optional"])
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "byteorder": sys.byteorder,
        "cpu_brand": brand,
        "cpu_flags": flags,
        "torch_cpu_capability": cpu_capability,
        "torch_config": torch.__config__.show(),
        "numpy_config": numpy_config.getvalue(),
        "ci": {
            key: os.environ.get(key)
            for key in (
                "GITHUB_RUN_ID",
                "GITHUB_RUN_ATTEMPT",
                "GITHUB_RUN_NUMBER",
                "GITHUB_JOB",
                "GITHUB_SHA",
                "GITHUB_REF",
            )
            if os.environ.get(key)
        },
    }


def _saved_scores(root, arm, seed, split):
    with (root / "predictions.csv").open(newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["arm"] == arm and int(row["seed"]) == seed and row["split"] == "test"
        ]
    expected_ids = [int(value) for value in split.row_ids]
    if len(rows) != len(expected_ids):
        raise GateError(f"Saved test prediction count differs for {arm} seed {seed}")
    by_id = {}
    for row in rows:
        row_id = int(row["row_id"])
        if row_id in by_id:
            raise GateError(f"Duplicate saved test row ID {row_id} for {arm} seed {seed}")
        by_id[row_id] = row
    if set(by_id) != set(expected_ids):
        raise GateError(f"Saved test row IDs differ for {arm} seed {seed}")
    ordered = [by_id[row_id] for row_id in expected_ids]
    scores = np.asarray([float(row["score"]) for row in ordered], dtype=np.float64)
    predicted = np.asarray([row["predicted"] == "True" for row in ordered], dtype=np.bool_)
    thresholds = np.asarray([float(row["threshold"]) for row in ordered], dtype=np.float64)
    return scores, predicted, thresholds


def _score_hash(scores):
    return sha256_bytes(np.ascontiguousarray(scores, dtype=np.float64).tobytes())


def _record_delta(root, record, dataset, config, device):
    arm = record["arm"]
    seed = int(record["seed"])
    split = dataset.splits["test"]
    checkpoint = _read_json(root / record["checkpoint"]["path"])
    model = build_model(
        arm,
        len(dataset.feature_names),
        config["data"]["sequence_length"],
        config["model"],
        config["data"].get("event"),
    )
    load_state_dict_json(model, checkpoint["state_dict"])
    threshold = float(record["threshold_selection"]["threshold"])
    recomputed_scores, _ = _predict(model, split, device, config["model"]["batch_size"])
    saved_scores, saved_predicted, saved_thresholds = _saved_scores(root, arm, seed, split)
    recomputed_predicted = recomputed_scores >= threshold
    saved_metrics = classification_metrics(split.y, saved_scores, threshold)
    recomputed_metrics = classification_metrics(split.y, recomputed_scores, threshold)
    saved_families = family_classification_metrics(split.y, split.families, saved_scores, threshold)
    recomputed_families = family_classification_metrics(split.y, split.families, recomputed_scores, threshold)
    family_deltas = {}
    for family in sorted(set(saved_families) | set(recomputed_families) | set(record.get("test_by_family", {}))):
        family_deltas[family] = {
            "saved_to_expected": compare_metrics(
                saved_families.get(family, {}),
                record.get("test_by_family", {}).get(family, {}),
                f"saved scores family {family} for {arm} seed {seed}",
            ),
            "recomputed_to_expected": compare_metrics(
                recomputed_families.get(family, {}),
                record.get("test_by_family", {}).get(family, {}),
                f"reloaded scores family {family} for {arm} seed {seed}",
            ),
            "recomputed_to_saved": compare_metrics(
                recomputed_families.get(family, {}),
                saved_families.get(family, {}),
                f"reloaded versus saved family {family} for {arm} seed {seed}",
            ),
        }
    return {
        "arm": arm,
        "seed": seed,
        "threshold": threshold,
        "saved_score_sha256": _score_hash(saved_scores),
        "recomputed_score_sha256": _score_hash(recomputed_scores),
        "max_abs_score_delta": float(np.max(np.abs(recomputed_scores - saved_scores))),
        "max_abs_threshold_delta": float(np.max(np.abs(saved_thresholds - threshold))),
        "changed_prediction_count": int(np.count_nonzero(recomputed_predicted != saved_predicted)),
        "overall": {
            "saved_to_expected": compare_metrics(
                saved_metrics, record["test"], f"saved scores for {arm} seed {seed}"
            ),
            "recomputed_to_expected": compare_metrics(
                recomputed_metrics, record["test"], f"reloaded scores for {arm} seed {seed}"
            ),
            "recomputed_to_saved": compare_metrics(
                recomputed_metrics, saved_metrics, f"reloaded versus saved scores for {arm} seed {seed}"
            ),
        },
        "families": family_deltas,
    }


def build_delta_report(run_dir, repo_root):
    root = Path(run_dir).resolve()
    repo_root = Path(repo_root).resolve()
    verify_run(root)
    manifest = _read_json(root / "run-manifest.json")
    metrics = _read_json(root / "metrics.json")
    config = _read_json(root / "config.json")
    settings = config.get("controls", {}).get("representation", {})
    if not settings.get("enabled", False):
        raise GateError("Representation delta requires controls.representation.enabled")
    dataset = load_dataset(config, repo_root)
    if dataset.data_sha256 != manifest["data_sha256"]:
        raise GateError("Regenerated data hash differs from the run manifest")
    if sha256_bytes(canonical_json(split_manifest(dataset))) != manifest["split_manifest_sha256"]:
        raise GateError("Regenerated split manifest hash differs from the run manifest")
    expected_shift = build_shift_report(dataset, settings)
    if canonical_json(expected_shift) != canonical_json(_read_json(root / "shift-audit.json")):
        raise GateError("Regenerated shift audit differs from saved evidence")
    device, _ = resolve_device("cpu")
    records = [_record_delta(root, record, dataset, config, device) for record in metrics["records"]]
    comparisons = []
    for record in records:
        comparisons.extend([
            record["overall"]["saved_to_expected"],
            record["overall"]["recomputed_to_expected"],
            record["overall"]["recomputed_to_saved"],
            *[
                comparison
                for family in record["families"].values()
                for comparison in family.values()
            ],
        ])
    numeric_deltas = [
        field["absolute_delta"]
        for comparison in comparisons
        for field in comparison["fields"].values()
        if isinstance(field, dict) and field.get("absolute_delta") is not None
    ]
    return {
        "format": FORMAT,
        "diagnostic_only": True,
        "gate_changed": False,
        "existing_metric_tolerance": 1e-9,
        "existing_threshold_tolerance": 1e-12,
        "run_id": manifest["run_id"],
        "source_code": manifest.get("code"),
        "config_sha256": manifest["config_sha256"],
        "data_sha256": manifest["data_sha256"],
        "split_manifest_sha256": manifest["split_manifest_sha256"],
        "environment": environment_report(),
        "summary": {
            "records_checked": len(records),
            "comparisons_checked": len(comparisons),
            "saved_to_expected_error_count": sum(
                len(comparison["audit_errors"])
                for comparison in comparisons
                if comparison["label"].startswith("saved scores")
            ),
            "recomputed_to_expected_error_count": sum(
                len(comparison["audit_errors"])
                for comparison in comparisons
                if comparison["label"].startswith("reloaded scores")
            ),
            "recomputed_to_saved_error_count": sum(
                len(comparison["audit_errors"])
                for comparison in comparisons
                if comparison["label"].startswith("reloaded versus saved")
            ),
            "max_metric_absolute_delta": max(numeric_deltas, default=0.0),
            "max_abs_score_delta": max((record["max_abs_score_delta"] for record in records), default=0.0),
            "changed_prediction_count": sum(record["changed_prediction_count"] for record in records),
        },
        "records": records,
    }


def compact_report(report):
    compact = {key: value for key, value in report.items() if key != "records"}
    records = []
    for record in report["records"]:
        overall = {
            key: value
            for key, value in record["overall"].items()
            if value["audit_errors"]
        }
        families = {}
        for family, comparisons in record["families"].items():
            selected = {
                key: value
                for key, value in comparisons.items()
                if value["audit_errors"]
            }
            if selected:
                families[family] = selected
        if overall or families or record["max_abs_score_delta"] or record["changed_prediction_count"]:
            records.append({
                "arm": record["arm"],
                "seed": record["seed"],
                "max_abs_score_delta": record["max_abs_score_delta"],
                "changed_prediction_count": record["changed_prediction_count"],
                "saved_score_sha256": record["saved_score_sha256"],
                "recomputed_score_sha256": record["recomputed_score_sha256"],
                "overall": overall,
                "families": families,
            })
    compact["records"] = records
    return compact


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read-only JEPA representation delta diagnostic")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args(argv)
    try:
        run_root = Path(args.run_dir).resolve()
        output = Path(args.output).resolve()
        if output == run_root or run_root in output.parents:
            raise GateError("Diagnostic output must be outside the evidence run directory")
        report = build_delta_report(run_root, args.repo_root)
        text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text)
        if not args.quiet:
            printed = report if args.full else compact_report(report)
            print(json.dumps(printed, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (GateError, OSError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
