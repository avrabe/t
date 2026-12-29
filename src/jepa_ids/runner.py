import csv
import json
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import canonical_json, config_digest, sha256_bytes, sha256_file, validate_config
from .data import load_dataset, preprocessing_json, split_manifest
from .errors import GateError
from .hardware import resolve_device
from .metrics import aggregate_seed_metrics, classification_metrics, family_classification_metrics, select_validation_threshold
from .models import build_model, parameter_count, state_dict_json, trainable_parameter_count


def _torch():
    try:
        import torch
    except ImportError as error:
        raise GateError("PyTorch is required for training; run scripts/boot.sh first") from error
    return torch


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _git_info(root):
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], text=True, capture_output=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(root), "status", "--porcelain"], text=True, capture_output=True, check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _seed_everything(seed):
    torch = _torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _batches(torch, values, labels, batch_size, seed, device):
    generator = np.random.default_rng(seed)
    order = generator.permutation(len(labels))
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        index_tensor = torch.from_numpy(indices).to(device)
        yield values[index_tensor], labels[index_tensor]


def _train_baseline(model, train, config, seed, device):
    torch = _torch()
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam((parameter for parameter in model.parameters() if parameter.requires_grad), lr=config["model"]["learning_rate"])
    loss_function = torch.nn.BCEWithLogitsLoss()
    values = torch.from_numpy(train.x).to(device)
    labels = torch.from_numpy(train.y.astype(np.float32)).to(device)
    losses = []
    for epoch in range(config["model"]["baseline_epochs"]):
        epoch_losses = []
        for batch_values, batch_labels in _batches(torch, values, labels, config["model"]["batch_size"], seed + epoch, device):
            optimizer.zero_grad()
            loss = loss_function(model(batch_values), batch_labels)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        losses.append(float(np.mean(epoch_losses)))
    return losses


def _train_detector(model, train, config, seed, device):
    torch = _torch()
    model.to(device)
    values = torch.from_numpy(train.x).to(device)
    labels = torch.from_numpy(train.y.astype(np.float32)).to(device)
    detector_optimizer = torch.optim.Adam(model.detector.parameters(), lr=config["model"]["learning_rate"])
    loss_function = torch.nn.BCEWithLogitsLoss()
    detector_losses = []
    model.train()
    for epoch in range(config["model"]["detector_epochs"]):
        epoch_losses = []
        for batch_values, batch_labels in _batches(torch, values, labels, config["model"]["batch_size"], seed + 1000 + epoch, device):
            detector_optimizer.zero_grad()
            with torch.no_grad():
                latent = model.encode(batch_values)
            loss = loss_function(model.detector(latent).squeeze(-1), batch_labels)
            loss.backward()
            detector_optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        detector_losses.append(float(np.mean(epoch_losses)))
    return detector_losses


def _train_frozen_probe(model, train, config, seed, device):
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    return _train_detector(model, train, config, seed, device)


def _train_temporal_jepa(model, train, config, seed, device):
    torch = _torch()
    model.to(device)
    values = torch.from_numpy(train.x).to(device)
    labels = torch.from_numpy(train.y.astype(np.float32)).to(device)
    pretrain_optimizer = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.predictor.parameters()),
        lr=config["model"]["learning_rate"],
    )
    pretrain_losses = []
    model.train()
    for epoch in range(config["model"]["pretrain_epochs"]):
        epoch_losses = []
        for batch_values, _ in _batches(torch, values, labels, config["model"]["batch_size"], seed + epoch, device):
            pretrain_optimizer.zero_grad()
            loss = model.pretext_loss(batch_values)
            loss.backward()
            pretrain_optimizer.step()
            model.update_target_encoder()
            epoch_losses.append(float(loss.detach().cpu()))
        pretrain_losses.append(float(np.mean(epoch_losses)))
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    for parameter in model.predictor.parameters():
        parameter.requires_grad_(False)
    detector_losses = _train_detector(model, train, config, seed, device)
    return {"pretrain": pretrain_losses, "detector": detector_losses}


def _predict(model, split, device, batch_size=256):
    torch = _torch()
    model.to(device)
    model.eval()
    values = torch.from_numpy(split.x).to(device)
    scores = []
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            logits = model(values[start:start + batch_size])
            scores.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - started
    scores_array = np.asarray(scores, dtype=np.float64)
    return scores_array, {
        "latency_ms_per_sequence": float(elapsed * 1000 / max(1, len(scores))),
        "throughput_sequences_per_second": float(len(scores) / max(elapsed, 1e-12)),
        "measurement": "single local inference pass; includes device transfer and synchronization; not a production benchmark",
    }


def _checkpoint(model, arm, seed, config, dataset, threshold, losses, training_seconds, hardware, split_hashes, threshold_source):
    return {
        "format": "jepa-ids-json-checkpoint-v1",
        "arm": arm,
        "seed": seed,
        "model_config": config["model"],
        "data_config": config["data"],
        "feature_names": dataset.feature_names,
        "preprocessing": preprocessing_json(dataset.preprocessing),
        "threshold": threshold,
        "threshold_selection": threshold_source,
        "state_dict": state_dict_json(model),
        "losses": losses,
        "training_seconds": training_seconds,
        "hardware": hardware,
        "data_sha256": dataset.data_sha256,
        "split_manifest_sha256": sha256_bytes(canonical_json(split_hashes)),
        "limitations": "Simplified smoke prototype; not a full I-JEPA/V-JEPA implementation or a frozen experiment.",
    }


def _predictions_rows(arm, seed, split_name, split, scores, threshold):
    predicted = scores >= threshold
    return [
        {
            "arm": arm,
            "seed": seed,
            "split": split_name,
            "row_id": int(row_id),
            "source": str(source),
            "family": str(family),
            "label": int(label),
            "score": float(score),
            "predicted": bool(prediction),
            "threshold": float(threshold),
        }
        for row_id, source, family, label, score, prediction in zip(
            split.row_ids, split.sources, split.families, split.y, scores, predicted
        )
    ]


def _write_predictions(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["arm", "seed", "split", "row_id", "source", "family", "label", "score", "predicted", "threshold"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _comparison_markdown(metrics):
    lines = [
        "# Smoke comparison",
        "",
        "Software smoke evidence only. This is not a frozen experiment, a state-of-the-art claim, or an operational IDS verdict.",
        "",
        "| Arm | Seed | Test PR-AUC | Test recall | Test FPR | Latency ms/sequence | Throughput sequences/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record in metrics["records"]:
        test = record["test"]
        lines.append(
            f"| {record['arm']} | {record['seed']} | {test['pr_auc_average_precision']:.6f} | "
            f"{test['recall']:.6f} | {test['false_positive_rate']:.6f} | "
            f"{test['latency_ms_per_sequence']:.6f} | {test['throughput_sequences_per_second']:.6f} |"
        )
    lines.extend([
        "",
        "Thresholds were selected only on the configured validation or calibration split. False-alerts/day and detection delay are null because the input lacks the required timestamps and observation window.",
        "The temporal arm is a simplified stop-gradient latent-prediction prototype; parameter counts and training budgets are recorded but not controlled as a scientific ablation.",
        "",
    ])
    return "\n".join(lines)


def run_training(config, root, output_dir, data_path=None, approve_real_data=False, approval_note="", device_override=None):
    root = Path(root).resolve()
    output = Path(output_dir).resolve()
    if output.exists() and not output.is_dir():
        raise GateError(f"Output path is not a directory: {output}")
    if output.exists() and any(output.iterdir()):
        raise GateError(f"Output directory is not empty: {output}")
    if device_override is not None:
        config = dict(config)
        config["device"] = device_override
    validate_config(config)
    device, hardware = resolve_device(config["device"])
    dataset = load_dataset(config, root, data_path, approve_real_data, approval_note)
    hashes = split_manifest(dataset)
    output.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    _write_json(output / "config.json", config)
    _write_json(output / "data-audit.json", dataset.audit)
    _write_json(output / "split-manifest.json", hashes)
    _write_json(output / "preprocessing.json", preprocessing_json(dataset.preprocessing))
    records = []
    prediction_rows = []
    seeds = config.get("seeds", [config["seed"]])
    for seed in seeds:
        for arm in config["arms"]:
            _seed_everything(seed)
            model = build_model(arm, len(dataset.feature_names), config["data"]["sequence_length"], config["model"])
            train_started = time.perf_counter()
            if arm in {"supervised_mlp", "supervised_linear", "supervised_temporal"}:
                losses = _train_baseline(model, dataset.splits["train"], config, seed, device)
            elif arm == "random_temporal":
                losses = _train_frozen_probe(model, dataset.splits["train"], config, seed, device)
            else:
                losses = _train_temporal_jepa(model, dataset.splits["train"], config, seed, device)
            training_seconds = time.perf_counter() - train_started
            validation_scores, validation_timing = _predict(model, dataset.splits["validation"], device, config["model"]["batch_size"])
            selection_split = config["evaluation"]["threshold_source"]
            if selection_split == "calibration":
                selection_scores, selection_timing = _predict(model, dataset.splits["calibration"], device, config["model"]["batch_size"])
                selection_data = dataset.splits["calibration"]
            else:
                selection_scores = validation_scores
                selection_timing = validation_timing
                selection_data = dataset.splits["validation"]
            try:
                selection = select_validation_threshold(
                    selection_data.y,
                    selection_scores,
                    config["evaluation"]["target_fpr"],
                    config["evaluation"]["min_validation_recall"],
                    selection_split,
                )
            except GateError as error:
                raise GateError(f"Threshold selection failed for {arm} seed {seed}: {error}") from error
            threshold = selection["threshold"]
            selection["selection_metrics"].update(selection_timing)
            validation_metrics = classification_metrics(dataset.splits["validation"].y, validation_scores, threshold)
            validation_metrics.update(validation_timing)
            selection["validation_metrics"] = validation_metrics
            test_scores, test_timing = _predict(model, dataset.splits["test"], device, config["model"]["batch_size"])
            test_metrics = classification_metrics(dataset.splits["test"].y, test_scores, threshold)
            test_metrics.update(test_timing)
            test_metrics["validation_target_fpr"] = config["evaluation"]["target_fpr"]
            test_metrics["threshold_selection_split"] = selection_split
            test_metrics["threshold_min_recall"] = config["evaluation"]["min_validation_recall"]
            test_metrics["validation_observed_fpr"] = validation_metrics["false_positive_rate"]
            test_metrics["selection_observed_fpr"] = selection["selection_metrics"]["false_positive_rate"]
            test_metrics["fpr_caution"] = "The target and observed selection-split FPR do not guarantee the test FPR under distribution shift."
            prediction_rows.extend(_predictions_rows(arm, seed, "validation", dataset.splits["validation"], validation_scores, threshold))
            if selection_split == "calibration":
                prediction_rows.extend(_predictions_rows(arm, seed, "calibration", selection_data, selection_scores, threshold))
            prediction_rows.extend(_predictions_rows(arm, seed, "test", dataset.splits["test"], test_scores, threshold))
            checkpoint = _checkpoint(
                model, arm, seed, config, dataset, threshold, losses, training_seconds, hardware, hashes, selection_split
            )
            checkpoint_path = output / "checkpoints" / f"{arm}-seed{seed}.json"
            _write_json(checkpoint_path, checkpoint)
            record = {
                "arm": arm,
                "seed": seed,
                "parameter_count": parameter_count(model),
                "trainable_parameter_count": trainable_parameter_count(model),
                "training_seconds": training_seconds,
                "losses": losses,
                "threshold_selection": selection,
                "validation": validation_metrics,
                "validation_by_family": family_classification_metrics(
                    dataset.splits["validation"].y, dataset.splits["validation"].families, validation_scores, threshold
                ),
                "test": test_metrics,
                "test_by_family": family_classification_metrics(
                    dataset.splits["test"].y, dataset.splits["test"].families, test_scores, threshold
                ),
                "checkpoint": {
                    "path": str(checkpoint_path.relative_to(output)),
                    "sha256": sha256_file(checkpoint_path),
                    "bytes": checkpoint_path.stat().st_size,
                },
            }
            if selection_split == "calibration":
                record["calibration"] = selection["selection_metrics"]
                record["calibration_by_family"] = family_classification_metrics(
                    selection_data.y, selection_data.families, selection_scores, threshold
                )
            records.append(record)
    _write_predictions(output / "predictions.csv", prediction_rows)
    aggregates = {
        arm: aggregate_seed_metrics([record for record in records if record["arm"] == arm])
        for arm in config["arms"]
    }
    metrics = {
        "claim_level": "software_smoke_only",
        "experiment_status": "not_frozen_not_a_research_verdict",
        "started_at": started_at,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "config_sha256": config_digest(config),
        "data_sha256": dataset.data_sha256,
        "split_manifest_sha256": sha256_bytes(canonical_json(hashes)),
        "hardware": hardware,
        "software": {"python": platform.python_version(), "numpy": np.__version__, "torch": _torch().__version__},
        "seeds": seeds,
        "records": records,
        "aggregates": aggregates,
        "unavailable_operational_metrics": {
            "false_alerts_per_day": "No timestamps or observation-window duration are available.",
            "detection_delay_seconds": "No event timestamps or attack-start annotations are available.",
        },
        "limitations": dataset.audit["limitations"] + [
            "The configured arms are not capacity- or compute-matched scientific ablations.",
            "One small local run does not establish detection effectiveness, drift robustness, or deployment readiness.",
        ],
    }
    hardware["mps_tested"] = device.type == "mps"
    metrics["hardware"] = hardware
    metrics["resource_usage"] = {
        "training_seconds_total": float(sum(record["training_seconds"] for record in records)),
        "parameter_counts": {record["arm"]: record["parameter_count"] for record in records},
        "trainable_parameter_counts": {record["arm"]: record["trainable_parameter_count"] for record in records},
        "cloud_cost": None,
        "cloud_cost_reason": "Local batch only; no managed job, paid API call, or cloud spending was used.",
    }
    for record in records:
        checkpoint_path = output / record["checkpoint"]["path"]
        checkpoint = json.loads(checkpoint_path.read_text())
        checkpoint["hardware"] = hardware
        _write_json(checkpoint_path, checkpoint)
        record["checkpoint"]["sha256"] = sha256_file(checkpoint_path)
        record["checkpoint"]["bytes"] = checkpoint_path.stat().st_size
    _write_json(output / "metrics.json", metrics)
    (output / "comparison.md").write_text(_comparison_markdown(metrics))
    artifact_paths = sorted(
        path for path in output.rglob("*") if path.is_file() and path.name != "run-manifest.json"
    )
    artifacts = {
        str(path.relative_to(output)): {"sha256": sha256_file(path), "bytes": path.stat().st_size}
        for path in artifact_paths
    }
    manifest = {
        "format": "jepa-ids-run-manifest-v1",
        "run_id": sha256_bytes(canonical_json({"config": config_digest(config), "data": dataset.data_sha256, "started_at": started_at}))[:16],
        "started_at": started_at,
        "completed_at": metrics["completed_at"],
        "root_relative_output": output.name,
        "config_sha256": config_digest(config),
        "data_sha256": dataset.data_sha256,
        "split_manifest_sha256": sha256_bytes(canonical_json(hashes)),
        "seeds": seeds,
        "split_counts": {name: int(len(split.y)) for name, split in dataset.splits.items()},
        "code": _git_info(root),
        "hardware": hardware,
        "software": metrics["software"],
        "resource_usage": metrics["resource_usage"],
        "approval": {"real_data": bool(approve_real_data), "note": approval_note or ("not required for synthetic data" if dataset.audit["synthetic"] else "explicit CLI flag")},
        "claim_level": "software_smoke_only",
        "experiment_status": "not_frozen_not_a_research_verdict",
        "artifacts": artifacts,
    }
    _write_json(output / "run-manifest.json", manifest)
    return manifest
