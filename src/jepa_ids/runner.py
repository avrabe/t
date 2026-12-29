import csv
import json
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .arms import CONTROLLED_TEMPORAL_ARMS, TEMPORAL_OBJECTIVE_ARMS, base_arm_name, control_kind
from .config import canonical_json, config_digest, sha256_bytes, sha256_file, validate_config
from .controls import class_weight_report, oversample_minority, representation_diagnostics, rolling_capture_folds
from .data import SplitData, load_dataset, preprocessing_json, split_manifest
from .errors import GateError
from .event import EVENT_METADATA_FIELDS, event_detection_metrics, first_event_detection_metrics
from .hardware import resolve_device
from .metrics import (
    aggregate_campaign_evaluation,
    aggregate_seed_metrics,
    classification_metrics,
    family_classification_metrics,
    select_validation_threshold,
)
from .models import build_model, parameter_count, state_dict_json, trainable_parameter_count
from .shift import build_shift_report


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


def _plateau_state(config, status="active"):
    patience = config["model"].get("plateau_patience")
    return {
        "enabled": patience is not None,
        "status": status,
        "patience": patience,
        "min_delta": config["model"].get("plateau_min_delta", 0.0),
        "best_epoch": None,
        "best_loss": None,
        "epochs_without_improvement": 0,
        "plateaued": False,
        "completed_epochs": 0,
        "stopped_early": False,
    }


def _plateau_step(state, epoch, loss):
    if not state["enabled"]:
        return False
    if state["best_loss"] is None or loss < state["best_loss"] - state["min_delta"]:
        state["best_epoch"] = epoch
        state["best_loss"] = float(loss)
        state["epochs_without_improvement"] = 0
    else:
        state["epochs_without_improvement"] += 1
    state["plateaued"] = state["epochs_without_improvement"] >= state["patience"]
    return state["plateaued"]


def _plateau_finish(state, losses, stopped_early):
    state["completed_epochs"] = len(losses)
    state["stopped_early"] = bool(stopped_early)
    if not state["enabled"]:
        state["status"] = "fixed_epochs"
    elif stopped_early:
        state["status"] = "stopped_at_plateau"
    else:
        state["status"] = "completed_without_plateau_stop"
    return state


def _epoch_loss(model, values, labels, optimizer, loss_function, batch_size, seed, device, pretext_objective=None):
    torch = _torch()
    epoch_losses = []
    for batch_values, batch_labels in _batches(torch, values, labels, batch_size, seed, device):
        optimizer.zero_grad()
        if pretext_objective is None:
            loss = loss_function(model(batch_values), batch_labels)
        else:
            loss = model.pretext_loss(batch_values, pretext_objective)
        loss.backward()
        optimizer.step()
        if pretext_objective is not None:
            model.update_target_encoder()
        epoch_losses.append(float(loss.detach().cpu()))
    return float(np.mean(epoch_losses))


def _train_baseline(model, train, config, seed, device, kind=None):
    torch = _torch()
    control_report = None
    if kind == "ros":
        train, control_report = oversample_minority(train, seed)
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam((parameter for parameter in model.parameters() if parameter.requires_grad), lr=config["model"]["learning_rate"])
    if kind == "class_weight":
        control_report = class_weight_report(train.y)
        loss_function = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(control_report["positive_weight"], dtype=torch.float32, device=device))
    else:
        loss_function = torch.nn.BCEWithLogitsLoss()
    values = torch.from_numpy(train.x).to(device)
    labels = torch.from_numpy(train.y.astype(np.float32)).to(device)
    losses = []
    plateau = _plateau_state(config)
    stopped = False
    for epoch in range(config["model"]["baseline_epochs"]):
        loss = _epoch_loss(model, values, labels, optimizer, loss_function, config["model"]["batch_size"], seed + epoch, device)
        losses.append(loss)
        if _plateau_step(plateau, epoch, loss):
            stopped = True
            break
    return {
        "objective": "supervised_bce",
        "epochs": losses,
        "plateau": _plateau_finish(plateau, losses, stopped),
    }, control_report


def _train_detector(model, train, config, seed, device):
    torch = _torch()
    model.to(device)
    values = torch.from_numpy(train.x).to(device)
    labels = torch.from_numpy(train.y.astype(np.float32)).to(device)
    detector_optimizer = torch.optim.Adam(model.detector.parameters(), lr=config["model"]["learning_rate"])
    loss_function = torch.nn.BCEWithLogitsLoss()
    detector_losses = []
    plateau = _plateau_state(config)
    stopped = False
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
        loss = float(np.mean(epoch_losses))
        detector_losses.append(loss)
        if _plateau_step(plateau, epoch, loss):
            stopped = True
            break
    return {
        "objective": "supervised_bce_on_frozen_latent",
        "epochs": detector_losses,
        "plateau": _plateau_finish(plateau, detector_losses, stopped),
    }


def _train_frozen_probe(model, train, config, seed, device):
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    return _train_detector(model, train, config, seed, device)


def _train_temporal_jepa(model, train, config, seed, device, objective="latent", skip_pretext=False):
    torch = _torch()
    model.to(device)
    values = torch.from_numpy(train.x).to(device)
    labels = torch.from_numpy(train.y.astype(np.float32)).to(device)
    if skip_pretext:
        pretrain = {
            "objective": objective,
            "epochs": [],
            "plateau": _plateau_state(config, "skipped_latent_weight_zero"),
        }
    else:
        pretrain_optimizer = torch.optim.Adam(
            list(model.encoder.parameters()) + list(model.predictor.parameters()),
            lr=config["model"]["learning_rate"],
        )
        pretrain_losses = []
        plateau = _plateau_state(config)
        stopped = False
        model.train()
        for epoch in range(config["model"]["pretrain_epochs"]):
            loss = _epoch_loss(
                model, values, labels, pretrain_optimizer, None,
                config["model"]["batch_size"], seed + epoch, device, objective,
            )
            pretrain_losses.append(loss)
            if _plateau_step(plateau, epoch, loss):
                stopped = True
                break
        pretrain = {
            "objective": objective,
            "epochs": pretrain_losses,
            "plateau": _plateau_finish(plateau, pretrain_losses, stopped),
        }
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    for parameter in model.predictor.parameters():
        parameter.requires_grad_(False)
    detector = _train_detector(model, train, config, seed, device)
    return {"pretrain": pretrain, "detector": detector}


def _metadata_batch_tensor(torch, array, device):
    """Move one event-metadata batch slice to ``device``.

    The MPS backend rejects float64 tensors, so float64 metadata is cast to
    float32 at the device boundary on MPS only. CPU and CUDA keep the source
    dtype, leaving their numerics bit-identical to previous runs.
    """
    tensor = torch.from_numpy(np.asarray(array))
    if device.type == "mps" and tensor.dtype == torch.float64:
        tensor = tensor.to(torch.float32)
    return tensor.to(device)


def _predict(model, split, device, batch_size=256):
    torch = _torch()
    model.to(device)
    model.eval()
    values = torch.from_numpy(split.x).to(device)
    requires_metadata = bool(getattr(model, "requires_event_metadata", False))
    if requires_metadata and split.metadata is None:
        raise GateError("This control requires event metadata for every prediction split")
    # Phase C controls slice: metadata-consuming controls (frequency_control) receive
    # the target-position ROW view of the split metadata. unit=event metadata is
    # already 1D per row, so the view is value-identical there (existing arms
    # unchanged); for dense_event the raw per-position (count, W) cells would break
    # the control's batch-size contract, so the well-defined row view is the target
    # (last) position — the same view predictions.csv writes
    # (runner._target_position_metadata).
    row_metadata = _target_position_metadata(split) if requires_metadata else None
    scores = []
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            batch_values = values[start:start + batch_size]
            if requires_metadata:
                batch_metadata = {
                    key: _metadata_batch_tensor(torch, row_metadata[key][start:start + batch_size], device)
                    for key in sorted(EVENT_METADATA_FIELDS)
                }
                logits = model(batch_values, batch_metadata)
            else:
                logits = model(batch_values)
            scores.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - started
    scores_array = np.asarray(scores, dtype=np.float64)
    timing = {
        "latency_ms_per_sequence": float(elapsed * 1000 / max(1, len(scores))),
        "throughput_sequences_per_second": float(len(scores) / max(elapsed, 1e-12)),
        "measurement": "single local inference pass; includes device transfer and synchronization; not a production benchmark",
    }
    if split.metadata is not None:
        # Phase C metrics slice: dense_event splits carry per-position (count, W)
        # metadata and are scored at the target (last) window position only, so their
        # timing block is labeled for what is actually scored instead of the generic
        # "event" label. unit=event splits keep the exact legacy block.
        per_position_metadata = any(np.asarray(value).ndim > 1 for value in split.metadata.values())
        if per_position_metadata:
            timing.update({
                "scoring_unit": "dense_event_target_position",
                "latency_ms_per_target_event": timing["latency_ms_per_sequence"],
                "throughput_target_events_per_second": timing["throughput_sequences_per_second"],
                "measurement": "single local offline dense-event scoring pass over target (last) window positions only; context positions are input only and never scored; includes device transfer and synchronization; not streaming or alert-delivery latency",
            })
        else:
            timing.update({
                "scoring_unit": "event",
                "latency_ms_per_event": timing["latency_ms_per_sequence"],
                "throughput_events_per_second": timing["throughput_sequences_per_second"],
                "measurement": "single local offline event-scoring pass; includes device transfer and synchronization; not streaming or alert-delivery latency",
            })
    return scores_array, timing


def _representation_report(model, split, device, objective, batch_size=256, include_control_metadata=False):
    if not hasattr(model, "diagnostic_outputs"):
        return None
    torch = _torch()
    model.to(device)
    model.eval()
    targets = []
    predictions = []
    values = torch.from_numpy(split.x).to(device)
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            target, predicted = model.diagnostic_outputs(values[start:start + batch_size], objective)
            targets.append(target.detach().cpu().numpy())
            predictions.append(predicted.detach().cpu().numpy())
    target = np.concatenate(targets).astype(np.float64)
    predicted = np.concatenate(predictions).astype(np.float64)
    if np.allclose(target, predicted, rtol=0.0, atol=1e-12):
        paired_cosine = 1.0
    else:
        target_norm = np.linalg.norm(target, axis=1, keepdims=True)
        predicted_norm = np.linalg.norm(predicted, axis=1, keepdims=True)
        target_normalized = np.divide(target, target_norm, out=np.zeros_like(target), where=target_norm > 1e-12)
        predicted_normalized = np.divide(predicted, predicted_norm, out=np.zeros_like(predicted), where=predicted_norm > 1e-12)
        paired_cosine = float(np.mean(np.sum(target_normalized * predicted_normalized, axis=1)))
    report = {
        "split": "validation",
        "objective": objective,
        "target": representation_diagnostics(target),
        "predictor": representation_diagnostics(predicted),
        "paired_cosine_mean": paired_cosine,
        "caution": "Validation-only diagnostics; effective rank, cosine, variance, and latent loss do not alone establish useful or non-collapsed task representations.",
    }
    if include_control_metadata and hasattr(model, "target_layer"):
        report["target_layer"] = model.target_layer
        report["hybrid_value_weight"] = model.hybrid_value_weight
        report["variance_weight"] = model.variance_weight
    return report


def _plateau_summary(losses):
    if "plateau" in losses:
        return losses["plateau"]
    return {name: value["plateau"] for name, value in losses.items() if isinstance(value, dict) and "plateau" in value}


def _objective_for(arm):
    base_arm = base_arm_name(arm)
    if arm == "quantile_control":
        return "training-only median/IQR robust-z quantile control"
    if arm == "frequency_control":
        return "training-only smoothed negative-log event-triple frequency shortcut audit"
    if arm == "pca_control":
        return "training-only PCA reconstruction error"
    if arm == "dependency_control":
        return "training-only pairwise dependency-residual error"
    if base_arm == "temporal_value_only":
        return "value"
    if base_arm == "temporal_hybrid":
        return "hybrid"
    if base_arm in {"temporal_jepa", "temporal_latent_zero", "temporal_target_intermediate", "temporal_target_multidepth"}:
        return "latent"
    if base_arm == "causal_dense_event_jepa":
        # Phase C causal dense-event JEPA: latent prediction only (DD-001). The model's
        # pretext_loss fails closed on any other objective, so the previous fall-through
        # to "supervised_bce" must not apply here.
        return "latent"
    if base_arm == "random_temporal":
        return "random_frozen_encoder"
    return "supervised_bce"


def _checkpoint(model, arm, seed, config, dataset, threshold, losses, training_seconds, hardware, split_hashes, threshold_source, metadata):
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
        **metadata,
    }


def _target_position_metadata(split):
    """Row-level (1D) view of a split's event metadata for CSV rows and event metrics.

    unit=event metadata is already 1D per row and is returned unchanged. dense_event
    metadata is per-position with shape (count, W); row labels, families, sources, and
    row_ids describe the target (last) window position, so the well-defined row-level
    view is the target-position slice metadata[key][:, -1] — a raw 2D cell would write
    a broken CSV value and cannot feed event_detection_metrics (1D only). Any metadata
    without a well-defined per-row view fails closed with a clear GateError.
    """
    if split.metadata is None:
        return None
    metadata = {}
    for key in sorted(EVENT_METADATA_FIELDS):
        values = np.asarray(split.metadata[key])
        if values.ndim == 2:
            # dense_event per-position metadata (count, W): target-position view.
            values = values[:, -1]
        if values.ndim != 1 or len(values) != len(split.y):
            raise GateError(
                f"Event metadata {key} in split {split.name} has no well-defined per-row view"
            )
        metadata[key] = values
    return metadata


def _predictions_rows(arm, seed, split_name, split, scores, threshold):
    predicted = scores >= threshold
    rows = []
    row_metadata = _target_position_metadata(split)
    for index, (row_id, source, family, label, score, prediction) in enumerate(zip(
        split.row_ids, split.sources, split.families, split.y, scores, predicted
    )):
        row = {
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
        if row_metadata is not None:
            for key in sorted(EVENT_METADATA_FIELDS):
                value = row_metadata[key][index]
                row[key] = value.item() if isinstance(value, np.generic) else value
        rows.append(row)
    return rows


def _write_predictions(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["arm", "seed", "split", "row_id", "source", "family", "label", "score", "predicted", "threshold"]
    event_fields = sorted(EVENT_METADATA_FIELDS)
    if any(any(key in row for key in event_fields) for row in rows):
        fieldnames.extend(event_fields)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _comparison_markdown(metrics):
    event_run = "event_evaluation" in metrics
    unit = "event" if event_run else "sequence"
    lines = [
        "# Smoke comparison",
        "",
        "Software smoke evidence only. This is not a frozen experiment, a state-of-the-art claim, or an operational IDS verdict.",
        "",
        f"| Arm | Seed | Test PR-AUC | Test recall | Test FPR | Latency ms/{unit} | Throughput {unit}s/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record in metrics["records"]:
        test = record["test"]
        lines.append(
            f"| {record['arm']} | {record['seed']} | {test['pr_auc_average_precision']:.6f} | "
            f"{test['recall']:.6f} | {test['false_positive_rate']:.6f} | "
            f"{test['latency_ms_per_sequence']:.6f} | {test['throughput_sequences_per_second']:.6f} |"
        )
    lines.append("")
    lines.append("Thresholds were selected only on each record's configured training, validation, or calibration split.")
    if event_run:
        lines.append("Offline event-to-alert latency and operational false-alerts/day are null. Campaign delays are synthetic timestamp differences, not streaming measurements; grouped fixtures are not campaign-disjoint holdouts.")
    else:
        lines.append("False-alerts/day and detection delay are null because the input lacks the required timestamps and observation window.")
    lines.extend([
        "The temporal arm is a simplified stop-gradient latent-prediction prototype. Named paired controls are matched only as documented; other arms are not capacity- or compute-matched scientific ablations.",
        "",
    ])
    return "\n".join(lines)


def _combined_splits(dataset):
    splits = list(dataset.splits.values())
    metadata = None
    if any(split.metadata is not None for split in splits):
        if not all(split.metadata is not None for split in splits):
            raise GateError("Cannot combine splits with inconsistent event metadata")
        metadata = {
            key: np.concatenate([np.asarray(split.metadata[key]) for split in splits])
            for key in sorted(EVENT_METADATA_FIELDS)
        }
    return SplitData(
        "all",
        np.concatenate([split.x for split in splits]),
        np.concatenate([split.y for split in splits]),
        np.concatenate([split.families for split in splits]),
        np.concatenate([split.sources for split in splits]),
        np.concatenate([split.row_ids for split in splits]),
        metadata,
    )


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
    grouped_fold_count = config.get("controls", {}).get("grouped_folds", 0)
    if grouped_fold_count:
        _write_json(output / "grouped-folds.json", rolling_capture_folds(_combined_splits(dataset), grouped_fold_count))
    representation_enabled = config.get("controls", {}).get("representation", {}).get("enabled", False)
    shift_report = None
    if representation_enabled:
        shift_report = build_shift_report(dataset, config["controls"]["representation"])
        _write_json(output / "shift-audit.json", shift_report)
    records = []
    prediction_rows = []
    seeds = config.get("seeds", [config["seed"]])
    # Phase C metrics slice: the new metric blocks (first_event_metrics,
    # campaign_evaluation) are added ONLY for dense_event runs, so Event-P1
    # (unit=event) and window runs keep their exact metric key sets.
    dense_event_unit = config["data"].get("unit") == "dense_event"
    for seed in seeds:
        for arm in config["arms"]:
            _seed_everything(seed)
            base_arm = base_arm_name(arm)
            kind = control_kind(arm)
            objective = _objective_for(arm)
            model = build_model(
                arm,
                len(dataset.feature_names),
                config["data"]["sequence_length"],
                config["model"],
                config["data"].get("event"),
            )
            train_started = time.perf_counter()
            control_report = None
            if arm == "quantile_control":
                model.fit(dataset.splits["train"].x)
                losses = {
                    "objective": objective,
                    "epochs": [],
                    "plateau": _plateau_state(config, "not_applicable_no_iterative_training"),
                }
            elif arm in {"frequency_control", "pca_control", "dependency_control"}:
                if arm == "frequency_control":
                    # Phase C controls slice: fit on the target-position row view of
                    # the training metadata (see _predict). Value-identical for
                    # unit=event (already 1D per row); well-defined for dense_event
                    # per-position (count, W) metadata, where the raw 2D cells would
                    # otherwise be counted at every window position.
                    model.fit(dataset.splits["train"].x, _target_position_metadata(dataset.splits["train"]))
                else:
                    model.fit(dataset.splits["train"].x)
                losses = {
                    "objective": objective,
                    "epochs": [],
                    "plateau": _plateau_state(config, "not_applicable_no_iterative_training"),
                }
                control_report = {
                    "fit_split": "train",
                    "method": objective,
                    "trainable_parameters": 0,
                }
                if arm == "frequency_control":
                    control_report["role"] = "shortcut audit only; not an inductive candidate"
                    control_report["training_events"] = int(model.total.item())
            elif base_arm in {"supervised_mlp", "supervised_linear", "supervised_temporal"}:
                losses, control_report = _train_baseline(model, dataset.splits["train"], config, seed, device, kind)
            elif base_arm == "random_temporal":
                losses = _train_frozen_probe(model, dataset.splits["train"], config, seed, device)
            elif base_arm in TEMPORAL_OBJECTIVE_ARMS:
                objective_name = "value" if base_arm == "temporal_value_only" else "hybrid" if base_arm == "temporal_hybrid" else "latent"
                losses = _train_temporal_jepa(
                    model, dataset.splits["train"], config, seed, device,
                    objective_name,
                    skip_pretext=base_arm == "temporal_latent_zero",
                )
            elif base_arm == "causal_dense_event_jepa":
                # Phase C runner dispatch (draft EXP-005). Reuses _train_temporal_jepa
                # through the model's read-only aliases (encoder/target_encoder/
                # predictor/detector/encode/pretext_loss/update_target_encoder); the
                # objective is "latent", the only one the model accepts (DD-001).
                # Conscious limitations, recorded in the run record below (not silent):
                # (a) the reused detector stage trains score_detector on target-position
                #     error vectors only — the same position forward() scores and
                #     predictions.csv writes — while the pretext stage is already dense
                #     over positions 1..W-1. The dense_event data contract exposes row
                #     labels for the target position only, so per-position detector
                #     labels do not exist yet; broadcasting the target label to context
                #     positions would train on future-relative-to-position information
                #     and is deliberately NOT done (data-slice follow-up).
                # (b) null_context_logit (the position-0 prior) is not part of
                #     model.detector.parameters() and no position-0 labels exist, so it
                #     remains at its initialized prior in this slice.
                losses = _train_temporal_jepa(model, dataset.splits["train"], config, seed, device, "latent")
                losses["dense_event_training"] = {
                    "pretext_scope": "dense latent prediction over window positions 1..W-1 (every position with in-window past context)",
                    "detector_scope": "target (last) position error vectors only; the same position forward() scores and predictions.csv writes",
                    "detector_limitation": "score_detector is not trained on non-target positions: the dense_event data contract exposes target-position row labels only, so per-position detector labels do not exist yet (data-slice follow-up); the target label is deliberately not broadcast to context positions",
                    "null_context_logit": "remains at its initialized prior (0.0); position 0 is never scored by the runner and has no labels in the current data contract",
                    "dense_outputs_status": "forward_dense positions 0..W-2 are outside this slice's scoring path; per-position metrics are blocked by the data contract (see per_position_metrics)",
                    # Phase C metrics slice: per-position metrics fail closed — the
                    # limitation is documented here next to the dense-training record,
                    # never fabricated from target-position labels.
                    "per_position_metrics": {
                        "status": "blocked_data_contract",
                        "reason": "the dense_event data contract exposes row labels for the target (last) window position only; context-position labels do not exist, so per-position metrics are not computed and must not be fabricated by broadcasting the target label to context positions",
                        "fail_closed_surface": "jepa_ids.metrics.per_position_dense_event_metrics raises GateError on any per-position metric request without genuine per-position labels",
                    },
                }
            else:
                raise GateError(f"Unsupported training arm: {arm}")
            training_seconds = time.perf_counter() - train_started
            evaluation = config["evaluation"]
            selection_split = evaluation.get("threshold_source_overrides", {}).get(arm, evaluation["threshold_source"])
            split_key = {"training": "train", "validation": "validation", "calibration": "calibration"}[selection_split]
            prediction_cache = {}
            timing_cache = {}
            for name in ("validation", "calibration"):
                if name in dataset.splits and (name == "validation" or selection_split == "calibration"):
                    prediction_cache[name], timing_cache[name] = _predict(model, dataset.splits[name], device, config["model"]["batch_size"])
            if split_key not in prediction_cache:
                prediction_cache[split_key], timing_cache[split_key] = _predict(model, dataset.splits[split_key], device, config["model"]["batch_size"])
            selection_data = dataset.splits[split_key]
            selection_scores = prediction_cache[split_key]
            try:
                selection = select_validation_threshold(
                    selection_data.y,
                    selection_scores,
                    evaluation["target_fpr"],
                    evaluation["min_validation_recall"],
                    selection_split,
                )
            except GateError as error:
                raise GateError(f"Threshold selection failed for {arm} seed {seed}: {error}") from error
            threshold = selection["threshold"]
            selection["selection_metrics"].update(timing_cache[split_key])
            validation_scores = prediction_cache["validation"]
            validation_metrics = classification_metrics(dataset.splits["validation"].y, validation_scores, threshold)
            validation_metrics.update(timing_cache["validation"])
            selection["validation_metrics"] = validation_metrics
            test_scores, test_timing = _predict(model, dataset.splits["test"], device, config["model"]["batch_size"])
            prediction_cache["test"] = test_scores
            timing_cache["test"] = test_timing
            test_metrics = classification_metrics(dataset.splits["test"].y, test_scores, threshold)
            test_metrics.update(test_timing)
            test_metrics["validation_target_fpr"] = evaluation["target_fpr"]
            test_metrics["threshold_selection_split"] = selection_split
            test_metrics["threshold_min_recall"] = evaluation["min_validation_recall"]
            test_metrics["validation_observed_fpr"] = validation_metrics["false_positive_rate"]
            test_metrics["selection_observed_fpr"] = selection["selection_metrics"]["false_positive_rate"]
            test_metrics["fpr_caution"] = "The target and observed selection-split FPR do not guarantee the test FPR under distribution shift."
            saved_splits = ["validation"]
            if "calibration" in prediction_cache:
                saved_splits.append("calibration")
            if split_key not in saved_splits:
                saved_splits.append(split_key)
            saved_splits.append("test")
            for name in saved_splits:
                prediction_name = "training" if name == "train" else name
                prediction_rows.extend(_predictions_rows(arm, seed, prediction_name, dataset.splits[name], prediction_cache[name], threshold))
            event_metrics = {}
            first_event_metrics = {}
            if dataset.splits["test"].metadata is not None:
                for name in saved_splits:
                    prediction_name = "training" if name == "train" else name
                    split = dataset.splits[name]
                    # event_detection_metrics requires 1D per-row metadata; dense_event
                    # carries per-position (count, W) metadata, so pass the target-position
                    # view (the same view predictions.csv writes). Richer per-position
                    # handling belongs to the metrics slice.
                    row_metadata = _target_position_metadata(split)
                    event_metrics[prediction_name] = event_detection_metrics(
                        split.y,
                        prediction_cache[name] >= threshold,
                        row_metadata,
                    )
                    if dense_event_unit:
                        # Phase C metrics slice: first-event recall over the same
                        # target-position view (draft EXP-005 primary metric).
                        first_event_metrics[prediction_name] = first_event_detection_metrics(
                            split.y,
                            prediction_cache[name] >= threshold,
                            row_metadata,
                        )
            representations = _representation_report(
                model, dataset.splits["validation"], device,
                "value" if base_arm == "temporal_value_only" else "latent",
                config["model"]["batch_size"],
                include_control_metadata=representation_enabled,
            )
            plateau = _plateau_summary(losses)
            metadata = {
                "base_arm": base_arm,
                "control_kind": kind,
                "objective": objective,
                "control_report": control_report,
                "plateau": plateau,
                "representation_diagnostics": representations,
            }
            if representation_enabled:
                if base_arm == "temporal_latent_zero":
                    matching = "explicit skipped-pretext control; not optimizer-step matched"
                elif base_arm in TEMPORAL_OBJECTIVE_ARMS:
                    matching = "same-architecture and optimizer-step matched temporal objective arm; exact wall-clock and FLOP matching are not claimed"
                else:
                    matching = "context arm only; not capacity- or compute-matched"
                metadata["control_metadata"] = {
                    "target_layer": getattr(model, "target_layer", None),
                    "hybrid_value_weight": getattr(model, "hybrid_value_weight", None),
                    "variance_weight": getattr(model, "variance_weight", None),
                    "matching": matching,
                }
            checkpoint = _checkpoint(
                model, arm, seed, config, dataset, threshold, losses, training_seconds, hardware, hashes, selection_split, metadata
            )
            checkpoint_path = output / "checkpoints" / f"{arm}-seed{seed}.json"
            _write_json(checkpoint_path, checkpoint)
            record = {
                "arm": arm,
                "base_arm": base_arm,
                "control_kind": kind,
                "objective": objective,
                "control_report": control_report,
                "plateau": plateau,
                "representation_diagnostics": representations,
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
            if "control_metadata" in metadata:
                record["control_metadata"] = metadata["control_metadata"]
            if event_metrics:
                record["event_metrics"] = event_metrics
            if first_event_metrics:
                record["first_event_metrics"] = first_event_metrics
            if "calibration" in prediction_cache:
                calibration_metrics = classification_metrics(
                    dataset.splits["calibration"].y, prediction_cache["calibration"], threshold
                )
                calibration_metrics.update(timing_cache["calibration"])
                record["calibration"] = calibration_metrics
                record["calibration_by_family"] = family_classification_metrics(
                    dataset.splits["calibration"].y, dataset.splits["calibration"].families,
                    prediction_cache["calibration"], threshold,
                )
            if split_key == "train":
                training_metrics = classification_metrics(selection_data.y, selection_scores, threshold)
                training_metrics.update(timing_cache[split_key])
                record["training"] = training_metrics
                record["training_by_family"] = family_classification_metrics(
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
            "Unless a paired control is explicitly named, the configured arms are not capacity- or compute-matched scientific ablations.",
            "One small local run does not establish detection effectiveness, drift robustness, or deployment readiness.",
        ],
    }
    if representation_enabled:
        metrics["shift_audit"] = shift_report
        metrics["comparison_protocol"] = {
            "status": "synthetic_software_controls_only",
            "controlled_arms": sorted(arm for arm in config["arms"] if base_arm_name(arm) in TEMPORAL_OBJECTIVE_ARMS and base_arm_name(arm) != "temporal_latent_zero"),
            "skipped_pretext_controls": sorted(arm for arm in config["arms"] if base_arm_name(arm) == "temporal_latent_zero"),
            "context_arms": sorted(arm for arm in config["arms"] if base_arm_name(arm) not in TEMPORAL_OBJECTIVE_ARMS),
            "matching": "Controlled temporal objective arms share architecture, data, seeds, and optimizer-step budgets; latent-zero is an explicit skipped-pretext control. Exact wall-clock and FLOP matching are not claimed; measured seconds and parameter counts are preserved.",
            "research_gate": "These runs do not execute or freeze EXP-002, EXP-003, EXP-005, or Phase C and do not bypass EXP-001 or representative-data gates.",
        }
    if config["data"].get("unit") == "event":
        metrics["event_evaluation"] = {
            "detection_unit": "event",
            "arrival_unit": "event",
            "label_levels": ["event anomaly", "single-event attack classification", "contextual event/entity risk", "campaign detection"],
            "implemented_levels": ["event anomaly", "campaign detection"],
            "caution": "Synthetic offline event scoring does not establish streaming detection, single-event attack-family classification, contextual risk, or operational latency.",
        }
        metrics["unavailable_operational_metrics"] = {
            "false_alerts_per_day": "The synthetic event fixture has no verified operational observation window or deployment alert stream.",
            "event_to_alert_latency_seconds": "Offline batch scoring does not measure streaming inference or alert-delivery latency.",
        }
        metrics["limitations"].extend([
            "Event timestamps and campaign labels are synthetic fixture metadata, not verified operational telemetry.",
            "Campaign detection is evaluated separately from per-event classification and is not evidence of streaming detection.",
        ])
    if dense_event_unit:
        # Phase C metrics slice: campaign-level evaluator aggregated across seeds at
        # the frozen calibration-selected budget — a separate evaluator, never
        # inferred from per-event PR-AUC.
        metrics["campaign_evaluation"] = aggregate_campaign_evaluation(records, config["evaluation"])
        metrics["limitations"].extend([
            "First-event recall is computed over scorable first attack events only (target-position rows); campaigns whose first attack event falls in a context-only stream position are reported as not_scorable and are not counted as misses.",
            "Campaign detection and first-event recall are a separate campaign-level evaluator aggregated across seeds (mean/min/max); they are never inferred from per-event PR-AUC, and the cross-seed aggregate is not grouped-split uncertainty.",
            "Per-position dense metrics are not computed: the dense_event data contract exposes target-position row labels only (see each record's losses.dense_event_training.per_position_metrics).",
        ])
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
