import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from .config import canonical_json, sha256_file
from .errors import GateError
from .reference import load_manifest


SPLIT_ORDER = ("train", "validation", "calibration", "test")


def require_approval_note(note):
    if not note.strip():
        raise GateError("Real data requires an --approval-note that says who approved what")


def validate_source_splits(source_splits):
    if not isinstance(source_splits, dict) or not {"train", "validation", "test"}.issubset(source_splits):
        raise GateError("Reference manifest source_splits must define train, validation, and test")
    if not set(source_splits).issubset(set(SPLIT_ORDER)):
        raise GateError("Reference manifest source_splits contains unsupported splits")
    source_to_split = {}
    for split_name, sources in source_splits.items():
        if not isinstance(sources, list) or not sources:
            raise GateError(f"Source split {split_name} must be a non-empty list")
        for source in sources:
            if source in source_to_split:
                raise GateError(f"Source appears in more than one split: {source}")
            source_to_split[source] = split_name
    split_names = sorted(source_splits, key=SPLIT_ORDER.index)
    return source_to_split, split_names


def _vector_digest(vector):
    return hashlib.sha256(canonical_json(list(vector))).digest()


def quality_gate_report(audit):
    duplicate_rows = audit["duplicate_rows_beyond_first"]
    conflicting = audit["conflicting_label_vectors"]
    cross_rows = sum(item["right_rows_with_overlap"] for item in audit["cross_split"].values())
    blocking = []
    if duplicate_rows:
        blocking.append(f"{duplicate_rows} duplicate rows beyond the first distinct feature vector")
    if cross_rows:
        blocking.append(f"{cross_rows} cross-split rows share exact feature vectors")
    if conflicting:
        blocking.append(f"{conflicting} feature vectors have conflicting labels")
    return {
        "status": "blocked" if blocking else "pass",
        "blocking_reasons": blocking,
        "review_reasons": [],
        "duplicate_rows_beyond_first": duplicate_rows,
        "cross_split_rows_with_overlap": cross_rows,
        "conflicting_label_vectors": conflicting,
    }


def audit_feature_vectors(records):
    split_vectors = defaultdict(set)
    label_vectors = defaultdict(set)
    vector_labels = defaultdict(set)
    split_vector_labels = defaultdict(set)
    counts = Counter()
    label_counts = defaultdict(Counter)
    rows = 0
    for record in records:
        split = record["split"]
        label = record["label"]
        digest = _vector_digest(record["vector"])
        rows += 1
        split_vectors[split].add(digest)
        label_vectors[(split, label)].add(digest)
        vector_labels[digest].add(label)
        split_vector_labels[(digest, split)].add(label)
        counts[(digest, split, label)] += 1
        label_counts[split][label] += 1
    split_names = sorted(split_vectors, key=lambda name: SPLIT_ORDER.index(name) if name in SPLIT_ORDER else len(SPLIT_ORDER))
    splits = {}
    for split in split_names:
        labels = {}
        for label in sorted(label_counts[split]):
            distinct = len(label_vectors[(split, label)])
            total = label_counts[split][label]
            labels[label] = {
                "rows": total,
                "distinct_vectors": distinct,
                "duplicate_rows_beyond_first": total - distinct,
            }
        distinct = len(split_vectors[split])
        total = sum(label_counts[split].values())
        splits[split] = {
            "rows": total,
            "distinct_vectors": distinct,
            "duplicate_rows_beyond_first": total - distinct,
            "labels": labels,
        }
    cross_split = {}
    for index, left in enumerate(split_names):
        for right in split_names[index + 1:]:
            shared = split_vectors[left] & split_vectors[right]
            total = 0
            same = 0
            different = 0
            for digest in shared:
                left_labels = split_vector_labels[(digest, left)]
                for label in split_vector_labels[(digest, right)]:
                    count = counts[(digest, right, label)]
                    total += count
                    if label in left_labels:
                        same += count
                    else:
                        different += count
            cross_split[f"{left}->{right}"] = {
                "shared_distinct_vectors": len(shared),
                "right_rows_with_overlap": total,
                "same_label_rows": same,
                "different_label_rows": different,
            }
    distinct_vectors = len(vector_labels)
    result = {
        "vector_hash_method": "SHA-256 of the canonical JSON array of raw feature strings",
        "rows": rows,
        "distinct_vectors": distinct_vectors,
        "duplicate_rows_beyond_first": rows - distinct_vectors,
        "conflicting_label_vectors": sum(len(labels) > 1 for labels in vector_labels.values()),
        "splits": splits,
        "cross_split": cross_split,
    }
    result["research_gate"] = quality_gate_report(result)
    return result


def audit_window_context(windows):
    windows = list(windows)
    target_classes = Counter()
    target_families = Counter()
    cross_binary = 0
    cross_family = 0
    attack_any = 0
    attack_all = 0
    attack_benign = 0
    attack_mixed = 0
    benign_with_attack = 0
    tp = fp = tn = fn = 0
    for window in windows:
        context = window[:-1]
        target = window[-1]
        target_binary = int(target["binary"])
        target_classes[str(target_binary)] += 1
        target_families[str(target["label"])] += 1
        context_binary = [int(row["binary"]) for row in context]
        if any(value != target_binary for value in context_binary):
            cross_binary += 1
        if any(row["label"] != target["label"] for row in context):
            cross_family += 1
        predicted = int(any(context_binary))
        if target_binary == 1:
            if any(context_binary):
                attack_any += 1
            if all(context_binary):
                attack_all += 1
            if not any(context_binary):
                attack_benign += 1
            if any(context_binary) and not all(context_binary):
                attack_mixed += 1
            if predicted:
                tp += 1
            else:
                fn += 1
        else:
            if any(context_binary):
                benign_with_attack += 1
            if predicted:
                fp += 1
            else:
                tn += 1
    attack_targets = tp + fn
    benign_targets = fp + tn
    return {
        "sequences": len(windows),
        "target_class_counts": dict(sorted(target_classes.items())),
        "target_family_counts": dict(sorted(target_families.items())),
        "cross_binary_context": cross_binary,
        "cross_family_context": cross_family,
        "attack_targets": attack_targets,
        "attack_with_any_attack_context": attack_any,
        "attack_with_all_attack_context": attack_all,
        "attack_with_all_benign_context": attack_benign,
        "attack_with_mixed_binary_context": attack_mixed,
        "benign_targets": benign_targets,
        "benign_with_attack_context": benign_with_attack,
        "oracle_context_rule": {
            "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "recall": tp / attack_targets if attack_targets else None,
            "false_positive_rate": fp / benign_targets if benign_targets else None,
            "caution": "Uses true context labels for leakage auditing only; this is not a deployable detector",
        },
    }


def _record_stream(reader, feature_names, label_mapping, source_to_split):
    for row_id, row in enumerate(reader):
        label = row.get("label", "")
        source = row.get("source_file", "")
        if label not in label_mapping:
            raise GateError(f"Unknown reference label at row {row_id}: {label!r}")
        if source not in source_to_split:
            raise GateError(f"Unknown reference source_file at row {row_id}: {source!r}")
        yield {
            "split": source_to_split[source],
            "label": label,
            "vector": tuple(row[name] for name in feature_names),
        }


def audit_reference_file(manifest_path, data_path, approve_real_data=False, approval_note=""):
    if not approve_real_data:
        raise GateError("Reference-data audit requires explicit --approve-real-data approval")
    require_approval_note(approval_note)
    manifest = load_manifest(manifest_path)
    path = Path(data_path)
    if not path.is_file():
        raise GateError(f"Reference CSV does not exist: {path}")
    actual_hash = sha256_file(path)
    source_hash = manifest.get("source", {}).get("sha256")
    subset_hash = manifest.get("subset", {}).get("sha256")
    if actual_hash not in {source_hash, subset_hash}:
        raise GateError(f"Reference CSV SHA-256 mismatch for audit: got {actual_hash}")
    source_kind = "full" if actual_hash == source_hash else "subset"
    feature_names = manifest.get("features")
    if not isinstance(feature_names, list) or not feature_names:
        raise GateError("Reference manifest features must be a non-empty list")
    label_mapping = manifest.get("label_mapping")
    if not isinstance(label_mapping, dict) or label_mapping.get("benign") != 0 or set(label_mapping.values()) != {0, 1}:
        raise GateError("Reference label_mapping must map benign to 0 and contain binary labels")
    source_to_split, split_names = validate_source_splits(manifest.get("source_splits"))
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [name for name in feature_names + ["label", "source_file"] if name not in fieldnames]
        if missing:
            raise GateError("Reference CSV is missing required columns: " + ", ".join(missing))
        audit = audit_feature_vectors(_record_stream(reader, feature_names, label_mapping, source_to_split))
    missing_splits = [name for name in split_names if not audit["splits"].get(name, {}).get("rows")]
    if missing_splits:
        raise GateError("Reference CSV has no rows for splits: " + ", ".join(missing_splits))
    timestamp_columns = [
        name for name in fieldnames
        if any(token in name.lower() for token in ("timestamp", "datetime", "date"))
    ]
    identity_columns = [
        name for name in fieldnames
        if any(token in name.lower() for token in ("src_ip", "dst_ip", "src_port", "dst_port", "flow_id", "src_mac", "dst_mac"))
    ]
    gate = audit["research_gate"]
    if not timestamp_columns:
        gate["review_reasons"].append("No timestamp columns detected; temporal ordering and detection delay are not validated")
    if source_kind == "subset":
        gate["review_reasons"].append("Subset selection must be reviewed for representative evaluation priors")
    if gate["review_reasons"] and gate["status"] == "pass":
        gate["status"] = "review_required"
    return {
        "format": "jepa-ids-reference-audit-v1",
        "reference_file": path.name,
        "reference_manifest_sha256": sha256_file(manifest_path),
        "data_sha256": actual_hash,
        "source_kind": source_kind,
        "feature_count": len(feature_names),
        "timestamp_columns": timestamp_columns,
        "identity_columns": identity_columns,
        "approval": {"provided": True, "note": approval_note},
        "audit": audit,
        "claim_level": "data_quality_audit_only_not_model_evidence",
    }
