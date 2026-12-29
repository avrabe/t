import hashlib

import numpy as np

from .data import SplitData, metadata_subset
from .errors import GateError


def _vector_digest(value):
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(str(array.shape).encode("utf-8"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _vector_overlap(left, right):
    left_vectors = {}
    for index, vector in enumerate(left.x):
        left_vectors.setdefault(_vector_digest(vector), set()).add(int(left.y[index]))
    right_vectors = {}
    shared_rows = 0
    same_label_rows = 0
    different_label_rows = 0
    for index, vector in enumerate(right.x):
        digest = _vector_digest(vector)
        right_vectors.setdefault(digest, set()).add(int(right.y[index]))
        if digest not in left_vectors:
            continue
        shared_rows += 1
        if int(right.y[index]) in left_vectors[digest]:
            same_label_rows += 1
        else:
            different_label_rows += 1
    shared = set(left_vectors) & set(right_vectors)
    return {
        "shared_distinct_vectors": len(shared),
        "right_rows_with_overlap": shared_rows,
        "same_label_rows": same_label_rows,
        "different_label_rows": different_label_rows,
    }


def deduplication_report(splits):
    names = list(splits)
    per_split = {}
    for name, split in splits.items():
        distinct = len({_vector_digest(vector) for vector in split.x})
        per_split[name] = {
            "rows": int(len(split.y)),
            "distinct_vectors": distinct,
            "duplicate_rows_beyond_first": int(len(split.y)) - distinct,
        }
    pairs = {}
    for index, left_name in enumerate(names):
        for right_name in names[index + 1:]:
            pairs[f"{left_name}->{right_name}"] = _vector_overlap(splits[left_name], splits[right_name])
    pretraining = {
        name: value for name, value in pairs.items() if name.startswith("train->")
    }
    overlap_rows = sum(value["right_rows_with_overlap"] for value in pairs.values())
    duplicate_rows = sum(value["duplicate_rows_beyond_first"] for value in per_split.values())
    return {
        "method": "SHA-256 over dtype, shape, and raw transformed feature bytes",
        "per_split": per_split,
        "cross_split": pairs,
        "pretraining_to_evaluation": pretraining,
        "duplicate_rows_beyond_first": duplicate_rows,
        "cross_split_rows_with_overlap": overlap_rows,
        "status": "pass" if duplicate_rows == 0 and overlap_rows == 0 else "blocked",
    }


def covariate_report(splits):
    train = splits["train"]
    train_sources = {str(value) for value in train.sources}
    train_rows = {int(value) for value in train.row_ids}
    evaluations = {}
    for name, split in splits.items():
        if name == "train":
            continue
        sources = {str(value) for value in split.sources}
        shared = sorted(train_sources & sources)
        row_overlap = train_rows & {int(value) for value in split.row_ids}
        evaluations[name] = {
            "shared_sources": shared,
            "evaluation_rows_with_source_overlap": int(sum(str(value) in train_sources for value in split.sources)),
            "row_id_overlap": len(row_overlap),
            "status": "synthetic_source_disjoint_only" if not shared and not row_overlap else "overlap_not_entity_disjoint",
        }
    return {
        "evaluations": evaluations,
        "caution": "Source names are synthetic fixtures, not verified hosts or network entities; disjoint names alone do not establish cross-network transfer.",
    }


def label_report(splits, granularities):
    levels = {}
    for level, mapping in granularities.items():
        mapped = {}
        for name, split in splits.items():
            missing = sorted({str(value) for value in split.families} - set(mapping))
            if missing:
                raise GateError(f"family granularity {level} is missing mappings for: {', '.join(missing)}")
            attack = [mapping[str(value)] for value in split.families[split.y == 1]]
            benign = [mapping[str(value)] for value in split.families[split.y == 0]]
            mapped[name] = {
                "attack_families": sorted(set(attack)),
                "benign_families": sorted(set(benign)),
                "attack_rows": int(len(attack)),
                "benign_rows": int(len(benign)),
            }
        train_families = set(mapped["train"]["attack_families"])
        evaluations = {}
        for name, value in mapped.items():
            if name == "train":
                continue
            families = set(value["attack_families"])
            evaluations[name] = {
                "shared_attack_families_with_train": sorted(train_families & families),
                "evaluation_only_attack_families": sorted(families - train_families),
                "train_only_attack_families": sorted(train_families - families),
            }
        levels[level] = {
            "splits": mapped,
            "evaluations": evaluations,
        }
    return {
        "levels": levels,
        "caution": "Family overlap changes with taxonomy granularity; coarse and fine labels must be reported separately and never selected after seeing test results.",
    }


def build_shift_report(dataset, settings):
    splits = dataset.splits
    deduplication = deduplication_report(splits)
    covariate = covariate_report(splits)
    label = label_report(splits, settings["family_granularities"])
    temporal_verified = bool(dataset.audit.get("temporal_order_verified", False))
    concept = {
        "status": "synthetic_order_only" if temporal_verified else "not_evaluated",
        "reason": "Synthetic split order is recorded but feature-label concept drift is not independently constructed" if temporal_verified else "No verified timestamps or independent concept-shift fixture are available; split names alone do not establish temporal or concept shift",
    }
    confirmatory_reasons = ["Synthetic software fixture only"]
    if deduplication["status"] != "pass":
        confirmatory_reasons.append("Exact duplicate or cross-split overlap detected")
    if any(value["status"] != "synthetic_source_disjoint_only" for value in covariate["evaluations"].values()):
        confirmatory_reasons.append("Training and evaluation source groups overlap")
    if concept["status"] == "not_evaluated":
        confirmatory_reasons.append("Concept and verified temporal shift are not evaluated")
    return {
        "format": "jepa-ids-shift-audit-v1",
        "confirmatory": False,
        "confirmatory_reasons": confirmatory_reasons,
        "deduplication": deduplication,
        "covariate": covariate,
        "label": label,
        "concept": concept,
        "limitations": [
            "This audit reports fixture properties; it does not create representative data, a sealed holdout, or an operational shift claim.",
            "Exact transformed-vector deduplication does not replace raw-flow, near-duplicate, campaign, or entity-level auditing.",
        ],
    }


def perturb_split(split, train, condition, severity, seed):
    if condition not in {"noise", "covariate_drift", "signal_suppression"}:
        raise GateError(f"Unsupported robustness condition: {condition}")
    values = np.array(split.x, dtype=np.float32, copy=True)
    if condition == "noise":
        rng = np.random.default_rng(seed)
        values += rng.normal(0.0, severity, size=values.shape).astype(np.float32)
    elif condition == "covariate_drift":
        values[:, :, -1] += np.float32(severity)
    else:
        benign = train.x[train.y == 0]
        if not len(benign):
            raise GateError("signal_suppression requires training benign rows")
        centroid = benign.mean(axis=0, keepdims=True)
        attack = split.y == 1
        values[attack] = (1.0 - severity) * values[attack] + severity * centroid
    if not np.isfinite(values).all():
        raise GateError(f"robustness condition {condition} produced non-finite values")
    return SplitData(
        split.name,
        values,
        np.array(split.y, copy=True),
        np.array(split.families, copy=True),
        np.array(split.sources, copy=True),
        np.array(split.row_ids, copy=True),
        metadata_subset(split.metadata, np.arange(len(split.y))),
    )


def embedding_drift(clean, perturbed):
    clean = np.asarray(clean, dtype=np.float64)
    perturbed = np.asarray(perturbed, dtype=np.float64)
    if clean.ndim != 2 or clean.shape != perturbed.shape or not len(clean):
        raise GateError("Embedding drift requires equally shaped non-empty 2D matrices")
    if not np.isfinite(clean).all() or not np.isfinite(perturbed).all():
        raise GateError("Embedding drift requires finite matrices")
    clean_norm = np.linalg.norm(clean, axis=1)
    perturbed_norm = np.linalg.norm(perturbed, axis=1)
    denominator = clean_norm * perturbed_norm
    numerator = np.sum(clean * perturbed, axis=1)
    cosine = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-12)
    both_zero = (clean_norm <= 1e-12) & (perturbed_norm <= 1e-12)
    cosine[both_zero] = 1.0
    return {
        "mean_cosine": float(np.mean(cosine)),
        "median_cosine": float(np.median(cosine)),
        "min_cosine": float(np.min(cosine)),
        "mean_l2": float(np.mean(np.linalg.norm(clean - perturbed, axis=1))),
        "rows": int(len(clean)),
    }
