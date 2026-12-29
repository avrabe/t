import math

import numpy as np

from .config import canonical_json, sha256_bytes
from .data import SplitData, metadata_subset
from .errors import GateError


def class_weight_report(labels):
    labels = np.asarray(labels, dtype=np.int64)
    negative = int(np.sum(labels == 0))
    positive = int(np.sum(labels == 1))
    if not negative or not positive:
        raise GateError("Class-weight control requires both binary classes")
    return {
        "fit_split": "train",
        "negative": negative,
        "positive": positive,
        "positive_weight": negative / positive,
    }


def oversample_minority(split, seed):
    labels = np.asarray(split.y, dtype=np.int64)
    classes = [int(np.sum(labels == value)) for value in (0, 1)]
    if not all(classes):
        raise GateError("Random oversampling requires both binary classes")
    minority = int(np.argmin(classes))
    majority = 1 - minority
    minority_indices = np.flatnonzero(labels == minority)
    extra_count = classes[majority] - classes[minority]
    rng = np.random.default_rng(seed)
    extra = rng.choice(minority_indices, size=extra_count, replace=True)
    indices = np.concatenate([np.arange(len(labels), dtype=np.int64), extra])
    rng.shuffle(indices)
    resampled = SplitData(
        split.name,
        split.x[indices],
        split.y[indices],
        split.families[indices],
        split.sources[indices],
        split.row_ids[indices],
        metadata_subset(split.metadata, indices),
    )
    report = {
        "fit_split": "train",
        "method": "minority random oversampling with replacement",
        "seed": seed,
        "original_class_counts": {"0": classes[0], "1": classes[1]},
        "resampled_class_counts": {
            "0": int(np.sum(resampled.y == 0)),
            "1": int(np.sum(resampled.y == 1)),
        },
        "added_minority_rows": int(extra_count),
    }
    return resampled, report


def _subset(split, indices):
    return SplitData(
        split.name,
        split.x[indices],
        split.y[indices],
        split.families[indices],
        split.sources[indices],
        split.row_ids[indices],
        metadata_subset(split.metadata, indices),
    )


def _partition_report(split):
    return {
        "rows": int(len(split.y)),
        "class_counts": {
            "0": int(np.sum(split.y == 0)),
            "1": int(np.sum(split.y == 1)),
        },
        "row_ids_sha256": sha256_bytes(canonical_json([int(value) for value in split.row_ids])),
    }


def rolling_capture_folds(split, fold_count):
    if not isinstance(fold_count, int) or isinstance(fold_count, bool) or fold_count <= 0:
        raise GateError("fold_count must be a positive integer")
    groups = sorted(set(str(value) for value in split.sources))
    if len(groups) < fold_count + 3:
        raise GateError("Rolling capture folds require at least fold_count + 3 capture groups")
    folds = []
    for origin in range(fold_count):
        partition_groups = {
            "train": groups[:origin + 1],
            "validation": [groups[origin + 1]],
            "calibration": [groups[origin + 2]],
            "holdout": [groups[-1]],
        }
        partitions = {}
        for name, selected_groups in partition_groups.items():
            indices = np.flatnonzero(np.isin(split.sources, selected_groups))
            if not len(indices):
                raise GateError(f"Rolling fold {origin} has an empty {name} partition")
            partitions[name] = _subset(split, indices)
        names = list(partitions)
        campaign_overlap = 0
        for left_index, left in enumerate(names):
            for right in names[left_index + 1:]:
                left_groups = set(str(value) for value in partitions[left].sources)
                right_groups = set(str(value) for value in partitions[right].sources)
                left_rows = set(int(value) for value in partitions[left].row_ids)
                right_rows = set(int(value) for value in partitions[right].row_ids)
                if left_groups & right_groups or left_rows & right_rows:
                    raise GateError(f"Rolling fold {origin} has overlap between {left} and {right}")
                if split.metadata is not None:
                    left_campaigns = set(int(value) for value in partitions[left].metadata["campaign_id"])
                    right_campaigns = set(int(value) for value in partitions[right].metadata["campaign_id"])
                    campaign_overlap += len(left_campaigns & right_campaigns)
        folds.append({
            "origin": origin,
            "groups": partition_groups,
            "partitions": {name: _partition_report(value) for name, value in partitions.items()},
            "group_overlap": 0,
            "row_id_overlap": 0,
            **({"campaign_overlap": campaign_overlap} if split.metadata is not None else {}),
        })
    return {
        "format": "jepa-ids-grouped-folds-v1",
        "source_split": split.name,
        "fold_count": fold_count,
        "capture_groups": groups,
        "folds": folds,
        "caution": "Synthetic grouped-split fixture only. The final holdout repeats across development origins for fixture validation and is not a confirmatory test result; a real final holdout must be sealed and touched once.",
        **({
            "event_campaign_caution": "Event campaigns can span capture groups. campaign_overlap is reported explicitly; these folds are not campaign-disjoint and must not be used for confirmatory campaign evaluation.",
        } if split.metadata is not None else {}),
    }


def representation_diagnostics(matrix):
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or not len(values) or not values.shape[1]:
        raise GateError("Representation diagnostics require a non-empty 2D matrix")
    if not np.isfinite(values).all():
        raise GateError("Representation diagnostics require finite values")
    centered = values - values.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    energy = float(np.sum(singular ** 2))
    constant = bool(np.allclose(values, values[[0]], rtol=0.0, atol=1e-12))
    if energy <= 1e-24:
        effective_rank = 1.0
        probabilities = np.asarray([1.0])
    else:
        probabilities = singular ** 2 / energy
        nonzero = probabilities[probabilities > 1e-15]
        effective_rank = float(math.exp(-float(np.sum(nonzero * np.log(nonzero)))))
    variances = values.var(axis=0, ddof=0)
    if constant:
        mean_cosine = 1.0
    elif len(values) < 2:
        mean_cosine = None
    else:
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        normalized = np.divide(values, norms, out=np.zeros_like(values), where=norms > 1e-12)
        similarity = normalized @ normalized.T
        mean_cosine = float(np.mean(similarity[np.triu_indices(len(values), k=1)]))
    return {
        "samples": int(len(values)),
        "latent_dim": int(values.shape[1]),
        "constant_map": constant,
        "constant_rank_convention": "Zero-energy and constant maps report effective rank 1 by convention",
        "effective_rank": effective_rank,
        "standard_rank": int(np.sum(singular > 1e-12)),
        "mean_pairwise_cosine": mean_cosine,
        "dimension_variance_mean": float(np.mean(variances)),
        "dimension_variance_min": float(np.min(variances)),
        "dimension_zero_variance_fraction": float(np.mean(variances <= 1e-12)),
        "singular_value_energy": energy,
        "caution": "Diagnostics describe this matrix only; low latent loss or high rank alone does not establish task-relevant representation quality",
    }
