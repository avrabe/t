"""Phase C matched controls for the causal dense-event JEPA (draft EXP-005).

Scope decision (rebase overlap map, plan section 12): the cloud's shift.py
reports are REUSED where the overlap map says they fit — the entity/source-identity
ablation composes shift.deduplication_report + shift.covariate_report, and the
benign-shift fixture reuses shift.perturb_split / shift.embedding_drift — instead of
duplicating them here. Dense_event-specific fixtures that shift.py does not provide
(the shuffled-context causality kill test) live in this module. Nothing here is a
selectable arm: the arm-level controls (frequency/PCA/dependency/supervised
comparators) run through the normal runner dispatch on the identical Phase C data
via configs/exp-005/causal-dense-event-controls.json.

All controls are synthetic software fixtures under draft EXP-005; none of them is a
research verdict, and negative results are reported as measured, never tuned away.
"""

import numpy as np

from .data import SplitData, metadata_subset
from .errors import GateError
from .shift import covariate_report, deduplication_report, perturb_split


def entity_source_ablation_report(dataset):
    """Entity/source-identity ablation for a dense_event dataset, reusing shift.py.

    Composes the cloud's deduplication_report (exact transformed-vector overlap,
    at WHOLE-WINDOW granularity for dense_event: the digest covers the full
    (W, features) window, context + target) and covariate_report (source/capture
    identity overlap between train and each evaluation split). No shift logic is
    reimplemented here. The report states plainly what the fixture can and cannot
    show: synthetic capture names are grouping fixtures, not verified entities, and
    source overlap across splits blocks entity-generalization claims.
    """
    splits = dataset.splits
    deduplication = deduplication_report(splits)
    covariate = covariate_report(splits)
    window = int(next(iter(splits.values())).x.shape[1])
    return {
        "format": "jepa-ids-phasec-entity-source-ablation-v1",
        "unit": "dense_event",
        "reused_reports": {
            "deduplication": "jepa_ids.shift.deduplication_report",
            "covariate": "jepa_ids.shift.covariate_report",
        },
        "deduplication_granularity": (
            f"whole window: SHA-256 over the full ({window}, features) transformed window "
            "(context + target positions); per-event and near-duplicate granularity are NOT audited here"
        ),
        "deduplication": deduplication,
        "covariate": covariate,
        "entity_disjoint_status": (
            "blocked_source_overlap"
            if any(value["status"] != "synthetic_source_disjoint_only" for value in covariate["evaluations"].values())
            else "synthetic_source_disjoint_only"
        ),
        "caution": (
            "Synthetic capture names repeat across splits in the dense_event fixture, so source identity is "
            "generally NOT disjoint between train and evaluation; entity-generalization claims are blocked "
            "unless every evaluation split reports synthetic_source_disjoint_only. Dedup at whole-window "
            "granularity does not replace per-event, campaign, or entity-level auditing."
        ),
        "limitations": [
            "This ablation reuses shift.py fixture audits; it does not create representative data or a sealed holdout.",
            "A blocked entity_disjoint_status is a measured fixture property, not a tuning target.",
        ],
    }


def shuffled_context_split(split, seed):
    """Shuffled-context causality kill-test fixture for a dense_event split.

    Each row keeps its own TARGET (last) window position, labels, families, sources,
    row_ids, and target-position metadata, but its CONTEXT positions (all but the
    last) are replaced by the context of a deterministically permuted donor row.
    This breaks the context<->target alignment while leaving the scored event
    untouched: if the model's performance survives this shuffle, its score does not
    depend on the past context and the causal claim is killed; if performance is
    destroyed, the context genuinely carries signal.

    Note (documented architectural fact): the causal model mean-pools context
    latents, so PERMUTING positions WITHIN a window's context leaves its scores
    unchanged by construction; the operative kill test is therefore this CROSS-ROW
    context shuffle, not a within-window position permutation.

    Fails closed on splits without a well-defined window axis.
    """
    values = np.asarray(split.x)
    if values.ndim != 3 or values.shape[1] < 2:
        raise GateError("Shuffled-context kill test requires dense_event windows [rows, W>=2, features]")
    count = len(split.y)
    if count < 2:
        raise GateError("Shuffled-context kill test requires at least two rows")
    rng = np.random.default_rng(seed)
    donors = rng.permutation(count)
    # Guard against a donor mapping that leaves every row unchanged (identity
    # permutation would vacuously pass the kill test).
    if np.array_equal(donors, np.arange(count)):
        donors = np.roll(donors, 1)
    window = values.shape[1]
    shuffled = np.array(values, copy=True)
    shuffled[:, :window - 1, :] = values[donors][:, :window - 1, :]
    metadata = None
    if split.metadata is not None:
        metadata = {}
        for key, value in split.metadata.items():
            array = np.asarray(value)
            if array.ndim == 2 and array.shape[1] == window:
                # Per-position metadata: context positions follow the donor row, the
                # target position stays the row's own (consistent with the values).
                copied = np.array(array, copy=True)
                copied[:, :window - 1] = array[donors][:, :window - 1]
                metadata[key] = copied
            elif array.ndim == 1 and len(array) == count:
                metadata[key] = np.array(array, copy=True)
            else:
                raise GateError(f"Shuffled-context kill test has no well-defined view for metadata {key}")
    return SplitData(
        f"{split.name}_shuffled_context",
        shuffled,
        np.array(split.y, copy=True),
        np.array(split.families, copy=True),
        np.array(split.sources, copy=True),
        np.array(split.row_ids, copy=True),
        metadata,
    )


def benign_shift_fixture(split, train, severity, seed, condition="noise"):
    """Benign-shift fixture reusing the cloud's shift.perturb_split.

    Selects the BENIGN rows of the given split (the false-positive-relevant
    population) and applies shift.perturb_split's deterministic perturbation to
    that subset, so the fixture measures what happens to benign traffic under
    shift at a frozen threshold. The perturbation mechanics are shift.py's; this
    wrapper only chooses the benign subset (which perturb_split does not support)
    and records the provenance. Returns (clean_benign, perturbed_benign, report).
    """
    labels = np.asarray(split.y)
    benign_indices = np.flatnonzero(labels == 0)
    if not len(benign_indices):
        raise GateError("Benign-shift fixture requires benign rows in the split")
    clean = SplitData(
        f"{split.name}_benign",
        np.asarray(split.x)[benign_indices],
        np.asarray(split.y)[benign_indices],
        np.asarray(split.families)[benign_indices],
        np.asarray(split.sources)[benign_indices],
        np.asarray(split.row_ids)[benign_indices],
        metadata_subset(split.metadata, benign_indices),
    )
    perturbed = perturb_split(clean, train, condition, severity, seed)
    report = {
        "format": "jepa-ids-phasec-benign-shift-fixture-v1",
        "reused_report": "jepa_ids.shift.perturb_split",
        "condition": condition,
        "severity": float(severity),
        "seed": int(seed),
        "source_split": split.name,
        "benign_rows": int(len(benign_indices)),
        "caution": (
            "Deterministic synthetic perturbation of benign rows only, reusing shift.perturb_split; "
            "it is a software fixture, not representative shift coverage, and any metric change is "
            "reported as measured, never tuned."
        ),
    }
    return clean, perturbed, report
