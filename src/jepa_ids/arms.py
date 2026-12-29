TEMPORAL_OBJECTIVE_ARMS = {
    "temporal_jepa",
    "temporal_value_only",
    "temporal_latent_zero",
    "temporal_hybrid",
    "temporal_target_intermediate",
    "temporal_target_multidepth",
}

CONTROLLED_TEMPORAL_ARMS = {
    "temporal_hybrid",
    "temporal_target_intermediate",
    "temporal_target_multidepth",
}

SUPPORTED_BASE_ARMS = {
    "supervised_mlp",
    "supervised_linear",
    "supervised_temporal",
    "random_temporal",
    "quantile_control",
    "frequency_control",
    "pca_control",
    "dependency_control",
    *TEMPORAL_OBJECTIVE_ARMS,
    "causal_dense_event_jepa",
}

EVENT_UNIT_ARMS = {
    "supervised_linear",
    "supervised_mlp",
    "quantile_control",
    "frequency_control",
    "pca_control",
    "dependency_control",
}

# Phase C dense-event unit compatibility (EVENT_UNIT_ARMS above stays Event-P1's six arms).
#
# CONSCIOUS RULE EXTENSION (Phase C controls slice, plan section 13 open decision):
# the foundation slice pinned this set to {causal_dense_event_jepa} only. The controls
# slice deliberately extends it with the matched comparator/control arms below so the
# EXP-005 controls run on the IDENTICAL Phase C data (same data_sha256) at the frozen
# calibration-selected budget, instead of on separate target-position event views
# (which would build different data and break the matched-control requirement).
# frequency/PCA/dependency additionally pass the unit rule in config.py, extended to
# unit in {"event", "dense_event"}; the runner feeds metadata-consuming controls the
# target-position row view (runner._target_position_metadata). quantile_control is
# deliberately NOT extended here (not in EXP-005's required control list) and stays
# fail-closed on dense_event. This extension was decided and documented openly, never
# silently bypassed.
DENSE_EVENT_UNIT_ARMS = {
    "causal_dense_event_jepa",
    "supervised_linear",
    "supervised_mlp",
    "frequency_control",
    "pca_control",
    "dependency_control",
}

CONTROL_SUFFIXES = {
    "_train_threshold": "train_threshold",
    "_class_weight": "class_weight",
    "_ros": "ros",
}


def control_kind(arm):
    for suffix, kind in CONTROL_SUFFIXES.items():
        if arm.endswith(suffix):
            return kind
    return None


def base_arm_name(arm):
    for suffix in CONTROL_SUFFIXES:
        if arm.endswith(suffix):
            return arm[:-len(suffix)]
    return arm
