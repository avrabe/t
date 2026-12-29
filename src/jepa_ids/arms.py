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
DENSE_EVENT_UNIT_ARMS = {
    "causal_dense_event_jepa",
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
