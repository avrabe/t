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

# Arms of the link-break fixture (issue #33). Each is supervised_mlp with another
# view of the same windows; pattern.py makes the views.
VIEW_ARMS = {
    "last_event_mlp",
    "shuffled_past_mlp",
    "answer_canary_mlp",
}

LINK_BREAK_ARMS = {"one_value_threshold", *VIEW_ARMS}

SUPPORTED_BASE_ARMS = {
    "one_value_threshold",
    "supervised_mlp",
    "supervised_linear",
    "supervised_temporal",
    "random_temporal",
    "quantile_control",
    "frequency_control",
    "pca_control",
    "dependency_control",
    *TEMPORAL_OBJECTIVE_ARMS,
}

EVENT_UNIT_ARMS = {
    "supervised_linear",
    "supervised_mlp",
    "quantile_control",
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
    if arm in VIEW_ARMS:
        return "supervised_mlp"
    for suffix in CONTROL_SUFFIXES:
        if arm.endswith(suffix):
            return arm[:-len(suffix)]
    return arm
