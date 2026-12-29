import copy

import numpy as np

from .arms import TEMPORAL_OBJECTIVE_ARMS, base_arm_name
from .errors import GateError


def _torch():
    try:
        import torch
        from torch import nn
    except ImportError as error:
        raise GateError("PyTorch is required for model training; run scripts/boot.sh first") from error
    return torch, nn


def build_model(arm, feature_count, sequence_length, model_config, event_config=None):
    torch, nn = _torch()
    hidden = model_config["hidden_dim"]
    latent = model_config["latent_dim"]
    base_arm = base_arm_name(arm)
    if arm == "quantile_control":
        class QuantileControl(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("median", torch.zeros(feature_count))
                self.register_buffer("q1", torch.zeros(feature_count))
                self.register_buffer("q3", torch.zeros(feature_count))
                self.register_buffer("iqr", torch.ones(feature_count))

            def fit(self, values):
                array = np.asarray(values, dtype=np.float64).reshape(-1, feature_count)
                self.median.copy_(torch.from_numpy(np.median(array, axis=0)).to(self.median.dtype))
                self.q1.copy_(torch.from_numpy(np.percentile(array, 25, axis=0)).to(self.q1.dtype))
                self.q3.copy_(torch.from_numpy(np.percentile(array, 75, axis=0)).to(self.q3.dtype))
                self.iqr.copy_(torch.from_numpy(np.maximum(self.q3.numpy() - self.q1.numpy(), 1e-6)).to(self.iqr.dtype))
                return self

            def forward(self, values):
                robust_z = (values - self.median) / self.iqr
                return robust_z.abs().amax(dim=(1, 2)) - 3.0

        return QuantileControl()
    if arm == "frequency_control":
        event_config = event_config or model_config.get("event") or {}
        event_types = int(event_config.get("event_types", 4))
        source_groups = int(event_config.get("source_groups", 6))
        destination_groups = int(event_config.get("destination_groups", 4))
        smoothing = float(model_config.get("frequency_smoothing", 1.0))

        class FrequencyControl(nn.Module):
            requires_event_metadata = True

            def __init__(self):
                super().__init__()
                self.register_buffer("counts", torch.zeros(event_types, source_groups, destination_groups))
                self.register_buffer("total", torch.zeros(()))
                self.register_buffer("smoothing", torch.tensor(smoothing))

            def fit(self, values, metadata=None):
                if metadata is None and isinstance(values, dict):
                    metadata = values
                elif metadata is None and hasattr(values, "metadata"):
                    metadata = values.metadata
                if metadata is None:
                    raise GateError("Frequency control requires training event metadata")
                try:
                    event = np.asarray(metadata["event_type"], dtype=np.int64)
                    source = np.asarray(metadata["source_group"], dtype=np.int64)
                    destination = np.asarray(metadata["destination_group"], dtype=np.int64)
                except KeyError as error:
                    raise GateError(f"Frequency control is missing metadata: {error.args[0]}") from error
                if not len(event) or not (len(event) == len(source) == len(destination)):
                    raise GateError("Frequency control requires equally sized, non-empty event metadata")
                if (
                    np.any(event < 0) or np.any(event >= event_types)
                    or np.any(source < 0) or np.any(source >= source_groups)
                    or np.any(destination < 0) or np.any(destination >= destination_groups)
                ):
                    raise GateError("Frequency control metadata exceeds the configured event cardinalities")
                counts = np.zeros((event_types, source_groups, destination_groups), dtype=np.float64)
                np.add.at(counts, (event, source, destination), 1.0)
                self.counts.copy_(torch.from_numpy(counts).to(self.counts.dtype))
                self.total.copy_(torch.tensor(float(len(event)), dtype=self.total.dtype))
                return self

            def _metadata_tensor(self, metadata, key, dtype, device):
                if key not in metadata:
                    raise GateError(f"Frequency control is missing metadata: {key}")
                value = metadata[key]
                if not torch.is_tensor(value):
                    value = torch.from_numpy(np.asarray(value))
                return value.to(device=device, dtype=dtype)

            def forward(self, values, metadata=None):
                if metadata is None:
                    raise GateError("Frequency control requires event metadata at inference")
                device = values.device
                event = self._metadata_tensor(metadata, "event_type", torch.int64, device)
                source = self._metadata_tensor(metadata, "source_group", torch.int64, device)
                destination = self._metadata_tensor(metadata, "destination_group", torch.int64, device)
                if event.numel() != values.shape[0] or source.numel() != values.shape[0] or destination.numel() != values.shape[0]:
                    raise GateError("Frequency metadata batch size does not match the event batch")
                counts = self.counts[event, source, destination]
                probability = (counts + self.smoothing) / (self.total + self.smoothing * self.counts.numel())
                return -torch.log(probability)

        return FrequencyControl()
    if arm == "pca_control":
        feature_size = feature_count * sequence_length
        components = int(model_config.get("pca_components", 4))
        if components > feature_size:
            raise GateError("pca_components cannot exceed the flattened feature count")

        class PCAControl(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("mean", torch.zeros(feature_size))
                self.register_buffer("components", torch.zeros(components, feature_size))

            def fit(self, values):
                array = np.asarray(values, dtype=np.float64).reshape(-1, feature_size)
                if not len(array):
                    raise GateError("PCA control requires non-empty training values")
                mean = array.mean(axis=0)
                _, _, vectors = np.linalg.svd(array - mean, full_matrices=False)
                if len(vectors) < components:
                    raise GateError("PCA control requires at least pca_components training rows")
                self.mean.copy_(torch.from_numpy(mean).to(self.mean.dtype))
                self.components.copy_(torch.from_numpy(vectors[:components]).to(self.components.dtype))
                return self

            def forward(self, values):
                flat = values.reshape(values.shape[0], feature_size)
                centered = flat - self.mean
                reconstructed = (centered @ self.components.transpose(0, 1)) @ self.components + self.mean
                return (flat - reconstructed).square().mean(dim=1)

        return PCAControl()
    if arm == "dependency_control":
        feature_size = feature_count * sequence_length
        threshold = float(model_config.get("dependency_threshold", 0.5))

        class DependencyControl(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("median", torch.zeros(feature_size))
                self.register_buffer("iqr", torch.ones(feature_size))
                self.register_buffer("correlation", torch.eye(feature_size))
                self.register_buffer("threshold", torch.tensor(threshold))

            def fit(self, values):
                array = np.asarray(values, dtype=np.float64).reshape(-1, feature_size)
                if not len(array):
                    raise GateError("Dependency control requires non-empty training values")
                median = np.median(array, axis=0)
                q1 = np.percentile(array, 25, axis=0)
                q3 = np.percentile(array, 75, axis=0)
                iqr = np.maximum(q3 - q1, 1e-6)
                scaled = (array - median) / iqr
                correlation = np.corrcoef(scaled, rowvar=False)
                correlation = np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)
                np.fill_diagonal(correlation, 1.0)
                self.median.copy_(torch.from_numpy(median).to(self.median.dtype))
                self.iqr.copy_(torch.from_numpy(iqr).to(self.iqr.dtype))
                self.correlation.copy_(torch.from_numpy(correlation).to(self.correlation.dtype))
                return self

            def forward(self, values):
                flat = values.reshape(values.shape[0], feature_size)
                scaled = (flat - self.median) / self.iqr
                pair_mask = torch.triu(torch.ones_like(self.correlation, dtype=torch.bool), diagonal=1)
                pair_mask = pair_mask & (self.correlation.abs() >= self.threshold)
                pairs = torch.nonzero(pair_mask, as_tuple=False).detach().cpu().tolist()
                if not pairs:
                    return torch.zeros(values.shape[0], dtype=values.dtype, device=values.device)
                residuals = []
                for left, right in pairs:
                    residual = scaled[:, right] - self.correlation[left, right] * scaled[:, left]
                    residuals.append(residual.square())
                return torch.stack(residuals, dim=1).mean(dim=1)

        return DependencyControl()
    if base_arm == "supervised_mlp":
        class SupervisedMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.network = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(feature_count * sequence_length, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, 1),
                )

            def forward(self, values):
                return self.network(values).squeeze(-1)

        return SupervisedMLP()
    if base_arm == "supervised_linear":
        class SupervisedLinear(nn.Module):
            def __init__(self):
                super().__init__()
                self.network = nn.Sequential(nn.Flatten(), nn.Linear(feature_count * sequence_length, 1))

            def forward(self, values):
                return self.network(values).squeeze(-1)

        return SupervisedLinear()
    if base_arm in {"supervised_temporal", "random_temporal"}:
        class TemporalProbe(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(feature_count, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, latent),
                )
                self.detector = nn.Linear(latent, 1)

            def encode(self, values):
                return self.encoder(values).mean(dim=1)

            def forward(self, values):
                return self.detector(self.encode(values)).squeeze(-1)

        return TemporalProbe()
    if base_arm in TEMPORAL_OBJECTIVE_ARMS:
        class TemporalJEPA(nn.Module):
            def __init__(self):
                super().__init__()
                options = model_config.get("arm_overrides", {}).get(arm, {})
                default_target = {
                    "temporal_target_intermediate": "intermediate",
                    "temporal_target_multidepth": "multidepth",
                }.get(arm, "final")
                self.latent_dim = latent
                self.target_layer = options.get("target_layer", default_target)
                self.hybrid_value_weight = float(options.get("hybrid_value_weight", 1.0))
                self.variance_weight = float(options.get("variance_weight", 0.01))
                self.encoder = nn.Sequential(
                    nn.Linear(feature_count, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, latent),
                )
                self.target_encoder = copy.deepcopy(self.encoder)
                for parameter in self.target_encoder.parameters():
                    parameter.requires_grad_(False)
                self.predictor = nn.Sequential(
                    nn.Linear(latent, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, latent),
                )
                self.detector = nn.Linear(latent, 1)

            def encode(self, values):
                return self.encoder(values).mean(dim=1)

            def forward(self, values):
                return self.detector(self.encode(values)).squeeze(-1)

            @torch.no_grad()
            def _target_states(self, values):
                hidden = self.target_encoder[0](values)
                intermediate = self.target_encoder[1](hidden)
                final = self.target_encoder[2](intermediate)
                return intermediate, final

            def diagnostic_outputs(self, values, objective="latent"):
                context = values[:, :-1, :]
                context_latent = self.encoder(context).mean(dim=1)
                predicted = self.predictor(context_latent)
                if objective == "value":
                    target = values[:, :, :self.latent_dim].mean(dim=1)
                else:
                    intermediate, final = self._target_states(values[:, -1, :])
                    if self.target_layer in {"intermediate", "multidepth"} and intermediate.shape != predicted.shape:
                        raise GateError("Intermediate and multi-depth targets require hidden_dim == latent_dim")
                    target = intermediate if self.target_layer == "intermediate" else final
                return target, predicted

            def pretext_loss(self, values, objective="latent"):
                if objective not in {"latent", "value", "hybrid"}:
                    raise GateError(f"Unknown pretext objective: {objective}")
                target, predicted = self.diagnostic_outputs(values, "value" if objective == "value" else "latent")
                prediction_loss = torch.mean((predicted - target) ** 2)
                if objective == "hybrid":
                    value_target = values[:, :, :self.latent_dim].mean(dim=1)
                    value_loss = torch.mean((predicted - value_target) ** 2)
                    prediction_loss = prediction_loss + self.hybrid_value_weight * value_loss
                elif objective == "latent" and self.target_layer == "multidepth":
                    intermediate, _ = self._target_states(values[:, -1, :])
                    intermediate_loss = torch.mean((predicted - intermediate) ** 2)
                    prediction_loss = 0.5 * (prediction_loss + intermediate_loss)
                variance = torch.relu(1.0 - predicted.std(dim=0, unbiased=False)).mean()
                return prediction_loss + self.variance_weight * variance

            @torch.no_grad()
            def update_target_encoder(self, momentum=0.95):
                for target, source in zip(self.target_encoder.parameters(), self.encoder.parameters()):
                    target.mul_(momentum).add_(source, alpha=1.0 - momentum)

        return TemporalJEPA()
    if arm == "causal_dense_event_jepa":
        class CausalDenseEventJEPA(nn.Module):
            """Phase C causal dense-event JEPA (draft EXP-005; DD-001: latent prediction, not reconstruction).

            Causality contract: the score at window position t is a learned linear head on the
            stop-gradient latent-prediction error at t. The prediction for position t comes from
            a context that is the mean of the encoder latents at positions < t ONLY, so positions
            > t never influence the score at t (no future leakage). The scored event's own
            features enter only through the stop-gradient target encoder. W (the past-context
            window) is data.sequence_length, fixed at build time and validated on every call.

            Dense outputs: forward_dense(values) returns one logit per window position, shape
            [batch, W]; forward(values) returns the target (last) position logit, one logit per
            row, and the runner applies sigmoid.

            Null/prior policy: position 0 has no in-window past context. It receives the learned
            prior logit `null_context_logit` (an nn.Parameter initialized to 0.0, i.e. a sigmoid
            prior of 0.5) and contributes nothing to the pretext loss. No position ever falls
            back to future data.

            Metadata policy: the model consumes event feature values only
            (requires_event_metadata is False). Passing any event metadata — including
            evaluation-only fields such as campaign_label or attack_start_timestamp — fails
            closed with GateError.

            Temporal-path interface: encoder/target_encoder/predictor/detector are read-only
            aliases of the distinctly named modules below (state-dict keys keep the distinct
            names, so TemporalJEPA checkpoints never collide with this model's), and encode(),
            pretext_loss(values, objective), diagnostic_outputs(values, objective), and
            update_target_encoder() mirror the TemporalJEPA interface so the runner dispatch
            slice MAY reuse _train_temporal_jepa. Caveats for that slice: _objective_for must
            return "latent" (only the latent objective is accepted; value/hybrid objectives
            fail closed per DD-001), the reused detector stage trains only on target-position
            error vectors, and null_context_logit stays at its initialized prior unless the
            dispatch adds a dense-aware step that optimizes it.
            """

            requires_event_metadata = False

            def __init__(self):
                super().__init__()
                self.feature_count = feature_count
                self.context_window = sequence_length
                self.latent_dim = latent
                # Mirrors the TemporalJEPA default variance_weight; not config-exposed yet
                # (model.arm_overrides is restricted to controlled temporal arms).
                self.variance_weight = 0.01
                self.context_encoder = nn.Sequential(
                    nn.Linear(feature_count, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, latent),
                )
                self.target_context_encoder = copy.deepcopy(self.context_encoder)
                for parameter in self.target_context_encoder.parameters():
                    parameter.requires_grad_(False)
                self.latent_predictor = nn.Sequential(
                    nn.Linear(latent, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, latent),
                )
                self.score_detector = nn.Linear(latent, 1)
                self.null_context_logit = nn.Parameter(torch.zeros(()))

            # Read-only aliases for the temporal training path; the registered module
            # names above keep this model's state-dict namespace distinct.
            encoder = property(lambda self: self.context_encoder)
            target_encoder = property(lambda self: self.target_context_encoder)
            predictor = property(lambda self: self.latent_predictor)
            detector = property(lambda self: self.score_detector)

            def _validate_values(self, values):
                if not torch.is_tensor(values) or values.ndim != 3:
                    raise GateError(
                        "causal_dense_event_jepa requires a torch tensor of shape [batch, window, features]"
                    )
                if values.shape[1] != self.context_window:
                    raise GateError(
                        f"causal_dense_event_jepa window {values.shape[1]} does not match the configured "
                        f"data.sequence_length context window {self.context_window}"
                    )
                if values.shape[2] != self.feature_count:
                    raise GateError(
                        f"causal_dense_event_jepa feature count {values.shape[2]} does not match the "
                        f"configured {self.feature_count}"
                    )
                return values

            @staticmethod
            def _reject_metadata(metadata):
                if metadata is not None:
                    raise GateError(
                        "causal_dense_event_jepa consumes event feature values only; event metadata "
                        "(including evaluation-only fields such as campaign_label and "
                        "attack_start_timestamp) must never be passed to the model"
                    )

            def _causal_errors(self, values):
                """Latent-prediction errors for positions 1..W-1 (index p-1 <-> position p).

                Returns (errors, predicted, targets): errors and predicted have shape
                [batch, W-1, latent]; targets has shape [batch, W, latent] and is computed
                under no_grad (stop-gradient target encoder). The context for position p is
                the mean of the encoder latents at positions < p only (causal cumsum).
                """
                latents = self.context_encoder(values)
                past_sums = torch.cumsum(latents, dim=1)[:, :-1, :]
                counts = torch.arange(1, values.shape[1], device=values.device, dtype=latents.dtype).view(1, -1, 1)
                predicted = self.latent_predictor(past_sums / counts)
                with torch.no_grad():
                    targets = self.target_context_encoder(values)
                return predicted - targets[:, 1:, :], predicted, targets

            def encode(self, values):
                """Stop-gradient prediction-error vector at each row's target (last) position."""
                errors, _, _ = self._causal_errors(self._validate_values(values))
                return errors[:, -1, :]

            def forward_dense(self, values, metadata=None):
                """One logit per window position; position 0 receives the null/prior logit."""
                self._reject_metadata(metadata)
                values = self._validate_values(values)
                errors, _, _ = self._causal_errors(values)
                logits = self.score_detector(errors).squeeze(-1)
                null = self.null_context_logit.expand(values.shape[0], 1)
                return torch.cat([null, logits], dim=1)

            def forward(self, values, metadata=None):
                """One logit per row: the target (last) position score; the runner applies sigmoid."""
                return self.forward_dense(values, metadata)[:, -1]

            def diagnostic_outputs(self, values, objective="latent"):
                if objective != "latent":
                    raise GateError(
                        f"causal_dense_event_jepa supports only the latent objective (DD-001): {objective}"
                    )
                values = self._validate_values(values)
                _, predicted, targets = self._causal_errors(values)
                return targets[:, -1, :], predicted[:, -1, :]

            def pretext_loss(self, values, objective="latent"):
                if objective != "latent":
                    raise GateError(
                        f"causal_dense_event_jepa supports only the latent objective (DD-001): {objective}"
                    )
                values = self._validate_values(values)
                errors, predicted, _ = self._causal_errors(values)
                prediction_loss = errors.square().mean()
                variance = torch.relu(1.0 - predicted.std(dim=0, unbiased=False)).mean()
                return prediction_loss + self.variance_weight * variance

            @torch.no_grad()
            def update_target_encoder(self, momentum=0.95):
                for target, source in zip(
                    self.target_context_encoder.parameters(), self.context_encoder.parameters()
                ):
                    target.mul_(momentum).add_(source, alpha=1.0 - momentum)

        return CausalDenseEventJEPA()
    raise GateError(f"Unknown model arm: {arm}")


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def trainable_parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def state_dict_json(model):
    return {
        key: {
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "values": value.detach().cpu().reshape(-1).tolist(),
        }
        for key, value in model.state_dict().items()
    }


def load_state_dict_json(model, state):
    torch, _ = _torch()
    current = model.state_dict()
    if set(current) != set(state):
        raise GateError("Checkpoint state keys do not match the model")
    loaded = {}
    for key, value in state.items():
        tensor = torch.tensor(value["values"], dtype=current[key].dtype).reshape(value["shape"])
        if tensor.shape != current[key].shape:
            raise GateError(f"Checkpoint tensor shape mismatch for {key}")
        loaded[key] = tensor
    model.load_state_dict(loaded)
