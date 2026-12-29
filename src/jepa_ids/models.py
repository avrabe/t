import copy

from .errors import GateError


def _torch():
    try:
        import torch
        from torch import nn
    except ImportError as error:
        raise GateError("PyTorch is required for model training; run scripts/boot.sh first") from error
    return torch, nn


def build_model(arm, feature_count, sequence_length, model_config):
    torch, nn = _torch()
    hidden = model_config["hidden_dim"]
    latent = model_config["latent_dim"]
    if arm == "supervised_mlp":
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
    if arm == "supervised_linear":
        class SupervisedLinear(nn.Module):
            def __init__(self):
                super().__init__()
                self.network = nn.Sequential(nn.Flatten(), nn.Linear(feature_count * sequence_length, 1))

            def forward(self, values):
                return self.network(values).squeeze(-1)

        return SupervisedLinear()
    if arm in {"supervised_temporal", "random_temporal"}:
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
    if arm == "temporal_jepa":
        class TemporalJEPA(nn.Module):
            def __init__(self):
                super().__init__()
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

            def pretext_loss(self, values):
                context = values[:, :-1, :]
                target = values[:, -1, :]
                context_latent = self.encoder(context).mean(dim=1)
                with torch.no_grad():
                    target_latent = self.target_encoder(target)
                predicted = self.predictor(context_latent)
                prediction_loss = torch.mean((predicted - target_latent) ** 2)
                variance = torch.relu(1.0 - predicted.std(dim=0, unbiased=False)).mean()
                return prediction_loss + 0.01 * variance

            @torch.no_grad()
            def update_target_encoder(self, momentum=0.95):
                for target, source in zip(self.target_encoder.parameters(), self.encoder.parameters()):
                    target.mul_(momentum).add_(source, alpha=1.0 - momentum)

        return TemporalJEPA()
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
