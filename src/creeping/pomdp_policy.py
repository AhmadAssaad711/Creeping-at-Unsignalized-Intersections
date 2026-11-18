"""Policy network for POMDP fine-tuning from the MDP checkpoint.

``ExtendedAttentionExtractor`` is ``route_attention.NearVehicleAttentionExtractor`` (same parameter
names, same token and aux slicing of the first 203 values) plus ``extra_features`` inputs that
join *after* vehicle aggregation: the head's first layer takes [ego embedding, attention context,
aux, extra]. Transferred from an MDP checkpoint, the columns for the extra inputs start at zero, so
the transferred actor and critic reproduce the MDP outputs exactly whatever the extra inputs are.
There is no observation normalisation in this pipeline (features are scaled in the builder).
"""
from __future__ import annotations

import math

import numpy as np


class ExtendedAttentionExtractor:
    """SB3 features extractor factory (see module docstring)."""

    def __new__(cls, observation_space, features_dim: int = 128, vehicles_count: int = 15, token_features: int = 13,
                aux_features: int = 8, extra_features: int = 0, embed_dim: int = 64, distance_bias: float = 2.5):
        import torch
        import torch.nn as nn
        from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

        class _Extended(BaseFeaturesExtractor):
            def __init__(self, observation_space):
                super().__init__(observation_space, features_dim)
                self.vehicles_count, self.token_features = vehicles_count, token_features
                self.aux_features, self.extra_features = aux_features, extra_features
                self.token_size = vehicles_count * token_features
                self.distance_bias = float(distance_bias)
                self.ego_encoder = nn.Sequential(nn.Linear(token_features, embed_dim), nn.ReLU(),
                                                 nn.Linear(embed_dim, embed_dim), nn.ReLU())
                self.vehicle_encoder = nn.Sequential(nn.Linear(token_features, embed_dim), nn.ReLU(),
                                                     nn.Linear(embed_dim, embed_dim), nn.ReLU())
                self.query = nn.Linear(embed_dim, embed_dim)
                self.key = nn.Linear(embed_dim, embed_dim)
                self.value = nn.Linear(embed_dim, embed_dim)
                self.head = nn.Sequential(nn.Linear(embed_dim * 2 + aux_features + extra_features, features_dim), nn.ReLU(),
                                          nn.Linear(features_dim, features_dim), nn.ReLU())

            def forward(self, observations):
                x = observations.float()
                tokens = x[:, : self.token_size].reshape(-1, self.vehicles_count, self.token_features)
                aux = x[:, self.token_size: self.token_size + self.aux_features]
                extra = x[:, self.token_size + self.aux_features: self.token_size + self.aux_features + self.extra_features]
                ego_token, other_tokens = tokens[:, 0, :], tokens[:, 1:, :]
                mask = other_tokens[:, :, 0] > 0.5
                distances = other_tokens[:, :, 7].clamp(0.0, 2.0)
                ego_embedding = self.ego_encoder(ego_token)
                vehicle_embedding = self.vehicle_encoder(other_tokens)
                query = self.query(ego_embedding).unsqueeze(1)
                keys, values = self.key(vehicle_embedding), self.value(vehicle_embedding)
                scores = (query * keys).sum(dim=-1) / math.sqrt(keys.shape[-1]) - self.distance_bias * distances
                scores = scores.masked_fill(~mask, -1e9)
                weights = torch.softmax(scores, dim=1) * mask.float()
                weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
                context = (weights.unsqueeze(-1) * values).sum(dim=1)
                return self.head(torch.cat([ego_embedding, context, aux, extra], dim=1))

        return _Extended(observation_space)


def transfer_state_dict(src: dict, dst: dict) -> tuple[dict, list[str]]:
    """Copy an MDP policy state dict into an extended one; widened head inputs get zero columns."""
    import torch

    out, widened = {}, []
    for key, value in dst.items():
        if key not in src:
            raise KeyError(f"{key} missing from the source checkpoint")
        s = src[key]
        if s.shape == value.shape:
            out[key] = s.clone()
        elif key.endswith("head.0.weight") and s.shape[0] == value.shape[0] and s.shape[1] < value.shape[1]:
            w = torch.zeros_like(value)
            w[:, : s.shape[1]] = s
            out[key] = w
            widened.append(key)
        else:
            raise ValueError(f"cannot transfer {key}: {tuple(s.shape)} -> {tuple(value.shape)}")
    return out, widened


def load_mdp_into(model, src_path) -> list[str]:
    """Load an MDP checkpoint (actor, critic, log-std) into ``model`` (possibly extended)."""
    from stable_baselines3 import PPO

    src = PPO.load(src_path, device="cpu").policy.state_dict()
    state, widened = transfer_state_dict(src, model.policy.state_dict())
    model.policy.load_state_dict(state)
    return widened


def distribution_params(model, obs: np.ndarray):
    import torch

    with torch.no_grad():
        dist = model.policy.get_distribution(torch.as_tensor(obs, dtype=torch.float32))
        values = model.policy.predict_values(torch.as_tensor(obs, dtype=torch.float32))
    return dist.distribution.mean.numpy(), dist.distribution.stddev.numpy(), values.numpy()


def verify_transfer(ref_model, new_model, obs_mdp: np.ndarray, obs_new: np.ndarray, rng=None, tol: float = 1e-5) -> dict:
    """Numerical checks before training: equal action distribution and value at init, invariance to the
    extra inputs, and non-zero gradients on the new (zero-initialised) weights."""
    import torch

    rng = rng or np.random.default_rng(0)
    m0, s0, v0 = distribution_params(ref_model, obs_mdp)
    m1, s1, v1 = distribution_params(new_model, obs_new)
    base = obs_mdp.shape[1]
    perturbed = obs_new.copy()
    if obs_new.shape[1] > base:
        perturbed[:, base:] = rng.random(perturbed[:, base:].shape)
    m2, s2, v2 = distribution_params(new_model, perturbed)
    # gradient through the new columns: surrogate = mean action + value on the perturbed batch
    new_model.policy.zero_grad()
    x = torch.as_tensor(perturbed, dtype=torch.float32)
    dist = new_model.policy.get_distribution(x)
    loss = dist.distribution.mean.sum() + new_model.policy.predict_values(x).sum()
    loss.backward()
    head =[p for n, p in new_model.policy.named_parameters() if n.endswith("head.0.weight")]
    in_old = head[0].shape[1] - (obs_new.shape[1] - base)
    grad_new = float(head[0].grad[:, in_old:].abs().sum()) if obs_new.shape[1] > base else 0.0
    new_model.policy.zero_grad()
    return dict(
        max_abs_mean_diff=float(np.abs(m0 - m1).max()), max_abs_std_diff=float(np.abs(s0 - s1).max()),
        max_abs_value_diff=float(np.abs(v0 - v1).max()),
        max_abs_mean_diff_extra_perturbed=float(np.abs(m1 - m2).max()),
        max_abs_value_diff_extra_perturbed=float(np.abs(v1 - v2).max()),
        grad_abs_sum_new_columns=grad_new, n_extra=int(obs_new.shape[1] - base),
        passed=bool(np.abs(m0 - m1).max() < tol and np.abs(s0 - s1).max() < tol and np.abs(v0 - v1).max() < tol * 100
                    and np.abs(m1 - m2).max() < tol and (obs_new.shape[1] == base or grad_new > 0)),
    )
