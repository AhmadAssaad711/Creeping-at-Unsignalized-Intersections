"""Recurrent (LSTM) policy for the POMDP v2 memory baseline (report section 3.20), and a loader that hides the
difference between feed-forward PPO and RecurrentPPO checkpoints from the evaluation code.

ResidualLstmPolicy: features f_t -> f_t + W h_t -> the usual MLP heads, with h_t the LSTM output and W
zero-initialised. At W = 0 the policy is exactly the feed-forward policy it was initialised from (C1 s1), so a
recurrent arm starts from the same policy as the feed-forward arms and training decides how much memory to use.
Actor and critic have separate LSTMs (sb3-contrib default).
"""
from __future__ import annotations

import zipfile

import numpy as np
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
from torch import nn

NEW_PREFIXES = ("lstm_actor.", "lstm_critic.", "res_pi.", "res_vf.")


class ResidualLstmPolicy(RecurrentActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, *args, **kwargs):
        super().__init__(observation_space, action_space, lr_schedule, *args, **kwargs)
        h = self.lstm_actor.hidden_size
        assert h == self.features_dim, "lstm_hidden_size must equal features_dim (the MLP heads read features_dim)"
        self.res_pi = nn.Linear(h, self.features_dim, bias=False)
        self.res_vf = nn.Linear(h, self.features_dim, bias=False)
        nn.init.zeros_(self.res_pi.weight)
        nn.init.zeros_(self.res_vf.weight)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _process_sequence(self, features, lstm_states, episode_starts, lstm):  # instance method on purpose
        out, states = RecurrentActorCriticPolicy._process_sequence(features, lstm_states, episode_starts, lstm)
        res = self.res_pi if lstm is self.lstm_actor else self.res_vf
        return features + res(out), states


class StatefulPolicy:
    """predict(obs) for one env, carrying the LSTM state; reset() at every episode start."""

    def __init__(self, model):
        self.model = model
        self.reset()

    def reset(self):
        self.state = None
        self.start = np.ones((1,), dtype=bool)

    def predict(self, obs, deterministic: bool = True):
        a, self.state = self.model.predict(obs, state=self.state, episode_start=self.start, deterministic=deterministic)
        self.start = np.zeros((1,), dtype=bool)
        return a, None


def is_recurrent(path) -> bool:
    with zipfile.ZipFile(str(path)) as z:
        return "_last_lstm_states" in z.read("data").decode("utf-8", "replace")


def load_policy(path, device: str = "cpu"):
    """PPO for feed-forward checkpoints; StatefulPolicy(RecurrentPPO) for recurrent ones."""
    if is_recurrent(path):
        from sb3_contrib import RecurrentPPO

        return StatefulPolicy(RecurrentPPO.load(str(path), device=device))
    from stable_baselines3 import PPO

    return PPO.load(str(path), device=device)


def reset_policy(policy):
    r = getattr(policy, "reset", None)
    if callable(r):
        r()
