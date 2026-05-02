"""State Purifier with Dynamics-Aware Adaptive Purification (DAAP).

This module implements the test-time defence used by PSRFQI. The purifier sits
between the environment and the (already trained) RFQI/FQI policy:

    env -> tilde{s}_t -> StatePurifier.purify -> hat{s}_t -> policy -> a_t

It contains two trainable networks:

* ``EnsembleDynamics``: an ensemble of forward MLPs predicting
  ``s_{t+1}`` from ``(s_t, a_t)``; the ensemble's mean and std are used by
  DAAP to monitor dynamics shift.
* ``StateDenoiser``: a conditional MLP that recovers a clean state from a
  noised observation, conditioned on the dynamics prediction and a discrete
  noise-level embedding.

DAAP (Dynamics-Aware Adaptive Purification)
-------------------------------------------
At test time we cannot tell a priori whether the agent is facing
*observation noise* (random perturbations on top of the true state) or
*dynamics shift* (a different transition kernel). The two scenarios call for
opposite behaviours of the denoiser: the former should be fully on, the
latter should be turned off. DAAP performs this decision online by
monitoring the temporal consistency of the prediction error
``e_t = f_phi(prev_state, prev_action) - obs_t``:

* random observation noise produces zero-mean errors -> the signed EMA
  ``\\bar{e}_t`` decays to 0 -> Dynamics-Shift Score ``DSS_t \\to 0``;
* dynamics shift produces a systematic bias -> ``\\bar{e}_t`` accumulates
  to a non-zero limit -> ``DSS_t \\to 1``.

A sigmoid-shaped gate ``g_t = sigmoid(k * (threshold - DSS_t))`` then
multiplies the original denoising weight, giving the final purified state

    hat{s}_t = (1 - w_base * g_t) * tilde{s}_t + w_base * g_t * D(...)

The sharp transition of the sigmoid creates a positive-feedback lock-in:
once ``DSS_t`` exceeds the threshold the gate collapses to ``min_gate`` and
``hat{s}_t`` is essentially the raw observation, which feeds back as
``prev_state`` and keeps the dynamics prediction obviously inconsistent
with the perturbed environment, holding ``DSS_t`` high.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import json
import math


class DynamicsModel(nn.Module):
    """Forward dynamics model: ``(s_t, a_t) -> s_{t+1}``."""

    def __init__(self, state_dim, action_dim, hidden_dim=256, num_layers=3):
        super().__init__()
        layers = [nn.Linear(state_dim + action_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers.append(nn.Linear(hidden_dim, state_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, state, action):
        return self.net(torch.cat([state, action], dim=-1))


class StateDenoiser(nn.Module):
    """Conditional denoiser ``D(noised_obs, dynamics_pred, noise_level)``."""

    def __init__(self, state_dim, hidden_dim=256, num_layers=4,
                 num_noise_levels=16):
        super().__init__()
        self.noise_embed = nn.Embedding(num_noise_levels, hidden_dim)
        input_dim = state_dim * 2 + hidden_dim
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers.append(nn.Linear(hidden_dim, state_dim))
        self.net = nn.Sequential(*layers)
        self.num_noise_levels = num_noise_levels

    def forward(self, noised_state, predicted_state, noise_level_idx):
        noise_emb = self.noise_embed(noise_level_idx)
        if noise_emb.dim() == 1:
            noise_emb = noise_emb.unsqueeze(0).expand(noised_state.size(0), -1)
        x = torch.cat([noised_state, predicted_state, noise_emb], dim=-1)
        return self.net(x)


class EnsembleDynamics(nn.Module):
    """Ensemble of independent ``DynamicsModel`` instances."""

    def __init__(self, state_dim, action_dim, hidden_dim=256,
                 num_layers=3, num_models=5):
        super().__init__()
        self.models = nn.ModuleList([
            DynamicsModel(state_dim, action_dim, hidden_dim, num_layers)
            for _ in range(num_models)
        ])

    def forward(self, state, action):
        preds = torch.stack([m(state, action) for m in self.models], dim=0)
        return preds.mean(dim=0), preds.std(dim=0)

    def forward_all(self, state, action):
        return torch.stack([m(state, action) for m in self.models], dim=0)


class StatePurifier:
    """Test-time state purification with DAAP adaptive gating.

    Parameters
    ----------
    state_dim, action_dim : int
    hidden_dim : int
    num_ensemble : int
        Number of forward dynamics models in the ensemble.
    denoise_repeat : int
        Forward passes averaged inside the denoiser to reduce variance.
    noise_scales : list[float] or None
        Noise standard deviations used during training. If ``None`` the
        default schedule (matching ``run_attack_experiments.py``) is used.
    device : str
    adapt_alpha : float
        EMA decay of the prediction-error statistics used by DAAP.
    adapt_beta : float
        Reserved for backward compatibility; the sigmoid gate does not use it.
    adapt_min_gate : float
        Lower bound of the adaptive gate.
    adapt_warmup : int
        Number of initial steps where the gate is held at 1.0 so DSS estimates
        can stabilise.
    adapt_ens_weight : float
        Convex weight of the ensemble-uncertainty gate
        ``g_ens = exp(-3 * std)`` against the DSS gate.
    adapt_threshold : float
        Centre of the sigmoid that maps DSS to a gate.
    adapt_sharpness : float
        Slope of the sigmoid; larger values produce a sharper cut-off.
    """

    def __init__(self, state_dim, action_dim, hidden_dim=256,
                 num_ensemble=5, denoise_repeat=10,
                 noise_scales=None, device='cuda',
                 adapt_alpha=0.85, adapt_beta=2.0,
                 adapt_min_gate=0.01, adapt_warmup=3,
                 adapt_ens_weight=0.3,
                 adapt_threshold=0.5, adapt_sharpness=15.0):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        self.denoise_repeat = denoise_repeat

        if noise_scales is None:
            noise_scales = [0.025, 0.05, 0.075, 0.1, 0.125,
                            0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3]
        self.noise_scales = noise_scales
        num_noise_levels = len(noise_scales)

        self.dynamics = EnsembleDynamics(
            state_dim, action_dim, hidden_dim, num_layers=3,
            num_models=num_ensemble
        ).to(device)

        self.denoiser = StateDenoiser(
            state_dim, hidden_dim, num_layers=4,
            num_noise_levels=num_noise_levels
        ).to(device)

        self.obs_mean = torch.zeros(state_dim, device=device)
        self.obs_std = torch.ones(state_dim, device=device)

        self._prev_state = None
        self._prev_action = None

        # DAAP state.
        self.adapt_alpha = adapt_alpha
        self.adapt_beta = adapt_beta
        self.adapt_min_gate = adapt_min_gate
        self.adapt_warmup = adapt_warmup
        self.adapt_ens_weight = adapt_ens_weight
        self.adapt_threshold = adapt_threshold
        self.adapt_sharpness = adapt_sharpness
        self._pred_error_ema = None
        self._pred_error_mag_ema = None
        self._ens_std_ema = None
        self._step_count = 0
        self._last_dss = 0.0
        self._last_gate = 1.0

    def reset(self):
        """Reset per-episode state. Should be called at episode boundaries."""
        self._prev_state = None
        self._prev_action = None
        self._pred_error_ema = None
        self._pred_error_mag_ema = None
        self._ens_std_ema = None
        self._step_count = 0
        self._last_dss = 0.0
        self._last_gate = 1.0

    def set_obs_stats(self, mean, std):
        self.obs_mean = torch.tensor(mean, dtype=torch.float32,
                                     device=self.device)
        self.obs_std = torch.tensor(std, dtype=torch.float32,
                                    device=self.device).clamp(min=1e-6)

    def _update_pred_error_stats(self, obs_t, pred_mean, pred_std):
        """Update EMAs of signed/absolute prediction error and ensemble std."""
        err = (pred_mean - obs_t).squeeze(0)
        err_abs = torch.abs(err)
        ens_std = pred_std.squeeze(0).mean()

        alpha = self.adapt_alpha
        if self._pred_error_ema is None:
            self._pred_error_ema = err
            self._pred_error_mag_ema = err_abs
            self._ens_std_ema = ens_std
        else:
            self._pred_error_ema = alpha * self._pred_error_ema + (1 - alpha) * err
            self._pred_error_mag_ema = alpha * self._pred_error_mag_ema + (1 - alpha) * err_abs
            self._ens_std_ema = alpha * self._ens_std_ema + (1 - alpha) * ens_std

    def _compute_adaptive_gate(self):
        """Compute the DAAP gate ``g_t \\in [adapt_min_gate, 1]``.

        The gate is a convex combination of a DSS-based sigmoid and an
        ensemble-uncertainty-based exponential. The sigmoid centre at
        ``adapt_threshold`` produces a sharp transition: when DSS crosses
        the threshold the gate collapses to ``adapt_min_gate``, fully
        bypassing the denoiser.
        """
        if (self._pred_error_ema is None
                or self._step_count < self.adapt_warmup):
            return 1.0

        mean_err_norm = torch.abs(self._pred_error_ema).sum()
        err_mag_norm = self._pred_error_mag_ema.sum() + 1e-8
        dss = (mean_err_norm / err_mag_norm).item()
        dss = min(dss, 1.0)
        self._last_dss = dss

        k = self.adapt_sharpness
        gate_dss = 1.0 / (1.0 + math.exp(k * (dss - self.adapt_threshold)))

        if self.adapt_ens_weight > 0 and self._ens_std_ema is not None:
            ens_val = self._ens_std_ema.item()
            gate_ens = math.exp(-3.0 * ens_val)
            gate = ((1 - self.adapt_ens_weight) * gate_dss
                    + self.adapt_ens_weight * gate_ens)
        else:
            gate = gate_dss

        return max(self.adapt_min_gate, min(gate, 1.0))

    @torch.no_grad()
    def purify(self, obs, noise_level_hint=None):
        """Denoise a single observation with the DAAP gate.

        Parameters
        ----------
        obs : np.ndarray of shape ``(state_dim,)``
        noise_level_hint : int or None
            Index into ``self.noise_scales``. ``None`` uses the middle level.
        """
        obs_t = torch.tensor(obs, dtype=torch.float32,
                             device=self.device).reshape(1, -1)

        if self._prev_state is None or self._prev_action is None:
            return obs.copy() if isinstance(obs, np.ndarray) else obs

        pred_state, pred_std = self.dynamics(self._prev_state,
                                             self._prev_action)

        self._step_count += 1
        self._update_pred_error_stats(obs_t, pred_state, pred_std)
        gate = self._compute_adaptive_gate()
        self._last_gate = gate

        if noise_level_hint is None:
            noise_level_hint = len(self.noise_scales) // 2
        nl_idx = torch.tensor([noise_level_hint], device=self.device)

        denoised_sum = torch.zeros_like(obs_t)
        for _ in range(self.denoise_repeat):
            denoised_sum += self.denoiser(obs_t, pred_state, nl_idx)
        denoised = denoised_sum / self.denoise_repeat

        noise_scale = self.noise_scales[noise_level_hint]
        w_base = min(0.8, noise_scale / 0.15)
        w = w_base * gate

        output = (1.0 - w) * obs_t + w * denoised
        return output.cpu().numpy().flatten()

    @torch.no_grad()
    def purify_batch(self, obs, prev_states, prev_actions,
                     noise_level_hint=None):
        """Vectorised counterpart of :meth:`purify` (no DAAP gate)."""
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
        prev_s = torch.tensor(prev_states, dtype=torch.float32,
                              device=self.device)
        prev_a = torch.tensor(prev_actions, dtype=torch.float32,
                              device=self.device)
        pred_state, _ = self.dynamics(prev_s, prev_a)

        if noise_level_hint is None:
            noise_level_hint = len(self.noise_scales) // 2
        nl_idx = torch.full((obs_t.size(0),), noise_level_hint,
                            dtype=torch.long, device=self.device)

        denoised_sum = torch.zeros_like(obs_t)
        for _ in range(self.denoise_repeat):
            denoised_sum += self.denoiser(obs_t, pred_state, nl_idx)
        return (denoised_sum / self.denoise_repeat).cpu().numpy()

    def update_history(self, denoised_state, action):
        """Store ``(denoised_state, action)`` for the next dynamics prediction."""
        if isinstance(denoised_state, np.ndarray):
            self._prev_state = torch.tensor(
                denoised_state, dtype=torch.float32,
                device=self.device
            ).reshape(1, -1)
        else:
            self._prev_state = denoised_state.reshape(1, -1)

        if isinstance(action, np.ndarray):
            self._prev_action = torch.tensor(
                action, dtype=torch.float32,
                device=self.device
            ).reshape(1, -1)
        else:
            self._prev_action = action.reshape(1, -1)

    def save(self, save_dir):
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.dynamics.state_dict(),
                   os.path.join(save_dir, 'dynamics.pt'))
        torch.save(self.denoiser.state_dict(),
                   os.path.join(save_dir, 'denoiser.pt'))
        config = {
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'noise_scales': self.noise_scales,
            'denoise_repeat': self.denoise_repeat,
            'obs_mean': self.obs_mean.cpu().tolist(),
            'obs_std': self.obs_std.cpu().tolist(),
            'adapt_alpha': self.adapt_alpha,
            'adapt_beta': self.adapt_beta,
            'adapt_min_gate': self.adapt_min_gate,
            'adapt_warmup': self.adapt_warmup,
            'adapt_ens_weight': self.adapt_ens_weight,
            'adapt_threshold': self.adapt_threshold,
            'adapt_sharpness': self.adapt_sharpness,
        }
        with open(os.path.join(save_dir, 'config.json'), 'w') as f:
            json.dump(config, f, indent=2)

    @classmethod
    def load(cls, save_dir, device='cuda',
             adapt_alpha=None, adapt_beta=None,
             adapt_min_gate=None, adapt_warmup=None,
             adapt_ens_weight=None,
             adapt_threshold=None, adapt_sharpness=None):
        """Load a previously trained purifier.

        Any DAAP hyperparameter passed explicitly overrides the value stored
        in ``config.json``; otherwise the persisted defaults are used. This
        keeps purifiers trained before DAAP backwards compatible.
        """
        with open(os.path.join(save_dir, 'config.json'), 'r') as f:
            config = json.load(f)
        purifier = cls(
            state_dim=config['state_dim'],
            action_dim=config['action_dim'],
            noise_scales=config['noise_scales'],
            denoise_repeat=config['denoise_repeat'],
            device=device,
            adapt_alpha=(adapt_alpha if adapt_alpha is not None
                         else config.get('adapt_alpha', 0.85)),
            adapt_beta=(adapt_beta if adapt_beta is not None
                        else config.get('adapt_beta', 2.0)),
            adapt_min_gate=(adapt_min_gate if adapt_min_gate is not None
                            else config.get('adapt_min_gate', 0.01)),
            adapt_warmup=(adapt_warmup if adapt_warmup is not None
                          else config.get('adapt_warmup', 3)),
            adapt_ens_weight=(adapt_ens_weight if adapt_ens_weight is not None
                              else config.get('adapt_ens_weight', 0.3)),
            adapt_threshold=(adapt_threshold if adapt_threshold is not None
                             else config.get('adapt_threshold', 0.5)),
            adapt_sharpness=(adapt_sharpness if adapt_sharpness is not None
                             else config.get('adapt_sharpness', 15.0)),
        )
        purifier.dynamics.load_state_dict(
            torch.load(os.path.join(save_dir, 'dynamics.pt'),
                       map_location=device))
        purifier.denoiser.load_state_dict(
            torch.load(os.path.join(save_dir, 'denoiser.pt'),
                       map_location=device))
        purifier.set_obs_stats(config['obs_mean'], config['obs_std'])
        return purifier


class PurifiedPolicy:
    """Wrap a base policy so each call goes through the purifier first.

    The wrapper exposes ``select_action`` and ``predict``, mirroring the
    interface used by RFQI/FQI throughout this codebase, so it can be passed
    transparently to existing evaluation code.
    """

    def __init__(self, policy, purifier, noise_level_hint=None):
        self.policy = policy
        self.purifier = purifier
        self.noise_level_hint = noise_level_hint
        self._last_action = None

    def select_action(self, state):
        denoised = self.purifier.purify(state, self.noise_level_hint)
        action = self.policy.select_action(denoised)
        self.purifier.update_history(denoised, action)
        self._last_action = action
        return action

    def predict(self, state):
        denoised = self.purifier.purify(state, self.noise_level_hint)
        action = self.policy.predict(denoised)
        action_for_hist = np.array(action) if np.isscalar(action) else action
        self.purifier.update_history(denoised, action_for_hist)
        return action

    def reset(self):
        self.purifier.reset()
        self._last_action = None
