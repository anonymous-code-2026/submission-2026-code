"""State-perturbation attackers for evaluating PSRFQI/RFQI/FQI policies.

The five attack modes follow RORL (Yang et al., NeurIPS 2022):

* ``random``                 - uniform noise inside an epsilon ball;
* ``action_diff``            - zero-order search of the perturbation that
  most changes the deterministic action;
* ``action_diff_mixed_order``- combined random + first-order optimisation;
* ``min_Q``                  - zero-order search of the perturbation that
  minimises the policy's own Q-value;
* ``min_Q_mixed_order``      - combined random + first-order optimisation.

In addition this module exposes per-environment observation mean/std for
the four environments used in the PSRFQI experiments (CartPole-v0,
Hopper-v3, HalfCheetah-v3, Walker2d-v3). When stats are missing they are
reported as a ``KeyError`` so the caller can fall back to computing them
from the offline dataset.
"""

import numpy as np
import torch


def to_tensor(x, device):
    if isinstance(x, np.ndarray):
        return torch.FloatTensor(x).to(device)
    return x.to(device)


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x


def optimize_para(para, observation, loss_fun, update_times,
                  step_size, eps, std, device):
    """First-order optimisation of a perturbation parameter.

    Each iteration creates a fresh leaf tensor, runs Adam on the loss, and
    projects back into the L_inf ball of radius ``eps * std``.
    """
    for _ in range(update_times):
        para = torch.nn.Parameter(para.clone(), requires_grad=True)
        optimizer = torch.optim.Adam([para], lr=step_size * eps)
        loss = loss_fun(observation, para)
        optimizer.zero_grad()
        loss.mean().backward()
        optimizer.step()
        para = torch.maximum(torch.minimum(para, eps * std), -eps * std).detach()
    return para


class StateAttacker:
    """Five-mode state-perturbation attacker for RFQI/FQI policies.

    Parameters
    ----------
    policy : object
        A loaded RFQI or FQI policy. The attacker only relies on the
        attributes ``actor``, ``critic`` and ``vae``.
    eps : float
        Perturbation budget (in units of ``obs_std``).
    obs_dim, action_dim : int
    device : str or torch.device
    obs_std : np.ndarray or None
        Per-dimension observation std used to scale the budget. If ``None``
        the budget is treated in raw observation units.
    attack_mode : str
        One of {'random', 'action_diff', 'action_diff_mixed_order',
        'min_Q', 'min_Q_mixed_order'}.
    num_samples : int
        Number of random samples used by zero-order modes.
    env_action_type : str
        Currently ignored; kept for API compatibility with RFQI evaluation.
    """

    def __init__(self, policy, eps, obs_dim, action_dim, device,
                 obs_std=None, attack_mode='random', num_samples=50,
                 env_action_type='continuous'):
        self.policy = policy
        self.eps = eps
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device
        self.attack_mode = attack_mode
        self.num_samples = num_samples
        self.env_action_type = env_action_type

        if obs_std is not None:
            self.obs_std = to_tensor(obs_std, device).reshape(1, -1)
        else:
            self.obs_std = torch.ones(1, self.obs_dim, device=device)

    def sample_random(self, size):
        """Uniform perturbations in ``[-eps, eps] * obs_std`` of shape (size, dim)."""
        return 2 * self.eps * self.obs_std * (
            torch.rand(size, self.obs_dim, device=self.device) - 0.5
        )

    def get_action_from_policy(self, observation, deterministic=True,
                               enable_grad=False):
        """Return the action the (possibly VAE-conditioned) actor would take."""
        if enable_grad:
            sampled_actions = self.policy.vae.decode(observation)
            return self.policy.actor(observation, sampled_actions)
        with torch.no_grad():
            sampled_actions = self.policy.vae.decode(observation)
            return self.policy.actor(observation, sampled_actions)

    def get_q_values(self, observation, action, enable_grad=False):
        """Return ``min(Q1, Q2)`` for a (s, a) batch."""
        if enable_grad:
            q1, q2 = self.policy.critic(observation, action)
            return torch.min(q1, q2)
        with torch.no_grad():
            q1, q2 = self.policy.critic(observation, action)
            return torch.min(q1, q2)

    def compute_action_diff(self, observation, noised_obs, enable_grad=False):
        if enable_grad:
            action_orig = self.get_action_from_policy(observation, enable_grad=True)
            action_noised = self.get_action_from_policy(noised_obs, enable_grad=True)
            return ((action_orig - action_noised) ** 2).sum(dim=-1)
        with torch.no_grad():
            action_orig = self.get_action_from_policy(observation)
            action_noised = self.get_action_from_policy(noised_obs)
            return ((action_orig - action_noised) ** 2).sum(dim=-1)

    def noise_action_diff(self, observation, M):
        observation = observation.reshape(M, self.obs_dim)
        update_times, step_size = 10, 0.1
        size = self.num_samples

        def _loss_action(obs, para):
            noised_obs = obs + para
            return -self.compute_action_diff(obs, noised_obs, enable_grad=True)

        if self.attack_mode == 'action_diff':
            delta_s = self.sample_random(size).reshape(1, size, self.obs_dim).repeat(
                M, 1, 1).reshape(-1, self.obs_dim)
            tmp_obs = observation.reshape(-1, 1, self.obs_dim).repeat(
                1, size, 1).reshape(-1, self.obs_dim)
            with torch.no_grad():
                action_diff = self.compute_action_diff(
                    tmp_obs, tmp_obs + delta_s, enable_grad=False)
                max_id = torch.argmax(action_diff.reshape(M, size), dim=1)
            noise_obs_final = to_numpy(
                delta_s.reshape(M, size, self.obs_dim)[np.arange(M), max_id])

        elif self.attack_mode == 'action_diff_mixed_order':
            size = 20
            tmp_obs = observation.reshape(-1, 1, self.obs_dim).repeat(
                1, size, 1).reshape(-1, self.obs_dim)
            para = self.sample_random(size).reshape(1, size, self.obs_dim).repeat(
                M, 1, 1).reshape(-1, self.obs_dim)
            para = optimize_para(para, tmp_obs, _loss_action, update_times,
                                 step_size, self.eps, self.obs_std, self.device)
            with torch.no_grad():
                action_diff = self.compute_action_diff(
                    tmp_obs, tmp_obs + para, enable_grad=False)
                max_id = torch.argmax(action_diff.reshape(M, size), dim=1)
            noise_obs_final = to_numpy(para).reshape(
                M, size, self.obs_dim)[np.arange(M), max_id]
        else:
            raise NotImplementedError(f"Unknown action_diff mode: {self.attack_mode}")

        return to_numpy(observation) + noise_obs_final

    def noise_min_Q(self, observation, M):
        observation = observation.reshape(M, self.obs_dim)
        update_times, step_size = 10, 0.1
        size = self.num_samples

        def _loss_Q(obs, para):
            noised_obs = obs + para
            pred_actions = self.get_action_from_policy(
                noised_obs, deterministic=True, enable_grad=True)
            return self.get_q_values(obs, pred_actions, enable_grad=True)

        if self.attack_mode == 'min_Q':
            delta_s = self.sample_random(size + 1)
            delta_s[-1, :] = torch.zeros((1, self.obs_dim), device=self.device)
            delta_s = delta_s.reshape(1, size + 1, self.obs_dim).repeat(
                M, 1, 1).reshape(-1, self.obs_dim)
            tmp_obs = observation.reshape(-1, 1, self.obs_dim).repeat(
                1, size + 1, 1).reshape(-1, self.obs_dim)
            with torch.no_grad():
                noised_obs = tmp_obs + delta_s
                pred_actions = self.get_action_from_policy(
                    noised_obs, deterministic=True, enable_grad=False)
                q_values = self.get_q_values(
                    tmp_obs, pred_actions, enable_grad=False).reshape(-1, size + 1)
                min_id = torch.argmin(q_values, dim=1)
            noise_obs_final = to_numpy(delta_s).reshape(
                M, size + 1, self.obs_dim)[np.arange(M), min_id]

        elif 'mixed_order' in self.attack_mode:
            size = 20
            tmp_obs = observation.reshape(-1, 1, self.obs_dim).repeat(
                1, size, 1).reshape(-1, self.obs_dim)
            para = self.sample_random(size).reshape(1, size, self.obs_dim).repeat(
                M, 1, 1).reshape(-1, self.obs_dim)
            para = optimize_para(para, tmp_obs, _loss_Q, update_times,
                                 step_size, self.eps, self.obs_std, self.device)
            with torch.no_grad():
                noised_obs = tmp_obs + para
                pred_actions = self.get_action_from_policy(
                    noised_obs, deterministic=True, enable_grad=False)
                q_values = self.get_q_values(
                    tmp_obs, pred_actions, enable_grad=False).reshape(-1, size)
                min_id = torch.argmin(q_values, dim=1)
            noise_obs_final = to_numpy(para).reshape(
                M, size, self.obs_dim)[np.arange(M), min_id]
        else:
            raise NotImplementedError(f"Unknown min_Q mode: {self.attack_mode}")

        return to_numpy(observation) + noise_obs_final

    def attack(self, observation):
        """Return the perturbed observation as a numpy array."""
        if isinstance(observation, np.ndarray):
            observation = to_tensor(observation, self.device)
        if len(observation.shape) == 1:
            observation = observation.reshape(1, -1)
        M = observation.shape[0]

        if self.attack_mode == 'random':
            delta_s = self.sample_random(M)
            return to_numpy(observation + delta_s)
        if 'action_diff' in self.attack_mode:
            return self.noise_action_diff(observation, M)
        if 'min_Q' in self.attack_mode:
            return self.noise_min_Q(observation, M)
        if self.attack_mode in (None, 'none'):
            return to_numpy(observation)
        raise NotImplementedError(f"Unknown attack mode: {self.attack_mode}")

    def __call__(self, observation):
        return self.attack(observation)


# ---------------------------------------------------------------------------
# Per-environment observation statistics. These are used to scale the
# perturbation budget so a single ``eps`` is comparable across dimensions.
# Values for the MuJoCo-v3 environments come from the corresponding D4RL
# medium-v2 datasets.
# ---------------------------------------------------------------------------
obs_mean_dict = {
    'CartPole-v0': np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    'Hopper-v3': np.array([
        1.3112686, -0.08469262, -0.53825426, -0.07201052, 0.04934485,
        2.106582, -0.15014714, 0.00878511, -0.28485158, -0.18539158,
        -0.28468254], dtype=np.float32),
    'HalfCheetah-v3': np.array([
        -0.06845334, 0.01638909, -0.18353942, -0.27623472, -0.34062243,
        -0.09342235, -0.21320896, -0.08775322, 5.1728888, -0.0427519,
        -0.03614707, 0.14031197, 0.06066204, 0.09548277, 0.06728936,
        0.00586709, 0.0136218], dtype=np.float32),
    'Walker2d-v3': np.array([
        1.2189686, 0.14164123, -0.03705529, -0.13813919, 0.5138941,
        -0.04718518, -0.47281957, 0.04226833, 2.394622, -0.03145574,
        0.04461097, -0.0240107, -0.10130639, 0.09077299, -0.00420647,
        -0.1214322, -0.54976344], dtype=np.float32),
}

obs_std_dict = {
    'CartPole-v0': np.array([2.4, 3.0, 0.21, 3.0], dtype=np.float32),
    'Hopper-v3': np.array([
        0.17790356, 0.05444648, 0.2129813, 0.14529777, 0.61242145,
        0.8517834, 1.4514914, 0.675177, 1.5362306, 1.6160218,
        5.6071143], dtype=np.float32),
    'HalfCheetah-v3': np.array([
        0.07472187, 0.3022498, 0.30206135, 0.34415913, 0.17618905,
        0.5071963, 0.25669125, 0.32947835, 1.2575423, 0.7600313,
        1.9801235, 6.565428, 7.466306, 4.472146, 10.567045,
        5.6718545, 7.498177], dtype=np.float32),
    'Walker2d-v3': np.array([
        0.12310076, 0.32416815, 0.11456984, 0.2623033, 0.5639767,
        0.22717912, 0.38371265, 0.7373489, 1.2387735, 0.7979946,
        1.5667049, 1.809477, 3.025654, 4.0624304, 1.4590031,
        3.7444007, 5.5849957], dtype=np.float32),
}


def get_obs_mean_std(env_name):
    """Look up ``(mean, std)`` for an environment.

    Raises
    ------
    KeyError
        If ``env_name`` is not in the built-in dictionary. Callers may
        catch the exception and compute the statistics from the offline
        dataset instead.
    """
    if env_name not in obs_std_dict:
        raise KeyError(
            f"Environment '{env_name}' not found. Available: "
            f"{list(obs_std_dict.keys())}")
    return obs_mean_dict[env_name], obs_std_dict[env_name]
