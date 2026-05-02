"""Run the five RORL-style state-attack evaluations on a trained RFQI/FQI policy.

For each attack mode (``random``, ``action_diff``, ``action_diff_mixed_order``,
``min_Q``, ``min_Q_mixed_order``) the script sweeps 13 perturbation budgets
``epsilon = linspace(0, 0.3, 13)`` and reports the mean and std of the
episodic return over ``--eval_episodes`` rollouts. Results are dumped as a
single JSON file under ``attack_results/``.

When ``--purifier_path`` is given, the loaded policy is wrapped by the DAAP
state purifier from ``state_purifier.py`` before each action selection. The
purifier resets its EMA statistics at every episode boundary, so the
``epsilon = 0`` row provides a clean reference point.

Examples
--------

```bash
# PSRFQI on mixed-Hopper-v3 (DAAP defaults are used)
python run_attack_experiments.py --env Hopper-v3 --eval_episodes 20 --device cuda \
    --model_path models/RFQI_mixed_Hopper-v3_rho0.5_dataeps0.3_datapolsac_policy_smooth_eps0.05_reg0.1_q_smooth_eps0.05_reg0.1_tau0.2_samples20 \
    --purifier_path models/purifier_mixed_Hopper-v3_dataeps0.3_datapolsac_adv_aware

# RFQI baseline (no smoothness, no purifier)
python run_attack_experiments.py --env Hopper-v3 --eval_episodes 20 --device cuda \
    --model_path models/RFQI_Hopper-v3_rho0.5_d4rl

# FQI baseline (vanilla Fitted Q-Iteration)
python run_attack_experiments.py --env Hopper-v3 --eval_episodes 20 --device cuda \
    --model_path models/FQI_Hopper-v3_d4rl --phi 0.1
```
"""

import argparse
import json
import os
import numpy as np
import torch
import gym
from gym import spaces

from rfqi import RFQI
from fqi import PQL_BCQ
from state_attacker import StateAttacker, get_obs_mean_std
from state_purifier import StatePurifier, PurifiedPolicy


def get_action_type(action_space):
    if isinstance(action_space, spaces.Box):
        shape = action_space.shape
        assert len(shape) == 1
        if shape[0] == 1:
            return 'continuous'
        return 'multi_continuous'
    if isinstance(action_space, spaces.Discrete):
        return 'discrete'
    raise NotImplementedError


def load_rfqi_policy(model_path, state_dim, action_dim, min_action, max_action,
                     device, env_action_type, phi, gamma, tau, lmbda, rho):
    """Load a trained RFQI/PSRFQI checkpoint (actor + critic + VAE)."""
    policy = RFQI(state_dim=state_dim, action_dim=action_dim,
                  min_action=min_action, max_action=max_action,
                  device=device, env_action_type=env_action_type,
                  phi=phi, gamma=gamma, tau=tau, lmbda=lmbda, rho=rho)
    policy.actor.load(f"{model_path}_actor", device=device)
    policy.critic.load(f"{model_path}_critic", device=device)
    policy.vae.load(f"{model_path}_vae", device=device)
    return policy


def load_fqi_policy(model_path, state_dim, action_dim, max_state, min_action,
                    max_action, device, phi, gamma, tau, lmbda):
    """Load a trained FQI (PQL_BCQ) checkpoint (actor + critic + 2 VAEs)."""
    required = [f"{model_path}_actor", f"{model_path}_critic",
                f"{model_path}_action_vae", f"{model_path}_state_vae"]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Missing FQI model files:\n  " + "\n  ".join(missing))

    policy = PQL_BCQ(state_dim=state_dim, action_dim=action_dim,
                     max_state=max_state, min_action=min_action,
                     max_action=max_action, device=device,
                     discount=gamma, tau=tau, lmbda=lmbda, phi=phi,
                     ql_noise=0.15)
    policy.actor.load(f"{model_path}_actor", device=device)
    policy.critic.load(f"{model_path}_critic", device=device)
    policy.vae.load(f"{model_path}_action_vae", device=device)
    policy.vae2.load(f"{model_path}_state_vae", device=device)
    return policy


def evaluate_with_attack(policy, env_name, attacker, eval_episodes,
                         purifier=None, noise_level_hint=None):
    """Roll out ``eval_episodes`` episodes with the given attacker.

    The ``policy`` argument may be the bare RFQI/FQI policy or an instance of
    ``PurifiedPolicy``. When a purifier is provided it is reset at the start
    of each episode; the wrapper is responsible for calling
    ``purifier.update_history`` after every step.
    """
    env = gym.make(env_name)
    env_action_type = get_action_type(env.action_space)

    rewards = []
    for _ in range(eval_episodes):
        reset_result = env.reset(seed=np.random.randint(100000))
        state = reset_result[0] if isinstance(reset_result, tuple) else reset_result
        if purifier is not None:
            purifier.reset()

        done = False
        ep_reward = 0.0
        while not done:
            attacked = attacker.attack(np.array(state)).flatten() \
                if attacker is not None else state

            if purifier is not None:
                purified = purifier.purify(np.array(attacked), noise_level_hint)
            else:
                purified = attacked

            action = policy.select_action(np.array(purified))
            if env_action_type == 'discrete':
                action = np.rint(action[0]).astype(int)
            elif env_action_type == 'continuous':
                action = action[0]

            if purifier is not None:
                act_for_hist = (np.array([action]) if np.isscalar(action)
                                else action)
                purifier.update_history(purified, act_for_hist)

            step = env.step(action)
            if len(step) == 4:
                next_state, reward, done, _ = step
            else:
                next_state, reward, terminated, truncated, _ = step
                done = terminated or truncated
            ep_reward += reward
            state = next_state
        rewards.append(ep_reward)

    env.close()
    return float(np.mean(rewards)), float(np.std(rewards)), rewards


def run_experiments(args):
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'

    env = gym.make(args.env)
    env_action_type = get_action_type(env.action_space)
    if isinstance(env.observation_space, spaces.Discrete):
        state_dim = 1
        max_state = env.observation_space.n - 1
    else:
        state_dim = env.observation_space.shape[0]
        max_state = np.inf

    if env_action_type == 'continuous':
        action_dim = 1
        max_action = env.action_space.high
        min_action = env.action_space.low
    elif env_action_type == 'discrete':
        action_dim = 1
        max_action = env.action_space.n - 1
        min_action = 0
    elif env_action_type == 'multi_continuous':
        action_dim = env.action_space.shape[0]
        max_action = env.action_space.high
        min_action = env.action_space.low
    else:
        raise NotImplementedError
    env.close()

    is_rfqi = 'RFQI' in args.model_path.upper()
    is_fqi = (not is_rfqi) and ('FQI' in args.model_path.upper())

    print(f"\n{'=' * 60}")
    print(f"Loading policy from: {args.model_path}")
    if is_rfqi:
        print("Detected RFQI model")
        policy = load_rfqi_policy(
            args.model_path, state_dim, action_dim,
            min_action, max_action, device, env_action_type,
            phi=args.phi, gamma=args.gamma, tau=args.tau,
            lmbda=args.lmbda, rho=args.rho)
    elif is_fqi:
        print("Detected FQI (PQL_BCQ) model")
        policy = load_fqi_policy(
            args.model_path, state_dim, action_dim, max_state,
            min_action, max_action, device,
            phi=args.phi, gamma=args.gamma, tau=args.tau, lmbda=args.lmbda)
    else:
        raise ValueError(
            f"Cannot infer model type from path: {args.model_path}\n"
            "Path must contain either 'RFQI' or 'FQI'.")

    purifier = None
    if args.purifier_path is not None:
        purifier_dir = (args.purifier_path if os.path.isabs(args.purifier_path)
                        else args.purifier_path)
        if not os.path.isdir(purifier_dir):
            purifier_dir = os.path.join('models',
                                        os.path.basename(args.purifier_path))
        print(f"\nLoading StatePurifier from: {purifier_dir}")
        purifier = StatePurifier.load(
            purifier_dir, device=device,
            adapt_alpha=args.adapt_alpha,
            adapt_beta=args.adapt_beta,
            adapt_min_gate=args.adapt_min_gate,
            adapt_warmup=args.adapt_warmup,
            adapt_ens_weight=args.adapt_ens_weight,
            adapt_threshold=args.adapt_threshold,
            adapt_sharpness=args.adapt_sharpness,
        )
        print(f"  StatePurifier loaded (denoise_repeat={purifier.denoise_repeat})")
        print(f"  DAAP: alpha={purifier.adapt_alpha},"
              f" beta={purifier.adapt_beta},"
              f" min_gate={purifier.adapt_min_gate},"
              f" warmup={purifier.adapt_warmup},"
              f" ens_weight={purifier.adapt_ens_weight},"
              f" threshold={purifier.adapt_threshold},"
              f" sharpness={purifier.adapt_sharpness}")

    try:
        _, obs_std = get_obs_mean_std(args.env)
    except KeyError:
        print(f"No obs stats for {args.env}, using ones.")
        obs_std = np.ones(state_dim, dtype=np.float32)

    epsilon_values = np.linspace(0.0, 0.3, 13)
    print(f"Epsilon values: {epsilon_values}")

    attack_modes = ['random', 'action_diff', 'action_diff_mixed_order',
                    'min_Q', 'min_Q_mixed_order']

    results = {
        'env': args.env,
        'model_path': args.model_path,
        'eval_episodes': args.eval_episodes,
        'epsilon_values': epsilon_values.tolist(),
        'purifier_path': args.purifier_path,
        'attacks': {},
    }

    for attack_mode in attack_modes:
        print(f"\n{'=' * 60}")
        print(f"Running {attack_mode} attack...")
        if purifier is not None:
            print("  [State Purifier ENABLED]")
        print('=' * 60)

        means, stds = [], []
        for eps in epsilon_values:
            print(f"  epsilon = {eps:.3f}...", end=' ', flush=True)

            if eps == 0.0:
                attacker = None
            else:
                attacker = StateAttacker(
                    policy=policy, eps=eps, obs_dim=state_dim,
                    action_dim=action_dim, device=device, obs_std=obs_std,
                    attack_mode=attack_mode, num_samples=args.num_samples,
                    env_action_type=env_action_type)

            active_purifier = purifier if (purifier is not None and eps > 0) else None
            noise_level_hint = None
            if active_purifier is not None:
                noise_level_hint = min(
                    range(len(purifier.noise_scales)),
                    key=lambda i: abs(purifier.noise_scales[i] - eps))

            mean_r, std_r, _ = evaluate_with_attack(
                policy, args.env, attacker, args.eval_episodes,
                purifier=active_purifier, noise_level_hint=noise_level_hint)

            means.append(mean_r)
            stds.append(std_r)
            print(f"reward: {mean_r:.2f} +/- {std_r:.2f}")

        results['attacks'][attack_mode] = {'means': means, 'stds': stds}

    results_dir = 'attack_results'
    os.makedirs(results_dir, exist_ok=True)
    safe_name = os.path.basename(args.model_path).replace('-', '_').replace('.', '_')

    purifier_tag = ''
    if args.purifier_path is not None:
        purifier_tag = (f'_PURIFIED_DAAP_a{args.adapt_alpha}'
                        f'_b{args.adapt_beta}_g{args.adapt_min_gate}'
                        f'_th{args.adapt_threshold}_sh{args.adapt_sharpness}')

    seed_tag = '' if args.seed == 123 else f'_seed{args.seed}'
    output_file = os.path.join(
        results_dir, f'attack_results_{safe_name}{purifier_tag}{seed_tag}.json')

    results['seed'] = args.seed
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_file}")
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Run the five RORL-style state-attack evaluations on a '
                    'trained RFQI/FQI/PSRFQI policy.')
    parser.add_argument('--env', type=str, default='Hopper-v3',
                        help='Environment name (CartPole-v0, Hopper-v3, '
                             'HalfCheetah-v3, Walker2d-v3).')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path prefix to the trained model files (without '
                             'the _actor/_critic/_vae suffix).')
    parser.add_argument('--eval_episodes', type=int, default=20)
    parser.add_argument('--num_samples', type=int, default=50,
                        help='Random samples used by zero-order attacks.')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=123)

    parser.add_argument('--phi', type=float, default=0.1,
                        help='Actor perturbation range (must match training).')
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--rho', type=float, default=0.5,
                        help='Robust uncertainty radius (RFQI only).')
    parser.add_argument('--tau', type=float, default=0.005)
    parser.add_argument('--lmbda', type=float, default=0.75)

    parser.add_argument('--purifier_path', type=str, default=None,
                        help='Directory of a trained StatePurifier (relative '
                             'to ./models or absolute).')

    parser.add_argument('--adapt_alpha', default=0.85, type=float)
    parser.add_argument('--adapt_beta', default=2.0, type=float)
    parser.add_argument('--adapt_min_gate', default=0.01, type=float)
    parser.add_argument('--adapt_warmup', default=3, type=int)
    parser.add_argument('--adapt_ens_weight', default=0.3, type=float)
    parser.add_argument('--adapt_threshold', default=0.5, type=float)
    parser.add_argument('--adapt_sharpness', default=15.0, type=float)

    args = parser.parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    run_experiments(args)
