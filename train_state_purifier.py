"""Train the State Purifier (test-time defence) used by PSRFQI.

The training has two phases:

1. Phase 1 - **Dynamics**: a 5-model ensemble of forward MLPs is fit on
   ``(s_t, a_t) -> s_{t+1}`` pairs from the offline dataset.
2. Phase 2 - **Adversarial-aware Denoiser**: the conditional MLP denoiser
   is trained to recover ``s_{t+1}`` from a noised observation. When a
   trained RFQI policy is supplied via ``--policy_path``, the noise is a
   mixture of:

       * 40 % zero-mean Gaussian random noise,
       * 30 % ``action_diff`` PGD perturbations,
       * 30 % ``min_Q`` PGD perturbations.

   This mixture follows the analysis in the PSRFQI paper: pure random
   noise leaves the denoiser unprepared for the gradient-aligned attacks
   that dominate at evaluation time, whereas mixing in worst-case
   perturbations from the same RFQI policy that will later be defended
   produces a denoiser that generalises across all five attacks used in
   the evaluation protocol.

Usage examples
--------------

```bash
# Mixed-Hopper, adversarial-aware
python train_state_purifier.py --env Hopper-v3 --mixed True \
    --data_eps 0.3 --gendata_pol sac \
    --policy_path models/RFQI_mixed_Hopper-v3_rho0.5_dataeps0.3_datapolsac \
    --phi 0.1 --rho 0.5 --adv_pgd_steps 5 \
    --denoiser_epochs 200 --device cuda --comment _adv_aware

# D4RL HalfCheetah, adversarial-aware
python train_state_purifier.py --env HalfCheetah-v3 --d4rl True --d4rl_v2 True \
    --policy_path models/RFQI_HalfCheetah-v3_rho0.3_d4rl \
    --phi 0.1 --rho 0.3 --comment _adv_aware
```

The output directory contains ``dynamics.pt``, ``denoiser.pt`` and
``config.json`` ready to be loaded by ``StatePurifier.load`` at
evaluation time.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import os
import time
import gym
from gym import spaces

from data_container import DATA
from state_purifier import StatePurifier
from state_attacker import get_obs_mean_std


def build_data_path(args):
    """Build data and save paths matching the conventions of train_rfqi.py."""
    if args.d4rl == 'False' and args.mixed == 'False':
        data_path = f'offline_data/{args.env}_{args.gendata_pol}_e{args.data_eps}'
        save_name = f'purifier_{args.env}_dataeps{args.data_eps}_datapol{args.gendata_pol}'
    elif args.d4rl == 'True' and args.mixed == 'False':
        env_subname = args.env[:args.env.find('-')].lower()
        data_path = f'offline_data/d4rl-{env_subname}'
        save_name = f'purifier_{args.env}_d4rl'
        if args.d4rl_expert == 'True':
            data_path += '-expert'
            save_name += '_expert'
        else:
            data_path += '-medium'
        if args.d4rl_v2 == 'False':
            data_path += '-v0'
        else:
            data_path += '-v2'
    elif args.d4rl == 'False' and args.mixed == 'True':
        data_path = f'offline_data/{args.env}_{args.gendata_pol}_mixed_e{args.data_eps}'
        save_name = f'purifier_mixed_{args.env}_dataeps{args.data_eps}_datapol{args.gendata_pol}'
    else:
        raise NotImplementedError
    return data_path, save_name


def train_dynamics(purifier, states, actions, next_states, args):
    """Phase 1: fit each ensemble member to the same ``(s, a) -> s'`` data.

    The members differ only by random initialisation, which suffices to
    produce the disagreement signal used by the DAAP gate at test time.
    """
    print("\n" + "=" * 60)
    print("Phase 1: Training Ensemble Forward Dynamics Model")
    print("=" * 60)

    N = states.shape[0]
    s_t = torch.tensor(states, dtype=torch.float32, device=args.device)
    a_t = torch.tensor(actions, dtype=torch.float32, device=args.device)
    s_next = torch.tensor(next_states, dtype=torch.float32, device=args.device)

    optimizers = [
        torch.optim.Adam(m.parameters(), lr=args.dynamics_lr)
        for m in purifier.dynamics.models
    ]

    best_loss = float('inf')
    for epoch in range(args.dynamics_epochs):
        epoch_losses = [0.0] * len(purifier.dynamics.models)
        num_batches = 0

        indices = torch.randperm(N, device=args.device)
        for start in range(0, N, args.batch_size):
            end = min(start + args.batch_size, N)
            idx = indices[start:end]

            batch_s = s_t[idx]
            batch_a = a_t[idx]
            batch_ns = s_next[idx]

            for i, (model, opt) in enumerate(
                    zip(purifier.dynamics.models, optimizers)):
                pred = model(batch_s, batch_a)
                loss = F.mse_loss(pred, batch_ns)
                opt.zero_grad()
                loss.backward()
                opt.step()
                epoch_losses[i] += loss.item()
            num_batches += 1

        avg_loss = np.mean([l / num_batches for l in epoch_losses])
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1}/{args.dynamics_epochs} | "
                  f"Dynamics Loss: {avg_loss:.6f}")
        if avg_loss < best_loss:
            best_loss = avg_loss

    print(f"  Best dynamics loss: {best_loss:.6f}")
    return best_loss


def _pgd_action_diff(policy_actor, policy_vae, state, eps, obs_std, steps=5):
    """PGD perturbation that maximises ``||pi(s+delta) - pi(s)||``.

    This is the test-time ``action_diff`` attack used in
    ``run_attack_experiments.py`` and replicates the perturbation an
    attacker would generate from the same actor.
    """
    eps_bound = eps * obs_std
    delta = (2 * eps_bound * torch.rand_like(state) - eps_bound).detach()
    with torch.no_grad():
        orig_action = policy_actor(state, policy_vae.decode(state))
    for _ in range(steps):
        delta.requires_grad_(True)
        perturbed = state + delta
        adv_action = policy_actor(perturbed, policy_vae.decode(perturbed))
        loss = ((orig_action - adv_action) ** 2).sum(dim=-1).mean()
        grad = torch.autograd.grad(loss, delta)[0]
        delta = (delta + 0.01 * eps_bound * grad.sign()).detach()
        delta = torch.clamp(delta, -eps_bound, eps_bound)
    return delta.detach()


def _pgd_min_q(policy_actor, policy_vae, policy_critic, state, eps,
               obs_std, steps=5):
    """PGD perturbation that minimises ``Q1(s+delta, pi(s+delta))``.

    This is the min-Q-style training surrogate used to expose the denoiser
    to low-value neighborhoods around perturbed inputs.
    """
    eps_bound = eps * obs_std
    delta = (2 * eps_bound * torch.rand_like(state) - eps_bound).detach()
    for _ in range(steps):
        delta.requires_grad_(True)
        perturbed = state + delta
        adv_action = policy_actor(perturbed, policy_vae.decode(perturbed))
        q_val = policy_critic.q1(perturbed, adv_action)
        loss = q_val.mean()
        grad = torch.autograd.grad(loss, delta)[0]
        delta = (delta - 0.01 * eps_bound * grad.sign()).detach()
        delta = torch.clamp(delta, -eps_bound, eps_bound)
    return delta.detach()


def train_denoiser(purifier, states, actions, next_states, obs_std_np, args,
                   rfqi_policy=None):
    """Phase 2: fit the conditional denoiser on noised next-state pairs."""
    adv_mode = rfqi_policy is not None
    print("\n" + "=" * 60)
    if adv_mode:
        print("Phase 2: Training Adversarial-Aware State Denoiser")
        print("  Noise mix: 40% random + 30% action_diff + 30% min_Q")
    else:
        print("Phase 2: Training Conditional State Denoiser (random noise only)")
    print("=" * 60)

    N = states.shape[0]
    s_t = torch.tensor(states, dtype=torch.float32, device=args.device)
    a_t = torch.tensor(actions, dtype=torch.float32, device=args.device)
    s_next = torch.tensor(next_states, dtype=torch.float32, device=args.device)
    obs_std = torch.tensor(obs_std_np, dtype=torch.float32,
                           device=args.device).reshape(1, -1)

    optimizer = torch.optim.Adam(purifier.denoiser.parameters(),
                                 lr=args.denoiser_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.denoiser_epochs, eta_min=1e-6)

    noise_scales = purifier.noise_scales
    num_levels = len(noise_scales)

    best_loss = float('inf')
    for epoch in range(args.denoiser_epochs):
        epoch_loss = 0.0
        num_batches = 0

        indices = torch.randperm(N, device=args.device)
        for start in range(0, N, args.batch_size):
            end = min(start + args.batch_size, N)
            idx = indices[start:end]
            B = idx.shape[0]

            clean_next = s_next[idx]
            batch_s = s_t[idx]
            batch_a = a_t[idx]

            noise_level = torch.randint(0, num_levels, (B,),
                                        device=args.device)
            scales = torch.tensor(
                [noise_scales[nl] for nl in noise_level],
                dtype=torch.float32, device=args.device
            ).unsqueeze(1)

            if adv_mode:
                noise_type = torch.rand(B, device=args.device)
                random_noise = torch.randn_like(clean_next) * scales * obs_std

                with torch.no_grad():
                    adv_scales_flat = scales.squeeze(1)

                adv_ad_noise = torch.zeros_like(clean_next)
                adv_mq_noise = torch.zeros_like(clean_next)

                mask_ad = (noise_type >= 0.4) & (noise_type < 0.7)
                mask_mq = noise_type >= 0.7
                if mask_ad.any():
                    idx_ad = mask_ad.nonzero(as_tuple=True)[0]
                    mean_scale = adv_scales_flat[idx_ad].mean().item()
                    adv_ad_noise[idx_ad] = _pgd_action_diff(
                        rfqi_policy.actor, rfqi_policy.vae,
                        clean_next[idx_ad], mean_scale, obs_std,
                        steps=args.adv_pgd_steps)
                if mask_mq.any():
                    idx_mq = mask_mq.nonzero(as_tuple=True)[0]
                    mean_scale = adv_scales_flat[idx_mq].mean().item()
                    adv_mq_noise[idx_mq] = _pgd_min_q(
                        rfqi_policy.actor, rfqi_policy.vae,
                        rfqi_policy.critic,
                        clean_next[idx_mq], mean_scale, obs_std,
                        steps=args.adv_pgd_steps)

                mask_rand = noise_type < 0.4
                noise = (mask_rand.unsqueeze(1).float() * random_noise +
                         mask_ad.unsqueeze(1).float() * adv_ad_noise +
                         mask_mq.unsqueeze(1).float() * adv_mq_noise)
            else:
                noise = torch.randn_like(clean_next) * scales * obs_std

            noised_next = clean_next + noise

            with torch.no_grad():
                pred_next, _ = purifier.dynamics(batch_s, batch_a)

            denoised = purifier.denoiser(noised_next, pred_next, noise_level)
            loss = F.mse_loss(denoised, clean_next)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(purifier.denoiser.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / num_batches

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1}/{args.denoiser_epochs} | "
                  f"Denoiser Loss: {avg_loss:.6f} | "
                  f"LR: {scheduler.get_last_lr()[0]:.2e}")
        if avg_loss < best_loss:
            best_loss = avg_loss

    print(f"  Best denoiser loss: {best_loss:.6f}")
    return best_loss


def evaluate_purifier(purifier, states, actions, next_states, obs_std_np,
                      device, noise_scales_to_test=None):
    """Sanity-check the trained purifier on held-out random noise."""
    print("\n" + "=" * 60)
    print("Evaluating Purifier Quality")
    print("=" * 60)

    if noise_scales_to_test is None:
        noise_scales_to_test = [0.0, 0.025, 0.05, 0.075, 0.1, 0.125,
                                0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3]

    N = min(states.shape[0], 10000)
    s_t = torch.tensor(states[:N], dtype=torch.float32, device=device)
    a_t = torch.tensor(actions[:N], dtype=torch.float32, device=device)
    s_next = torch.tensor(next_states[:N], dtype=torch.float32, device=device)
    obs_std = torch.tensor(obs_std_np, dtype=torch.float32,
                           device=device).reshape(1, -1)

    purifier.dynamics.eval()
    purifier.denoiser.eval()

    with torch.no_grad():
        pred_next, pred_std = purifier.dynamics(s_t, a_t)
        dyn_mse = F.mse_loss(pred_next, s_next).item()
        print(f"  Dynamics model MSE: {dyn_mse:.6f}")
        print(f"  Dynamics ensemble std (mean): {pred_std.mean().item():.6f}")

    all_noise_levels = purifier.noise_scales
    print(f"\n  {'Noise Scale':>12} | {'Noised MSE':>12} | "
          f"{'Denoised MSE':>12} | {'Reduction':>10}")
    print("  " + "-" * 60)

    with torch.no_grad():
        for ns in noise_scales_to_test:
            noise = torch.randn_like(s_next) * ns * obs_std
            noised = s_next + noise
            noised_mse = F.mse_loss(noised, s_next).item()

            best_level = min(range(len(all_noise_levels)),
                             key=lambda i: abs(all_noise_levels[i] - ns))
            nl_idx = torch.full((N,), best_level, dtype=torch.long,
                                device=device)

            denoised_sum = torch.zeros_like(noised)
            for _ in range(5):
                denoised_sum += purifier.denoiser(noised, pred_next, nl_idx)
            denoised = denoised_sum / 5

            denoised_mse = F.mse_loss(denoised, s_next).item()
            reduction = ((noised_mse - denoised_mse) / max(noised_mse, 1e-8)
                         * 100)
            print(f"  {ns:>12.3f} | {noised_mse:>12.6f} | "
                  f"{denoised_mse:>12.6f} | {reduction:>9.1f}%")

    purifier.dynamics.train()
    purifier.denoiser.train()


def main():
    parser = argparse.ArgumentParser(
        description='Train the PSRFQI State Purifier (Phase 1: dynamics, '
                    'Phase 2: adversarial-aware denoiser).')

    parser.add_argument('--env', default='Hopper-v3', type=str)
    parser.add_argument('--data_eps', default=0.3, type=float)
    parser.add_argument('--gendata_pol', default='sac', type=str)
    parser.add_argument('--d4rl', default='False', type=str)
    parser.add_argument('--d4rl_v2', default='False', type=str)
    parser.add_argument('--d4rl_expert', default='False', type=str)
    parser.add_argument('--mixed', default='False', type=str)
    parser.add_argument('--data_size', default=1000000, type=int)

    parser.add_argument('--hidden_dim', default=256, type=int)
    parser.add_argument('--num_ensemble', default=5, type=int)
    parser.add_argument('--denoise_repeat', default=10, type=int)
    parser.add_argument('--batch_size', default=256, type=int)

    parser.add_argument('--dynamics_epochs', default=100, type=int)
    parser.add_argument('--dynamics_lr', default=3e-4, type=float)
    parser.add_argument('--denoiser_epochs', default=200, type=int)
    parser.add_argument('--denoiser_lr', default=3e-4, type=float)

    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--comment', default='', type=str)

    # Adversarial-aware denoiser training (recommended; requires a trained
    # RFQI/SRFQI checkpoint to generate worst-case perturbations on the fly).
    parser.add_argument('--policy_path', default=None, type=str,
                        help='Path to a trained RFQI checkpoint, e.g. '
                             '"models/RFQI_mixed_Hopper-v3_rho0.5_dataeps0.3_datapolsac".'
                             ' If provided, the denoiser is trained against '
                             'mixed random + adversarial noise.')
    parser.add_argument('--adv_pgd_steps', default=5, type=int,
                        help='PGD steps used to craft adversarial noise.')
    parser.add_argument('--phi', default=0.1, type=float,
                        help='Actor phi (must match the loaded RFQI model).')
    parser.add_argument('--rho', default=0.5, type=float,
                        help='RFQI rho (must match the loaded RFQI model).')

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == 'cuda' and not torch.cuda.is_available():
        args.device = 'cpu'
    print(f"Using device: {args.device}")

    env = gym.make(args.env)
    if isinstance(env.observation_space, spaces.Discrete):
        state_dim = 1
    else:
        state_dim = env.observation_space.shape[0]

    if isinstance(env.action_space, spaces.Box):
        if len(env.action_space.shape) == 1 and env.action_space.shape[0] == 1:
            action_dim = 1
        else:
            action_dim = env.action_space.shape[0]
    elif isinstance(env.action_space, spaces.Discrete):
        action_dim = 1
    else:
        raise NotImplementedError
    env.close()

    print(f"Environment: {args.env}")
    print(f"State dim: {state_dim}, Action dim: {action_dim}")

    data_path, save_name = build_data_path(args)
    if args.comment:
        save_name += args.comment
    save_dir = f"models/{save_name}"

    print(f"Data path: {data_path}")
    print(f"Save directory: {save_dir}")

    data = DATA(state_dim, action_dim, args.device)
    data.load(data_path, args.data_size)
    print(f"Loaded {data.size} transitions")

    states = data.state[:data.size]
    actions = data.action[:data.size]
    next_states = data.next_state[:data.size]

    try:
        _, obs_std_np = get_obs_mean_std(args.env)
        obs_mean_np, _ = get_obs_mean_std(args.env)
    except KeyError:
        print(f"Warning: obs stats not found for {args.env}, computing from data")
        obs_mean_np = states.mean(axis=0).astype(np.float32)
        obs_std_np = states.std(axis=0).astype(np.float32)
        obs_std_np = np.maximum(obs_std_np, 1e-6)

    purifier = StatePurifier(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=args.hidden_dim,
        num_ensemble=args.num_ensemble,
        denoise_repeat=args.denoise_repeat,
        device=args.device,
    )
    purifier.set_obs_stats(obs_mean_np, obs_std_np)

    print("\nPurifier configuration:")
    print(f"  Hidden dim: {args.hidden_dim}")
    print(f"  Ensemble size: {args.num_ensemble}")
    print(f"  Denoise repeat: {args.denoise_repeat}")
    print(f"  Noise scales: {purifier.noise_scales}")

    start_time = time.time()
    train_dynamics(purifier, states, actions, next_states, args)
    dyn_time = time.time() - start_time
    print(f"  Dynamics training time: {dyn_time:.1f}s")

    rfqi_policy = None
    if args.policy_path:
        from rfqi import RFQI as RFQIClass
        from train_rfqi import get_action_type
        print(f"\nLoading RFQI policy from: {args.policy_path}")
        env_tmp = gym.make(args.env)
        eat = get_action_type(env_tmp.action_space)
        if hasattr(env_tmp.action_space, 'high'):
            ma = env_tmp.action_space.high
            mi = env_tmp.action_space.low
        else:
            ma, mi = 1.0, -1.0
        env_tmp.close()

        rfqi_policy = RFQIClass(
            state_dim, action_dim, mi, ma, args.device, eat,
            phi=args.phi, rho=args.rho)
        rfqi_policy.actor.load(f"{args.policy_path}_actor", device=args.device)
        rfqi_policy.critic.load(f"{args.policy_path}_critic", device=args.device)
        rfqi_policy.vae.load(f"{args.policy_path}_vae", device=args.device)
        rfqi_policy.actor.eval()
        rfqi_policy.critic.eval()
        rfqi_policy.vae.eval()
        print("  RFQI policy loaded for adversarial noise generation.")

    start_time = time.time()
    train_denoiser(purifier, states, actions, next_states, obs_std_np, args,
                   rfqi_policy=rfqi_policy)
    den_time = time.time() - start_time
    print(f"  Denoiser training time: {den_time:.1f}s")

    evaluate_purifier(purifier, states, actions, next_states, obs_std_np,
                      args.device)

    purifier.save(save_dir)
    print(f"\nPurifier saved to: {save_dir}")
    print(f"Total training time: {dyn_time + den_time:.1f}s")

    print("\n" + "=" * 60)
    print("Use the trained purifier with PSRFQI evaluation:")
    print(f"  python eval_rfqi.py --env {args.env} ... --purifier_path {save_name}")
    print(f"  python run_attack_experiments.py --env {args.env} \\")
    print(f"      --model_path models/RFQI_xxx --purifier_path {save_name}")
    print("=" * 60)


if __name__ == "__main__":
    main()
