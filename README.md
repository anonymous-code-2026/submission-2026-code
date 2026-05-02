# PSRFQI: Purified Smoothed Robust Fitted Q-Iteration

PSRFQI augments **Robust Fitted Q-Iteration** (RFQI) with three components
that together defend an offline-trained policy against both *state-observation
attacks* (test-time observation perturbations) and *environment-parameter
shifts* (transition-kernel perturbations) at the same time:

1. **Conservative smoothness regularisation**  is added to RFQI's
   actor and critic losses to flatten the Q-function and the policy around
   states seen in the offline data. This is the SRFQI training-time defence.
2. **An adversarial-aware state purifier** (a forward-dynamics ensemble + a
   conditional denoiser) is trained on the same offline data and used at
   test time to recover clean observations before they reach the policy.
3. **DAAP** (*Dynamics-Aware Adaptive Purification*) is a lightweight
   test-time mechanism that monitors the temporal consistency of the
   dynamics-prediction error to gate the purifier on (under random
   observation noise) or off (under systematic environment shift),
   automatically, with no human switch.

The same DAAP mechanism is used for both threat models: the gate detects
the threat type online, so no manual mode switching is required at
evaluation time.

The framework is a strict super-set of RFQI; if you set
`policy_smooth_reg = q_smooth_reg = 0` and omit `--purifier_path` it
reduces exactly to the original RFQI training and evaluation pipeline.

## Repository layout

| File | Role |
|------|------|
| `rfqi.py` | RFQI core (actor, critic, VAE, eta optimisation) **+** RORL smoothness losses. |
| `train_rfqi.py` | Train RFQI/SRFQI from offline data. |
| `eval_rfqi.py` | Evaluate on perturbed environments, with optional purifier wrapping. |
| `fqi.py` / `train_fqi.py` / `eval_fqi.py` | Vanilla FQI baseline (PQL_BCQ). |
| `state_purifier.py` | `EnsembleDynamics`, `StateDenoiser`, `StatePurifier` (with DAAP), `PurifiedPolicy`. |
| `train_state_purifier.py` | Adversarial-aware purifier training (Phase 1 + Phase 2). |
| `state_attacker.py` | Five-mode test-time attacker + per-environment obs statistics. |
| `run_attack_experiments.py` | Five-attack robustness sweep, with optional DAAP purifier. |
| `data_container.py`, `generate_offline_data.py`, `load_d4rl_data.py` | Offline data utilities. |
| `perturbed_env/` | Cart-Pole / Hopper / Half-Cheetah / Walker2d environments with reset-time parameter perturbations. |
| `scripts/` | Shell scripts reproducing data generation and the standard RFQI training runs. |

## 1. Setup

```bash
pip install -r requirements.txt
```

After installing MuJoCo and D4RL, register the four perturbed environments
inside your `gym/envs/__init__.py` (placing the corresponding files under
`gym/envs/classic_control/` for CartPole and `gym/envs/mujoco/` for the
MuJoCo environments):

```python
register(
    id="CartPolePerturbed-v0",
    entry_point="gym.envs.classic_control.cartpole_perturbed:CartPolePerturbedEnv",
    max_episode_steps=200,
    reward_threshold=195.0,
)
register(
    id="HopperPerturbed-v3",
    entry_point="gym.envs.mujoco.hopper_perturbed:HopperPerturbedEnv",
    max_episode_steps=1000,
    reward_threshold=3800.0,
)
register(
    id="HalfCheetahPerturbed-v3",
    entry_point="gym.envs.mujoco.half_cheetah_perturbed:HalfCheetahPerturbedEnv",
    max_episode_steps=1000,
    reward_threshold=4800.0,
)
register(
    id="Walker2dPerturbed-v3",
    entry_point="gym.envs.mujoco.walker2d_perturbed:Walker2dPerturbedEnv",
    max_episode_steps=1000,
    reward_threshold=4800.0,
)
```

Verify the registration:

```python
import gym
gym.make("HopperPerturbed-v3")
gym.make("Walker2dPerturbed-v3")
```

## 2. Generate offline data

The anonymous release does not include the `models/` directory. For the
CartPole and mixed MuJoCo data-generation commands below,
`generate_offline_data.py` expects a Stable-Baselines3 behavior policy under
`./models/` with the corresponding prefix:

| Dataset | Expected behavior-policy prefix |
|---------|---------------------------------|
| CartPole-v0 | `models/ppo_CartPole-v0` |
| mixed-Hopper-v3 | `models/sac_mixed_Hopper-v3` |
| mixed-Walker2d-v3 | `models/sac_mixed_Walker2d-v3` |

These behavior policies are used only to generate the offline datasets and
are not part of the proposed PSRFQI algorithm. They can be regenerated with
standard PPO/SAC training or replaced by equivalent behavior-policy
checkpoints before running the data-generation script. Generated offline
datasets are written to `offline_data/`, which is also excluded from the
anonymous repository. The D4RL HalfCheetah data are prepared directly by
`load_d4rl_data.py`.

```bash
# CartPole-v0 (epsilon-greedy, eps=0.3)
python generate_offline_data.py --env=CartPole-v0 --gendata_pol=ppo --eps=0.3

# Mixed-Hopper / Mixed-Walker2d-v3 (Appendix E.1 mix)
python generate_offline_data.py --env=Hopper-v3 --gendata_pol=sac --eps=0.3 --mixed=True
python generate_offline_data.py --env=Walker2d-v3 --gendata_pol=sac --eps=0.3 --mixed=True

# D4RL-HalfCheetah-v3 (medium-v2)
python load_d4rl_data.py
```

## 3. Train RFQI / SRFQI policies

First train the corresponding RFQI checkpoints used by the adversarial-aware
purifier; the original RFQI training commands are provided in
`scripts/run_*.sh`. SRFQI then adds conservative smoothness on top of RFQI.
The smoothed-policy commands below match the values used in the paper.

```bash
# Mixed-Hopper-v3 (``scripts/run_hopper.sh``)
python train_rfqi.py --data_eps=0.3 --rho=0.5 --gendata_pol=sac --env=Hopper-v3 \
    --max_trn_steps=500000 --eval_freq=1000 --eval_episodes=10 --device=cuda --batch_size=1000 \
    --actor_lr=3e-4 --critic_lr=8e-4 --adam_eps=1e-6 --adam_lr=1e-3 --mixed=True \
    --policy_smooth_eps=0.05 --policy_smooth_reg=0.1 \
    --q_smooth_eps=0.05 --q_smooth_reg=0.1 --q_smooth_tau=0.2 --num_smooth_samples=20

# Mixed-Walker2d-v3 (``scripts/run_walker2d.sh``)
python train_rfqi.py --env=Walker2d-v3 --mixed=True --data_eps=0.3 --gendata_pol=sac --rho=0.5 \
    --max_trn_steps=500000 --eval_freq=1000 --eval_episodes=10 --device=cuda --batch_size=1000 \
    --actor_lr=3e-4 --critic_lr=8e-4 --adam_eps=1e-6 --adam_lr=1e-3 \
    --policy_smooth_eps=0.05 --policy_smooth_reg=0.1 \
    --q_smooth_eps=0.05 --q_smooth_reg=0.1 --q_smooth_tau=0.2 --num_smooth_samples=20

python train_rfqi.py --env=Walker2d-v3 --mixed=True --data_eps=0.3 --gendata_pol=sac --rho=0.5 \
    --max_trn_steps=250000 --eval_freq=1000 --eval_episodes=10 --device=cuda --batch_size=1000 \
    --actor_lr=3e-4 --critic_lr=8e-4 --adam_eps=1e-6 --adam_lr=1e-3 \
    --policy_smooth_eps=0.07 --policy_smooth_reg=0.5 \
    --q_smooth_eps=0.03 --q_smooth_reg=0.0001 --q_smooth_tau=0.2 --num_smooth_samples=20

# D4RL-HalfCheetah-v3 (``scripts/run_half_cheetah.sh``)
python train_rfqi.py --env=HalfCheetah-v3 \
    --max_trn_steps=500000 --eval_freq=1000 --device=cuda --data_size=1000000 --batch_size=1000 \
    --rho=0.3 --actor_lr=3e-4 --critic_lr=8e-4 --adam_eps=1e-6 --adam_lr=1e-3 --eval_episodes=10 \
    --d4rl=True --d4rl_v2=True \
    --policy_smooth_eps=0.05 --policy_smooth_reg=0.1 \
    --q_smooth_eps=0.05 --q_smooth_reg=0.1 --q_smooth_tau=0.2 --num_smooth_samples=20

# CartPole-v0 (``scripts/run_cartpole.sh``)
python train_rfqi.py --data_eps=0.3 --env=CartPole-v0 \
    --max_trn_steps=20000 --eval_freq=500 --device=cuda \
    --data_size=1000000 --batch_size=100 --rho=0.5 --gendata_pol=ppo \
    --policy_smooth_eps=0.05 --policy_smooth_reg=0.1 \
    --q_smooth_eps=0.05 --q_smooth_reg=0.1 --q_smooth_tau=0.2 --num_smooth_samples=20


```

Setting both `--policy_smooth_reg 0` and `--q_smooth_reg 0` recovers the
original RFQI training run.

## 4. Train the adversarial-aware state purifier

The adversarial-aware purifier needs a *trained* RFQI policy in order to
craft on-the-fly worst-case perturbations. Train the corresponding RFQI
checkpoint first; see `scripts/run_*.sh` for the reference RFQI commands.
`--policy_path` is required for adversarial-aware training and must be
the checkpoint **prefix** only, i.e. the local path before `_actor`,
`_critic`, and `_vae`. The concrete prefix depends on your own training
output, so it is represented below by `POLICY_PREFIX`.

If `--policy_path` is omitted, the script still runs, but the denoiser is
trained with random noise only rather than the 40/30/30 adversarial-aware
noise mix used by PSRFQI.

```bash
POLICY_PREFIX="<checkpoint prefix without _actor/_critic/_vae>"

# CartPole-v0
python train_state_purifier.py --env CartPole-v0 --mixed False \
    --data_eps 0.3 --gendata_pol ppo \
    --policy_path "$POLICY_PREFIX" \
    --phi 0.1 --rho 0.5 --adv_pgd_steps 5 \
    --denoiser_epochs 200 --device cuda --comment _adv_aware

# Mixed-Hopper-v3
python train_state_purifier.py --env Hopper-v3 --mixed True \
    --data_eps 0.3 --gendata_pol sac \
    --policy_path "$POLICY_PREFIX" \
    --phi 0.1 --rho 0.5 --adv_pgd_steps 5 \
    --denoiser_epochs 200 --device cuda --comment _adv_aware

# Mixed-Walker2d-v3 
python train_state_purifier.py --env Walker2d-v3 --mixed True \
    --data_eps 0.3 --gendata_pol sac \
    --policy_path "$POLICY_PREFIX" \
    --phi 0.1 --rho 0.5 --adv_pgd_steps 5 \
    --denoiser_epochs 200 --device cuda --comment _adv_aware

# D4RL HalfCheetah-v3 
python train_state_purifier.py --env HalfCheetah-v3 --d4rl True --d4rl_v2 True \
    --policy_path "$POLICY_PREFIX" \
    --phi 0.1 --rho 0.3 --adv_pgd_steps 5 \
    --denoiser_epochs 200 --device cuda --comment _adv_aware
```

`train_state_purifier.py` saves a purifier directory under `models/`.
In later **PSRFQI** runs, point `--purifier_path` in `eval_rfqi.py` or
`run_attack_experiments.py` to that saved directory so state
perturbations are purified before they reach the policy.

## 5. Evaluate on environment perturbations

`eval_rfqi.py` loads the RFQI policy from `./models/` using the checkpoint
suffix supplied via `--comment`. It also loads the purifier from
`./models/<PURIFIER_DIR>` when `--purifier_path` is a relative path, so do
not prefix purifier directory names with `models/` unless you pass an
absolute path.

`--model_suffix` defaults to an empty string and can be omitted. Only use
it when the checkpoint has an additional suffix that is not already included
in `--comment`.

```bash
# CartPole-v0
CARTPOLE_PURIFIER_DIR="<trained CartPole purifier directory name under models>"
CARTPOLE_POLICY_COMMENT="<comment suffix used by the trained CartPole policy checkpoint>"

python eval_rfqi.py --data_eps 0.3 --gendata_pol ppo --env CartPole-v0 --rho 0.5 \
    --purifier_path "$CARTPOLE_PURIFIER_DIR" \
    --adapt_threshold 0.35 --adapt_sharpness 15.0 --adapt_min_gate 0.01 \
    --adapt_warmup 3 --adapt_ens_weight 0.3 \
    --device cuda --eval_episodes 20 --hard True \
    --comment "$CARTPOLE_POLICY_COMMENT"

# Mixed-Hopper-v3
HOPPER_PURIFIER_DIR="<trained Hopper purifier directory name under models>"
HOPPER_POLICY_COMMENT="<comment suffix used by the trained Hopper policy checkpoint>"

python eval_rfqi.py --env Hopper-v3 --mixed True --rho 0.5 \
    --data_eps 0.3 --gendata_pol sac \
    --purifier_path "$HOPPER_PURIFIER_DIR" \
    --adapt_threshold 0.30 --adapt_sharpness 18.0 --adapt_min_gate 0.01 \
    --adapt_warmup 3 --adapt_ens_weight 0.3 \
    --device cuda --eval_episodes 20 --hard True \
    --comment "$HOPPER_POLICY_COMMENT"

# D4RL-HalfCheetah-v3
HALFCHEETAH_PURIFIER_DIR="<trained HalfCheetah purifier directory name under models>"
HALFCHEETAH_POLICY_COMMENT="<comment suffix used by the trained HalfCheetah policy checkpoint>"

python eval_rfqi.py --env HalfCheetah-v3 --d4rl True --d4rl_v2 True --rho 0.3 \
    --purifier_path "$HALFCHEETAH_PURIFIER_DIR" \
    --adapt_threshold 0.30 --adapt_sharpness 20.0 --adapt_min_gate 0.01 \
    --adapt_warmup 3 --adapt_ens_weight 0.3 \
    --device cuda --eval_episodes 20 --hard True \
    --comment "$HALFCHEETAH_POLICY_COMMENT"
```

DAAP automatically sets the gate to `~min_gate` once the dynamics-prediction
error becomes systematically biased (the signature of an environment shift),
which keeps the policy operating on the raw observation under environment
perturbations.

## 6. Evaluate on test-time state attacks

`run_attack_experiments.py` sweeps the five attacks
(`random`, `action_diff`, `action_diff_mixed_order`, `min_Q`,
`min_Q_mixed_order`) over 13 perturbation budgets and writes a single
JSON to `attack_results/`.

Unlike `eval_rfqi.py`, this script does not reconstruct the checkpoint
name from `--env`, `--comment`, `--mixed`, or `--d4rl`. Pass the trained
policy checkpoint prefix directly through `--model_path`. The options
`--comment`, `--model_suffix`, and `--hard` are not used here.

```bash
# Mixed-Hopper-v3
HOPPER_POLICY_PREFIX="<trained mixed-Hopper SRFQI checkpoint prefix>"
HOPPER_PURIFIER_DIR="<trained mixed-Hopper purifier directory name under models, or an absolute path>"

python run_attack_experiments.py \
    --env Hopper-v3 --rho 0.5 --eval_episodes 20 --device cuda \
    --model_path "$HOPPER_POLICY_PREFIX" \
    --purifier_path "$HOPPER_PURIFIER_DIR"

# Mixed-Walker2d-v3
WALKER_POLICY_PREFIX="<trained mixed-Walker2d SRFQI checkpoint prefix>"
WALKER_PURIFIER_DIR="<trained mixed-Walker2d purifier directory name under models, or an absolute path>"

python run_attack_experiments.py \
    --env Walker2d-v3 --rho 0.5 --eval_episodes 20 --device cuda \
    --model_path "$WALKER_POLICY_PREFIX" \
    --purifier_path "$WALKER_PURIFIER_DIR"

# D4RL-HalfCheetah-v3
HALFCHEETAH_POLICY_PREFIX="<trained D4RL-HalfCheetah SRFQI checkpoint prefix>"
HALFCHEETAH_PURIFIER_DIR="<trained D4RL-HalfCheetah purifier directory name under models, or an absolute path>"

python run_attack_experiments.py \
    --env HalfCheetah-v3 --rho 0.3 --eval_episodes 20 --device cuda \
    --model_path "$HALFCHEETAH_POLICY_PREFIX" \
    --purifier_path "$HALFCHEETAH_PURIFIER_DIR"
```

For exact reproduction of the paper's mixed-Walker2d-v3 state-attack
curves, use the Walker2d checkpoint matching the attack family in the
SRFQI hyperparameter table: the random/action-diff/action-diff mixed-order
curves use the Walker-specific smoothing setting, while the min-Q/min-Q
mixed-order curves use the shared `0.05/0.1` smoothing setting.

To evaluate the FQI baseline:

```bash
FQI_PREFIX="<trained FQI checkpoint prefix>"

python run_attack_experiments.py --env Hopper-v3 --device cuda \
    --model_path "$FQI_PREFIX" --phi 0.1
```

## 7. PSRFQI hyperparameter cheat-sheet

The defaults in `eval_rfqi.py` and `run_attack_experiments.py` are the
unified DAAP defaults. Section 5 shows the environment-perturbation
evaluation settings used for the three main datasets; if no override is
passed, the following defaults are used:

| Parameter | Default | Role |
|-----------|---------|------|
| `--adapt_alpha` | `0.85` | EMA decay of the prediction error. |
| `--adapt_min_gate` | `0.01` | Lower bound on the adaptive gate. |
| `--adapt_warmup` | `3` | Steps before DAAP starts gating. |
| `--adapt_ens_weight` | `0.3` | Weight of the ensemble-uncertainty signal. |
| `--adapt_threshold` | `0.5` | DSS at which the sigmoid gate is at 0.5. |
| `--adapt_sharpness` | `15.0` | Slope of the sigmoid gate. |

`--adapt_beta` is kept for backward compatibility with checkpoints saved
before the sigmoid-gate revision but no longer affects the gate.

