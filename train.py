"""
train.py — PPO training script for the Unitree A1 quadruped get-up task.

Algorithm: Proximal Policy Optimisation (Schulman et al. 2017)
Library:   Stable-Baselines3 (Raffin et al. 2021)

Why PPO for this task?
-----------------------
- On-policy: collects fresh rollouts each update, stable for locomotion tasks
  where stale data can mislead the value function.
- Clipped surrogate objective prevents destructively large policy updates,
  which is critical when early falls are common.
- Works well with continuous action spaces (joint position targets).
- Widely used in quadruped locomotion papers (ANYmal, MIT Cheetah, Unitree).

Parallelism
-----------
We use DummyVecEnv (sequential) rather than SubprocVecEnv (multiprocessing)
to avoid macOS fork/spawn issues with MuJoCo's OpenGL context. Even
sequentially, multiple envs diversify the rollout buffer (each env has its
own random terrain and domain parameters).

To enable observation/reward normalisation (recommended for locomotion),
we wrap the vec-env with VecNormalize. This standardises the observation
mean and variance online and optionally scales rewards, helping the value
function learn a stable baseline.
"""

import os
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    BaseCallback,
)
from stable_baselines3.common.monitor import Monitor

from config import EnvConfig, TrainConfig
from envs.quadruped_env import QuadrupedStandEnv


# --------------------------------------------------------------------------- #
#  Custom callback: print reward breakdown every N rollouts                    #
# --------------------------------------------------------------------------- #

class RewardLogCallback(BaseCallback):
    """
    Prints a concise per-rollout summary including terrain distribution
    and the height / upright sub-rewards so you can diagnose learning.
    """

    def __init__(self, log_interval: int = 10, verbose: int = 1):
        super().__init__(verbose)
        self.log_interval = log_interval
        self._rollout_count = 0

    def _on_rollout_end(self) -> bool:
        self._rollout_count += 1
        if self._rollout_count % self.log_interval != 0:
            return True

        # ep_rew_mean is logged by SB3 internally; read from logger
        if self.verbose >= 1 and len(self.model.ep_info_buffer) > 0:
            mean_ep_rew = np.mean([ep['r'] for ep in self.model.ep_info_buffer])
            mean_ep_len = np.mean([ep['l'] for ep in self.model.ep_info_buffer])
            total_steps = self.num_timesteps
            print(
                f"  [step {total_steps:>9,}]  "
                f"mean_ep_rew={mean_ep_rew:+.2f}  "
                f"mean_ep_len={mean_ep_len:.0f}"
            )
        return True

    def _on_step(self) -> bool:
        return True


# --------------------------------------------------------------------------- #
#  Main training entry-point                                                   #
# --------------------------------------------------------------------------- #

def train():
    env_cfg   = EnvConfig()
    train_cfg = TrainConfig()

    os.makedirs(train_cfg.log_dir,   exist_ok=True)
    os.makedirs(train_cfg.model_dir, exist_ok=True)

    print("=" * 60)
    print("Unitree A1 — Quadruped Standing Task — PPO Training")
    print("=" * 60)
    print(f"  Observation dim : 46")
    print(f"  Action dim      : 12  (delta joint positions)")
    print(f"  Parallel envs   : {train_cfg.n_envs}  (DummyVecEnv)")
    print(f"  Rollout length  : {train_cfg.n_steps} steps/env")
    print(f"  Total timesteps : {train_cfg.total_timesteps:,}")
    print(f"  Terrain mix     : {dict(zip(env_cfg.terrain_types, env_cfg.terrain_probs))}")
    print("=" * 60)

    # ---- training environments -------------------------------------------
    # make_vec_env creates n_envs copies, each wrapped with Monitor for
    # episode stats (ep_rew_mean, ep_len_mean).
    train_env = make_vec_env(
        QuadrupedStandEnv,
        n_envs=train_cfg.n_envs,
        vec_env_cls=DummyVecEnv,
        env_kwargs={'config': env_cfg},
    )

    # VecNormalize: standardise observations and clip rewards.
    # gamma must match PPO's gamma so the return normalisation is correct.
    train_env = VecNormalize(
        train_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=train_cfg.gamma,
    )

    # ---- evaluation environment (separate, no reward normalisation) ------
    eval_env = make_vec_env(
        QuadrupedStandEnv,
        n_envs=1,
        vec_env_cls=DummyVecEnv,
        env_kwargs={'config': env_cfg},
    )
    # Share the obs normalisation stats from training env (read-only in eval)
    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,
        norm_reward=False,   # don't normalise rewards during eval
        clip_obs=10.0,
        training=False,      # don't update running stats
    )

    # ---- callbacks -------------------------------------------------------
    checkpoint_cb = CheckpointCallback(
        save_freq   = max(1, train_cfg.save_freq // train_cfg.n_envs),
        save_path   = train_cfg.model_dir,
        name_prefix = "a1_ppo",
        verbose     = 1,
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path = os.path.join(train_cfg.model_dir, "best"),
        log_path             = train_cfg.log_dir,
        eval_freq            = max(1, train_cfg.eval_freq // train_cfg.n_envs),
        n_eval_episodes      = train_cfg.n_eval_episodes,
        deterministic        = True,
        verbose              = 1,
    )

    reward_log_cb = RewardLogCallback(log_interval=5, verbose=1)

    # ---- PPO model -------------------------------------------------------
    # Network architecture: two separate MLP heads (actor + critic),
    # each with layers [256, 256, 128].
    # Using separate networks (not shared) is standard for locomotion tasks
    # where the value function needs different features than the policy.
    policy_kwargs = dict(
        net_arch = dict(
            pi = train_cfg.policy_net_arch,   # actor
            vf = train_cfg.policy_net_arch,   # critic
        ),
        # log_std_init=-1.0: initialise action std at exp(-1)≈0.37 rad.
        # Prevents the policy from taking huge exploratory actions at the start
        # which would destabilise the sitting robot before any learning occurs.
        log_std_init = -2.0,
        # ortho_init=True: orthogonal weight initialisation (Andrychowicz 2021).
        # Improves early gradient flow and training stability for locomotion tasks.
        ortho_init = True,
    )

    model = PPO(
        policy        = "MlpPolicy",
        env           = train_env,
        learning_rate = train_cfg.learning_rate,
        n_steps       = train_cfg.n_steps,
        batch_size    = train_cfg.batch_size,
        n_epochs      = train_cfg.n_epochs,
        gamma         = train_cfg.gamma,
        gae_lambda    = train_cfg.gae_lambda,
        clip_range    = train_cfg.clip_range,
        ent_coef      = train_cfg.ent_coef,
        vf_coef       = train_cfg.vf_coef,
        max_grad_norm = train_cfg.max_grad_norm,
        policy_kwargs = policy_kwargs,
        verbose       = 1,
        tensorboard_log = train_cfg.log_dir,
        device        = "cpu",    # MuJoCo physics runs on CPU; policy is small
    )

    print(f"\nPolicy network:\n{model.policy}\n")

    # ---- train -----------------------------------------------------------
    print("Starting training… (Ctrl-C to stop early)\n")
    try:
        model.learn(
            total_timesteps = train_cfg.total_timesteps,
            callback        = [checkpoint_cb, eval_cb, reward_log_cb],
            progress_bar    = False,   # requires tqdm; disabled for simplicity
            reset_num_timesteps = True,
        )
    except KeyboardInterrupt:
        print("\n[interrupted] Saving current model…")

    # ---- save final model and normalisation stats ------------------------
    final_model_path = os.path.join(train_cfg.model_dir, "a1_ppo_final")
    model.save(final_model_path)

    # Save VecNormalize stats so evaluate.py can restore them
    norm_stats_path = os.path.join(train_cfg.model_dir, "vec_normalize.pkl")
    train_env.save(norm_stats_path)

    print(f"\n✓ Model saved  → {final_model_path}.zip")
    print(f"✓ Norm stats   → {norm_stats_path}")
    print("\nTo evaluate: ./venv/bin/python3 evaluate.py")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    train()
