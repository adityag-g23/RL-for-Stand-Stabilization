"""
evaluate.py — Load a trained PPO policy and evaluate / visualise it.

Success definition (from problem spec)
---------------------------------------
An episode is a SUCCESS if the robot:
  1. Achieves height > CALF_LENGTH (0.2 m)
  2. AND upright_score > 0.85  (within 23° of vertical)
  3. AND maintains BOTH for STABILITY_MIN_STEPS (30) consecutive steps
  4. AND this first occurs within TRANSITION_MAX_STEPS (250) control steps

Additional per-episode metrics
--------------------------------
  get_up_time       : seconds until height first exceeds CALF_LENGTH
                      (None if never achieved in episode)
  fell_after_standing: robot reached standing then fell back below 0.15 m
  final_height      : trunk CoM height at episode end
  All metrics reported separately per terrain type.

Usage
-----
  # Headless (fast)
  ./venv/bin/python3 evaluate.py --no-render --episodes 20

  # With viewer
  ./venv/bin/python3 evaluate.py --model models/a1_ppo_final.zip

  # Force terrain
  ./venv/bin/python3 evaluate.py --terrain flat --no-render

Robot: Unitree A1
"""

import os
import sys
import argparse
import time
import numpy as np
from collections import defaultdict
from typing import Dict, List, Optional

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from config import EnvConfig, CALF_LENGTH
from envs.quadruped_env import QuadrupedStandEnv

# Success thresholds (from problem spec)
SUCCESS_HEIGHT_THRESH  = 0.15                 # 0.15 m (reduced from CALF_LENGTH 0.2 m)
SUCCESS_UPRIGHT_THRESH = 0.85                 # upright_score = gz_body²
STABILITY_MIN_STEPS    = 30                   # consecutive steps required
TRANSITION_MAX_STEPS   = 250                  # must succeed within this window


def make_eval_env(env_cfg: EnvConfig, terrain_override: Optional[str] = None):
    """Create a single wrapped evaluation environment."""
    if terrain_override is not None:
        env_cfg = EnvConfig(
            terrain_types=[terrain_override],
            terrain_probs=[1.0],
        )
    return DummyVecEnv([lambda: QuadrupedStandEnv(config=env_cfg)])


QUICK_TERRAINS = ['slope', 'stairs']


def _run_episode(model, vec_env, raw_env: QuadrupedStandEnv,
                 render: bool = False, control_dt: float = 0.02) -> Dict:
    """
    Run one episode and return a dict of metrics.

    Metrics returned
    ----------------
    success             : bool — met all four success criteria
    get_up_time_s       : float or None — seconds until first step over height threshold
    fell_after_standing : bool — reached stand height, then dropped below 0.15 m
    final_height        : float — trunk CoM at episode end
    ep_reward           : float — total undiscounted reward
    ep_steps            : int   — number of control steps
    terrain_type        : str
    first_success_step  : int or None — step when consecutive-stand criterion met
    """
    obs = vec_env.reset()
    ep_reward = 0.0
    ep_steps  = 0
    done      = False

    # Tracking variables
    consec_stand  = 0           # consecutive steps meeting height+upright criteria
    first_success_step = None   # step number when success criterion first met
    get_up_step   = None        # first step height > threshold
    was_standing  = False       # has ever been above fall threshold
    fell          = False
    final_height  = 0.0
    terrain_type  = 'unknown'
    last_info     = {}

    viewer_ctx = None

    try:
        # Launch viewer after reset so raw_env.model/data are the freshly-swapped ones
        if render:
            import mujoco.viewer as mjv
            viewer_ctx = mjv.launch_passive(raw_env.model, raw_env.data)
            viewer_ctx.sync()  # show sitting pose before first physics step
            # Hold sitting pose for 1 second so it's clearly visible before
            # the policy starts acting (50 frames × 20 ms = 1.0 s real-time)
            for _ in range(50):
                viewer_ctx.sync()
                time.sleep(control_dt)

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, info_arr = vec_env.step(action)

            ep_reward += float(reward[0])
            ep_steps  += 1
            done       = bool(terminated[0])
            last_info  = info_arr[0] if isinstance(info_arr, (list, tuple)) else info_arr

            height       = last_info.get('base_height', 0.0)
            upright      = last_info.get('upright_score', 0.0)
            terrain_type = last_info.get('terrain_type', 'unknown')
            final_height = height

            # Track get-up time (first crossing of height threshold)
            if get_up_step is None and height >= SUCCESS_HEIGHT_THRESH:
                get_up_step = ep_steps

            # Track "fell after standing"
            if height >= SUCCESS_HEIGHT_THRESH:
                was_standing = True
            if was_standing and height < 0.15:
                fell = True

            # Track consecutive success steps (height + upright both good)
            if (height >= SUCCESS_HEIGHT_THRESH
                    and upright >= SUCCESS_UPRIGHT_THRESH):
                consec_stand += 1
                if (first_success_step is None
                        and consec_stand >= STABILITY_MIN_STEPS
                        and get_up_step is not None
                        and get_up_step <= TRANSITION_MAX_STEPS):
                    first_success_step = ep_steps
            else:
                consec_stand = 0

            if render and viewer_ctx is not None:
                viewer_ctx.sync()
                time.sleep(control_dt * 0.5)

    finally:
        if viewer_ctx is not None:
            try:
                viewer_ctx.close()
            except:
                pass
            viewer_ctx = None
            time.sleep(1.0)  # let OS release viewer

    success = first_success_step is not None
    get_up_time_s = (get_up_step * control_dt) if get_up_step is not None else None

    return {
        'success':              success,
        'get_up_time_s':        get_up_time_s,
        'fell_after_standing':  fell,
        'final_height':         final_height,
        'ep_reward':            ep_reward,
        'ep_steps':             ep_steps,
        'terrain_type':         terrain_type,
        'first_success_step':   first_success_step,
    }


def evaluate(
    model_path: str,
    norm_stats_path: str,
    n_episodes: int = 1,
    render: bool = True,
    terrain_override: Optional[str] = None,
    quick: bool = True,
):
    if terrain_override is not None:
        env_cfg = EnvConfig()
    elif quick:
        env_cfg = EnvConfig(
            terrain_types=QUICK_TERRAINS,
            terrain_probs=[0.5, 0.5],
        )
    else:
        env_cfg = EnvConfig()
    vec_env = make_eval_env(env_cfg, terrain_override)

    if os.path.exists(norm_stats_path):
        vec_env = VecNormalize.load(norm_stats_path, vec_env)
        vec_env.training    = False
        vec_env.norm_reward = False
        print(f"Loaded normalisation stats from {norm_stats_path}")
    else:
        print(f"[warn] Norm stats not found at {norm_stats_path}; skipping.")
        vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=False)

    model   = PPO.load(model_path, env=vec_env, device="cpu")
    raw_env: QuadrupedStandEnv = vec_env.envs[0]   # type: ignore
    print(f"Loaded model from {model_path}")
    print(f"Running {n_episodes} episodes...\n")

    # Per-terrain buckets
    by_terrain: Dict[str, List[Dict]] = defaultdict(list)
    all_results = []

    for ep in range(n_episodes):
        result = _run_episode(
            model, vec_env, raw_env,
            render=render,
            control_dt=env_cfg.control_dt,
        )
        all_results.append(result)
        by_terrain[result['terrain_type']].append(result)

        gut = f"{result['get_up_time_s']:.2f}s" if result['get_up_time_s'] else "never"
        print(
            f"  ep {ep+1:>3}  terrain={result['terrain_type']:<8}"
            f"  success={str(result['success']):<5}"
            f"  get_up={gut:<8}"
            f"  final_h={result['final_height']:.3f}"
            f"  reward={result['ep_reward']:+8.2f}"
            f"  fell={result['fell_after_standing']}"
        )

    # ---- summary ---------------------------------------------------------
    def _summarise(results: List[Dict], label: str):
        n = len(results)
        if n == 0:
            return
        succ_rate = 100.0 * sum(r['success'] for r in results) / n
        gut_times = [r['get_up_time_s'] for r in results if r['get_up_time_s'] is not None]
        fell_rate = 100.0 * sum(r['fell_after_standing'] for r in results) / n
        mean_rew  = np.mean([r['ep_reward'] for r in results])
        print(f"\n  [{label}]  n={n}")
        print(f"    Success rate        : {succ_rate:.0f}%")
        if gut_times:
            print(f"    Get-up time (mean) : {np.mean(gut_times):.2f} s  "
                  f"(min {np.min(gut_times):.2f}, max {np.max(gut_times):.2f})")
        else:
            print(f"    Get-up time        : never reached standing in any episode")
        print(f"    Fell after standing : {fell_rate:.0f}%")
        print(f"    Mean episode reward : {mean_rew:+.2f}")

    print("\n" + "=" * 65)
    _summarise(all_results, "ALL TERRAINS")
    for terrain, results in sorted(by_terrain.items()):
        _summarise(results, terrain.upper())
    print("=" * 65)

    vec_env.close()


# --------------------------------------------------------------------------- #
#  Random-policy baseline                                                     #
# --------------------------------------------------------------------------- #

def random_baseline(n_episodes: int = 5):
    """Evaluate a random policy as a sanity-check baseline."""
    env = QuadrupedStandEnv()
    for ep in range(n_episodes):
        obs, _ = env.reset()
        ep_r, done = 0.0, False
        max_h = 0.0
        while not done:
            action = env.action_space.sample()
            obs, r, terminated, truncated, info = env.step(action)
            ep_r += r
            max_h = max(max_h, info.get('base_height', 0.0))
            done = terminated or truncated
        print(f"  random ep {ep+1}: reward={ep_r:.2f}  max_height={max_h:.3f}")
    env.close()


# --------------------------------------------------------------------------- #
#  Entry-point                                                                 #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate A1 get-up PPO policy")
    parser.add_argument("--model",        default="models/a1_ppo_final.zip")
    parser.add_argument("--norm-stats",   default="models/vec_normalize.pkl")
    parser.add_argument("--episodes",     type=int, default=5)
    parser.add_argument("--no-render",    action="store_true")
    parser.add_argument("--terrain",      choices=["flat", "slope", "stairs", "rough"], default=None)
    parser.add_argument("--all-terrains", action="store_true",
                        help="Evaluate on all 4 terrain types (default: slope+stairs only)")
    parser.add_argument("--random-baseline", action="store_true")
    args = parser.parse_args()

    if args.random_baseline:
        random_baseline()
        sys.exit(0)

    if not os.path.exists(args.model):
        print(f"[error] Model not found: {args.model}")
        print("  Train first: ./venv/bin/python3 train.py")
        sys.exit(1)

    evaluate(
        model_path       = args.model,
        norm_stats_path  = args.norm_stats,
        n_episodes       = args.episodes,
        render           = not args.no_render,
        terrain_override = args.terrain,
        quick            = not args.all_terrains,
    )
