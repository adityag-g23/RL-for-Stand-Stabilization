"""
stand_scripted.py — Smooth scripted stand-up without a trained policy.

Bypasses the action mapping entirely and directly interpolates joint targets
from sit_joint_pos → default_joint_pos over `rise_steps` control steps,
then holds the standing pose.  This makes the get-up motion slow and visible.

Usage:
  python stand_scripted.py              # flat terrain, viewer
  python stand_scripted.py --terrain slope
  python stand_scripted.py --rise-steps 150   # slower (default 120)
"""

import argparse
import time
import numpy as np
import mujoco
import mujoco.viewer as mjv

from config import EnvConfig
from envs.quadruped_env import QuadrupedStandEnv


def run(terrain: str = "flat", rise_steps: int = 120):
    cfg = EnvConfig(terrain_types=[terrain], terrain_probs=[1.0])
    env = QuadrupedStandEnv(config=cfg)
    env.reset()

    sit   = np.array(cfg.sit_joint_pos,     dtype=np.float64)
    stand = np.array(cfg.default_joint_pos, dtype=np.float64)

    viewer = mjv.launch_passive(env.model, env.data)
    viewer.sync()

    print(f"Terrain: {terrain} | rise_steps={rise_steps} | Ctrl-C to stop\n")
    print(f"{'step':>5}  {'trunk_z_rel':>11}  {'phase':>12}")

    total_steps = rise_steps + 300   # rise then hold for 6 s
    for step in range(total_steps):
        # Interpolation fraction: 0→1 during rise, 1 after
        t = min(1.0, step / rise_steps)
        # Ease-in-out so motion starts/ends gently
        t_smooth = t * t * (3 - 2 * t)

        target = sit + t_smooth * (stand - sit)
        env.data.ctrl[:] = target

        for _ in range(env.sim_steps):
            mujoco.mj_step(env.model, env.data)

        trunk_z_rel = float(env.data.qpos[2]) - env._terrain_surface_z
        phase = "STANDING" if trunk_z_rel >= cfg.stand_height_threshold else "rising"

        if step % 20 == 0:
            print(f"{step:>5}  {trunk_z_rel:>11.4f}  {phase:>12}")

        viewer.sync()
        time.sleep(cfg.control_dt)   # real-time playback

    viewer.close()
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--terrain", default="flat",
                        choices=["flat", "slope", "stairs", "rough"])
    parser.add_argument("--rise-steps", type=int, default=120)
    args = parser.parse_args()
    run(terrain=args.terrain, rise_steps=args.rise_steps)
