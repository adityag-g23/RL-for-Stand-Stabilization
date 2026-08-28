# Quadruped Sit-to-Stand — PPO in MuJoCo

Training a Unitree A1 quadruped to get up off the ground and hold a stable
stance, from scratch, using reinforcement learning in MuJoCo. The robot spawns
collapsed (torso resting on the floor, legs folded) and has to learn — purely
from proprioception, no terrain map, no privileged information — how to push
itself upright and stay balanced, including on slopes, stairs, and rough
ground.

<p align="center">
  <img src="docs/training_curve.png" width="720" alt="PPO training curve">
</p>

## Results

The final policy (`a1_ppo_final`, 3,000,000 PPO timesteps) was evaluated over
10 episodes split across all four terrain types:

| Terrain | Success rate | Fell after standing |
|---|---|---|
| Flat  | 100% | 0% |
| Rough | 100% | 0% |
| Slope | 0%   | 0% |
| Stairs | 0%  | 100% |
| **Overall** | **60%** | 10% |

*Success = height above 0.15 m **and** upright score above 0.85, sustained
for 30 consecutive steps, achieved within the first 250 control steps (5 s).*

Get-up time is consistently ~0.06 s once the robot commits to rising — the
reward function caps rise speed, so this is close to the fastest controlled
stand-up the policy is allowed to attempt.

**Reading the result honestly:** the policy is robust on flat and rough
terrain, reaches standing height on slopes and stairs too, but can't hold a
stable, upright stance there long enough to count as a "success" — it
oscillates or tips just past the threshold. That's the open problem (see
[Limitations](#limitations--next-steps) below), not a train-longer problem —
reward shaping for balance on inclined/discontinuous terrain is genuinely
harder than the flat-ground case.

Reproduce this table yourself:
```bash
./venv/bin/python3 evaluate.py --no-render --episodes 20 --all-terrains
```

## How it works

### Task

- **Observation (46-dim, proprioceptive only):** projected gravity vector
  (IMU-style, 3), body-frame linear velocity (3), body-frame angular velocity
  (3), 12 joint angles, 12 joint velocities, previous action (12), trunk
  height (1). No terrain height map, no contact flags — the policy has to
  infer ground contact and terrain shape indirectly.
- **Action (12-dim):** delta joint-position targets, added to a nominal
  standing pose and sent to the A1's position actuators (`target =
  default_joint_pos + action × action_scale`). A zero action always targets
  standing, so the PD controller alone provides a lot of the get-up motion —
  the policy's job is to correct and stabilize it.
- **Episode:** 500 control steps (10 s at 50 Hz). The robot must reach
  standing height within the first 250 steps, then hold it.

### Reward shaping

The reward is **phase-aware** — different terms are active depending on
whether the robot is still transitioning off the ground or already standing
(see [`envs/quadruped_env.py`](envs/quadruped_env.py) for the full
breakdown). Roughly:

- Always active: Gaussian height-tracking reward, upright orientation
  (squared cosine to the foot-contact-plane normal — this generalizes
  "upright" correctly on slopes), an alive bonus, action smoothness, joint
  limit avoidance.
- Transition-only: a speed cap on how fast the robot is allowed to rise
  (uncapped, the policy learned to launch itself upward and overshoot).
- Standing-only: stillness/stability, XY drift from the point it first stood,
  center-of-mass balance projected onto the foot-contact plane, per-foot
  contact-force balance, anti-tipping (penalizes backward pitch rate — the
  direction the robot tends to fall on an incline).

This is the result of a lot of iteration — several of the terms (COM balance,
contact-force balance, anti-tipping, the rise-speed cap) were added
specifically to fix failure modes observed in earlier runs (jumping off the
ground, tipping backward on slopes, one leg carrying all the load).

### Terrain

[`terrain/terrain_generator.py`](terrain/terrain_generator.py) procedurally
builds MuJoCo scenes by editing the A1's XML at runtime: flat ground, a
tilted-box slope, a box staircase, a randomized rough-ground grid of tilted
blocks, and a Perlin-noise heightfield. During training, a `TrainingTerrainPool`
pre-builds a pool of terrain variants (4 per type) up front so episode resets
swap between pre-built models instead of regenerating XML every reset.

### Domain randomization

Every episode randomizes floor friction, trunk mass, spawn joint noise, and
spawn tilt angle, so the policy doesn't overfit to one exact physical setup.

### Training

PPO via [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3),
`[256, 256, 128]` separate actor/critic MLPs, `DummyVecEnv` (4 parallel envs,
sequential — avoids macOS multiprocessing issues with MuJoCo's GL context) +
`VecNormalize` for observation/reward normalization. Full hyperparameters are
in [`config.py`](config.py).

## Repo layout

```
config.py                  All environment + PPO hyperparameters (single source of truth)
envs/quadruped_env.py      Gymnasium environment: obs/action spaces, reward, termination
terrain/terrain_generator.py   Procedural MuJoCo terrain generation + terrain pool
train.py                   PPO training entry point (Stable-Baselines3)
evaluate.py                 Load a checkpoint, run episodes, report success/get-up/fall metrics
stand_scripted.py           Non-learned scripted stand-up (sanity-check baseline, launches viewer)
test_terrain.py             Visual sanity check — cycles through all terrain types in the viewer
models/                     a1_ppo_final.zip, models/best/best_model.zip, vec_normalize.pkl
docs/training_curve.png     Eval-reward curve over the full 3M-step run
```

`mujoco_menagerie/` (the A1's MuJoCo model/XML assets) is a third-party
dependency and is **not** committed — see Setup below.

## Setup

```bash
# 1. Clone this repo
git clone <this-repo-url>
cd stochlab_project

# 2. Get the robot models (A1 XML/meshes) — this repo expects it at ./mujoco_menagerie
git clone https://github.com/google-deepmind/mujoco_menagerie.git

# 3. Create a virtualenv and install dependencies
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
```

Requires Python 3.9+ (developed and tested on 3.9.6).

## Usage

```bash
# Train from scratch (3M timesteps, ~a few hours on CPU)
./venv/bin/python3 train.py

# Evaluate the trained policy, headless, across all terrain types
./venv/bin/python3 evaluate.py --no-render --episodes 20 --all-terrains

# Watch it in the MuJoCo viewer (single terrain type)
./venv/bin/python3 evaluate.py --terrain flat

# Sanity-check baseline: scripted (non-learned) stand-up
python3 stand_scripted.py --terrain slope

# Look at the terrain generator's output types
python3 test_terrain.py
```

## Limitations & next steps

- **Slope and stairs balance is unsolved** — the policy reaches standing
  height but can't sustain it there. Likely needs either curriculum
  (train flat → slope → stairs progressively) or terrain-conditioned
  observations rather than pure proprioception.
- **Success threshold is somewhat strict** (30 consecutive stable steps) —
  worth reporting a softer "peak stability" metric alongside binary success
  to see partial progress on hard terrain.
- Only the Unitree A1 is currently implemented. Go2 checkpoints exist from
  an earlier iteration of this project but the Go2-specific environment code
  was since replaced by the current A1-only pipeline.

## Acknowledgements

Robot model and MuJoCo assets from
[google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(Unitree A1). RL training via
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) (PPO,
Raffin et al. 2021).
