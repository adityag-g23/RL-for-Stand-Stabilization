"""
config.py — All hyperparameters for the quadruped get-up + standing task.

Task description
----------------
The robot spawns lying/sitting on the ground (torso touching the surface).
It must learn to:
  1. Transition from ground to standing within ~3–5 s (TRANSITION_MAX_STEPS steps)
  2. Maintain a stable upright stance afterwards

Key constants are defined at module level so they can be imported directly
(e.g. `from config import CALF_LENGTH`) without instantiating the dataclass.

Robot: Unitree A1
"""

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Module-level constants (importable without creating EnvConfig)
# ---------------------------------------------------------------------------

# Distance from knee joint to foot sphere, read directly from a1.xml:
#   FL_calf body at pos="0 0 -0.2" from thigh; foot geom at pos="0 0 -0.2"
#   inside calf body → calf link spans 0.2 m.
CALF_LENGTH: float = 0.2   # metres

# The robot is considered "standing" when trunk CoM exceeds this height.
# Using CALF_LENGTH gives a physically meaningful threshold: the torso must
# be at least one calf-length off the ground.
STAND_HEIGHT_THRESHOLD: float = CALF_LENGTH   # = 0.2 m


@dataclass
class EnvConfig:
    # ------------------------------------------------------------------ paths
    scene_xml_path: str = "mujoco_menagerie/unitree_a1/scene.xml"

    # ------------------------------------------------------------------ sim
    # MuJoCo inner timestep (500 Hz)
    sim_dt: float = 0.002
    # Control timestep (50 Hz) — policy runs at this rate
    control_dt: float = 0.02
    # 10 s × 50 Hz = 500 control steps per episode
    episode_length_s: float = 10.0

    # ------------------------------------------------------------------ robot
    # Target trunk height for full standing pose (from "home" keyframe)
    target_height: float = 0.27

    # Actions are DELTA angles added to this nominal standing pose.
    # Policy outputs ∈ [−1, 1] × action_scale rad.
    # Even though the robot STARTS in the sit config, the target for the PD
    # controller is always expressed as offset from the standing default.
    # A zero action therefore drives joints toward standing — which is
    # exactly the right behaviour for a get-up task.
    action_scale: float = 0.5

    # Position-actuator proportional gain (kp).
    # a1.xml uses position actuators (kp=100 in XML); we override to kp=60
    # programmatically (gainprm[0]=kp, biasprm[1]=-kp) without touching the XML.
    # kp=60 reduces overshoot while still providing enough torque to lift from sit.
    kp_gain: float = 30    # lowered from 50 — reduces the leg-spring snap that caused airborne overshoot

    # Standing (target) joint angles — from the a1 "home" keyframe.
    # Order matches a1 XML joint declaration order (and qpos[7:19] / ctrl[0:12]):
    #   FR_hip, FR_thigh, FR_calf, FL_hip, FL_thigh, FL_calf,
    #   RR_hip, RR_thigh, RR_calf, RL_hip, RL_thigh, RL_calf
    default_joint_pos: list = field(default_factory=lambda: [
        0.0,  0.9, -1.8,   # Front-Right leg (FR)
        0.0,  0.9, -1.8,   # Front-Left leg  (FL)
        0.0,  0.9, -1.8,   # Rear-Right leg  (RR)
        0.0,  0.9, -1.8,   # Rear-Left leg   (RL)
    ])

    # Sitting (spawn) joint angles — legs folded so trunk rests LOW on the ground.
    # Verified against a1.xml joint limits:
    #   abduction  0.0  ∈ [−0.802851, +0.802851] ✓
    #   thigh      1.8  ∈ [−1.0472,   +4.18879]  ✓
    #   knee      −2.5  ∈ [−2.69653,  −0.916298] ✓  (0.197 rad from lower limit)
    # ±0.1 noise keeps thigh in [1.7, 1.9], knee in [−2.6, −2.4] — all within limits.
    #
    # Measured settled trunk_z_rel after 200 settle steps on flat ground:
    #   thigh=1.3 → 0.119 m   (old value — near r_stuck lower bound of 0.13 m)
    #   thigh=1.8 → 0.107 m   ← chosen: safely below 0.13 m on all terrain types
    # This ensures the natural sitting height never falls inside the r_stuck penalty
    # zone (0.13–0.20 m) at episode start, even with joint noise and uneven terrain.
    sit_joint_pos: list = field(default_factory=lambda: [
        0.0,  1.8, -2.5,   # Front-Right leg (FR)
        0.0,  1.8, -2.5,   # Front-Left leg  (FL)
        0.0,  1.8, -2.5,   # Rear-Right leg  (RR)
        0.0,  1.8, -2.5,   # Rear-Left leg   (RL)
    ])

    # ------------------------------------------------------------------ spawn
    # Trunk CoM z-range for the sitting spawn (set BEFORE physics settle).
    # Lowered to (0.05, 0.08) so that after 50 settle steps the robot
    # rests at ~0.10–0.12 m — firmly on the ground and well below the
    # stand threshold of 0.2 m.  The previous range (0.08, 0.13) was too
    # high: after settling the trunk had already risen to ~0.12–0.15 m,
    # meaning step 1 of the episode could cross 0.2 m almost immediately.
    spawn_height_range: tuple = (0.06, 0.10)

    # Maximum random tilt applied to the initial quaternion (radians).
    # ±15 ° ensures the robot doesn't always start perfectly level.
    spawn_tilt_max_rad: float = 0.05    # ~3 degrees — enough variation without causing flips

    # Noise added to sit_joint_pos at each reset (uniform ±)
    init_noise_scale: float = 0.10

    # ------------------------------------------------------------------ task thresholds
    # Height above which the robot is considered "standing"
    stand_height_threshold: float = STAND_HEIGHT_THRESHOLD   # 0.2 m

    # If the robot was standing and drops below this, episode terminates (fell)
    fall_after_stand_height: float = 0.12   # metres

    # Steps allowed for the get-up transition (5 s × 50 Hz = 250 steps)
    transition_max_steps: int = 250

    # Consecutive standing steps required to count as a successful stand
    stability_min_steps: int = 30   # 0.6 s at 50 Hz

    # ------------------------------------------------------------------ episode
    # Total episode length: 10 s = 500 control steps
    # (250 for get-up + 250 for maintaining stance)
    max_episode_steps: int = 500   # derived from episode_length_s at 50 Hz

    # No termination for low height during the first N steps.
    # The robot starts on the ground — being low is the correct initial state.
    getup_grace_steps: int = 50   # 1 second of grace

    # ------------------------------------------------------------------ reward weights (minimal)
    w_height:    float = 20.0   # Gaussian on trunk height — main signal
    w_upright:   float = 3.0    # stay upright throughout
    w_alive:     float = 0.1    # survive
    w_progress:  float = 0.0    # raw upward velocity reward — ZEROED (caused jumping; speed is now capped by w_speed_ctrl)
    w_stability: float = 30.0   # be still once standing
    w_smooth:    float = -0.7   # penalise jerky action changes
    w_velocity:         float = 5.0
    w_contact:          float = 12.0
    w_drift:            float = 10.0   # penalise XY drift from stand position
    w_com_balance:      float = 30.0   # penalise COM offset from foot-plane centre
    w_contact_balance:  float = 12.0   # penalise unequal per-foot contact forces
    w_anti_tipping:     float = 8.0    # penalise backward pitch angular velocity
    w_speed_ctrl:       float = 10.0   # penalise rising faster than 0.1 m/s during transition
    w_vert_vel:         float = 5.0    # penalise fast vertical velocity (transition + standing)
    w_overshoot:        float = 8.0    # penalise trunk exceeding target height

    # ------------------------------------------------------------------ domain randomisation
    friction_range: tuple = (0.5, 1.0)
    mass_scale_range: tuple = (0.9, 1.1)

    # ------------------------------------------------------------------ terrain
    terrain_types: list = field(default_factory=lambda: ['flat', 'slope', 'stairs', 'rough'])
    terrain_probs:  list = field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])


@dataclass
class TrainConfig:
    # ------------------------------------------------------------------ PPO
    total_timesteps: int = 3_000_000
    n_steps: int = 4096          # increased from 2048 — longer rollouts for sparse get-up signal
    batch_size: int = 256
    n_epochs: int = 5            # reduced from 10 — fewer reuse passes, less overfit to old data
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.17      # reduced from 0.2 — tighter trust region, more stable updates
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.3   # reduced from 0.5 — prevent large gradient steps
    learning_rate: float = 2e-4

    # ------------------------------------------------------------------ parallelism
    n_envs: int = 4   # DummyVecEnv (sequential) — avoids macOS multiprocessing issues

    # ------------------------------------------------------------------ network
    # [256, 256, 128] handles the 46-dim obs well; separate actor/critic heads
    policy_net_arch: list = field(default_factory=lambda: [256, 256, 128])

    # ------------------------------------------------------------------ logging
    save_freq: int = 200_000
    eval_freq: int = 50_000
    n_eval_episodes: int = 5
    log_dir: str = "logs/"
    model_dir: str = "models/"
