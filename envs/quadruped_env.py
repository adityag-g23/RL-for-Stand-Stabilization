"""
quadruped_env.py — Gymnasium environment for training the Unitree A1 to
transition from sitting on the ground to a stable upright stance.

Task overview:

The robot spawns in a "sitting" configuration with the torso resting on the
floor (trunk CoM at 0.08–0.13 m, legs folded under).  The policy must:
  1. Get up within ~5 s (TRANSITION_MAX_STEPS = 250 control steps)
  2. Maintain a stable standing pose for the rest of the episode


Design choices made:

1. PROPRIOCEPTIVE-ONLY observations (46-dim): no terrain map, no contact flags.
   The policy learns from joint encoders, an IMU-like gravity projection, and
   velocity estimates.

2. POSITION-CONTROLLED actuators with delta actions:
   target = default_joint_pos + action × action_scale  (always)
   Zero action always targets the standing configuration.  The PD controller
   naturally drives joints from the sitting spawn position toward standing —
   that IS the get-up motion.  The policy modulates this for balance and
   terrain adaptation.  action_scale=0.9 gives ±0.9 rad of correction range.
   The PD layer (kp=100) provides implicit stabilisation.

3. PHASE-AWARE reward:
   - During transition (height < 0.2 m): height + orientation + progress (upward vel)
   - During standing (height ≥ 0.2 m): height + orientation + stability + velocity
   The reward changes character depending on whether the robot is getting up
   or maintaining stance.  This avoids conflicting signals.
 
4. GRACE-PERIOD termination: no early stopping in the first 50 steps.
   The robot starts on the ground — low height is the correct initial state,
   not a failure.  Premature termination would prevent any learning signal.

5. DOMAIN RANDOMISATION: friction, trunk mass, initial joint noise, initial
   tilt angle — all randomised every episode for sim-to-real robustness.

Observation vector (46-dim, unchanged from standing task)
----------------------------------------------------------
 [0:3]  projected_gravity   — gravity direction in body frame (IMU)
 [3:6]  lin_vel_body        — trunk linear velocity in body frame
 [6:9]  ang_vel_body        — trunk angular velocity in body frame
 [9:21] joint_pos           — 12 joint angles
[21:33] joint_vel           — 12 joint velocities
[33:45] prev_action         — previous policy output
[45]    trunk_height        — world-frame z of trunk CoM

Action vector (12-dim, unchanged)
----------------------------------
Delta joint angles ∈ [−1, 1] × 0.5 rad, offset from standing default pose.
"""

import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any

from config import EnvConfig, CALF_LENGTH, STAND_HEIGHT_THRESHOLD


class QuadrupedStandEnv(gym.Env):
    """
    A1 quadruped get-up environment: spawn sitting → learn to stand and balance.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    # a1 XML joint order (matches qpos[7:19] and ctrl[0:12])
    JOINT_NAMES = [
        "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
        "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
        "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
        "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    ]

    def __init__(
        self,
        config: Optional[EnvConfig] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.config = config or EnvConfig()
        self.render_mode = render_mode

        # Build MuJoCo model (writes _custom_scene.xml with heightfield)
        self.model = self._build_model()
        self.data  = mujoco.MjData(self.model)

        # Override actuator gains.
        # a1.xml already defines position actuators (kp=100 in XML); we override
        # to kp=60 to reduce overshoot and give the policy a gentler response.
        # gainprm[:,0] is the proportional gain for all position actuators.
        self.model.actuator_gainprm[:, 0] = self.config.kp_gain
        # biasprm[:,1] must match -kp so the implicit spring restoring force
        # is consistent with the gain (MuJoCo position actuator convention).
        self.model.actuator_biasprm[:, 1] = -self.config.kp_gain

        # 10 inner sim steps per control step (500 Hz / 50 Hz)
        self.sim_steps = max(1, round(self.config.control_dt / self.config.sim_dt))

        # Episode length in control steps
        self.max_episode_steps = self.config.max_episode_steps  # 500

        # ---- joint bookkeeping ------------------------------------------
        self.n_joints = 12
        self.default_joint_pos = np.array(self.config.default_joint_pos, dtype=np.float64)
        self.sit_joint_pos     = np.array(self.config.sit_joint_pos,     dtype=np.float64)

        # Joint limits from model (jnt 0 = freejoint, revolute joints start at 1)
        self.joint_limits_lo = np.array([
            self.model.jnt_range[j + 1, 0] for j in range(self.n_joints)
        ])
        self.joint_limits_hi = np.array([
            self.model.jnt_range[j + 1, 1] for j in range(self.n_joints)
        ])

        # ---- spaces ------------------------------------------------------
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.n_joints,), dtype=np.float32
        )
        obs_dim = 3 + 3 + 3 + 12 + 12 + 12 + 1   # = 46
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # ---- terrain pool -----------------------------------------------
        from terrain.terrain_generator import TrainingTerrainPool
        self.terrain_pool = TrainingTerrainPool(
            self.config.terrain_types,
            self.config.terrain_probs,
            sim_dt=self.config.sim_dt,
        )

        # ---- domain-randomisation bookkeeping ---------------------------
        self.trunk_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, 'trunk'
        )
        if self.trunk_body_id == -1:
            raise RuntimeError("Body 'trunk' not found in model.")
        self._base_trunk_mass = float(self.model.body_mass[self.trunk_body_id])

        self._floor_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, 'floor'
        )

        self._foot_geom_ids = self._find_foot_geom_ids()

        # ---- episode state ----------------------------------------------
        self.prev_action      = np.zeros(self.n_joints, dtype=np.float64)
        self.step_count       = 0
        self.has_been_standing = False
        self._xy_anchor: Optional[np.ndarray] = None  # XY position latched at first stand
        self.terrain_info: Dict[str, Any] = {}
        self._terrain_surface_z: float = 0.0  # set each reset from terrain pool

        # ---- renderer ---------------------------------------------------
        self._renderer: Optional[mujoco.Renderer] = None
        if render_mode in ("human", "rgb_array"):
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)

    # ------------------------------------------------------------------ #
    #  Model construction                                                  #
    # ------------------------------------------------------------------ #

    def _build_model(self) -> mujoco.MjModel:
        """Load the base a1 flat scene. Terrain variants come from the pool."""
        base_dir   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        scene_path = os.path.join(base_dir, self.config.scene_xml_path)
        model = mujoco.MjModel.from_xml_path(scene_path)
        model.opt.timestep = self.config.sim_dt
        return model

    def _find_foot_geom_ids(self) -> list:
        """Return the geom ID of the sphere foot geom in each of the 4 calf bodies."""
        ids = []
        for name in ('FR_calf', 'FL_calf', 'RR_calf', 'RL_calf'):
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for gid in range(self.model.ngeom):
                if (self.model.geom_bodyid[gid] == body_id and
                        self.model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_SPHERE):
                    ids.append(gid)
                    break
        return ids

    # ------------------------------------------------------------------ #
    #  Gymnasium API — reset                                               #
    # ------------------------------------------------------------------ #

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)

        # 1. Sample terrain and swap model + data
        new_model, terrain_type, surface_z, slope_angle = self.terrain_pool.sample()
        self.model = new_model
        self.data  = mujoco.MjData(self.model)
        # Re-apply kp gain (freshly loaded model has default gains)
        self.model.actuator_gainprm[:, 0] = self.config.kp_gain
        self.model.actuator_biasprm[:, 1] = -self.config.kp_gain
        # Refresh IDs (same robot, same names — values identical but must ref new model)
        self.trunk_body_id  = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'trunk')
        self._floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
        self._base_trunk_mass = float(self.model.body_mass[self.trunk_body_id])
        self._foot_geom_ids = self._find_foot_geom_ids()
        # Recreate renderer if one exists (it's tied to the model)
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.terrain_info = {'type': terrain_type, 'slope_angle': slope_angle}
        self._terrain_surface_z = float(surface_z)  # world-z of terrain at spawn point

        # 2. Domain randomisation (friction, trunk mass)
        self._randomise_dynamics()

        # 3. Reset MuJoCo simulation state to the "sit" keyframe (index 1 in a1.xml).
        #    This pre-loads the sitting joint angles and low trunk height so the
        #    subsequent overrides are small adjustments rather than large jumps.
        mujoco.mj_resetDataKeyframe(self.model, self.data, 1)  # "sit" keyframe

        # 4. Trunk position: spawn above the actual terrain surface at x=0,y=0
        #    surface_z is computed at terrain-build time so we never spawn inside geometry
        self.data.qpos[0] = self.np_random.uniform(-0.05, 0.05)
        self.data.qpos[1] = self.np_random.uniform(-0.05, 0.05)
        foot_to_trunk   = 0.15    # a1 sit_joint_pos=[0,1.8,-2.5]: measured settled height ≈ 0.107 m; spawn at 0.17 m, settle drops it to ~0.107 m
        spawn_clearance = 0.02   # small clearance — feet start 0.02m above surface, ~0.63 m/s impact (was 0.12 → 1.36 m/s)
        self.data.qpos[2] = surface_z + foot_to_trunk + spawn_clearance
        # 5. Trunk orientation: small random tilt only — body spawns HORIZONTAL.
        #
        #    A slope-matching tilt was tried but caused front feet to dig into
        #    the terrain surface (penetration 4–11 cm), creating a hard anchor
        #    that tipped the body backward when legs tried to extend.  Spawning
        #    horizontal lets the 200-step settle find the natural sitting pose
        #    on the slope without induced penetration.
        tilt_angle = self.np_random.uniform(0.0, self.config.spawn_tilt_max_rad)
        tilt_dir   = self.np_random.uniform(0.0, 2.0 * np.pi)
        half       = tilt_angle / 2.0
        sin_half   = np.sin(half)
        spawn_quat = np.array([
            np.cos(half),
            sin_half * np.cos(tilt_dir),
            sin_half * np.sin(tilt_dir),
            0.0,
        ], dtype=np.float64)
        spawn_quat /= (np.linalg.norm(spawn_quat) + 1e-12)
        self.data.qpos[3:7] = spawn_quat
        # 6. Joint angles: sitting config + small noise
        #    ±0.1 rad noise diversifies the starting pose.
        #    np.clip ensures we stay within hard joint limits.
        joint_noise = self.np_random.uniform(
            -self.config.init_noise_scale,
             self.config.init_noise_scale,
            size=self.n_joints,
        )
        self.data.qpos[7:19] = np.clip(
            self.sit_joint_pos + joint_noise,
            self.joint_limits_lo,
            self.joint_limits_hi,
        )

        # 7. Velocities near zero — the robot starts still on the ground.
        #    (Old code had a random push here; removed for the get-up task
        #    because a push at spawn makes the sit-to-stand much harder.)
        self.data.qvel[:] = 0.0

        # 8. Terrain-aware initial joint references: hold the sampled pose
        # instead of snapping to one fixed nominal target for all terrains.
        self.data.ctrl[:] = self.data.qpos[7:19]

        # 9. Physics settle: 50 sim steps at the CLEAN sit_joint_pos target.
        #    Key design choice: we use self.sit_joint_pos (not the noisy version
        #    in qpos[7:19]) as the ctrl target.  This means the PD controller
        #    pulls joints toward the nominal sitting angles during settling,
        #    giving a physically consistent resting state.
        #
        #    Why 50 steps (100 ms)?  Settle test showed:
        #      10 steps → h≈0.073  (contacts not yet resolved)
        #      50 steps → h≈0.119  (stable contact, robot resting)
        #     100 steps → h≈0.112  (converged)
        #    50 steps is sufficient and keeps reset time low.
        #
        #    Velocities are zeroed after settling so the episode always
        #    starts from rest, regardless of contact transients.
        # Sync collision geometry BEFORE settling — without this, the first
        # mj_step uses stale broadphase data and robot falls through terrain
        mujoco.mj_forward(self.model, self.data)

        hold_target = self.data.qpos[7:19].copy()
        self.data.ctrl[:] = hold_target
        n_settle = 200
        for _ in range(n_settle):
            mujoco.mj_step(self.model, self.data)
            self.data.ctrl[:] = hold_target
        self.data.qvel[:] = 0.0  # zero residual settle velocities on all terrain types

        # 10. Final forward pass to sync derived quantities (Jacobians, etc.)
        mujoco.mj_forward(self.model, self.data)
        # 11. Reset per-episode state
        self.prev_action       = np.zeros(self.n_joints, dtype=np.float64)
        self.step_count        = 0
        self.has_been_standing = False
        self._xy_anchor        = None

        obs  = self._get_obs()
        info = {'terrain_type': self.terrain_info.get('type', 'unknown')}
        return obs, info

    # ------------------------------------------------------------------ #
    #  Gymnasium API — step                                                #
    # ------------------------------------------------------------------ #

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict]:

        # 1. Action → joint position targets (phase-aware, direction-corrected)
        #
        #    Standing phase (trunk_z ≥ 0.2 m):
        #      target = default_joint_pos + action × scale
        #      Zero action → holds standing pose; policy adds small corrections.
        #
        #    Transition phase (trunk_z < 0.2 m):
        #      Per-joint direction vector = sign(default - sit):
        #        hip   : 0.0−0.0 = 0   → direction=0  (no movement needed)
        #        thigh : 0.9−1.4 = −0.5 → direction=−1 (must decrease)
        #        knee  : −1.8−(−2.6)=+0.8 → direction=+1 (must increase)
        #
        #      offset = action × direction × scale
        #      target = sit_joint_pos + offset
        #
        #      Effect: positive action on ALL joints drives EVERY joint in the
        #      correct direction toward standing.  Hip joints (direction=0) are
        #      unaffected regardless of action value.
        if self.step_count < 50:
            action = np.zeros(self.n_joints, dtype=np.float64)
        action      = np.asarray(action, dtype=np.float64)

        target_joint_pos = np.clip(
            self.default_joint_pos + action * self.config.action_scale,
            self.joint_limits_lo,
            self.joint_limits_hi,
        )
        self.data.ctrl[:] = target_joint_pos

        # 2. Advance simulation (10 inner steps = 20 ms)
        for _ in range(self.sim_steps):
            mujoco.mj_step(self.model, self.data)

        # 3. Read current state for reward + termination (re-read after sim steps)
        trunk_z     = float(self.data.qpos[2])
        trunk_z_rel = trunk_z - self._mean_foot_z()  # height above current foot contact level
        quat        = self.data.qpos[3:7]
        grav_b      = _quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))

        # Foot-plane normal: cross the two diagonals of the 4 contact points.
        # On flat ground this equals world-up [0,0,1]; on a slope it tilts with
        # the terrain, so "upright" means perpendicular to the surface.
        _fp = np.array([
            [self.data.geom_xpos[gid, 0],
             self.data.geom_xpos[gid, 1],
             self.data.geom_xpos[gid, 2] - self.model.geom_size[gid, 0]]
            for gid in self._foot_geom_ids   # FR, FL, RR, RL
        ])
        _n = np.cross(_fp[3] - _fp[0], _fp[2] - _fp[1])   # RL-FR × RR-FL
        _n_len = float(np.linalg.norm(_n))
        if _n_len > 1e-6:
            foot_normal = _n / _n_len
            if foot_normal[2] < 0:
                foot_normal = -foot_normal   # always point upward
        else:
            foot_normal = np.array([0.0, 0.0, 1.0])

        # upright_score: squared cosine of angle between body-z and foot-plane normal.
        # Equivalent to old grav_b[2]² on flat ground (foot_normal = world-up).
        foot_normal_b = _quat_rotate_inverse(quat, foot_normal)
        upright_score = float(foot_normal_b[2] ** 2)   # 1.0 = aligned, 0.0 = orthogonal

        # 4. Update has_been_standing latch — relative height so slope doesn't
        #    immediately trigger "standing" just because terrain is elevated
        if trunk_z_rel >= self.config.stand_height_threshold:
            if not self.has_been_standing:
                self._xy_anchor = self.data.qpos[0:2].copy()
            self.has_been_standing = True

        # 5. Compute reward
        reward, reward_components = self._compute_reward(
            action, trunk_z_rel, grav_b, upright_score
        )

        # 6. Termination check
        terminated = self._check_termination(trunk_z_rel, upright_score)

        # 7. Bookkeeping
        self.prev_action = action.copy()
        self.step_count += 1
        truncated = (self.step_count >= self.max_episode_steps)

        # 8. Render if requested
        if self.render_mode == "human":
            self.render()

        obs  = self._get_obs()
        info = {
            **reward_components,
            'terrain_type':   self.terrain_info.get('type', 'unknown'),
            'base_height':    trunk_z_rel,       # height above terrain surface
            'upright_score':  upright_score,    # used by test script + evaluate.py
            'is_standing':    self.has_been_standing,
            'step_count':     self.step_count,
        }
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------ #
    #  Gymnasium API — render / close                                      #
    # ------------------------------------------------------------------ #

    def render(self):
        if self._renderer is None:
            return None
        self._renderer.update_scene(self.data, camera="track")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------------------------ #
    #  Terrain height helpers                                              #
    # ------------------------------------------------------------------ #

    def _mean_foot_z(self) -> float:
        """Mean world-z of the bottom of each foot sphere.

        Unlike the fixed _terrain_surface_z (anchored at spawn), this tracks
        the actual terrain height under the robot as it moves across the slope,
        giving an accurate trunk-above-terrain measurement at all times.
        """
        return float(np.mean([
            self.data.geom_xpos[gid, 2] - self.model.geom_size[gid, 0]
            for gid in self._foot_geom_ids
        ]))

    # ------------------------------------------------------------------ #
    #  Observation                                                         #
    # ------------------------------------------------------------------ #

    def _get_obs(self) -> np.ndarray:
        """
        46-dim proprioceptive observation (identical structure to standing task).
        No changes needed here — the observation is task-agnostic.
        """
        quat      = self.data.qpos[3:7]
        trunk_z   = float(self.data.qpos[2])
        lin_vel_w = self.data.qvel[0:3]
        ang_vel_w = self.data.qvel[3:6]
        joint_pos = self.data.qpos[7:19]
        joint_vel = self.data.qvel[6:18]

        # Gravity in body frame: [0,0,−1] when perfectly upright.
        # Encodes roll/pitch without needing to expose the full quaternion.
        projected_gravity = _quat_rotate_inverse(
            quat, np.array([0.0, 0.0, -1.0])
        )

        # Body-frame velocities are yaw-invariant (robot direction doesn't matter)
        lin_vel_body = _quat_rotate_inverse(quat, lin_vel_w)
        ang_vel_body = _quat_rotate_inverse(quat, ang_vel_w)

        trunk_z_rel = trunk_z - self._mean_foot_z()  # height above current foot contact level
        obs = np.concatenate([
            projected_gravity,       # [0:3]
            lin_vel_body,            # [3:6]
            ang_vel_body,            # [6:9]
            joint_pos.copy(),        # [9:21]
            joint_vel.copy(),        # [21:33]
            self.prev_action.copy(), # [33:45]
            [trunk_z_rel],           # [45] — height above current feet, not spawn terrain
        ]).astype(np.float32)
        return obs

    # ------------------------------------------------------------------ #
    #  Reward                                                              #
    # ------------------------------------------------------------------ #

    def _compute_reward(
        self,
        action: np.ndarray,
        trunk_z: float,
        grav_b: np.ndarray,
        upright_score: float,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Phase-aware dense reward for the sit-to-stand task.

        Two phases are detected from the current trunk height:
          Transitioning: trunk_z < stand_height_threshold (0.2 m)
          Standing:      trunk_z ≥ stand_height_threshold

        Terms active in BOTH phases
        ----------------------------
        r_height   — Gaussian centred on target_height (0.27 m)
                     Always active; provides gradient across the full trajectory.
        r_upright  — grav_body_z² (1 = upright, 0 = horizontal)
                     Encourages the trunk to be vertical throughout get-up.
        r_alive    — constant +1 every step; discourages early episode end.

        Terms active ONLY during TRANSITION
        -------------------------------------
        r_progress — max(0, qvel_z): rewards upward trunk velocity.
                     Only gives positive reward for moving UP; does NOT
                     penalise downward motion (that's handled by r_height).
                     Provides the only direct signal for "lift off ground".

        Terms active ONLY when STANDING
        ---------------------------------
        r_stability — exp(−2 × (‖v_xy‖² + ‖ω‖²))
                      Rewards being still once height threshold is crossed.
                      Value is 1.0 when perfectly still, decays with motion.
        r_velocity  — −‖v_xy‖²  (duplicate view of velocity, separate weight)
                      Additional penalty for horizontal drift when standing.

        Terms active in BOTH phases (always)
        --------------------------------------
        r_energy    — −|torque × velocity| (joint power)
        r_smooth    — −‖Δaction‖²
        r_joint_lim — quadratic barrier 10 % inside joint limits
        """
        is_standing     = (trunk_z >= self.config.stand_height_threshold)
        is_transitioning = not is_standing

        lin_vel_w = self.data.qvel[0:3]
        joint_pos = self.data.qpos[7:19]

        # --- HEIGHT (always) ---
        # Foot contact points (bottom of each foot sphere).
        foot_pts = np.array([
            [self.data.geom_xpos[gid, 0],
             self.data.geom_xpos[gid, 1],
             self.data.geom_xpos[gid, 2] - self.model.geom_size[gid, 0]]
            for gid in self._foot_geom_ids   # order: FR, FL, RR, RL
        ])  # shape (4, 3)
        mean_foot_z = float(np.mean(foot_pts[:, 2]))

        # Slope angle of the foot-contact plane from horizontal.
        # Cross the two diagonals (FR→RL, FL→RR) to get the plane normal,
        # then incline = arccos(|n_z|).  On flat ground n_z = 1 → angle = 0.
        v1 = foot_pts[3] - foot_pts[0]   # RL - FR
        v2 = foot_pts[2] - foot_pts[1]   # RR - FL
        normal = np.cross(v1, v2)
        normal_len = float(np.linalg.norm(normal))
        if normal_len > 1e-6:
            slope_angle = float(np.arccos(np.clip(abs(normal[2]) / normal_len, 0.0, 1.0)))
            foot_normal = normal / normal_len
            if foot_normal[2] < 0:
                foot_normal = -foot_normal
        else:
            slope_angle = 0.0
            foot_normal = np.array([0.0, 0.0, 1.0])

        # Target vertical height = target_height * cos(slope_angle).
        # On a slope the robot stands perpendicular to the surface; the vertical
        # component of that height is reduced by the cosine of the incline.
        h_err    = (float(self.data.qpos[2]) - mean_foot_z) - self.config.target_height * np.cos(slope_angle)
        r_height = float(np.exp(-200.0 * h_err ** 2))

        # --- UPRIGHT / ORIENTATION (always) ---
        r_upright = upright_score   # = (body-z · foot-plane-normal)²

        # --- ALIVE (always) ---
        # --- ALIVE (always) ---
        
        r_alive = 1.0

        # --- PROGRESS (logged but not used in reward) ---
        # r_speed_ctrl now serves as the sole upward-velocity incentive;
        # keeping r_progress too creates a double signal (see config).
        r_progress = float(max(0.0, self.data.qvel[2])) if is_transitioning else 0.0

        # --- STABILITY (standing only) ---
        # Reward being still once standing.
        # ‖v_xy‖² + ‖ω‖² should be near zero for a stable stand.
        if is_standing:
            v_xy    = lin_vel_w[:2]
            ang_vel = self.data.qvel[3:6]
            motion  = float(np.sum(v_xy ** 2) + np.sum(ang_vel ** 2))
            r_stability = float(np.exp(-2.0 * motion))
        else:
            r_stability = 0.0
        

        # --- VELOCITY PENALTY ---
        # Horizontal: standing only (lateral motion is needed during get-up).
        # Vertical: active in BOTH phases.
        #   Standing   → penalise any vertical velocity (stops bouncing after landing).
        #   Transition → penalise upward velocity above 0.1 m/s only, so the robot
        #                can still rise but cannot build the momentum that causes the
        #                airborne overshoot / jump onto stairs and ramps.
        vel_z = float(self.data.qvel[2])
        if is_standing:
            r_velocity = float(-np.sum(lin_vel_w[:2] ** 2) * 10)
            r_vert_vel = float(-vel_z ** 2)
        else:
            r_velocity = 0.0
            overspeed  = max(0.0, vel_z - 0.1)   # free up to 0.1 m/s, penalise above
            r_vert_vel = float(-overspeed ** 2)
        if is_standing:
        # reward feet pushing INTO ground (normal force)
            contact_forces = []
            for gid in self._foot_geom_ids:
                for i in range(self.data.ncon):
                    c = self.data.contact[i]
                    if c.geom1 == gid or c.geom2 == gid:
                        force = np.zeros(6)
                        mujoco.mj_contactForce(self.model, self.data, i, force)
                        contact_forces.append(abs(force[2]))
            r_contact = float(np.mean(contact_forces)) * 0.001 if contact_forces else 0.0
        else:
            r_contact = 0.0
        # --- ENERGY (always) ---
        if is_standing:
            torques = self.data.actuator_force
            jvels   = self.data.qvel[6:18]
            r_energy = float(-np.sum(np.abs(torques * jvels)))
        else:
            r_energy = 0.0
        # --- XY DRIFT (standing only) ---
        # Penalise horizontal displacement from the position where the robot
        # first reached standing height.  Prevents the robot from slowly
        # sliding across the terrain while upright.
        if is_standing and self._xy_anchor is not None:
            xy_drift = self.data.qpos[0:2] - self._xy_anchor
            r_drift = float(-np.dot(xy_drift, xy_drift))
        else:
            r_drift = 0.0

        # --- COM BALANCE ON FOOT PLANE (standing only) ---
        # Project the trunk COM onto the foot-contact plane and penalise
        # its in-plane displacement from the foot-centre.  On a slope this
        # directly pushes the policy to keep weight centred rather than
        # letting gravity tip the body rearward.
        if is_standing:
            foot_center = np.mean(foot_pts, axis=0)
            disp = self.data.qpos[0:3] - foot_center
            along_normal = float(np.dot(disp, foot_normal))
            proj_on_plane = disp - along_normal * foot_normal
            r_com_balance = float(-np.dot(proj_on_plane, proj_on_plane))
        else:
            r_com_balance = 0.0

        # --- CONTACT FORCE BALANCE (standing only) ---
        # Compute per-foot normal contact force and penalise its std/mean
        # (coefficient of variation).  A large imbalance means some feet
        # are barely touching — the symptom of rearward tipping on slopes.
        if is_standing:
            per_foot_force = []
            for gid in self._foot_geom_ids:
                foot_f = 0.0
                for i in range(self.data.ncon):
                    c = self.data.contact[i]
                    if c.geom1 == gid or c.geom2 == gid:
                        _cf = np.zeros(6)
                        mujoco.mj_contactForce(self.model, self.data, i, _cf)
                        foot_f += abs(_cf[2])
                per_foot_force.append(foot_f)
            mean_ff = float(np.mean(per_foot_force))
            if mean_ff > 1.0:
                r_contact_balance = float(-np.std(per_foot_force) / mean_ff)
            else:
                r_contact_balance = 0.0
        else:
            r_contact_balance = 0.0

        # --- SMOOTHNESS (always) ---
        r_smooth = float(-np.sum((action - self.prev_action) ** 2))

        # --- SPEED CONTROL (transition only) ---
        # Pure penalty above 0.1 m/s — no reward for fast rising.
        # The old version rewarded vel_z up to 0.3 m/s, which trained the policy
        # to rise as fast as possible and caused the airborne overshoot.
        # Now: any upward velocity beyond 0.1 m/s is penalised quadratically.
        # r_height's Gaussian gradient already gives enough incentive to rise;
        # this term just caps HOW FAST the policy is allowed to do it.
        if is_transitioning:
            overspeed    = max(0.0, vel_z - 0.1)
            r_speed_ctrl = float(-overspeed ** 2)
        else:
            r_speed_ctrl = 0.0

        # --- GROUND PENALTY (transition only, active from step 1) ---
        # A constant -3.0 penalty every step the robot is below stand threshold.
        # Active immediately (no grace) — grace period only suppresses TERMINATION,
        # not the reward signal.  This gives the policy an urgent incentive to
        # rise from the very first step.
        #
        # At step 1 with robot still sitting:   r_ground_penalty = -3.0
        # Once above stand threshold:            r_ground_penalty =  0.0
        if is_transitioning:
            r_ground_penalty = -2.0
        else:
            r_ground_penalty = 0.0

        # --- JOINT LIMIT (always) ---
        r_joint_limit = 0.0
        for i in range(self.n_joints):
            q      = joint_pos[i]
            q_lo   = self.joint_limits_lo[i]
            q_hi   = self.joint_limits_hi[i]
            margin = 0.1 * (q_hi - q_lo)
            if q < q_lo + margin:
                r_joint_limit -= (q_lo + margin - q) ** 2
            elif q > q_hi - margin:
                r_joint_limit -= (q - (q_hi - margin)) ** 2

        # --- STUCK IN BETWEEN PENALTY ---
        # If stuck in bw 0.27 and 0.13 put penalty 
        if (self.step_count > self.config.getup_grace_steps
            and trunk_z < self.config.stand_height_threshold
            and trunk_z > 0.1):
            r_stuck = -10.0
        else:
            r_stuck = 0.0

        # --- Dropping after standing penalty --- 
        if self.has_been_standing and trunk_z < self.config.stand_height_threshold:
            r_drop = -10.0
        else:
            r_drop = 0.0
        
        # overshoot penalty (same foot-relative, slope-adjusted target as r_height)
        trunk_above_feet = float(self.data.qpos[2]) - mean_foot_z
        target = self.config.target_height * np.cos(slope_angle)

        if trunk_above_feet > target:
            r_overshoot = -(trunk_above_feet - target)**2 * 10
        else:
            r_overshoot = 0.0

    
        # STANDING bonus
        if is_standing:
            r_hold = 25.0
        else:
            r_hold = 0.0
        # penalize getting up faster than 150 steps (3s)
        if self.has_been_standing and self.step_count < 150:
            r_timing = -7.0
        else:
            r_timing = 0.0

        # --- ANTI-TIPPING (always) ---
        # Penalise pitch angular velocity in the backward direction.
        # On a slope the robot tends to develop backward angular momentum as it
        # rises (front feet on higher terrain push the body backward).  Penalising
        # pitch rate directly counteracts this before the tilt grows large enough
        # to trigger termination.
        #
        # ang_vel_body[1] = pitch rate in body frame (Y_body axis, right-hand rule):
        #   positive = nose tilts DOWN (forward lean) — less dangerous
        #   negative = nose tilts UP  (backward lean) — triggers falling on slope
        # We penalise the SQUARED value so both directions are penalised equally,
        # but weight it only in the backward direction for a one-sided incentive:
        ang_vel_b_y = float(_quat_rotate_inverse(self.data.qpos[3:7], self.data.qvel[3:6])[1])
        backward_pitch_rate = max(0.0, -ang_vel_b_y)   # only penalise nose-up rotation
        r_anti_tipping = float(-backward_pitch_rate ** 2)

        # --- COMBINE ---
        # r_ground_penalty has weight 1.0 (added directly, not via a config
        # field) because it is a hard structural incentive, not a tunable term.
        reward = (
            self.config.w_height      * r_height       # Gaussian on trunk height
            + self.config.w_upright   * r_upright      # stay upright always
            + self.config.w_alive     * r_alive        # survive
            + self.config.w_progress  * r_progress     # (weight=0) — disabled, was causing jump
            + self.config.w_stability * r_stability    # be still when standing
            + self.config.w_smooth    * r_smooth       # no jerky actions
            + self.config.w_velocity        * r_velocity
            + self.config.w_contact         * r_contact
            + self.config.w_drift           * r_drift
            + self.config.w_com_balance     * r_com_balance
            + self.config.w_contact_balance * r_contact_balance
            + self.config.w_anti_tipping    * r_anti_tipping
            + self.config.w_speed_ctrl      * r_speed_ctrl    # cap rise speed at 0.1 m/s
            + self.config.w_vert_vel        * r_vert_vel      # penalise fast vertical velocity
            + self.config.w_overshoot       * r_overshoot     # penalise exceeding target height
            #+ r_ground_penalty
        )

        components = {
            'r_height':          r_height,
            'r_upright':         r_upright,
            'r_alive':           r_alive,
            'r_progress':        r_progress,
            'r_stability':       r_stability,
            'r_energy':          r_energy,
            'r_smooth':          r_smooth,
            'r_joint_limit':     r_joint_limit,
            'r_velocity':        r_velocity,
            'r_vert_vel':        r_vert_vel,
            'r_speed_ctrl':      r_speed_ctrl,
            'r_ground_penalty':  r_ground_penalty,
            'r_stuck':           r_stuck,
            'r_drop':            r_drop,
            'r_hold':            r_hold,
            'r_overshoot':       r_overshoot,
            'r_drift':           r_drift,
            'r_com_balance':     r_com_balance,
            'r_contact_balance': r_contact_balance,
            'r_anti_tipping':    r_anti_tipping,
        }
        return float(reward), components

    # ------------------------------------------------------------------ #
    #  Termination                                                         #
    # ------------------------------------------------------------------ #

    def _check_termination(self, trunk_z: float, upright_score: float) -> bool:
        """
        Determine whether the episode should end early.

        Grace period (first getup_grace_steps = 50 steps):
        ---------------------------------------------------
        NEVER terminate for height-related reasons.
        The robot starts on the ground — low height is the correct initial state.
        Only NaN values can trigger termination in this window.

        After grace period:
        -------------------
        1. NaN check (always): corrupted simulation state, end immediately.
        2. Stood-then-fell: has_been_standing AND trunk_z < fall_after_stand_height
           The robot achieved standing but then fell — episode over.
        3. Stood-then-tipped: has_been_standing AND upright_score < 0.2
           The robot is standing height but severely tilted — episode over.
        4. Standing-but-tipping: trunk_z > stand_threshold AND upright_score < 0.2
           Catches the case where the robot reached standing height but is
           about to topple (even if has_been_standing isn't latched yet).

        What we deliberately do NOT terminate on:
        ------------------------------------------
        - Low height before has_been_standing:  robot is still trying to get up.
        - Low upright_score during transition:  robot may tilt during get-up.
        """
        # --- NaN check (always active) ---
        if (np.any(np.isnan(self.data.qpos))
                or np.any(np.isnan(self.data.qvel))):
            return True

        # --- Grace period: no height-based termination ---
        if self.step_count < self.config.getup_grace_steps:
            return False

        # --- Post-grace termination conditions ---

        # Condition 1b: failed to get up within the transition window
        if (not self.has_been_standing
                and self.step_count > self.config.transition_max_steps):
            return True

        # Condition 2: stood and then fell back down
        if (self.has_been_standing
                and trunk_z < self.config.fall_after_stand_height):
            return True

        # Condition 3: stood and then tipped over badly
        if self.has_been_standing and upright_score < 0.2:
            return True

        # Condition 4: reached standing height but is tipping over
        if (trunk_z > self.config.stand_height_threshold
                and upright_score < 0.2):
            return True

        return False

    # ------------------------------------------------------------------ #
    #  Domain randomisation                                                #
    # ------------------------------------------------------------------ #

    def _randomise_dynamics(self):
        """
        Randomise friction and trunk mass each episode (unchanged from before).
        """
        lo, hi = self.config.friction_range
        if self._floor_geom_id != -1:
            self.model.geom_friction[self._floor_geom_id, 0] = (
                self.np_random.uniform(lo, hi)
            )

        lo_s, hi_s = self.config.mass_scale_range
        scale = self.np_random.uniform(lo_s, hi_s)
        self.model.body_mass[self.trunk_body_id] = self._base_trunk_mass * scale


# --------------------------------------------------------------------------- #
#  Utility: quaternion rotation (world → body frame)                          #
# --------------------------------------------------------------------------- #

def _quat_rotate_inverse(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """
    Rotate vec by the INVERSE of quaternion quat (world → body frame).

    For a unit quaternion q = [w, x, y, z] representing body→world rotation,
    the world→body transform is R(q)^T = R(q*) where q* = [w, −x, −y, −z].

    Efficient Rodrigues formula (avoids constructing the 3×3 matrix):
        R(q^{−1}) v = v + 2w(q_vec × v) + 2(q_vec × (q_vec × v))
    """
    w     = quat[0]
    q_vec = quat[1:4]
    t     = 2.0 * np.cross(q_vec, vec)
    return vec + w * t + np.cross(q_vec, t)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def _quat_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    axis = axis / n
    h = 0.5 * angle
    s = np.sin(h)
    return np.array([np.cos(h), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


def _quat_from_two_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Quaternion rotating v_from onto v_to."""
    a = np.asarray(v_from, dtype=np.float64)
    b = np.asarray(v_to, dtype=np.float64)
    a /= (np.linalg.norm(a) + 1e-12)
    b /= (np.linalg.norm(b) + 1e-12)
    d = np.dot(a, b)
    if d > 1.0 - 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if d < -1.0 + 1e-8:
        axis = np.cross(np.array([1.0, 0.0, 0.0]), a)
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(np.array([0.0, 1.0, 0.0]), a)
        return _quat_from_axis_angle(axis, np.pi)
    c = np.cross(a, b)
    q = np.array([1.0 + d, c[0], c[1], c[2]], dtype=np.float64)
    q /= (np.linalg.norm(q) + 1e-12)
    return q
