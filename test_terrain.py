"""
test_terrain.py — Visual test for all terrain types.

Run:
    python test_terrain.py          (or: mjpython test_terrain.py)

Cycles through flat / slope / stairs / rough / perlin.
Close the viewer window to advance to the next terrain.
"""

import sys
import time
import numpy as np
import mujoco
import mujoco.viewer
from terrain.terrain_generator import TerrainGenerator, OUTPUT_SCENE_PATH

SEP = "─" * 60
STEPS_PER_TERRAIN = 500   # ~10 s at 50 Hz

# Matches the "sit" keyframe (index 1) in a1.xml — joints [0, 1.3, -2.5] per leg
SIT_CTRL = np.array([0, 1.3, -2.5,
                     0, 1.3, -2.5,
                     0, 1.3, -2.5,
                     0, 1.3, -2.5], dtype=np.float64)


def build_terrain(name: str) -> TerrainGenerator:
    tg = TerrainGenerator()

    if name == "flat":
        pass  # just the ground plane from scene.xml

    elif name == "slope":
        # centred at origin
        tg.AddBox(position=[0.0, 0.0, 0.4],
                  euler=[0.0, -0.5, 0.0],
                  size=[4.0, 2.0, 0.1])

    elif name == "stairs":
        # 8 stairs × 0.25 m = 2.0 m total; start at -1.0 so centre is at x=0
        tg.AddStairs(init_pos=[-1.0, 0.0, 0.0], yaw=0.0,
                     width=0.25, height=0.12, length=1.5, stair_nums=8)

    elif name == "rough":
        # 8×8 grid × 0.42 m separation = 3.36 m; offset by half so centre is at (0,0)
        tg.AddRoughGround(init_pos=[-1.68, -1.68, 0.0],
                          euler=[0, 0, 0],
                          nums=[8, 8],
                          box_size=[0.35, 0.35, 0.12],
                          separation=[0.42, 0.42])

    elif name == "perlin":
        print("  generating Perlin noise heightfield (takes a few seconds)…")
        tg.AddPerlinHeighField(position=[0.0, 0.0, 0.0],
                               size=[4.0, 4.0],
                               height_scale=0.15,
                               negative_height=0.3,
                               smooth=80.0)
    return tg


# spawn z = surface_z_at_front_foot + foot_to_trunk(0.15) + clearance(0.02)
# surface_z is taken at the FRONT FOOT position (~0.25 m ahead of trunk), not trunk centre,
# so that the front feet never spawn inside the terrain geometry.
SPAWN = {
    "flat":   (0.0,  0.0,  0.17),   # ground=0.00  → 0.00+0.17
    "slope":  (0.0,  0.0,  0.77),   # surface_front≈0.594 (angle=0.5) → 0.594+0.17
    "stairs": (0.0,  0.0,  0.77),   # surface_front=5×0.12=0.60 (w=0.25,h=0.12) → 0.60+0.17
    "rough":  (0.0,  0.0,  0.28),   # surface_z=0.11 (tilted box top max) → 0.11+0.17
    "perlin": (0.0,  0.0,  0.29),   # approx 0.12    → 0.12+0.17
}


def run_terrain(name: str):
    print(f"\n{SEP}")
    print(f"  TERRAIN: {name.upper()}")
    print(SEP)

    # 1. Generate XML
    tg = build_terrain(name)
    tg.Save()

    # 2. Load model (a1 robot is included via scene.xml → a1.xml)
    model = mujoco.MjModel.from_xml_path(OUTPUT_SCENE_PATH)
    data  = mujoco.MjData(model)

    # 3. Sit pose from keyframe, then place robot above the terrain feature
    mujoco.mj_resetDataKeyframe(model, data, 1)   # "sit" keyframe in a1.xml
    sx, sy, sz = SPAWN[name]
    data.qpos[0] = sx
    data.qpos[1] = sy
    data.qpos[2] = sz
    data.ctrl[:]  = SIT_CTRL

    # 4. Settle a bit so the robot isn't floating
    for _ in range(100):
        mujoco.mj_step(model, data)

    print(f"  trunk z   : {data.qpos[2]:.3f} m")
    print(f"  contacts  : {data.ncon}")
    print(f"  [close viewer window to advance to next terrain]")

    # 5. Viewer
    with mujoco.viewer.launch_passive(model, data) as v:
        v.cam.distance  = 3.0
        v.cam.elevation = -20
        v.cam.azimuth   = 135

        step = 0
        while v.is_running() and step < STEPS_PER_TERRAIN:
            mujoco.mj_step(model, data)
            v.sync()
            time.sleep(0.02)
            step += 1


if __name__ == "__main__":
    for terrain in ["flat", "slope", "stairs", "rough", "perlin"]:
        run_terrain(terrain)

    print(f"\n{SEP}")
    print("  All terrains done.")
    print(SEP)
    sys.exit(0)
