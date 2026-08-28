import xml.etree.ElementTree as xml_et
import numpy as np
import cv2
import noise

ROBOT = "a1"
INPUT_SCENE_PATH = "./mujoco_menagerie/unitree_a1/scene.xml"
OUTPUT_SCENE_PATH = "./mujoco_menagerie/unitree_a1/scene_terrain.xml"

# Forward reach of the front feet from the trunk centre in the sit pose [0, 1.3, -2.5].
# Used to ensure surface_z accounts for the highest terrain point under any foot,
# not just under the trunk.  Conservative: 0.25 m > actual ~0.19 m.
_FOOTPRINT_X_EXTENT = 0.25


def euler_to_quat(roll, pitch, yaw):
    cx = np.cos(roll / 2)
    sx = np.sin(roll / 2)
    cy = np.cos(pitch / 2)
    sy = np.sin(pitch / 2)
    cz = np.cos(yaw / 2)
    sz = np.sin(yaw / 2)
    return np.array(
        [
            cx * cy * cz + sx * sy * sz,
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
        ],
        dtype=np.float64,
    )


def euler_to_rot(roll, pitch, yaw):
    rot_x = np.array(
        [
            [1, 0, 0],
            [0, np.cos(roll), -np.sin(roll)],
            [0, np.sin(roll), np.cos(roll)],
        ],
        dtype=np.float64,
    )
    rot_y = np.array(
        [
            [np.cos(pitch), 0, np.sin(pitch)],
            [0, 1, 0],
            [-np.sin(pitch), 0, np.cos(pitch)],
        ],
        dtype=np.float64,
    )
    rot_z = np.array(
        [
            [np.cos(yaw), -np.sin(yaw), 0],
            [np.sin(yaw), np.cos(yaw), 0],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    return rot_z @ rot_y @ rot_x


def rot2d(x, y, yaw):
    nx = x * np.cos(yaw) - y * np.sin(yaw)
    ny = x * np.sin(yaw) + y * np.cos(yaw)
    return nx, ny


def rot3d(pos, euler):
    R = euler_to_rot(euler[0], euler[1], euler[2])
    return R @ pos


def list_to_str(vec):
    return " ".join(str(s) for s in vec)


class TerrainGenerator:

    def __init__(self) -> None:
        self.scene = xml_et.parse(INPUT_SCENE_PATH)
        self.root = self.scene.getroot()
        self.worldbody = self.root.find("worldbody")
        self.asset = self.root.find("asset")

    def AddBox(self,
               position=[1.0, 0.0, 0.0],
               euler=[0.0, 0.0, 0.0],
               size=[0.1, 0.1, 0.1]):
        geo = xml_et.SubElement(self.worldbody, "geom")
        geo.attrib["pos"] = list_to_str(position)
        geo.attrib["type"] = "box"
        geo.attrib["size"] = list_to_str(0.5 * np.array(size))
        quat = euler_to_quat(euler[0], euler[1], euler[2])
        geo.attrib["quat"] = list_to_str(quat)

    def AddGeometry(self,
                    position=[1.0, 0.0, 0.0],
                    euler=[0.0, 0.0, 0.0],
                    size=[0.1, 0.1],
                    geo_type="box"):
        # geo_type supports "plane", "sphere", "capsule", "ellipsoid", "cylinder", "box"
        geo = xml_et.SubElement(self.worldbody, "geom")
        geo.attrib["pos"] = list_to_str(position)
        geo.attrib["type"] = geo_type
        geo.attrib["size"] = list_to_str(0.5 * np.array(size))
        quat = euler_to_quat(euler[0], euler[1], euler[2])
        geo.attrib["quat"] = list_to_str(quat)

    def AddStairs(self,
                  init_pos=[1.0, 0.0, 0.0],
                  yaw=0.0,
                  width=0.2,
                  height=0.15,
                  length=1.5,
                  stair_nums=10):
        local_pos = [0.0, 0.0, -0.5 * height]
        for i in range(stair_nums):
            local_pos[0] += width
            local_pos[2] += height
            x, y = rot2d(local_pos[0], local_pos[1], yaw)
            self.AddBox([x + init_pos[0], y + init_pos[1], local_pos[2]],
                        [0.0, 0.0, yaw], [width, length, height])

    def AddSuspendStairs(self,
                         init_pos=[1.0, 0.0, 0.0],
                         yaw=1.0,
                         width=0.2,
                         height=0.15,
                         length=1.5,
                         gap=0.1,
                         stair_nums=10):
        local_pos = [0.0, 0.0, -0.5 * height]
        for i in range(stair_nums):
            local_pos[0] += width
            local_pos[2] += height
            x, y = rot2d(local_pos[0], local_pos[1], yaw)
            self.AddBox([x + init_pos[0], y + init_pos[1], local_pos[2]],
                        [0.0, 0.0, yaw],
                        [width, length, abs(height - gap)])

    def AddRoughGround(self,
                       init_pos=[1.0, 0.0, 0.0],
                       euler=[0.0, -0.0, 0.0],
                       nums=[10, 10],
                       box_size=[0.5, 0.5, 0.5],
                       box_euler=[0.0, 0.0, 0.0],
                       separation=[0.2, 0.2],
                       box_size_rand=[0.05, 0.05, 0.05],
                       box_euler_rand=[0.2, 0.2, 0.2],
                       separation_rand=[0.05, 0.05]):
        local_pos = [0.0, 0.0, -0.5 * box_size[2]]
        new_separation = np.array(separation) + np.array(
            separation_rand) * np.random.uniform(-1.0, 1.0, 2)
        for i in range(nums[0]):
            local_pos[0] += new_separation[0]
            local_pos[1] = 0.0
            for j in range(nums[1]):
                new_box_size = np.array(box_size) + np.array(
                    box_size_rand) * np.random.uniform(-1.0, 1.0, 3)
                new_box_euler = np.array(box_euler) + np.array(
                    box_euler_rand) * np.random.uniform(-1.0, 1.0, 3)
                new_separation = np.array(separation) + np.array(
                    separation_rand) * np.random.uniform(-1.0, 1.0, 2)
                local_pos[1] += new_separation[1]
                pos = rot3d(local_pos, euler) + np.array(init_pos)
                self.AddBox(pos, new_box_euler, new_box_size)

    def AddPerlinHeighField(
            self,
            position=[1.0, 0.0, 0.0],
            euler=[0.0, -0.0, 0.0],
            size=[1.0, 1.0],
            height_scale=0.2,
            negative_height=0.2,
            image_width=128,
            img_height=128,
            smooth=100.0,
            perlin_octaves=6,
            perlin_persistence=0.5,
            perlin_lacunarity=2.0,
            output_hfield_image="height_field.png"):

        terrain_image = np.zeros((img_height, image_width), dtype=np.uint8)
        for y in range(image_width):
            for x in range(image_width):
                noise_value = noise.pnoise2(x / smooth,
                                            y / smooth,
                                            octaves=perlin_octaves,
                                            persistence=perlin_persistence,
                                            lacunarity=perlin_lacunarity)
                terrain_image[y, x] = int((noise_value + 1) / 2 * 255)

        cv2.imwrite(
            "./mujoco_menagerie/unitree_a1/" + output_hfield_image,
            terrain_image,
        )

        hfield = xml_et.SubElement(self.asset, "hfield")
        hfield.attrib["name"] = "perlin_hfield"
        hfield.attrib["size"] = list_to_str(
            [size[0] / 2.0, size[1] / 2.0, height_scale, negative_height])
        hfield.attrib["file"] = output_hfield_image

        geo = xml_et.SubElement(self.worldbody, "geom")
        geo.attrib["type"] = "hfield"
        geo.attrib["hfield"] = "perlin_hfield"
        geo.attrib["pos"] = list_to_str(position)
        quat = euler_to_quat(euler[0], euler[1], euler[2])
        geo.attrib["quat"] = list_to_str(quat)

    def AddHeighFieldFromImage(
            self,
            position=[1.0, 0.0, 0.0],
            euler=[0.0, -0.0, 0.0],
            size=[2.0, 1.6],
            height_scale=0.02,
            negative_height=0.1,
            input_img=None,
            output_hfield_image="height_field.png",
            image_scale=[1.0, 1.0],
            invert_gray=False):

        input_image = cv2.imread(input_img)
        width = int(input_image.shape[1] * image_scale[0])
        height = int(input_image.shape[0] * image_scale[1])
        resized_image = cv2.resize(input_image, (width, height),
                                   interpolation=cv2.INTER_AREA)
        terrain_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2GRAY)
        if invert_gray:
            terrain_image = 255 - terrain_image
        cv2.imwrite(
            "./mujoco_menagerie/unitree_a1/" + output_hfield_image,
            terrain_image,
        )

        hfield = xml_et.SubElement(self.asset, "hfield")
        hfield.attrib["name"] = "image_hfield"
        hfield.attrib["size"] = list_to_str(
            [size[0] / 2.0, size[1] / 2.0, height_scale, negative_height])
        hfield.attrib["file"] = output_hfield_image

        geo = xml_et.SubElement(self.worldbody, "geom")
        geo.attrib["type"] = "hfield"
        geo.attrib["hfield"] = "image_hfield"
        geo.attrib["pos"] = list_to_str(position)
        quat = euler_to_quat(euler[0], euler[1], euler[2])
        geo.attrib["quat"] = list_to_str(quat)

    def Save(self):
        self.scene.write(OUTPUT_SCENE_PATH)


class TrainingTerrainPool:
    """
    Pre-generates a pool of MuJoCo models at init time (one per terrain variant).
    Swapping models at episode reset costs ~1 ms instead of ~200 ms per load.
    """

    def __init__(self, terrain_types, terrain_probs, n_variants_per_type=4, sim_dt=0.002):
        import mujoco
        self._mujoco = mujoco
        self._terrain_types = list(terrain_types)
        self._probs = np.array(terrain_probs, dtype=np.float64)
        self._probs /= self._probs.sum()

        self._pool = {t: [] for t in self._terrain_types}
        total = len(self._terrain_types) * n_variants_per_type
        print(f"[TerrainPool] building {total} terrain models ({n_variants_per_type} per type)…")
        for ttype in self._terrain_types:
            for _ in range(n_variants_per_type):
                self._pool[ttype].append(self._build(ttype, sim_dt))
        print(f"[TerrainPool] ready.")

    def _build(self, terrain_type, sim_dt):
        """Build one terrain model and return (model, surface_z_at_spawn, slope_angle)."""
        tg = TerrainGenerator()
        surface_z = 0.0  # height of terrain surface at spawn point (x=0, y=0)
        slope_angle = 0.0  # pitch angle of terrain (0 for non-slope types)

        if terrain_type == 'flat':
            surface_z = 0.0

        elif terrain_type == 'slope':
            angle = float(np.random.uniform(0.15, 0.55))
            tg.AddBox(position=[0.0, 0.0, 0.4],
                      euler=[0.0, -angle, 0.0],
                      size=[4.0, 2.0, 0.1])
            # surface_z must cover the FRONT feet, not just the trunk centre.
            # Front feet sit ~_FOOTPRINT_X_EXTENT ahead on the uphill side, so
            # the terrain is higher there by: x_extent * tan(angle).
            surface_z_center = 0.4 + 0.05 / float(np.cos(angle))
            surface_z = surface_z_center + _FOOTPRINT_X_EXTENT * float(np.tan(angle))
            slope_angle = angle  # stored so reset() can align spawn quaternion

        elif terrain_type == 'stairs':
            h = float(np.random.uniform(0.08, 0.14))
            w = float(np.random.uniform(0.20, 0.30))
            tg.AddStairs(init_pos=[-1.0, 0.0, 0.0], yaw=0.0,
                         width=w, height=h, length=1.5, stair_nums=8)
            # surface_z at the front foot position (trunk at x=0, foot at x≈+_FOOTPRINT_X_EXTENT).
            # Distance from stair init_pos to front foot = 1.0 + _FOOTPRINT_X_EXTENT.
            n_steps_at_front = int((1.0 + _FOOTPRINT_X_EXTENT) / w)
            surface_z = n_steps_at_front * h

        elif terrain_type == 'rough':
            bh = float(np.random.uniform(0.06, 0.14))
            tg.AddRoughGround(init_pos=[-1.68, -1.68, 0.0],
                              euler=[0, 0, 0],
                              nums=[8, 8],
                              box_size=[0.35, 0.35, bh],
                              separation=[0.42, 0.42])
            # Box centers sit at z = -bh/2 so nominal tops are at z = 0.
            # Two effects push corners ABOVE z=0:
            #   1. size rand: box_size_rand[2]=0.05 → extra top = 0.025 m (always)
            #   2. tilt:  box_euler_rand=0.2 rad × half_xy=0.20 m → extra ≈ 0.08 m
            # Conservative max box top ≈ 0.025 + 0.08 = 0.11 m.
            surface_z = 0.11

        tg.Save()
        model = self._mujoco.MjModel.from_xml_path(OUTPUT_SCENE_PATH)
        model.opt.timestep = sim_dt
        return model, surface_z, slope_angle

    def sample(self):
        """Return (model, terrain_type, surface_z, slope_angle) sampled by terrain_probs."""
        ttype = str(np.random.choice(self._terrain_types, p=self._probs))
        model, surface_z, slope_angle = self._pool[ttype][np.random.randint(len(self._pool[ttype]))]
        return model, ttype, surface_z, slope_angle


if __name__ == "__main__":
    tg = TerrainGenerator()

    # Box obstacle
    tg.AddBox(position=[1.5, 0.0, 0.1], euler=[0, 0, 0.0], size=[1, 1.5, 0.2])

    # Geometry obstacle
    # geo_type supports "plane", "sphere", "capsule", "ellipsoid", "cylinder", "box"
    tg.AddGeometry(position=[1.5, 0.0, 0.25], euler=[0, 0, 0.0],
                   size=[1.0, 0.5, 0.5], geo_type="cylinder")

    # Slope
    tg.AddBox(position=[2.0, 2.0, 0.5], euler=[0.0, -0.5, 0.0],
              size=[3, 1.5, 0.1])

    # Stairs
    tg.AddStairs(init_pos=[1.0, 4.0, 0.0], yaw=0.0)

    # Suspend stairs
    tg.AddSuspendStairs(init_pos=[1.0, 6.0, 0.0], yaw=0.0)

    # Rough ground
    tg.AddRoughGround(init_pos=[-2.5, 5.0, 0.0], euler=[0, 0, 0.0],
                      nums=[10, 8])

    # Perlin height field
    tg.AddPerlinHeighField(position=[-1.5, 4.0, 0.0], size=[2.0, 1.5])

    # Height field from image (requires an input image file)
    # tg.AddHeighFieldFromImage(position=[-1.5, 2.0, 0.0],
    #                           euler=[0, 0, -1.57],
    #                           size=[2.0, 2.0],
    #                           input_img="./unitree_robot.jpeg",
    #                           image_scale=[1.0, 1.0],
    #                           output_hfield_image="unitree_hfield.png")

    tg.Save()
