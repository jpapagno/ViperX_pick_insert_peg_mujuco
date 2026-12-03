"""Seeded episode parameter sampling and reset-relative model changes."""

from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np
import yaml

from robot import ARM_JOINTS


PARAMETERS = yaml.safe_load((Path(__file__).resolve().parents[1] / "sim_params.yaml").read_text())
TRAINING = PARAMETERS["training"]
CATEGORIES = ("nominal", "physics", "visuals", "combined")
PHYSICS_FIELDS = tuple(TRAINING["physics"])
SCENE_FIELDS = (*PHYSICS_FIELDS, "radial_clearance_mm", "actuator", "action_latency_ms",
                "lighting", "textures", "camera_offset", "distractors")
NOMINAL = {key: value for key, value in PARAMETERS["nominal"].items() if key in SCENE_FIELDS}
NOMINAL.update(arm_kp_scale=[1.0] * 6, arm_damping_scale=[1.0] * 6)


def sample_variation(variation, seed, base_dir):
    scene_rng, target_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    scene = deepcopy(NOMINAL)

    def update(default, override):
        for key, value in override.items():
            if key not in default:
                raise ValueError(f"Unknown variation field {key!r}")
            if isinstance(value, dict):
                update(default[key], value)
            elif key == "distractors":
                default[key] = [{"mesh": str((base_dir / item["mesh"]).resolve()),
                                 "pos_mm": [sample_value(x, scene_rng) for x in item["pos_mm"]]}
                                for item in value]
            else:
                default[key] = sample_value(value, scene_rng)

    update(scene, {key: val for key, val in variation.items()
                   if key not in ("name", "target_hole", "task_string", "seed")})
    for surface, texture in scene["textures"].items():
        if texture != "default":
            scene["textures"][surface] = str((base_dir / texture).resolve())
    if scene["actuator"] not in ("original", "calibrated"):
        raise ValueError("actuator must be original or calibrated")
    if scene["action_latency_ms"] < 0:
        raise ValueError("action_latency_ms must be nonnegative")
    target = variation.get("target_hole", "random")
    if target == "random":
        target = str(target_rng.choice(tuple(NOMINAL["radial_clearance_mm"])))
    return scene, target


def compile_scene(scene=None):
    """Compile geometric variations and user assets before resetting data."""
    path = Path(__file__).resolve().parent / "scene" / "scene.xml"
    if scene is None:
        return mujoco.MjModel.from_xml_path(str(path))
    spec = mujoco.MjSpec.from_file(str(path))
    nominal = NOMINAL["radial_clearance_mm"]
    for i, hole in enumerate(nominal):
        gap = scene["radial_clearance_mm"][hole]
        if gap == nominal[hole]:
            continue
        if not 0 < gap < 10:
            raise ValueError("Radial clearance must be between 0 and 10 mm")
        center = np.array([0., (1 - i) * .045])
        inner_radius = (.010 + nominal[hole] / 1000) / np.cos(np.pi / 64)
        new_radius = (.010 + gap / 1000) / np.cos(np.pi / 64)
        for mesh in spec.meshes:
            if mesh.name.startswith(f"fixture_{hole}_"):
                points = np.array(mesh.uservert).reshape(-1, 3)
                delta = points[:, :2] - center
                inner = np.isclose(np.linalg.norm(delta, axis=1), inner_radius, atol=1e-8, rtol=0)
                points[inner, :2] = center + delta[inner] * new_radius / inner_radius
                mesh.uservert = points.flatten().tolist()
    for surface, path in scene["textures"].items():
        if Path(path).is_absolute():
            name = f"external_{surface}"
            spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=path)
            material = spec.add_material(name=name)
            material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    for i, item in enumerate(scene["distractors"]):
        if "mesh" in item:
            mesh = spec.add_mesh(name=f"external_distractor_{i}", file=item["mesh"])
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name,
                                    pos=[*(np.array(item["pos_mm"]) / 1000), 0.],
                                    contype=0, conaffinity=0, rgba=[.45, .50, .55, 1])
    return spec.compile()


def sample_value(value, rng):
    if isinstance(value, dict):
        return {key: sample_value(item, rng) for key, item in value.items()}
    if isinstance(value, list):
        if len(value) == 2 and all(isinstance(item, (int, float)) for item in value):
            return float(rng.uniform(*value))
        return [sample_value(item, rng) for item in value]
    return value


def sample_scene(seed, category="nominal", *, physics_fields=PHYSICS_FIELDS):
    if category not in CATEGORIES:
        raise ValueError(f"Unknown randomization category {category!r}")
    scene = deepcopy(NOMINAL)
    physics_rng, visual_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    if category in ("physics", "combined"):
        for field, bounds in TRAINING["physics"].items():
            value = (physics_rng.uniform(*bounds, size=6).tolist() if field.endswith("_scale")
                     and field.startswith("arm_") else sample_value(bounds, physics_rng))
            if field in physics_fields:
                scene[field] = value
    if category in ("visuals", "combined"):
        sample_visuals(scene, visual_rng)
    return scene


def sample_visuals(scene, rng):
    config = TRAINING["visuals"]
    for field in ("lighting", "camera_offset"):
        scene[field] = sample_value(config[field], rng)
    scene["textures"] = {surface: f"{surface}_{rng.integers(count)}"
                         for surface, count in config["texture_counts"].items()}
    low, high = config["distractor_count"]
    scene["distractors"] = sample_distractors(rng, rng.integers(low, high + 1))


def sample_distractors(rng, count, x_bounds=(140, 640), y_bounds=(265, 355)):
    # The corridor |y| < 260 mm contains the base, peg, fixture and swept task path.
    objects = []
    while len(objects) < count:
        xy = np.array([rng.uniform(*x_bounds), rng.choice([-1, 1]) * rng.uniform(*y_bounds)])
        if any(np.linalg.norm(xy - item["pos_mm"]) < 80 for item in objects):
            continue
        objects.append({"shape": len(objects), "pos_mm": xy.tolist(),
                        "yaw_deg": float(rng.uniform(-180, 180)),
                        "rgb": rng.uniform(0.23, 0.67, size=3).tolist()})
    return objects


def light_rgb(kelvin):
    """Approximate Planckian RGB, normalized at the baseline temperature."""
    t = kelvin / 100
    if t <= 66:
        channels = [255, 99.4708025861 * np.log(t) - 161.1195681661,
                    138.5177312231 * np.log(t - 10) - 305.0447927307]
    else:
        channels = [329.698727446 * (t - 60)**-0.1332047592,
                    288.1221695283 * (t - 60)**-0.0755148492, 255]
    return np.clip(channels, 0, 255) / 255


class SceneRandomizer:
    def __init__(self, model, fixture_geoms):
        self.model = model
        self.fixture = model.body("fixture").id
        self.peg_body = model.body("peg").id
        self.peg_qpos = model.joint("peg_free").qposadr[0]
        self.fixture_geoms = sorted(fixture_geoms)
        self.pads = [model.geom(f"{side}_finger_pad_{i}").id
                     for side in ("left", "right") for i in range(9)]
        self.actuators = [model.actuator(name).id for name in ARM_JOINTS]
        self.dofs = [model.joint(name).dofadr[0] for name in ARM_JOINTS]
        self.light = model.light("key").id
        self.cameras = {name: model.camera(name).id for name in ("front", "wrist")}
        self.surface_geoms = {"table": [model.geom("table").id], "fixture": self.fixture_geoms,
                              "peg": [model.geom("peg").id]}
        self.nominal = {name: getattr(model, name).copy() for name in (
            "body_pos", "body_quat", "body_mass", "body_inertia", "geom_friction",
            "actuator_gainprm", "actuator_biasprm", "dof_damping",
            "light_pos", "light_dir", "light_diffuse", "light_specular",
            "geom_pos", "geom_quat", "geom_rgba", "geom_matid", "cam_pos", "cam_quat",
        )}
        self.mass_scale = 1.0

    def apply(self, data, scene):
        model = self.model
        previous_mass_scale = self.mass_scale
        self.mass_scale = scene["peg_mass_scale"]
        for field, nominal in self.nominal.items():
            getattr(model, field)[:] = nominal

        pose = scene["fixture_pose"]
        model.body_pos[self.fixture, :2] += np.array([pose["x_mm"], pose["y_mm"]]) / 1000
        yaw = np.empty(4)
        mujoco.mju_axisAngle2Quat(yaw, np.array([0., 0., 1.]), np.deg2rad(pose["yaw_deg"]))
        mujoco.mju_mulQuat(model.body_quat[self.fixture], self.nominal["body_quat"][self.fixture], yaw)
        model.geom_friction[self.fixture_geoms, 0] = scene["peg_hole_friction"]
        model.geom_friction[self.pads, 0] = scene["peg_finger_friction"]
        model.body_mass[self.peg_body] *= self.mass_scale
        model.body_inertia[self.peg_body] *= self.mass_scale
        model.actuator_gainprm[self.actuators, 0] *= scene["arm_kp_scale"]
        model.actuator_biasprm[self.actuators, 1] *= scene["arm_kp_scale"]
        model.dof_damping[self.dofs] *= scene["arm_damping_scale"]
        if scene["actuator"] == "original":
            gripper = model.actuator("gripper").id
            model.actuator_gainprm[gripper, 0] = PARAMETERS["nominal"]["original_gripper_kp"]
            model.actuator_biasprm[gripper, 1] = -model.actuator_gainprm[gripper, 0]
        self.apply_visuals(scene)
        if previous_mass_scale != 1 or self.mass_scale != 1 or scene["actuator"] != "calibrated":
            mujoco.mj_setConst(model, data)

    def apply_visuals(self, scene):
        model = self.model
        lighting = scene["lighting"]
        if lighting != NOMINAL["lighting"]:
            azimuth, elevation = np.deg2rad([lighting["azimuth_deg"], lighting["elevation_deg"]])
            direction = np.array([np.cos(elevation) * np.cos(azimuth),
                                  np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
            model.light_pos[self.light] = np.linalg.norm(self.nominal["light_pos"][self.light]) * direction
            model.light_dir[self.light] = -direction
            scale = lighting["intensity"] * light_rgb(lighting["color_temp_K"]) / light_rgb(5500)
            model.light_diffuse[self.light] *= scale
            model.light_specular[self.light] *= scale

        for surface, material in scene["textures"].items():
            if material != "default":
                geoms = self.surface_geoms[surface]
                name = f"external_{surface}" if Path(material).is_absolute() else material
                model.geom_matid[geoms] = model.material(name).id
                # White allows the texture's own colors to show through.
                model.geom_rgba[geoms] = 1

        for name, offset in scene["camera_offset"].items():
            index = self.cameras[name]
            if offset == NOMINAL["camera_offset"][name]:
                continue
            rotation = self.nominal["cam_quat"][index]
            local_pos = np.array(offset["pos_mm"]) / 1000
            local_rot = np.empty(4)
            parent_pos = np.empty(3)
            mujoco.mju_euler2Quat(local_rot, np.deg2rad(offset["rot_deg"]), "XYZ")
            mujoco.mju_rotVecQuat(parent_pos, local_pos, rotation)
            model.cam_pos[index] += parent_pos
            mujoco.mju_mulQuat(model.cam_quat[index], rotation, local_rot)

        for item in scene["distractors"]:
            if "mesh" in item:
                continue  # Explicit evaluation meshes are compiled with the scene.
            geom = model.geom(f"distractor_{item['shape']}").id
            model.geom_pos[geom, :2] = np.array(item["pos_mm"]) / 1000
            model.geom_rgba[geom] = [*item["rgb"], 1]
            mujoco.mju_axisAngle2Quat(model.geom_quat[geom], np.array([0., 0., 1.]),
                                     np.deg2rad(item["yaw_deg"]))

    def reset_data(self, data, scene):
        peg = scene["peg_start"]
        data.qpos[self.peg_qpos:self.peg_qpos + 2] += np.array([peg["x_mm"], peg["y_mm"]]) / 1000
