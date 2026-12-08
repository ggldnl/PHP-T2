"""G1 and T2 kinematics for retargeting: keypoint pairs, G1 forward kinematics, T2 scene.

Each keypoint pairs a G1 body with the T2 body at the same anatomical place. Where
the T2 has no body there (toe, palm, sole corners), the scene adds a massless
child body at that point.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from g1_to_t2 import T2_XML, g1_xml
from g1_to_t2.g1_database import G1_JOINT_NAMES, Box

# (keypoint, G1 body, T2 body). The T2 elbow bend is elbow_yaw (elbow_pitch twists the upper arm)
_SIDE_KEYPOINTS = [
    ("hip", "{s}_hip_pitch_link", "{s}_hip_pitch_link"),
    ("knee", "{s}_knee_link", "{s}_knee_pitch_link"),
    ("ankle", "{s}_ankle_intermediate_1_link", "{s}_ankle_pitch_link"),
    ("toe", "{s}_ankle_roll_sphere_5_link", "{s}_toe_keypoint"),
    ("shoulder", "{s}_shoulder_roll_link", "{s}_shoulder_roll_link"),
    ("elbow", "{s}_elbow_link", "{s}_elbow_yaw_link"),
    ("hand", "{s}_sphere_hand_link", "{s}_hand_keypoint"),
]
KEYPOINTS: list[tuple[str, str, str]] = [("pelvis", "pelvis_contour_link", "waist_yaw_link")] + [
    (f"{s}_{name}", g1.format(s=s), t2.format(s=s)) for s in ("left", "right") for name, g1, t2 in _SIDE_KEYPOINTS
]
TOE_KEYPOINTS = ["left_toe", "right_toe"]

# Sole of the T2 foot capsules: x -0.065..0.150, bottom at z -0.0325 in ankle_roll_link
_SOLE_Z = -0.0265
_SOLE_CORNERS = [(-0.05, 0.02), (-0.05, -0.02), (0.13, 0.02), (0.13, -0.02)]


def _extra_t2_bodies() -> dict[str, tuple[str, tuple[float, float, float]]]:
    """Name -> (parent body, position in parent) of the bodies added to the T2."""
    bodies = {}
    for s, sign in (("left", 1.0), ("right", -1.0)):
        bodies[f"{s}_toe_keypoint"] = (f"{s}_ankle_roll_link", (0.138, 0.0, _SOLE_Z))
        bodies[f"{s}_hand_keypoint"] = (f"{s}_wrist_roll_link", (0.0, sign * 0.10, -0.01))
        for i, (x, y) in enumerate(_SOLE_CORNERS):
            bodies[f"{s}_sole_{i}_link"] = (f"{s}_ankle_roll_link", (x, y, _SOLE_Z))
    return bodies


T2_FOOT_STICKING_LINKS = [f"{s}_sole_{i}_link" for s in ("left", "right") for i in range(len(_SOLE_CORNERS))]
T2_DOF = 31
OBJECT_NAME = "multi_boxes"  # geoms named after it count as terrain in the retargeter


class G1Kinematics:
    """World positions of the G1 keypoint bodies for configurations ``[quat_wxyz, pos, dof29]``."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(g1_xml()))
        self.data = mujoco.MjData(self.model)
        self.qpos_adr = np.array([self.model.joint(name).qposadr[0] for name in G1_JOINT_NAMES])
        self.body_ids = [self.model.body(g1).id for _, g1, _ in KEYPOINTS]

    def keypoints(self, qpos: np.ndarray) -> np.ndarray:
        out = np.empty((len(qpos), len(KEYPOINTS), 3))
        for t, q in enumerate(qpos):
            self.data.qpos[3:7] = q[:4]
            self.data.qpos[:3] = q[4:7]
            self.data.qpos[self.qpos_adr] = q[7:]
            mujoco.mj_kinematics(self.model, self.data)
            out[t] = self.data.xpos[self.body_ids]
        return out


def t2_spec() -> mujoco.MjSpec:
    """T2 with the keypoint and sole bodies, meshes resolved to absolute paths."""
    spec = mujoco.MjSpec.from_file(str(T2_XML))
    spec.meshdir = str(T2_XML.parent / "meshes")
    # The retargeter reads joint limits of named joints only, the free joint must be unnamed
    spec.joint("world_joint").name = ""
    for name, (parent, pos) in _extra_t2_bodies().items():
        spec.body(parent).add_body(name=name, pos=pos)
    return spec


def write_scene(path: Path, box: Box | None) -> None:
    """T2, a ground plane and the box as a free body (the retargeter's object, last in qpos).

    Without a box the free body holds a small cube far away, so qpos keeps one layout.
    """
    spec = t2_spec()
    spec.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[100.0, 100.0, 0.1])
    body = spec.worldbody.add_body(name=f"{OBJECT_NAME}_link")
    body.add_freejoint()
    if box is None:
        geom_pos, geom_quat, half = [0.0, 0.0, -50.0], [1.0, 0.0, 0.0, 0.0], [0.1, 0.1, 0.1]
    else:
        geom_pos, geom_quat, half = box.pos, box.quat, box.size / 2.0
    body.add_geom(
        name=f"{OBJECT_NAME}_box",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=half,
        pos=geom_pos,
        quat=geom_quat,
        rgba=[0.3, 0.7, 0.9, 0.5],
    )
    path.write_text(spec.to_xml())


def arms_down_pose(model: mujoco.MjModel) -> np.ndarray:
    """T2 joint angles with arms hanging (the zero pose holds them sideways)."""
    dof = np.zeros(T2_DOF)
    names = [model.joint(i).name for i in range(1, T2_DOF + 1)]
    dof[names.index("left_shoulder_roll_joint")] = -1.4
    dof[names.index("right_shoulder_roll_joint")] = 1.4
    return dof
