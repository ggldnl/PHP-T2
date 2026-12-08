"""Read PHP's G1 motion-matching databases back into G1 joint trajectories.

A database (written by ``motion_matching.generate_database``) stores, per frame,
local bone rotations for ``[Simulation, pelvis, 29 G1 joints]``. Joint rotations
are ``from_angle_axis(dof, axis)``, so the joint angles are recovered exactly, and
the pelvis pose is its local transform composed with the simulation bone.

Every source clip is stored twice, as adjacent ranges: as recorded and mirrored.
Range ``i`` pairs with terrain ``i`` of the skill's terrain list.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from g1_to_t2 import DATABASE_DIR

# Joint order of the G1 URDF the databases were built from (motion_matching.metadata.constants)
G1_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
_PITCH, _ROLL, _YAW = [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]
G1_JOINT_AXES = np.array(
    [_PITCH, _ROLL, _YAW, _PITCH, _PITCH, _ROLL] * 2
    + [_YAW, _ROLL, _PITCH]
    + [_PITCH, _ROLL, _YAW, _PITCH, _ROLL, _PITCH, _YAW] * 2
)

DATABASE_FPS = 60.0

_STEP = ["terrain/step/box_mirror.obj", "terrain/step/box.obj"]


def _pair(folder: str) -> list[str]:
    return [f"terrain/{folder}/box.obj", f"terrain/{folder}/box_mirror.obj"]


# Database name -> terrain per range, as in motion_matching/scenarios/skill_registry.py.
# climb_94's descent uses box_xy_swapped there, the same box with x/y relabelled.
DATABASES: dict[str, list[str]] = {
    "locomotion": [],
    "step": _STEP,
    "step_high_speed": _STEP,
    "climb_58": _pair("climb_58") * 3,
    "climb_76": _pair("climb_76"),
    "climb_76_high_speed_up": _pair("climb_76_high_speed"),
    "climb_76_high_speed_down": _pair("climb_76"),
    "climb_94": _pair("climb_94"),
    "climb_94_high_speed": _pair("climb_94"),
    "climb_134": _pair("climb_134"),
    "roll_78": _pair("roll_78"),
    "roll_90": _pair("roll_90"),
    "roll_136_high_speed": _pair("roll_136"),
    "hurdle": _pair("hurdle"),
    "dash_vault_76_0.75x": _pair("dash_vault"),
    "speed_vault_0.7x": _pair("speed_vault"),
    "cat_vault": _pair("cat_vault"),
    "jump_35": _pair("jump"),
    "drop_92": _pair("drop_92"),
}


@dataclass
class Box:
    """Box obstacle: center position, wxyz orientation and full extents, in metres."""

    pos: np.ndarray
    quat: np.ndarray
    size: np.ndarray

    def scaled(self, s: float) -> Box:
        return Box(self.pos * s, self.quat.copy(), self.size * s)

    def to_json(self) -> dict:
        return {"pos": self.pos.tolist(), "quat": self.quat.tolist(), "size": self.size.tolist()}


@dataclass
class G1Clip:
    """One database range as G1 configurations ``[root_quat_wxyz, root_pos, dof29]``."""

    database: str
    range_index: int
    qpos: np.ndarray
    fps: float
    box: Box | None


def read_database(path: Path) -> dict[str, np.ndarray]:
    """Parse the binary layout written by ``motion_matching.generate_database``."""
    with open(path, "rb") as f:

        def matrix(width: int, dtype=np.float32) -> np.ndarray:
            rows, cols = struct.unpack("II", f.read(8))
            count = rows * cols * width
            data = np.frombuffer(f.read(count * np.dtype(dtype).itemsize), dtype=dtype)
            return data.reshape((rows, cols, width) if width > 1 else (rows, cols))

        def vector() -> np.ndarray:
            (size,) = struct.unpack("I", f.read(4))
            return np.frombuffer(f.read(size * 4), dtype=np.int32)

        db = {"positions": matrix(3)}
        matrix(3)  # velocities
        db["rotations"] = matrix(4)
        matrix(3)  # angular velocities
        db["parents"] = vector()
        db["range_starts"] = vector()
        db["range_stops"] = vector()
    return db


def _quat_rotate(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(q_wxyz, scalar_first=True).apply(v)


def decode_qpos(positions: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    """Bone arrays of one range -> ``(T, 36)`` G1 configurations."""
    sim_pos, sim_rot = positions[:, 0], rotations[:, 0]
    root_pos = sim_pos + _quat_rotate(sim_rot, positions[:, 1])
    root_rot = (
        Rotation.from_quat(sim_rot, scalar_first=True) * Rotation.from_quat(rotations[:, 1], scalar_first=True)
    ).as_quat(scalar_first=True)

    joint_rot = rotations[:, 2:]
    angle = 2.0 * np.arctan2(np.sum(joint_rot[..., 1:] * G1_JOINT_AXES, axis=-1), joint_rot[..., 0])
    dof = (angle + np.pi) % (2.0 * np.pi) - np.pi
    return np.concatenate([root_rot, root_pos, dof], axis=1)


def load_box(terrain_obj: str) -> Box:
    with open(DATABASE_DIR / Path(terrain_obj).with_suffix(".json")) as f:
        meta = json.load(f)
    return Box(np.array(meta["pos"]), np.array(meta["quat"]), np.array(meta["size"]))


def load_clips(database: str, mirrored: bool = False) -> list[G1Clip]:
    """All clips of a database; mirrored copies (odd ranges) only when asked."""
    if database not in DATABASES:
        raise KeyError(f"Unknown database {database!r}, choose from {sorted(DATABASES)}")
    db = read_database(DATABASE_DIR / f"database_g1_{database}.bin")
    if db["positions"].shape[1] != len(G1_JOINT_NAMES) + 2:
        raise ValueError(f"Expected {len(G1_JOINT_NAMES) + 2} bones, got {db['positions'].shape[1]}")

    terrains = DATABASES[database]
    nranges = len(db["range_starts"])
    if terrains and len(terrains) != nranges:
        raise ValueError(f"{database}: {nranges} ranges but {len(terrains)} terrains")

    clips = []
    for i, (start, stop) in enumerate(zip(db["range_starts"], db["range_stops"])):
        if i % 2 == 1 and not mirrored:
            continue
        qpos = decode_qpos(db["positions"][start:stop], db["rotations"][start:stop])
        box = load_box(terrains[i]) if terrains else None
        clips.append(G1Clip(database, i, qpos, DATABASE_FPS, box))
    return clips
