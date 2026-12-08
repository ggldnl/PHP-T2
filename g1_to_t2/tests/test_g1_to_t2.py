import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_to_t2 import DATABASE_DIR
from g1_to_t2.g1_database import G1_JOINT_AXES, G1_JOINT_NAMES, Box, decode_qpos, load_clips
from g1_to_t2.robots import KEYPOINTS, T2_DOF, T2_FOOT_STICKING_LINKS, G1Kinematics, write_scene


def _encode(qpos: np.ndarray, sim_pos: np.ndarray, sim_yaw: np.ndarray):
    """Bone arrays as motion_matching.generate_database stores them."""
    n = len(qpos)
    sim_rot = Rotation.from_euler("z", sim_yaw[:, None])
    root_rot = Rotation.from_quat(qpos[:, :4], scalar_first=True)
    positions = np.zeros((n, 2 + len(G1_JOINT_NAMES), 3))
    rotations = np.zeros((n, 2 + len(G1_JOINT_NAMES), 4))
    positions[:, 0] = sim_pos
    positions[:, 1] = sim_rot.inv().apply(qpos[:, 4:7] - sim_pos)
    rotations[:, 0] = sim_rot.as_quat(scalar_first=True)
    rotations[:, 1] = (sim_rot.inv() * root_rot).as_quat(scalar_first=True)
    half = qpos[:, 7:, None] / 2.0
    rotations[:, 2:] = np.concatenate([np.cos(half), np.sin(half) * G1_JOINT_AXES], axis=-1)
    return positions, rotations


def test_decode_inverts_database_encoding():
    rng = np.random.default_rng(0)
    n = 20
    root_quat = Rotation.random(n, random_state=1).as_quat(scalar_first=True)
    root_quat *= np.sign(root_quat[:, :1])
    qpos = np.concatenate([root_quat, rng.normal(size=(n, 3)), rng.uniform(-2.5, 2.5, (n, 29))], axis=1)
    sim_pos = np.concatenate([rng.normal(size=(n, 2)), np.zeros((n, 1))], axis=1)
    decoded = decode_qpos(*_encode(qpos, sim_pos, rng.uniform(-np.pi, np.pi, n)))
    decoded[:, :4] *= np.sign(decoded[:, :1])
    np.testing.assert_allclose(decoded, qpos, atol=1e-9)


def test_t2_scene_has_keypoint_bodies(tmp_path):
    scene = tmp_path / "scene.xml"
    write_scene(scene, Box(np.array([1.0, 0.0, 0.4]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([1.0, 0.7, 0.8])))
    model = mujoco.MjModel.from_xml_path(str(scene))
    assert model.nq == 7 + T2_DOF + 7  # T2 base, joints, box
    assert model.joint(0).name == ""  # the retargeter only skips unnamed free joints
    for _, _, body in KEYPOINTS:
        model.body(body)
    for body in T2_FOOT_STICKING_LINKS:
        model.body(body)


def test_g1_keypoints_stand_on_ground():
    qpos = np.zeros((1, 36))
    qpos[0, 0] = 1.0
    qpos[0, 6] = 0.793
    keypoints = G1Kinematics().keypoints(qpos)[0]
    names = [name for name, _, _ in KEYPOINTS]
    assert abs(keypoints[names.index("left_toe"), 2]) < 0.02
    assert keypoints[names.index("left_hip"), 1] > 0.0  # left is +y


@pytest.mark.skipif(not (DATABASE_DIR / "database_g1_jump_35.bin").exists(), reason="G1 databases not downloaded")
def test_released_database_decodes_to_joint_rotations():
    clip = load_clips("jump_35")[0]
    assert clip.box is not None
    assert np.all(np.abs(clip.qpos[:, 7:]) < np.pi)
    np.testing.assert_allclose(np.linalg.norm(clip.qpos[:, :4], axis=1), 1.0, atol=1e-5)
