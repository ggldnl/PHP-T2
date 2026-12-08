"""Retarget G1 motion-matching databases onto the T2 with OmniRetarget.

For every clip of a database: rebuild the G1 motion, take its keypoints (G1 body
positions) as the source skeleton, and solve OmniRetarget's interaction-mesh
retargeting for the T2 against the clip's box, so contacts with the box and the
ground carry over. Both the motion and the box are scaled by ``--scale`` (1.0 keeps
PHP's obstacle sizes).

Usage:
    python -m g1_to_t2.retarget --database climb_76
    python -m g1_to_t2.retarget --database all --workers 8
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import trimesh

from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter
from holosoma_retargeting.src.utils import extract_foot_sticking_sequence_velocity, weighted_surface_sampling

from g1_to_t2.g1_database import DATABASES, Box, G1Clip, load_clips
from g1_to_t2.robots import (
    KEYPOINTS,
    OBJECT_NAME,
    T2_DOF,
    T2_FOOT_STICKING_LINKS,
    TOE_KEYPOINTS,
    G1Kinematics,
    arms_down_pose,
    write_scene,
)

# Height of the T2 trunk (floating base) above its waist_yaw_link keypoint in the zero pose
_TRUNK_ABOVE_PELVIS = 0.166
_IDENTITY_POSE = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])  # MuJoCo free-joint order


def box_mesh(box: Box) -> trimesh.Trimesh:
    transform = trimesh.transformations.quaternion_matrix(box.quat)
    transform[:3, 3] = box.pos
    return trimesh.creation.box(extents=box.size, transform=transform)


def object_points(box: Box | None, keypoints: np.ndarray) -> np.ndarray | list[np.ndarray]:
    """Terrain points of the interaction mesh: the box surface (biased to its top), or a ground grid under the robot."""
    if box is not None:
        top = box.pos[2] + box.size[2] / 2.0
        return weighted_surface_sampling(box_mesh(box), 100, lambda p: 20 if p[2] > top - 0.02 else 1)
    grid = np.stack(np.meshgrid(np.linspace(-1, 1, 8), np.linspace(-1, 1, 8)), axis=-1).reshape(-1, 2)
    ground = np.concatenate([grid, np.zeros((len(grid), 1))], axis=1)
    pelvis_xy = keypoints[:, 0, :2]
    return [ground + np.array([x, y, 0.0]) for x, y in pelvis_xy]


def retargeter_constants(scene_xml: Path) -> SimpleNamespace:
    """The constants InteractionMeshRetargeter reads, for the T2 against a box."""
    return SimpleNamespace(
        ROBOT_URDF_FILE="",  # only used by the retargeter's own viewer
        SCENE_XML_FILE=str(scene_xml),
        OBJECT_NAME=OBJECT_NAME,
        ROBOT_DOF=T2_DOF,
        FOOT_STICKING_LINKS=T2_FOOT_STICKING_LINKS,
        DEMO_JOINTS=[name for name, _, _ in KEYPOINTS],
        JOINTS_MAPPING={name: t2 for name, _, t2 in KEYPOINTS},
        MANUAL_LB={"3": -1.0, "4": -1.0, "5": -1.0, "6": -1.0},  # base quaternion
        MANUAL_UB={"3": 1.0, "4": 1.0, "5": 1.0, "6": 1.0},
        MANUAL_COST={},
        NOMINAL_TRACKING_INDICES=np.array([], dtype=int),
    )


def keypoint_errors(scene_xml: Path, qpos: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Per-frame mean distance between the T2 keypoint bodies and their targets."""
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)
    body_ids = [model.body(t2).id for _, _, t2 in KEYPOINTS]
    errors = np.empty(len(qpos))
    for t, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        errors[t] = np.linalg.norm(data.xpos[body_ids] - targets[t], axis=1).mean()
    return errors


def retarget_clip(
    clip: G1Clip, output_dir: Path, scale: float, stride: int, foot_sticking_tolerance: float
) -> dict:
    name = f"{clip.database}_r{clip.range_index}"
    g1_qpos = clip.qpos[::stride]
    fps = clip.fps / stride
    keypoints = G1Kinematics().keypoints(g1_qpos) * scale
    box = clip.box.scaled(scale) if clip.box is not None else None

    with tempfile.TemporaryDirectory() as tmp:
        scene_xml = Path(tmp) / "scene.xml"
        write_scene(scene_xml, box)
        retargeter = InteractionMeshRetargeter(
            task_constants=retargeter_constants(scene_xml),
            object_urdf_path=None,
            foot_sticking_tolerance=foot_sticking_tolerance,
            nominal_tracking_tau=1e6,
        )

        root_quat = g1_qpos[0, :4]
        root_pos = keypoints[0, 0] + np.array([0.0, 0.0, _TRUNK_ABOVE_PELVIS])
        q_init = np.concatenate([root_pos, root_quat, arms_down_pose(retargeter.robot_model)])
        object_poses = np.tile(_IDENTITY_POSE, (len(keypoints), 1))
        points = object_points(box, keypoints)
        sticking = extract_foot_sticking_sequence_velocity(keypoints, retargeter.demo_joints, TOE_KEYPOINTS)

        started = time.time()
        raw_path = Path(tmp) / "raw.npz"
        retargeter.retarget_motion(
            human_joint_motions=keypoints,
            object_poses=object_poses,
            object_poses_augmented=object_poses,
            object_points_local_demo=points,
            object_points_local=points,
            foot_sticking_sequences=sticking,
            q_a_init=q_init,
            dest_res_path=str(raw_path),
        )
        qpos = np.load(raw_path)["qpos"]
        errors = keypoint_errors(scene_xml, qpos, keypoints)

    robot = qpos[:, : 7 + T2_DOF]
    model = retargeter.robot_model
    joint_names = [model.joint(i).name for i in range(1, T2_DOF + 1)]
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_dir / f"{name}_motion.npz",
        qpos=np.concatenate([robot[:, 3:7], robot[:, :3], robot[:, 7:]], axis=1),  # [root_quat_wxyz, root_pos, dof]
        fps=fps,
        joint_names=np.array(joint_names),
        root_body="trunk",
        keypoint_names=np.array([n for n, _, _ in KEYPOINTS]),
        target_keypoints=keypoints,
        keypoint_error=errors,
        source_database=clip.database,
        source_range=clip.range_index,
        scale=scale,
    )
    if box is not None:
        (output_dir / f"{name}_terrain.json").write_text(json.dumps(box.to_json(), indent=4))
        box_mesh(box).export(output_dir / f"{name}_terrain.obj")

    summary = {
        "clip": name,
        "frames": len(robot),
        "seconds": round(time.time() - started, 1),
        "mean_keypoint_error_m": round(float(errors.mean()), 4),
        "max_keypoint_error_m": round(float(errors.max()), 4),
    }
    print(summary, flush=True)
    return summary


def _run(args: tuple[G1Clip, Path, float, int, float]) -> dict:
    clip = args[0]
    try:
        return retarget_clip(*args)
    except RuntimeError as error:  # an infeasible solve fails the clip, not the batch
        summary = {"clip": f"{clip.database}_r{clip.range_index}", "error": str(error)}
        print(summary, flush=True)
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--database", nargs="+", required=True, help=f"'all' or any of: {', '.join(DATABASES)}")
    parser.add_argument("--ranges", type=int, nargs="*", help="Only these range indices (default: all)")
    parser.add_argument("--mirrored", action="store_true", help="Also retarget the mirrored copies (odd ranges)")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale of motion and boxes (T2/G1 legs: ~1.05)")
    parser.add_argument("--stride", type=int, default=2, help="Keep every n-th 60 FPS database frame")
    parser.add_argument(
        "--foot-sticking-tolerance", type=float, default=0.01, help="XY slack (m) of a planted foot between frames"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("g1_to_t2_results"))
    parser.add_argument("--workers", type=int, default=1, help="Clips solved in parallel")
    args = parser.parse_args()

    databases = list(DATABASES) if args.database == ["all"] else args.database
    jobs = []
    for database in databases:
        for clip in load_clips(database, mirrored=args.mirrored):
            if args.ranges is None or clip.range_index in args.ranges:
                jobs.append((clip, args.output_dir / database, args.scale, args.stride, args.foot_sticking_tolerance))
    if not jobs:
        parser.error("No clips selected")

    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            summaries = list(pool.map(_run, jobs))
    else:
        summaries = [_run(job) for job in jobs]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summaries, indent=2))
    failed = [s["clip"] for s in summaries if "error" in s]
    if failed:
        raise SystemExit(f"{len(failed)} of {len(summaries)} clips failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
