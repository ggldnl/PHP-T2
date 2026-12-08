"""Play retargeted T2 clips in the browser, with their box and the G1 keypoint targets.

Usage:
    python -m g1_to_t2.view --motion g1_to_t2_results/climb_76
    python -m g1_to_t2.view --motion g1_to_t2_results/climb_76/climb_76_r0_motion.npz
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import viser

from g1_to_t2.retarget import box_mesh
from g1_to_t2.g1_database import Box
from g1_to_t2.robots import t2_spec


class T2Scene:
    """T2 visual meshes in viser, posed from MuJoCo forward kinematics."""

    def __init__(self, server: viser.ViserServer) -> None:
        self.model = t2_spec().compile()
        self.data = mujoco.MjData(self.model)
        self.frames = {}
        m = self.model
        for g in range(m.ngeom):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] != 1:
                continue
            body = m.geom_bodyid[g]
            if body not in self.frames:
                self.frames[body] = server.scene.add_frame(f"/t2/{m.body(body).name}", show_axes=False)
            mesh_id = m.geom_dataid[g]
            v0, nv = m.mesh_vertadr[mesh_id], m.mesh_vertnum[mesh_id]
            f0, nf = m.mesh_faceadr[mesh_id], m.mesh_facenum[mesh_id]
            mesh = trimesh.Trimesh(m.mesh_vert[v0 : v0 + nv], m.mesh_face[f0 : f0 + nf], process=False)
            mesh.visual.face_colors = (np.array(m.geom_rgba[g]) * 255).astype(np.uint8)
            server.scene.add_mesh_trimesh(
                f"/t2/{m.body(body).name}/geom_{g}", mesh, position=m.geom_pos[g], wxyz=m.geom_quat[g]
            )

    def set_qpos(self, q: np.ndarray) -> None:
        """``q`` is ``[root_quat_wxyz, root_pos, dof]``."""
        self.data.qpos[:3] = q[4:7]
        self.data.qpos[3:7] = q[:4]
        self.data.qpos[7:] = q[7:]
        mujoco.mj_kinematics(self.model, self.data)
        for body, frame in self.frames.items():
            frame.position = self.data.xpos[body]
            frame.wxyz = self.data.xquat[body]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--motion", type=Path, required=True, help="A *_motion.npz or a folder of them")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    files = sorted(args.motion.glob("*_motion.npz")) if args.motion.is_dir() else [args.motion]
    if not files:
        parser.error(f"No *_motion.npz in {args.motion}")

    server = viser.ViserServer(port=args.port)
    server.scene.add_grid("/grid", width=20.0, height=20.0, cell_size=0.5)
    robot = T2Scene(server)
    clip = server.gui.add_dropdown("Clip", [f.name.removesuffix("_motion.npz") for f in files])
    frame = server.gui.add_slider("Frame", min=0, max=1, step=1, initial_value=0)
    playing = server.gui.add_checkbox("Playing", True)
    show_targets = server.gui.add_checkbox("G1 keypoints", True)
    error_text = server.gui.add_text("Keypoint error (m)", "", disabled=True)

    state = {}

    def load(name: str) -> None:
        path = next(f for f in files if f.name == f"{name}_motion.npz")
        data = np.load(path)
        state.update(qpos=data["qpos"], targets=data["target_keypoints"], errors=data["keypoint_error"])
        state["fps"] = float(data["fps"])
        terrain = path.with_name(f"{name}_terrain.json")
        if terrain.exists():
            meta = json.loads(terrain.read_text())
            box = Box(np.array(meta["pos"]), np.array(meta["quat"]), np.array(meta["size"]))
            server.scene.add_mesh_simple("/box", *_mesh_arrays(box_mesh(box)), color=(80, 170, 230), opacity=0.6)
        else:
            server.scene.add_frame("/box", show_axes=False)
        frame.max = len(state["qpos"]) - 1
        frame.value = 0

    clip.on_update(lambda _: load(clip.value))
    load(clip.value)

    while True:
        t = int(frame.value)
        robot.set_qpos(state["qpos"][t])
        server.scene.add_point_cloud(
            "/targets", state["targets"][t], colors=(230, 60, 60), point_size=0.03, visible=show_targets.value
        )
        error_text.value = f"{state['errors'][t]:.3f}"
        if playing.value:
            frame.value = (t + 1) % len(state["qpos"])
        time.sleep(1.0 / state["fps"])


def _mesh_arrays(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.uint32)


if __name__ == "__main__":
    main()
