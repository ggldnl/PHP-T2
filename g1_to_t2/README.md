# G1 → T2 retargeting

[Project overview](../README.md)

Retarget PHP's G1 motion-matching databases onto the Booster T2.

PHP releases its parkour skills only as G1 motion-matching databases (`database_g1_*.bin`),
not as the human motion capture behind them. This package recovers the G1 motions from those
databases and retargets them to the T2 with OmniRetarget (`holosoma_retargeting`, in the pinned
Holosoma submodule), using each clip's box obstacle. The output is T2 clips with their boxes,
in the format the motion-matching stage reads.

## Setup

From the PHP checkout root, with Conda installed and the Holosoma submodule checked out:

```bash
bash g1_to_t2/setup_env.sh
conda activate php-g1-to-t2
```

This uses its own environment because `holosoma_retargeting` pins `numpy==2.3.5` (Python ≥ 3.11),
which conflicts with the motion-matching environment. MuJoCo is pinned to 3.8.1: with MuJoCo 4 the
retargeter no longer recognises hinge joints and silently freezes them.

The G1 databases come from the motion-matching download (`~/.cache/php-parkour/databases`, or
`PHP_MOTION_DATABASE_DIR`):

```bash
python scripts/download_assets.py databases
```

## Retarget and inspect

```bash
python -m g1_to_t2.retarget --database climb_76
python -m g1_to_t2.view --motion g1_to_t2_results/climb_76
```

`--database` takes one or more names from `DATABASES` in
[g1_database.py](g1_to_t2/g1_database.py), or `all`. The viewer runs at `http://localhost:8080` and
shows the T2, the box and the G1 keypoint targets (red), with the per-frame keypoint error.

| Option | Default | Effect |
|---|---|---|
| `--ranges` | all | Range indices to retarget |
| `--mirrored` | off | Also retarget the mirrored copies (odd ranges); the database builder can mirror them again instead |
| `--scale` | 1.0 | Scales motion and boxes together. 1.0 keeps PHP's obstacle sizes; the T2's legs are about 5% longer than the G1's |
| `--stride` | 2 | Databases are 60 FPS; 2 retargets at 30 FPS |
| `--foot-sticking-tolerance` | 0.01 | XY slack (m) of a planted foot between frames. OmniRetarget's 1 mm makes some frames infeasible |
| `--workers` | 1 | Clips solved in parallel |

Each clip is written to `g1_to_t2_results/<database>/`:

| File | Contents |
|---|---|
| `<database>_r<range>_motion.npz` | `qpos` `(T, 38)` as `[root_quat_wxyz, root_pos, dof31]` (root: `trunk`, joints in `joint_names` order), `fps`, the G1 keypoint targets and the per-frame keypoint error |
| `<database>_r<range>_terrain.json` / `.obj` | The box (`pos`, `quat`, `size`) and its mesh, in the database terrain format |

`summary.json` lists frames, solve time and keypoint errors per clip. A clip whose solve fails is
reported there and the command exits with an error after the other clips finish. Retry it with a
larger `--foot-sticking-tolerance`: `step_high_speed` needs 0.02.

## How it works

1. **Decode** ([g1_database.py](g1_to_t2/g1_database.py)). A database stores local bone rotations
   for `[Simulation, pelvis, 29 joints]`, with each joint rotation built from its angle and axis.
   The joint angles and the pelvis pose are recovered exactly. Range `i` pairs with terrain `i` of
   the skill, as in `motion_matching/scenarios/skill_registry.py`.
2. **Keypoints** ([robots.py](g1_to_t2/robots.py)). G1 forward kinematics gives 15 keypoints: pelvis,
   hips, knees, ankles, toes, shoulders, elbows and hands. Each is paired with the matching T2 body.
   The T2 elbow bend is `elbow_yaw_joint`; `elbow_pitch_joint` twists the upper arm. Toe, palm and
   sole points are added to the T2 as massless bodies.
3. **Retarget** ([retarget.py](g1_to_t2/retarget.py)). OmniRetarget's interaction-mesh solver keeps
   the keypoints' spatial relation to the box surface (ground grid for locomotion), with ground and
   box non-penetration, joint limits and foot sticking. The box is a free body locked at identity,
   as in Holosoma's object-interaction scenes.

## T2 model

`g1_to_t2/assets/t2/` holds Booster's serial T2 model (the parallel ankles and waist as plain
hinges; 31 joints) and the meshes it references. They come from colosseum-dev
(`src/colosseum/robots/t2/xmls/t2.xml`, commit `aa81311`). The scene builder unnames the free
joint, because the retargeter reads joint limits from named joints only.

## Tests

```bash
python -m pytest g1_to_t2/tests
```

The released-database test is skipped when the databases are not downloaded.
