# python eval.py --obstruction_root asset_release_v1.1/Obstruction_mini_1/benchmark_eval --method fcl --pitch 0.025
# python eval.py --obstruction_root asset_release_v1.1/Obstruction_mini_1/benchmark_eval --method grn
# python eval.py --obstruction_root asset_release_v1.1/Obstruction_mini_1/benchmark_eval --method cbn
# python eval.py --obstruction_root asset_release_v1.1/Obstruction_mini_1/benchmark_eval --method cbn --robot_to_model_t -0.7 0.0 -0.1
# python eval.py --obstruction_root asset_release_v1.1/Obstruction_mini_1/benchmark_eval --method scn
# python eval.py --obstruction_root asset_release_v1.1/Obstruction_mini_1/benchmark_eval --method scn --robot_to_model_t -0.7 0.0 -0.1
# python eval.py --obstruction_root asset_release_v1.4/Obstruction_sam3d_test --method sam3d --sam3d_root asset_release_v1.4/Obstruction_sam3d_test/sam3d_recon
import argparse
import csv
import json
import pickle
import re
import subprocess
import sys
import tempfile
import yaml
from datetime import datetime
from pathlib import Path
from time import time
from typing import Dict, List, Optional, Set, Tuple

import h5py
import numpy as np
import open3d as o3d
import torch
import trimesh
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryF1Score,
    BinaryPrecision,
    BinaryRecall,
    BinarySpecificity,
    MultilabelAccuracy,
    MultilabelAUROC,
    MultilabelAveragePrecision,
    MultilabelF1Score,
    MultilabelPrecision,
    MultilabelRecall,
    MultilabelSpecificity,
)
from pykin.collision.collision_manager import CollisionManager
from pykin.kinematics.transform import Transform
from pykin.robots.single_arm import SingleArm

from pred_stat import (
    ArrayTriple,
    _parse_t_ratio,
    _scene_category,
    _t_index,
    compute_collision_metrics,
    compute_feasibility_metrics,
    compute_visibility_metrics,
    pad_and_concat,
)

GRN_PATH = "third_party/geometric_reasoning_networks"
sys.path.append(GRN_PATH)
from Network import GRN

SCN_PATH = "third_party/SceneCollisionNet/scenecollisionnet"
CBN_PATH = "third_party/cabinet/src"
sys.path.append(f"{SCN_PATH}")
sys.path.append(f"{CBN_PATH}")
try:
    from policy.robot import Robot
    from policy.collision_checker_custom import CabinetSceneCollisionChecker, NNSceneCollisionChecker
except ImportError:
    Robot = CabinetSceneCollisionChecker = NNSceneCollisionChecker = None

# Wrist camera-mount box: name of the extra collision object in the urdf-mode
# robot manager. Mirrors the GT generator (fetch_mesh_curobo_go.py CAM_BOX_NAME);
# spec (link/xyz/size) is read from each h5's `cam_box` dataset attrs.
CAM_BOX_NAME = "cam_box"


def _read_cam_box(f: h5py.File) -> Optional[Dict[str, np.ndarray]]:
    """Return {'link', 'xyz', 'size'} when this task was generated with the wrist
    cam box on, else None (box off or legacy h5 without the dataset)."""
    if "cam_box" not in f:
        return None
    if not bool(np.asarray(f["cam_box"])[()]):
        return None
    attrs = f["cam_box"].attrs
    link = attrs["link"]
    if isinstance(link, (bytes, np.bytes_)):
        link = link.decode("utf-8")
    return {
        "link": str(link),
        "xyz": np.asarray(attrs["xyz"], dtype=np.float64),
        "size": np.asarray(attrs["size"], dtype=np.float64),
    }


def _pred_out_path(log_dir: Path, root: Path, h5_path: Path) -> Path:
    """Mirror the input scene hierarchy under log_dir: e.g.
    <root>/<Category>/<Scene>/obstruction_data_t<N>.h5
    -> <log_dir>/<Category>/<Scene>/obstruction_data_t<N>_pred.h5"""
    rel = h5_path.relative_to(root)
    return log_dir / rel.parent / (h5_path.stem + "_pred.h5")


def _grn_pred_out_path(log_dir: Path, root: Path, h5_path: Path) -> Path:
    """GRN-specific output path. Source files live at
    <root>/<Category>/<Scene>/grn/grouped_data_t<N>.h5; we drop the trailing
    'grn/' segment and rename the stem so the output matches the fcl/cbn/scn
    layout consumed by FetchMeshCuroboGORun.load_prediction_h5:
    <log_dir>/<Category>/<Scene>/obstruction_data_t<N>_pred.h5"""
    rel = h5_path.relative_to(root)
    parent_parts = list(rel.parent.parts)
    if parent_parts and parent_parts[-1] == "grn":
        parent_parts = parent_parts[:-1]
    stem = h5_path.stem
    if stem.startswith("grouped_data_"):
        stem = "obstruction_data_" + stem[len("grouped_data_"):]
    return log_dir.joinpath(*parent_parts, stem + "_pred.h5")


# Datasets copied verbatim from the source obstruction h5 into each pred h5
# (same set as VORM's save_output_h5), so downstream metric analysis can slice
# by visibility / link / target without re-opening the source files.
SOURCE_PASSTHROUGH_KEYS = ("link_collision", "link_names", "obs_ids", "target", "visibility")


def _write_pred_h5(out_path: Path, source_h5: Optional[Path] = None, **datasets) -> None:
    """Write a per-scene-task prediction h5. Pass any of:
    collision_label/pred/prob, feasibility_label/pred/prob. None values are
    skipped. Everything is stored as float32 (matching the in-memory
    convention, so a torchmetrics pass over reloaded files needs no cast).
    When source_h5 is given, SOURCE_PASSTHROUGH_KEYS datasets present in it are
    copied as-is (dtype/shape/attrs preserved; missing keys are skipped)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as lf:
        for k, v in datasets.items():
            if v is None:
                continue
            lf.create_dataset(k, data=np.asarray(v).astype(np.float32))
        if source_h5 is not None:
            with h5py.File(source_h5, "r") as src:
                for key in SOURCE_PASSTHROUGH_KEYS:
                    if key in src and key not in lf:
                        src.copy(key, lf)


def build_pykin_world_from_ply(
    ply_path: Path,
    pitch: float,
) -> Tuple[CollisionManager, Dict[int, trimesh.Trimesh], Dict[int, np.ndarray]]:
    pcd = o3d.t.io.read_point_cloud(str(ply_path))
    if "positions" not in pcd.point:
        raise ValueError(f"positions not found in point cloud: {ply_path}")
    if "id" not in pcd.point:
        raise ValueError(f"id not found in point cloud: {ply_path}")

    xyz = pcd.point["positions"].numpy().astype(np.float32)
    rgb = pcd.point["colors"].numpy().astype(np.float64) if "colors" in pcd.point else np.zeros((xyz.shape[0], 3), dtype=np.float64)
    if rgb.size > 0 and rgb.max() <= 1.0:
        rgb = rgb * 255.0
    pid = pcd.point["id"].numpy().astype(np.int32).reshape(-1)

    world_collision = CollisionManager()
    mesh_map: Dict[int, trimesh.Trimesh] = {}
    color_map: Dict[int, np.ndarray] = {}
    h_mat = Transform().h_mat

    for obj_id in np.unique(pid):
        obj_id = int(obj_id)
        pts = xyz[pid == obj_id]
        if pts.shape[0] < 4:
            continue
        try:
            mesh = trimesh.voxel.ops.points_to_marching_cubes(trimesh.PointCloud(pts).vertices, pitch=pitch)
            world_collision.add_object(name=str(obj_id), gtype="mesh", gparam=mesh, h_mat=h_mat)
            mesh_map[obj_id] = mesh
            obj_rgb = rgb[pid == obj_id]
            if obj_rgb.shape[0] > 0:
                color_map[obj_id] = np.clip(np.mean(obj_rgb, axis=0), 0.0, 255.0)
        except Exception as exc:
            print(f"[WARN] Failed mesh conversion for id={obj_id} at {ply_path}: {exc}")

    return world_collision, mesh_map, color_map


def build_pykin_robot_from_pc_robot_ply(
    ply_path: Path,
    pitch: float,
) -> Tuple[CollisionManager, Optional[trimesh.Trimesh]]:
    """Build a pykin robot CollisionManager from a per-row pc_robot ply via marching
    cubes. The pc_robot ply already encodes the current qpos (it's the rendered
    robot surface), so no URDF/FK is needed. Returns (manager, mesh); mesh is
    None when the point cloud is too sparse or meshing fails."""
    pcd = o3d.t.io.read_point_cloud(str(ply_path))
    if "positions" not in pcd.point:
        raise ValueError(f"positions not found in point cloud: {ply_path}")
    xyz = pcd.point["positions"].numpy().astype(np.float32)

    manager = CollisionManager(is_robot=True)
    if xyz.shape[0] < 4:
        print(f"[WARN] pc_robot too sparse to mesh ({xyz.shape[0]} pts): {ply_path}")
        return manager, None
    try:
        mesh = trimesh.voxel.ops.points_to_marching_cubes(
            trimesh.PointCloud(xyz).vertices, pitch=pitch
        )
    except Exception as exc:
        print(f"[WARN] Failed pc_robot mesh conversion at {ply_path}: {exc}")
        return manager, None
    manager.add_object(name="robot", gtype="mesh", gparam=mesh, h_mat=Transform().h_mat)
    return manager, mesh


def visualize_trimesh_pred_collision(
    pykin_robot: Optional[SingleArm],
    pykin_robot_collision: CollisionManager,
    pred_ids: np.ndarray,
    mesh_map: Dict[int, trimesh.Trimesh],
    world_color_map: Dict[int, np.ndarray],
    robot_color: np.ndarray,
    robot_mesh: Optional[trimesh.Trimesh] = None,
) -> None:
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.axis())

    if pykin_robot is not None:
        # URDF mode: iterate link meshes placed by FK
        for link, info in pykin_robot.info[pykin_robot_collision.geom].items():
            gtype, mesh_data, h_mat = info[1], info[2], info[3]
            if gtype != "mesh":
                continue
            meshes = mesh_data if isinstance(mesh_data, list) else [mesh_data]
            for mesh in meshes:
                if not isinstance(mesh, trimesh.Trimesh):
                    continue
                m = mesh.copy()
                m.apply_transform(h_mat)
                if isinstance(m.visual, trimesh.visual.texture.TextureVisuals):
                    m.visual = m.visual.to_color()
                rc = np.clip(robot_color, 0.0, 255.0).astype(np.uint8)
                m.visual.face_colors = [int(rc[0]), int(rc[1]), int(rc[2]), 220]
                scene.add_geometry(m)
    elif robot_mesh is not None:
        # pc mode: single marching-cubes mesh built from pc_robot ply
        m = robot_mesh.copy()
        if isinstance(m.visual, trimesh.visual.texture.TextureVisuals):
            m.visual = m.visual.to_color()
        rc = np.clip(robot_color, 0.0, 255.0).astype(np.uint8)
        m.visual.face_colors = [int(rc[0]), int(rc[1]), int(rc[2]), 220]
        scene.add_geometry(m)

    for obj_id in pred_ids.tolist():
        obj_id = int(obj_id)
        if obj_id not in mesh_map:
            continue
        m = mesh_map[obj_id].copy()
        if isinstance(m.visual, trimesh.visual.texture.TextureVisuals):
            m.visual = m.visual.to_color()
        wc = np.clip(world_color_map.get(obj_id, np.array([220.0, 60.0, 60.0])), 0.0, 255.0).astype(np.uint8)
        m.visual.face_colors = [int(wc[0]), int(wc[1]), int(wc[2]), 220]
        scene.add_geometry(m)

    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp_file:
        scene_pickle = Path(tmp_file.name)
    with scene_pickle.open("wb") as f:
        pickle.dump(scene, f, protocol=pickle.HIGHEST_PROTOCOL)
    subprocess.run(
        [sys.executable, "-c",
         "import pickle,sys\nwith open(sys.argv[1],'rb') as f: scene=pickle.load(f)\nscene.show()",
         str(scene_pickle)],
        check=False,
    )
    try:
        scene_pickle.unlink(missing_ok=True)
    except OSError:
        pass


def build_fcl_arrays(
    obstruction_root: str,
    pitch: float,
    log_dir: Optional[Path],
    visualize: bool = False,
    robot_geom: str = "urdf",
    threshold: float = 0.5,
    world_geom: str = "mc",
    sam3d_root: Optional[Path] = None,
) -> Tuple[ArrayTriple, ArrayTriple]:
    """world_geom selects the scene representation fed to FCL: marching-cubes
    surface meshes (mc), CabiNet-style occupancy maps materialized as 1-pitch
    box-union meshes (occ), or SAM-3D reconstructed objects + pc_cam scene
    (sam3d, needs sam3d_root). Robot side and checking are identical for
    all. sam3d reads demo_fetchbench_sam3d.py's eval-ready pc_cam_sam3d_t*.ply
    (already downsampled to pc_voxel_size + scene-merged, same schema as pc_cam)
    and meshes it with the same build_pykin_world_from_ply as mc — no data prep
    here. The offline recon wall time recorded per task
    (recon_time_t*.json) is added to the cache-miss row's collision_time — the
    same place mc meshing time lands."""
    if robot_geom not in ("urdf", "pc"):
        raise ValueError(f"Unknown robot_geom: {robot_geom!r} (expected 'urdf' or 'pc')")
    if world_geom not in ("mc", "occ", "sam3d"):
        raise ValueError(f"Unknown world_geom: {world_geom!r} (expected 'mc', 'occ' or 'sam3d')")
    if world_geom == "sam3d" and sam3d_root is None:
        raise ValueError("world_geom='sam3d' requires sam3d_root")
    root = Path(obstruction_root).resolve()
    h5_files = sorted(root.rglob("obstruction_data_t*.h5"))
    if not h5_files:
        raise FileNotFoundError(f"No obstruction_data_t*.h5 found under: {root}")

    # URDF-mode shared robot kinematics; in pc mode the robot CollisionManager is
    # built per row from pc_robot ply (cached below), so URDF setup is skipped.
    pykin_robot: Optional[SingleArm] = None
    pykin_robot_collision_urdf: Optional[CollisionManager] = None
    if robot_geom == "urdf":
        config_file = root.parent / "config.yaml"
        if not config_file.exists():
            raise FileNotFoundError(f"config.yaml not found: {config_file}")
        with open(config_file) as f:
            rcm = yaml.safe_load(f)['obs_data_gen']['robot_collision_model']
        pykin_robot = SingleArm(
            f_name=f'InfiniGym/{rcm["robot_path"]}',
            offset=Transform(pos=rcm['offset']['pos'], rot=rcm['offset']['rot']),
            has_gripper=rcm['has_gripper'],
            gripper_name=rcm['gripper_name'],
        )
        pykin_robot.setup_link_name(base_name=rcm['base_name'], eef_name=rcm['eef_name'])
        pykin_robot_collision_urdf = CollisionManager(is_robot=True)
        pykin_robot_collision_urdf.setup_robot_collision(pykin_robot, geom=rcm['geom'])

    world_cache: Dict[str, Tuple[CollisionManager, Dict[int, trimesh.Trimesh], Dict[int, np.ndarray]]] = {}
    all_c_labels: List[np.ndarray] = []
    all_c_preds: List[np.ndarray] = []
    all_c_times: List[np.ndarray] = []
    all_c_cats: List[np.ndarray] = []
    all_c_tidx: List[np.ndarray] = []
    all_f_labels: List[np.ndarray] = []
    all_f_preds: List[np.ndarray] = []
    all_f_times: List[np.ndarray] = []
    all_f_cats: List[np.ndarray] = []
    all_f_tidx: List[np.ndarray] = []

    for h5_path in h5_files:
        print(f"[INFO] Processing {h5_path}")
        category = _scene_category(h5_path, root)
        t_idx = _t_index(h5_path)
        with h5py.File(h5_path, "r") as f:
            qpos = np.asarray(f["qpos"], dtype=np.float32)
            collision_label = np.asarray(f["collision"], dtype=np.bool_)
            pc_cam_list = [
                v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v)
                for v in np.asarray(f["pc_cam"])
            ]
            pc_robot_list = [
                v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v)
                for v in np.asarray(f["pc_robot"])
            ]
            cam_box = _read_cam_box(f)

        # GT for this task was generated with the wrist cam-mount box attached, so
        # the urdf-mode prediction robot gets the identical box (per-task spec from
        # the h5). In pc mode the box surface points are already in pc_robot ply.
        cam_box_T = None
        if robot_geom == "urdf":
            if cam_box is not None:
                # add_object replaces an existing entry, so per-task size changes are safe
                pykin_robot_collision_urdf.add_object(
                    name=CAM_BOX_NAME, gtype="box",
                    gparam=tuple(cam_box["size"]), h_mat=np.eye(4))
                cam_box_T = np.eye(4)
                cam_box_T[:3, 3] = cam_box["xyz"]
            elif CAM_BOX_NAME in pykin_robot_collision_urdf._objs:
                pykin_robot_collision_urdf.remove_object(CAM_BOX_NAME)

        collision_pred = np.zeros_like(collision_label, dtype=np.float32)
        collision_time = np.zeros(len(qpos), dtype=np.float32)
        scene_dir = h5_path.parent

        for i, (row_qpos, pc_cam_rel, pc_robot_rel) in enumerate(zip(qpos, pc_cam_list, pc_robot_list)):
            t0 = time()
            robot_mesh: Optional[trimesh.Trimesh] = None
            if robot_geom == "urdf":
                q = np.asarray(row_qpos, dtype=np.float32)
                if q.shape[0] > 7:
                    q = q[:7]
                pykin_robot.set_transform(q)
                pykin_robot.open_gripper()
                for link, info in pykin_robot.info[pykin_robot_collision_urdf.geom].items():
                    if link in pykin_robot_collision_urdf._objs:
                        pykin_robot_collision_urdf.set_transform(name=link, h_mat=info[3])
                if cam_box is not None:
                    # T_base_box = FK(link) @ T_xyz, same formula as the GT generator
                    link_h = np.asarray(pykin_robot.forward_kin(q)[cam_box["link"]].h_mat)
                    pykin_robot_collision_urdf.set_transform(
                        name=CAM_BOX_NAME, h_mat=link_h @ cam_box_T)
                pykin_robot_collision = pykin_robot_collision_urdf
            else:  # pc
                # pc_robot ply is unique per row (per-qpos rendered surface), so
                # caching gives no reuse and only accumulates memory — build and
                # discard per row
                pykin_robot_collision, robot_mesh = build_pykin_robot_from_pc_robot_ply(
                    (scene_dir / pc_robot_rel).resolve(), pitch
                )

            # sam3d: the offline recon wall time (sidecar) lands on the
            # cache-miss row, mirroring how mc meshing time lands there.
            recon_extra_s = 0.0
            cache_key = str((scene_dir / pc_cam_rel).resolve())
            if cache_key not in world_cache:
                if world_geom == "sam3d":
                    eval_ply, recon_time_json = _sam3d_recon_paths(
                        h5_path, root, sam3d_root)
                    if not eval_ply.is_file():
                        raise FileNotFoundError(
                            f"SAM-3D eval ply missing: {eval_ply} "
                            f"(run demo_fetchbench_sam3d.py first)")
                    # eval ply is already downsampled + scene-merged with pc_cam's
                    # schema, so the mc builder meshes it verbatim
                    world_cache[cache_key] = build_pykin_world_from_ply(eval_ply, pitch)
                    if not recon_time_json.is_file():
                        raise FileNotFoundError(
                            f"recon timing sidecar missing: {recon_time_json} "
                            f"(re-run demo_fetchbench_sam3d.py to regenerate)")
                    with recon_time_json.open() as jf:
                        recon_extra_s = float(json.load(jf)["total_s"])
                else:
                    world_builder = (build_pykin_world_from_ply if world_geom == "mc"
                                     else build_occ_world_from_ply)
                    world_cache[cache_key] = world_builder(Path(cache_key), pitch)
            pykin_world_collision, world_mesh_map, world_color_map = world_cache[cache_key]

            if len(pykin_robot_collision._objs) == 0:
                # pc mode with empty/sparse robot ply: no collidable robot geometry
                collision_time[i] = time() - t0 + recon_extra_s
                continue

            result, names = pykin_robot_collision.in_collision_other(pykin_world_collision, return_names=True)
            collision_time[i] = time() - t0 + recon_extra_s

            if result:
                for _, world_name in names:
                    try:
                        obj_id = int(world_name)
                        if 0 <= obj_id < collision_pred.shape[1]:
                            collision_pred[i, obj_id] = 1.0
                    except ValueError:
                        continue

                if visualize:
                    pred_ids = np.where(collision_pred[i])[0]
                    label_ids = np.where(collision_label[i])[0]
                    if pred_ids.tolist() != label_ids.tolist():
                        print(f"\t[DEBUG] Mismatch at row {i}: label={label_ids.tolist()}, pred={pred_ids.tolist()}")
                        pcd_robot = o3d.t.io.read_point_cloud(str(scene_dir / pc_robot_rel))
                        if "colors" in pcd_robot.point:
                            robot_colors = pcd_robot.point["colors"].numpy().astype(np.float64)
                            if robot_colors.size > 0 and robot_colors.max() <= 1.0:
                                robot_colors = robot_colors * 255.0
                            robot_color = np.clip(np.mean(robot_colors, axis=0), 0.0, 255.0)
                        else:
                            robot_color = np.array([30.0, 160.0, 30.0])
                        visualize_trimesh_pred_collision(
                            pykin_robot, pykin_robot_collision, pred_ids,
                            world_mesh_map, world_color_map, robot_color,
                            robot_mesh=robot_mesh,
                        )

        # Continuous-prob formulation (FCL: prob == pred in {0,1}, so results match
        # the previous binary derivation bit-for-bit):
        #   feasible iff no object collides  ⟺  max collision prob < threshold
        #   feas_prob > 1 - threshold  ⟺  ~any(collision_prob >= threshold)
        # feas_label = (~collision_label.any(axis=1)).reshape(-1, 1).astype(np.float32)
        # feas_pred = (~collision_pred.astype(bool).any(axis=1)).reshape(-1, 1).astype(np.float32)
        feas_label = (~collision_label.any(axis=1)).reshape(-1, 1).astype(np.float32)
        feas_prob = (1.0 - collision_pred.max(axis=1)).reshape(-1, 1).astype(np.float32)  # FCL: prob==pred
        feas_pred = (feas_prob > 1.0 - threshold).astype(np.float32)
        feas_time = collision_time

        if log_dir is not None:
            # FCL is binary (no probability), so collision_prob == collision_pred.
            _write_pred_h5(
                _pred_out_path(log_dir, root, h5_path),
                source_h5=h5_path,
                collision_label=collision_label,
                collision_pred=collision_pred,
                collision_prob=collision_pred,
                feasibility_label=feas_label,
                feasibility_pred=feas_pred,
                feasibility_prob=feas_prob,
            )
        cats_c = np.full(collision_label.shape[0], category, dtype=object)
        cats_f = np.full(feas_label.shape[0], category, dtype=object)
        tidx_c = np.full(collision_label.shape[0], t_idx, dtype=np.int32)
        tidx_f = np.full(feas_label.shape[0], t_idx, dtype=np.int32)
        all_c_labels.append(collision_label)
        all_c_preds.append(collision_pred)
        all_c_times.append(collision_time)
        all_c_cats.append(cats_c)
        all_c_tidx.append(tidx_c)
        all_f_labels.append(feas_label)
        all_f_preds.append(feas_pred)
        all_f_times.append(feas_time)
        all_f_cats.append(cats_f)
        all_f_tidx.append(tidx_f)

        if robot_geom == "pc":
            # pc_cam plys are per-task, so entries are never reused after this
            # file; without this the cache grows unboundedly over 1000+ files
            # and the process gets OOM-killed
            world_cache.clear()

    c_result = pad_and_concat(all_c_labels, all_c_preds, all_c_times, all_c_cats, all_c_tidx)
    f_result = pad_and_concat(all_f_labels, all_f_preds, all_f_times, all_f_cats, all_f_tidx)
    return c_result, f_result


def _voxel_centers(vg: "o3d.geometry.VoxelGrid") -> np.ndarray:
    """World-frame centers of all occupied voxels of an Open3D VoxelGrid."""
    voxels = vg.get_voxels()
    if not voxels:
        return np.zeros((0, 3), dtype=np.float64)
    idx = np.asarray([v.grid_index for v in voxels], dtype=np.float64)
    return np.asarray(vg.origin, dtype=np.float64) + (idx + 0.5) * vg.voxel_size


def build_occ_world_from_ply(
    ply_path: Path,
    pitch: float,
) -> Tuple[CollisionManager, Dict[int, trimesh.Trimesh], Dict[int, np.ndarray]]:
    """Occupancy-map world (CabiNet-style): per object id, voxelize the points
    with Open3D at `pitch` and materialize the occupied cells as a box-union
    trimesh registered in a pykin/FCL CollisionManager. Drop-in replacement for
    build_pykin_world_from_ply (same return contract), so build_fcl_arrays can
    swap the world representation while robot and checking stay identical."""
    pcd = o3d.t.io.read_point_cloud(str(ply_path))
    if "positions" not in pcd.point:
        raise ValueError(f"positions not found in point cloud: {ply_path}")
    if "id" not in pcd.point:
        raise ValueError(f"id not found in point cloud: {ply_path}")

    xyz = pcd.point["positions"].numpy().astype(np.float32)
    rgb = pcd.point["colors"].numpy().astype(np.float64) if "colors" in pcd.point else np.zeros((xyz.shape[0], 3), dtype=np.float64)
    if rgb.size > 0 and rgb.max() <= 1.0:
        rgb = rgb * 255.0
    pid = pcd.point["id"].numpy().astype(np.int32).reshape(-1)

    world_collision = CollisionManager()
    mesh_map: Dict[int, trimesh.Trimesh] = {}
    color_map: Dict[int, np.ndarray] = {}
    h_mat = Transform().h_mat

    for obj_id in np.unique(pid):
        obj_id = int(obj_id)
        pts = xyz[pid == obj_id]
        if pts.shape[0] < 4:
            continue
        try:
            vg = o3d.geometry.VoxelGrid.create_from_point_cloud(
                o3d.geometry.PointCloud(
                    o3d.utility.Vector3dVector(pts.astype(np.float64))),
                voxel_size=pitch)
            mesh = trimesh.voxel.ops.multibox(_voxel_centers(vg), pitch=pitch)
            world_collision.add_object(name=str(obj_id), gtype="mesh", gparam=mesh, h_mat=h_mat)
            mesh_map[obj_id] = mesh
            obj_rgb = rgb[pid == obj_id]
            if obj_rgb.shape[0] > 0:
                color_map[obj_id] = np.clip(np.mean(obj_rgb, axis=0), 0.0, 255.0)
        except Exception as exc:
            print(f"[WARN] Failed voxel-box conversion for id={obj_id} at {ply_path}: {exc}")

    return world_collision, mesh_map, color_map


def _sam3d_recon_paths(h5_path: Path, scan_root: Path, recon_root: Path) -> Tuple[Path, Path]:
    """Recon outputs for a task h5 under demo_fetchbench_sam3d.py's out_root
    layout <recon_root>/<split>/<Category>/<Scene>/: the eval-ready world ply
    (pc_cam_sam3d_t{t}.ply — recon objects downsampled to pc_voxel_size + pc_cam
    scene, same schema/new_id as pc_cam) and the recon timing sidecar
    (recon_time_t{t}.json)."""
    t_idx = _t_index(h5_path)
    d = recon_root / scan_root.name / h5_path.parent.relative_to(scan_root)
    return d / f"pc_cam_sam3d_t{t_idx}.ply", d / f"recon_time_t{t_idx}.json"


def _sum_sam3d_recon_time(scan_root: Path, recon_root: Path) -> float:
    """Total offline recon wall time (sidecar total_s) over all task h5s."""
    total = 0.0
    for h5_path in sorted(scan_root.rglob("obstruction_data_t*.h5")):
        _, sidecar = _sam3d_recon_paths(h5_path, scan_root, recon_root)
        with sidecar.open() as f:
            total += float(json.load(f)["total_s"])
    return total


def estimate_robot_to_model_t(
    h5_files: List[Path],
    bounds_wrt_model: np.ndarray,
    method_name: str,
    max_points: int = 2_000_000,
    z_bin: float = 0.01,
) -> Tuple[float, float, float]:
    """Estimate the robot->model translation (single global value) by aligning the
    dataset's ply point distribution (robot frame) to the network's trained box
    `bounds_wrt_model`. Geometry-only: x/y are centered on the robust p2-p98
    midpoint; z slides a box-height window to the position of maximum point
    coverage (the scene is taller than the box, so it cannot be centered).
    `pc_cam` points are assumed to be in the robot frame (pure-translation fit)."""
    # collect unique ply paths referenced by pc_cam
    ply_paths: set = set()
    for h5_path in h5_files:
        scene_dir = h5_path.parent
        with h5py.File(h5_path, "r") as f:
            for v in np.asarray(f["pc_cam"]):
                rel = v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v)
                ply_paths.add(str((scene_dir / rel).resolve()))
    ply_list = sorted(ply_paths)
    if not ply_list:
        raise ValueError("No pc_cam ply paths found; cannot auto-fit robot_to_model_t.")

    # read & aggregate points, subsampling per file to stay under max_points
    per_file_cap = max(1, max_points // len(ply_list))
    rng = np.random.default_rng(0)
    chunks: List[np.ndarray] = []
    for p in ply_list:
        pts_p = o3d.t.io.read_point_cloud(p).point["positions"].numpy().astype(np.float32)
        if pts_p.shape[0] > per_file_cap:
            pts_p = pts_p[rng.choice(pts_p.shape[0], per_file_cap, replace=False)]
        chunks.append(pts_p)
    pts = np.concatenate(chunks, axis=0)

    bm = bounds_wrt_model

    # robust per-axis center for x, y (scene fits inside the box on x/y)
    p2 = np.percentile(pts, 2, axis=0)
    p98 = np.percentile(pts, 98, axis=0)
    center_xy = 0.5 * (p2 + p98)

    # z: the scene is taller than the box, so it cannot be centered. Slide a
    # box-height window over the sorted z values and pick the position that
    # captures the most points (max coverage); align that window to the box.
    z = pts[:, 2]
    w_z = float(bm[2, 1] - bm[2, 0])
    zs = np.sort(z)
    counts = np.searchsorted(zs, zs + w_z, side="right") - np.arange(zs.shape[0])
    i_best = int(counts.argmax())
    z_win_lo = float(zs[i_best])
    z_cov = float(counts[i_best]) / zs.shape[0]

    # z histogram mode, diagnostics only (typically the table surface)
    z_lo, z_hi = np.percentile(z, [1, 99])
    n_bins = max(1, int(round((z_hi - z_lo) / z_bin)))
    hist, edges = np.histogram(z, bins=n_bins, range=(z_lo, z_hi))
    b = int(hist.argmax())
    z_table = 0.5 * (edges[b] + edges[b + 1])

    t_x = float(0.5 * (bm[0, 0] + bm[0, 1]) - center_xy[0])
    t_y = float(0.5 * (bm[1, 0] + bm[1, 1]) - center_xy[1])
    t_z = float(bm[2, 0] - z_win_lo)
    t = (t_x, t_y, t_z)

    # diagnostic: fraction of points landing inside the trained box after t
    pm = pts + np.array(t, dtype=np.float32)
    inside = np.all(
        (pm >= bm[:, 0].astype(np.float32)) & (pm <= bm[:, 1].astype(np.float32)), axis=1,
    )
    frac = float(inside.mean())
    print(
        f"[INFO] auto-fit robot_to_model_t [{method_name}] from {len(ply_list)} plys, "
        f"{pts.shape[0]} points\n"
        f"       scene robot-frame p2-p98: "
        f"x[{p2[0]:.3f},{p98[0]:.3f}] y[{p2[1]:.3f},{p98[1]:.3f}] z[{z_lo:.3f},{z_hi:.3f}]\n"
        f"       z histogram mode (table?)={z_table:.3f}; "
        f"z coverage window=[{z_win_lo:.3f},{z_win_lo + w_z:.3f}] covers {z_cov*100:.1f}% of points\n"
        f"       estimated t=({t_x:.4f}, {t_y:.4f}, {t_z:.4f}); "
        f"{frac*100:.1f}% of points inside bounds_wrt_model after t"
    )
    if frac < 0.5:
        print(
            "[WARN] <50% of points fit the trained box after translation — pure "
            "translation may be insufficient (rotation/scale mismatch?)."
        )
    return t


def build_cbn_arrays(
    obstruction_root: str,
    log_dir: Optional[Path],
    robot_to_model_t: Tuple[float, float, float] = (-0.7, 0.0, -0.2),
    auto_fit: bool = False,
) -> Tuple[ArrayTriple, Tuple[float, float, float]]:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    robot = Robot(
        "third_party/SceneCollisionNet/data/panda/panda.urdf",
        "right_gripper",
        device=device,
    )
    checker = CabinetSceneCollisionChecker(
        "third_party/cabinet/checkpoints/cabinet_collision",
        robot,
        device=device,
    )

    bounds_wrt_model = np.array([[-0.5, 0.5], [-0.8, 0.8], [-0.06, 0.44]])

    root = Path(obstruction_root).resolve()
    h5_files = sorted(root.rglob("obstruction_data_t*.h5"))
    if not h5_files:
        raise FileNotFoundError(f"No obstruction_data_t*.h5 found under: {root}")

    if auto_fit:
        robot_to_model_t = estimate_robot_to_model_t(h5_files, bounds_wrt_model, "CabiNet")

    robot_to_model = np.eye(4, dtype=np.float64)
    robot_to_model[:3, 3] = robot_to_model_t

    bounds_wrt_robot = bounds_wrt_model.copy()
    bounds_wrt_robot[:3, 0] -= robot_to_model[:3, 3]
    bounds_wrt_robot[:3, 1] -= robot_to_model[:3, 3]
    print(
        f"[INFO] CabiNet bounds\n"
        f"       model : x{bounds_wrt_model[0].tolist()}  y{bounds_wrt_model[1].tolist()}  z{bounds_wrt_model[2].tolist()}\n"
        f"       robot : x{bounds_wrt_robot[0].tolist()}  y{bounds_wrt_robot[1].tolist()}  z{bounds_wrt_robot[2].tolist()}"
    )

    all_f_labels: List[np.ndarray] = []
    all_f_preds: List[np.ndarray] = []
    all_f_times: List[np.ndarray] = []
    all_f_cats: List[np.ndarray] = []
    all_f_tidx: List[np.ndarray] = []

    for h5_path in h5_files:
        print(f"[INFO] Processing {h5_path} with CabiNet model")
        category = _scene_category(h5_path, root)
        t_idx = _t_index(h5_path)
        with h5py.File(h5_path, "r") as f:
            qpos = np.asarray(f["qpos"], dtype=np.float32)
            collision_label = np.asarray(f["collision"], dtype=np.bool_)
            pc_cam_list = [
                v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v)
                for v in np.asarray(f["pc_cam"])
            ]

        scene_dir = h5_path.parent
        n = len(qpos)
        feas_pred = np.zeros((n, 1), dtype=np.float32)
        feas_time = np.zeros(n, dtype=np.float32)
        feas_label = (
            (~collision_label.any(axis=1, keepdims=True)).astype(np.float32)
            if collision_label.ndim > 1
            else (~collision_label).reshape(-1, 1).astype(np.float32)
        )

        scene_to_indices: Dict[str, List[int]] = {}
        for i, pc_cam_rel in enumerate(pc_cam_list):
            key = str((scene_dir / pc_cam_rel).resolve())
            scene_to_indices.setdefault(key, []).append(i)

        for pc_cam_path, indices in scene_to_indices.items():
            pcd = o3d.t.io.read_point_cloud(pc_cam_path)
            scene_pc = pcd.point["positions"].numpy().astype(np.float32)

            checker.set_scene({
                "scene_pc": scene_pc,
                "object_pc": np.array([], dtype=np.float32),
                "robot_to_model": robot_to_model,
                "model_to_robot": np.linalg.inv(robot_to_model),
            })

            qs_batch = qpos[indices]
            if qs_batch.shape[1] < robot.dof:
                pad = np.full((len(qs_batch), robot.dof - qs_batch.shape[1]), 0.04, dtype=np.float32)
                qs_batch = np.concatenate([qs_batch, pad], axis=1)
            qs_tensor = torch.from_numpy(qs_batch[:, :robot.dof]).to(device)

            t0 = time()
            with torch.no_grad():
                coll = checker(qs_tensor, threshold=0.45)  # (B,) bool: True = collision
            t_per_query = (time() - t0) / len(indices)

            coll_np = coll.cpu().numpy()
            for j, idx in enumerate(indices):
                feas_pred[idx, 0] = 1.0 - float(coll_np[j])  # 1.0 = no collision = feasible
                feas_time[idx] = t_per_query

        if log_dir is not None:
            # CBN/SCN produce only pose-level feasibility (binary): prob == pred.
            _write_pred_h5(
                _pred_out_path(log_dir, root, h5_path),
                source_h5=h5_path,
                feasibility_label=feas_label,
                feasibility_pred=feas_pred,
                feasibility_prob=feas_pred,
            )
        all_f_labels.append(feas_label)
        all_f_preds.append(feas_pred)
        all_f_times.append(feas_time)
        all_f_cats.append(np.full(feas_label.shape[0], category, dtype=object))
        all_f_tidx.append(np.full(feas_label.shape[0], t_idx, dtype=np.int32))

    return (
        pad_and_concat(all_f_labels, all_f_preds, all_f_times, all_f_cats, all_f_tidx),
        tuple(robot_to_model_t),
    )


def build_scn_arrays(
    obstruction_root: str,
    log_dir: Optional[Path],
    robot_to_model_t: Tuple[float, float, float] = (-0.7, 0.0, -0.2),
    auto_fit: bool = False,
) -> Tuple[ArrayTriple, Tuple[float, float, float]]:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    robot = Robot(
        f"third_party/SceneCollisionNet/data/panda/panda.urdf",
        "right_gripper",
        device=device,
    )
    checker = NNSceneCollisionChecker(
        f"third_party/SceneCollisionNet/weights/scene_coll_nn",
        robot,
        device=device,
    )

    bounds_wrt_model = np.array([[-0.5, 0.5], [-0.8, 0.8], [0.24, 0.60]])

    root = Path(obstruction_root).resolve()
    h5_files = sorted(root.rglob("obstruction_data_t*.h5"))
    if not h5_files:
        raise FileNotFoundError(f"No obstruction_data_t*.h5 found under: {root}")

    if auto_fit:
        robot_to_model_t = estimate_robot_to_model_t(h5_files, bounds_wrt_model, "SceneCollisionNet")

    robot_to_model = np.eye(4, dtype=np.float64)
    robot_to_model[:3, 3] = robot_to_model_t

    bounds_wrt_robot = bounds_wrt_model.copy()
    bounds_wrt_robot[:3, 0] -= robot_to_model[:3, 3]
    bounds_wrt_robot[:3, 1] -= robot_to_model[:3, 3]
    print(
        f"[INFO] SceneCollisionNet bounds\n"
        f"       model : x{bounds_wrt_model[0].tolist()}  y{bounds_wrt_model[1].tolist()}  z{bounds_wrt_model[2].tolist()}\n"
        f"       robot : x{bounds_wrt_robot[0].tolist()}  y{bounds_wrt_robot[1].tolist()}  z{bounds_wrt_robot[2].tolist()}"
    )

    all_f_labels: List[np.ndarray] = []
    all_f_preds: List[np.ndarray] = []
    all_f_times: List[np.ndarray] = []
    all_f_cats: List[np.ndarray] = []
    all_f_tidx: List[np.ndarray] = []

    for h5_path in h5_files:
        print(f"[INFO] Processing {h5_path} with SceneCollisionNet model")
        category = _scene_category(h5_path, root)
        t_idx = _t_index(h5_path)
        with h5py.File(h5_path, "r") as f:
            qpos = np.asarray(f["qpos"], dtype=np.float32)
            collision_label = np.asarray(f["collision"], dtype=np.bool_)
            pc_cam_list = [
                v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v)
                for v in np.asarray(f["pc_cam"])
            ]

        scene_dir = h5_path.parent
        n = len(qpos)
        feas_pred = np.zeros((n, 1), dtype=np.float32)
        feas_time = np.zeros(n, dtype=np.float32)
        feas_label = (
            (~collision_label.any(axis=1, keepdims=True)).astype(np.float32)
            if collision_label.ndim > 1
            else (~collision_label).reshape(-1, 1).astype(np.float32)
        )

        scene_to_indices: Dict[str, List[int]] = {}
        for i, pc_cam_rel in enumerate(pc_cam_list):
            key = str((scene_dir / pc_cam_rel).resolve())
            scene_to_indices.setdefault(key, []).append(i)

        for pc_cam_path, indices in scene_to_indices.items():
            pcd = o3d.t.io.read_point_cloud(pc_cam_path)
            scene_pc = pcd.point["positions"].numpy().astype(np.float32)

            checker.set_scene({
                "scene_pc": scene_pc,
                "object_pc": np.array([], dtype=np.float32),
                "robot_to_model": robot_to_model,
                "model_to_robot": np.linalg.inv(robot_to_model),
            })

            qs_batch = qpos[indices]
            if qs_batch.shape[1] < robot.dof:
                pad = np.full((len(qs_batch), robot.dof - qs_batch.shape[1]), 0.04, dtype=np.float32)
                qs_batch = np.concatenate([qs_batch, pad], axis=1)
            qs_tensor = torch.from_numpy(qs_batch[:, :robot.dof]).to(device)

            t0 = time()
            with torch.no_grad():
                coll = checker(qs_tensor, threshold=0.45)  # (B,) bool: True = collision
            t_per_query = (time() - t0) / len(indices)

            coll_np = coll.cpu().numpy()
            for j, idx in enumerate(indices):
                feas_pred[idx, 0] = 1.0 - float(coll_np[j])  # 1.0 = no collision = feasible
                feas_time[idx] = t_per_query

        if log_dir is not None:
            # CBN/SCN produce only pose-level feasibility (binary): prob == pred.
            _write_pred_h5(
                _pred_out_path(log_dir, root, h5_path),
                source_h5=h5_path,
                feasibility_label=feas_label,
                feasibility_pred=feas_pred,
                feasibility_prob=feas_pred,
            )
        all_f_labels.append(feas_label)
        all_f_preds.append(feas_pred)
        all_f_times.append(feas_time)
        all_f_cats.append(np.full(feas_label.shape[0], category, dtype=object))
        all_f_tidx.append(np.full(feas_label.shape[0], t_idx, dtype=np.int32))

    return (
        pad_and_concat(all_f_labels, all_f_preds, all_f_times, all_f_cats, all_f_tidx),
        tuple(robot_to_model_t),
    )


def _unscramble_grn_edges(data):
    """2026-11-28: GO make_grn_data built edge_index with torch.tensor(pairs).reshape(2, -1), which flattens the [src, trg]
    pair list row-major instead of transposing it, so edge_index[0]/[1] are not (src, trg) (symptom: 'self-loop' edges with
    blocking_mask False have src != trg). The E pairs are still recoverable: pairs = ei.reshape(-1).reshape(E, 2); ei = pairs.T.
    Only applied when the stored graph is detected as scrambled, so correctly generated .pt files pass through unchanged."""
    ei = data.edge_index
    bm = data.blocking_mask.bool()
    if ei.numel() == 0 or bool(((ei[0] == ei[1]) | bm).all()):
        return data            # every non-blocking edge is a true self-loop -> already consistent
    E = ei.shape[1]
    fixed = ei.reshape(-1).reshape(E, 2).t().contiguous()
    assert bool(((fixed[0] == fixed[1]) | bm).all()), "edge_index neither consistent nor the known reshape(2,-1) scramble"
    data.edge_index = fixed
    return data


def build_grn_arrays(
    obstruction_root: str,
    log_dir: Optional[Path],
) -> Tuple[ArrayTriple, ArrayTriple]:
    root = Path(obstruction_root).resolve()
    pt_files = sorted(root.rglob("grouped_data_t*.pt"))
    h5_files = sorted(root.rglob("grouped_data_t*.h5"))
    if not pt_files:
        raise FileNotFoundError(f"No grouped_data_t*.pt found under: {root}")
    if not h5_files:
        raise FileNotFoundError(f"No grouped_data_t*.h5 found under: {root}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GRN(device=device).to(device)
    model.load_state_dict(torch.load(f"{GRN_PATH}/GRN_models/GRN_panda.pt", map_location=device))
    model.eval()

    all_c_labels: List[np.ndarray] = []
    all_c_preds: List[np.ndarray] = []
    all_c_times: List[np.ndarray] = []
    all_c_cats: List[np.ndarray] = []
    all_c_tidx: List[np.ndarray] = []
    all_f_labels: List[np.ndarray] = []
    all_f_preds: List[np.ndarray] = []
    all_f_times: List[np.ndarray] = []
    all_f_cats: List[np.ndarray] = []
    all_f_tidx: List[np.ndarray] = []

    for pt_path, h5_path in zip(pt_files, h5_files):
        print(f"[INFO] Processing {pt_path} with GRN model")
        category = _scene_category(h5_path, root)
        t_idx = _t_index(h5_path)

        with h5py.File(h5_path, "r") as f:
            grn_collision = np.asarray(f["grn_collision"], dtype=np.bool_)
            grn_target = np.asarray(f["grn_target"], dtype=np.int32).reshape(-1)
            grn_gtype = np.asarray(f["grn_gtype"], dtype=np.int32).reshape(-1)

        scene_data, _ = torch.load(pt_path, weights_only=False)
        scene_data = _unscramble_grn_edges(scene_data)   # see helper: GO .pt edge_index is stored scrambled
        t0 = time()
        with torch.no_grad():
            batch = scene_data.to(device)
            f_preds, _, go_preds = model(batch, "test")
        inference_time = time() - t0

        masks = batch.mask.cpu().numpy()
        edge_index = batch.edge_index.cpu().numpy()
        blocking_masks = batch.blocking_mask.cpu().numpy()
        go_preds_np = go_preds.detach().cpu().numpy()   # (num_edges, 5)
        f_preds_np = f_preds.detach().cpu().numpy()     # (num_objects, 6)

        num_movables = int(masks.sum())
        num_label_cols = num_movables + 1
        num_grasp_poses = grn_collision.shape[0]

        preds = np.zeros((num_grasp_poses, num_label_cols), dtype=np.float32)
        for i in range(num_grasp_poses):
            tgt = int(grn_target[i])
            gtype = int(grn_gtype[i])
            if gtype >= go_preds_np.shape[1]:
                continue
            edge_mask = (edge_index[1] == tgt) & blocking_masks
            for src, pred_val in zip(edge_index[0, edge_mask], go_preds_np[edge_mask, gtype]):
                if src < num_movables:
                    preds[i, src] = pred_val
                else:
                    preds[i, num_movables] = max(preds[i, num_movables], pred_val)

        feas_preds = np.zeros((num_grasp_poses, 1), dtype=np.float32)
        for i in range(num_grasp_poses):
            tgt = int(grn_target[i])
            gtype = int(grn_gtype[i])
            if gtype < f_preds_np.shape[1]:
                feas_preds[i, 0] = f_preds_np[tgt, gtype]
        feas_label = (~grn_collision.any(axis=1)).reshape(-1, 1).astype(np.float32)

        file_times = np.full(num_grasp_poses, inference_time, dtype=np.float32)

        if log_dir is not None:
            # GRN's grasp-pose ordering matches the sibling obs h5 (qpos[i] is
            # the IK for grasp pose i), but its movable indexing is a permutation
            # of obs's, and its fixed objects are stored per-object (vs. obs's
            # single fixed-aggregate column). To make the dumped file pass the
            # sim's array_equal(pred_label, obs_collision) check, we:
            #   1) read the sibling obs h5,
            #   2) derive perm[grn_idx]=obs_idx from row-wise target pairs,
            #   3) permute the movable cols of preds into obs ordering,
            #   4) dump obs's collision verbatim as collision_label.
            obs_h5 = h5_path.parent.parent / f"obstruction_data_t{t_idx}.h5"
            if not obs_h5.is_file():
                raise FileNotFoundError(
                    f"sibling obstruction h5 missing for GRN dump: {obs_h5}"
                )
            with h5py.File(obs_h5, "r") as f:
                obs_collision = np.asarray(f["collision"], dtype=np.bool_)
                obs_target = np.asarray(f["target"], dtype=np.int32).reshape(-1)
            if obs_collision.shape[0] != num_grasp_poses:
                raise ValueError(
                    f"row mismatch obs={obs_collision.shape[0]} vs grn={num_grasp_poses} "
                    f"at {obs_h5}"
                )
            perm = -np.ones(num_movables, dtype=np.int64)
            for i in range(num_grasp_poses):
                gi, oi = int(grn_target[i]), int(obs_target[i])
                if 0 <= gi < num_movables and 0 <= oi < num_movables:
                    if perm[gi] == -1:
                        perm[gi] = oi
                    elif perm[gi] != oi:
                        raise ValueError(
                            f"inconsistent grn->obs target permutation at row {i}: "
                            f"grn_t={gi} obs_t={oi} perm[gi]={perm[gi]} ({obs_h5})"
                        )
            # Movables that are never picked as a target (IK failed for all of
            # their grasp candidates) leave gaps in `perm`. Complete the
            # bijection from the unused obs indices: a single gap is forced; >1
            # gaps are ambiguous so we assign in sorted order with a warning
            # (those columns may still be queried by the KB but we have no
            # ground-truth correspondence to choose).
            unmapped_grn = np.where(perm < 0)[0]
            unused_obs = np.setdiff1d(
                np.arange(num_movables, dtype=np.int64),
                perm[perm >= 0],
            )
            if len(unmapped_grn) != len(unused_obs):
                raise ValueError(
                    f"unmapped grn {unmapped_grn.tolist()} vs unused obs "
                    f"{unused_obs.tolist()} counts differ at {obs_h5}"
                )
            if len(unmapped_grn) > 1:
                print(
                    f"[WARN] ambiguous grn->obs movable permutation at {obs_h5}: "
                    f"unmapped grn={unmapped_grn.tolist()} "
                    f"unused obs={unused_obs.tolist()} → assigning in sorted "
                    "order (may be incorrect for these columns)"
                )
            for gi, oi in zip(unmapped_grn, unused_obs):
                perm[gi] = oi
            preds_obs = np.zeros_like(preds)
            preds_obs[:, perm] = preds[:, :num_movables]   # permute movable cols
            preds_obs[:, num_movables] = preds[:, num_movables]  # fixed-aggregate stays last

            _write_pred_h5(
                _grn_pred_out_path(log_dir, root, h5_path),
                source_h5=obs_h5,
                collision_label=obs_collision,           # verbatim → sim assertion passes
                collision_pred=(preds_obs >= 0.5),
                collision_prob=preds_obs,
                feasibility_label=feas_label,
                feasibility_pred=(feas_preds >= 0.5),
                feasibility_prob=feas_preds,
            )
        cats = np.full(num_grasp_poses, category, dtype=object)
        tidx_arr = np.full(num_grasp_poses, t_idx, dtype=np.int32)
        all_c_labels.append(grn_collision[:, :num_label_cols])
        all_c_preds.append(preds)
        all_c_times.append(file_times)
        all_c_cats.append(cats)
        all_c_tidx.append(tidx_arr)
        all_f_labels.append(feas_label)
        all_f_preds.append(feas_preds)
        all_f_times.append(file_times)
        all_f_cats.append(cats)
        all_f_tidx.append(tidx_arr)

    c_result = pad_and_concat(all_c_labels, all_c_preds, all_c_times, all_c_cats, all_c_tidx)
    f_result = pad_and_concat(all_f_labels, all_f_preds, all_f_times, all_f_cats, all_f_tidx)
    return c_result, f_result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--obstruction_root", type=str,
                        default="asset_release_v1.1/Obstruction_mini_test",
                        help="Obstruction dataset root (the folder holding config.yaml and "
                             "the split folders); the scanned split is selected via --split.")
    parser.add_argument("--split", type=str, default="benchmark_eval",
                        help="Split folder under obstruction_root to evaluate "
                             "(default: benchmark_eval).")
    parser.add_argument("--no-save", dest="no_save", action="store_true", default=False,
                        help="If set, skip creating log_dir, saving config.json, per-file h5 dumps, and metrics CSVs (still prints to stdout).")
    parser.add_argument("--t-ratio", dest="t_ratio", type=str, default="111",
                        help="3-digit ratio for low:mid:high t-index bins, e.g. '111' (1:1:1) "
                             "or '123' (1:2:3). Total t-index range is split proportionally.")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Decision threshold for binarizing float predictions in "
                             "accuracy/precision/recall/f1 metrics. AP uses the raw scores. Default: 0.5.")
    parser.add_argument("--method", type=str, default="fcl", choices=["fcl", "grn", "cbn", "scn", "occ", "sam3d"])
    parser.add_argument("--pitch", type=float, default=0.015)
    parser.add_argument("--sam3d_root", type=str, default=None,
                        help="sam3d only: root of the demo_fetchbench_sam3d.py output tree "
                             "(default: <obstruction_root>/sam3d_recon; the split folder "
                             "is appended when locating pc_cam_sam3d_t*.ply). Objects are "
                             "already downsampled to pc_voxel_size by the demo script.")
    parser.add_argument("--robot_geom", type=str, default="urdf", choices=["urdf", "pc"],
                        help="fcl/occ only: define the robot collision model from URDF+FK (urdf, default) "
                             "or from per-row pc_robot ply via marching cubes (pc). fcl and occ differ "
                             "only in the world representation (mc mesh vs occupancy voxel boxes).")
    parser.add_argument("--exclude-scene", dest="exclude_scene",
                        action="store_true", default=False,
                        help="Exclude the trailing scene-aggregate visibility element from "
                             "per-visibility metrics; included by default.")
    parser.add_argument("--visualize", action="store_true", default=False)
    parser.add_argument("--robot_to_model_t", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        default=None, help="robot_to_model translation (x y z) for cbn/scn. "
                             "If omitted, it is auto-fit from the ply point distribution.")
    args = parser.parse_args()

    # method_str labels CSV rows and log_dir; fcl/occ/sam3d get robot_geom and pitch
    # baked in so the two robot collision modes (urdf vs pc) are easy to compare in logs.
    if args.method in ("fcl", "occ", "sam3d"):
        method_str = f"{args.method}_{args.robot_geom}_{args.pitch}"
    else:
        method_str = args.method

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{method_str}"
    log_dir: Optional[Path] = None
    pred_dir: Optional[Path] = None
    if not args.no_save:
        log_dir = Path("logs") / run_id
        log_dir.mkdir(parents=True, exist_ok=True)
        # Pred h5 dumps mirror the input tree wrapped in <split>/
        # (same layout as VORM's test.py outputs).
        pred_dir = log_dir / args.split

    # Scan <obstruction_root>/<split>; args.obstruction_root is the dataset root
    # holding config.yaml (build_* look it up at scan_root.parent). A root that
    # already points at the split folder is accepted with a warning.
    root_path = Path(args.obstruction_root)
    if (root_path / args.split).is_dir():
        scan_root = str(root_path / args.split)
    elif root_path.name == args.split and root_path.is_dir():
        print(f"[WARN] obstruction_root already points at '{args.split}'; scanning it "
              f"directly. Pass the dataset root and select the split via --split.")
        scan_root = str(root_path)
    else:
        raise FileNotFoundError(
            f"Split folder not found: {root_path / args.split} "
            f"(--obstruction_root must be the dataset root; choose the split via --split)")

    c_result: Optional[ArrayTriple] = None
    resolved_robot_to_model_t: Optional[Tuple[float, float, float]] = None
    sam3d_root: Optional[Path] = None

    build_wall_start = time()
    if args.method == "fcl":
        c_result, f_result = build_fcl_arrays(
            scan_root, args.pitch, pred_dir,
            visualize=args.visualize, robot_geom=args.robot_geom,
            threshold=args.threshold,
        )
    elif args.method == "occ":
        c_result, f_result = build_fcl_arrays(
            scan_root, args.pitch, pred_dir,
            visualize=args.visualize, robot_geom=args.robot_geom,
            threshold=args.threshold, world_geom="occ",
        )
    elif args.method == "sam3d":
        sam3d_root = (Path(args.sam3d_root) if args.sam3d_root
                            else root_path / "sam3d_recon").resolve()
        if not sam3d_root.is_dir():
            raise FileNotFoundError(
                f"sam3d recon root not found: {sam3d_root} "
                f"(run demo_fetchbench_sam3d.py first, or pass --sam3d_root)")
        c_result, f_result = build_fcl_arrays(
            scan_root, args.pitch, pred_dir,
            visualize=args.visualize, robot_geom=args.robot_geom,
            threshold=args.threshold, world_geom="sam3d",
            sam3d_root=sam3d_root,
        )
    elif args.method == "grn":
        c_result, f_result = build_grn_arrays(scan_root, pred_dir)
    elif args.method == "cbn":
        if args.robot_to_model_t:
            kwargs = {"robot_to_model_t": tuple(args.robot_to_model_t)}  # manual
        else:
            kwargs = {"auto_fit": True}                                 # auto-fit from ply
        f_result, resolved_robot_to_model_t = build_cbn_arrays(scan_root, pred_dir, **kwargs)
    elif args.method == "scn":
        if args.robot_to_model_t:
            kwargs = {"robot_to_model_t": tuple(args.robot_to_model_t)}  # manual
        else:
            kwargs = {"auto_fit": True}                                 # auto-fit from ply
        f_result, resolved_robot_to_model_t = build_scn_arrays(scan_root, pred_dir, **kwargs)
    else:
        raise ValueError(f"Unknown method: {args.method}")
    build_wall_sec = time() - build_wall_start

    # sam3d: fold the offline recon wall time (recorded per task by
    # demo_fetchbench_sam3d.py) into the wall_per_* averages so they reflect
    # the full observation->prediction cost; eval_total_time_sec in timing.json
    # stays eval-only, with the recon share reported separately.
    offline_recon_sec: Optional[float] = None
    total_wall_sec = build_wall_sec
    if args.method == "sam3d":
        offline_recon_sec = _sum_sam3d_recon_time(
            Path(scan_root).resolve(), sam3d_root)
        total_wall_sec += offline_recon_sec
        print(f"[INFO] offline SAM-3D recon time: {offline_recon_sec:.3f}s "
              f"(included in wall_per_* below)")

    # Wall-time averages for collision_metrics.csv. Prediction here is
    # row-by-row (no batching), so wall_per_batch stays blank.
    num_scenes = len(sorted(Path(scan_root).rglob("obstruction_data_t*.h5")))
    num_rows = int(f_result[0].shape[0])
    timing = {
        "wall_per_scene": total_wall_sec / num_scenes if num_scenes else None,
        "wall_per_batch": None,
        "wall_per_row": total_wall_sec / num_rows if num_rows else None,
    }
    print(f"[INFO] build wall time: {total_wall_sec:.3f}s over {num_scenes} scenes / "
          f"{num_rows} rows")

    # config.json is written after the build so it can record the resolved
    # robot_to_model translation actually used (auto-fit estimate or manual value).
    if log_dir is not None:
        config_record = {
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "argv": sys.argv,
            "args": vars(args),
            "resolved_robot_to_model_t": (
                list(resolved_robot_to_model_t)
                if resolved_robot_to_model_t is not None else None
            ),
            "resolved_sam3d_root": (
                str(sam3d_root) if sam3d_root is not None else None
            ),
        }
        with (log_dir / "config.json").open("w", encoding="utf-8") as f:
            json.dump(config_record, f, indent=2, ensure_ascii=False)
        print(f"[INFO] Saved run config to {log_dir / 'config.json'}")

        # timing.json lets pred_stat.py rebuild the wall_per_* columns when it
        # is re-run on this log_dir later.
        timing_record = {
            "eval_total_time_sec": build_wall_sec,
            "offline_recon_time_sec": offline_recon_sec,
            "num_h5_files": num_scenes,
            "num_chunks": None,
            "num_rows": num_rows,
            **timing,
        }
        with (log_dir / "timing.json").open("w", encoding="utf-8") as f:
            json.dump(timing_record, f, indent=2, ensure_ascii=False)
        print(f"[INFO] Saved wall timing to {log_dir / 'timing.json'}")

    total_tasks = int(f_result[4].max()) + 1
    t_bins = _parse_t_ratio(args.t_ratio, total_tasks)
    print(f"[INFO] t-bins (ratio={args.t_ratio}, total={total_tasks}): "
          + ", ".join(f"{n}:[{lo}-{hi}]" for n, lo, hi in t_bins))
    if c_result is not None:
        compute_collision_metrics(c_result, run_id, args.obstruction_root, method_str, args.no_save, t_bins, args.threshold, log_dir,
                                  timing=timing)
    compute_feasibility_metrics(f_result, run_id, args.obstruction_root, method_str, args.no_save, t_bins, args.threshold, log_dir)

    # Per-visibility metrics from the just-written pred h5 dumps (they carry the
    # `visibility` passthrough); skipped when nothing was saved.
    if log_dir is not None:
        compute_visibility_metrics(log_dir, run_id, args.obstruction_root, method_str,
                                   args.no_save, args.threshold,
                                   exclude_scene=args.exclude_scene)


if __name__ == "__main__":
    main()
