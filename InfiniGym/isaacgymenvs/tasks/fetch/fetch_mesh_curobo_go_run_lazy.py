"""FetchMeshCuroboGORunLazy: lazy in-sim singulation search.

GORun (fetch_mesh_curobo_go_run.py) reads a complete obstruction h5 (grasps,
IK, collision labels / predictions for EVERY candidate object, produced offline
by GO + eval.py / VORM) and only then searches + executes. This task instead
builds the KB object by object WHILE the backward-chaining search runs
(utils/lazy_kb.py + utils/sim_expander.py): grasp sampling -> IK -> obstruction
inference (gt | fcl | grn | vorm, utils/obs_backends.py) happen for an object
only when the search reaches it, inside the sim process (VORM through the file
RPC server in the `vorm` conda env).

Optionally every found plan is motion-planned step by step BEFORE execution
(`solution.search.verify`, plan_check = the same cuRobo stages GORun executes:
grasp IK -> reach goalset -> attach -> carry to free space, objects removed by
earlier steps hypothetically switched off in the collision world). A failing
step prunes the clauses of that object the plan relied on (clause level) and
the search continues from the pruned KB.

Targets: every backend reads the planner-chosen target cached in the scene's
task_config.npz (`planner_chosen` scalar written by GORun GT runs, or the
per-task `planner_chosen_mask` written here). `solution.search.target.target_only`
runs ONLY the selection (gt backend, one-level expansion + rank_final_targets
+ BC, no execution) and writes the cache for scenes that lack it.

Execution reuses FetchMeshCuroboGORun._execute_plan_step unchanged: the
LazyKB's row table plays the role of the obstruction h5 (`_obs_grasp`, ...).
"""
import json
import os
import time

import numpy as np
import torch
import trimesh
from isaacgym import gymtorch

from curobo.geom.types import WorldConfig
from curobo.types.math import Pose
from curobo.types.robot import JointState, RobotConfig
from curobo.util_file import get_robot_configs_path, join_path, load_yaml
from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig
from curobo.geom.sdf.world import CollisionCheckerType
from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig

from isaacgymenvs.utils.torch_jit_utils import to_torch, tf_combine, tf_inverse, quat_mul, quat_conjugate

from isaacgymenvs.tasks.fetch.fetch_ptd import FetchPointCloudBase
from isaacgymenvs.tasks.fetch.fetch_mesh_curobo_go_run import FetchMeshCuroboGORun, SPHERE_TYPE, image_to_video
from isaacgymenvs.tasks.fetch.fetch_mesh_curobo_go import FetchMeshCuroboGO, IsaacGymId, ROBOT_PLY_SAMPLE, CAM_BOX_NAME, PC_BOUND_TYPE
from isaacgymenvs.tasks.fetch.utils.robot_pc_batch import BatchFK, bound_mask, voxel_batch, transform_batch
from isaacgymenvs.tasks.fetch.utils.load_utils import get_franka_panda_asset
from isaacgymenvs.tasks.fetch.utils.singulation_search import plan_with_grasps, IncrementalSearch
from isaacgymenvs.tasks.fetch.utils.lazy_kb import LazyKB
from isaacgymenvs.tasks.fetch.utils.sim_expander import SimExpander
from isaacgymenvs.tasks.fetch.utils.obs_backends import make_backend, GTBackend, _fcl_rows

from pykin.robots.single_arm import SingleArm
from pykin.kinematics.transform import Transform
from pykin.collision.collision_manager import CollisionManager


class FetchMeshCuroboGORunLazy(FetchPointCloudBase, FetchMeshCuroboGORun):
    # GO's point-cloud / pykin helpers, reused as-is (they only need the
    # attributes set in __init__ / _capture_task_snapshot below).
    _filter_pc = FetchMeshCuroboGO._filter_pc
    _get_seg_color = FetchMeshCuroboGO._get_seg_color
    gen_pc_from_camera = FetchMeshCuroboGO.gen_pc_from_camera
    gen_pc_from_pykin_robot = FetchMeshCuroboGO.gen_pc_from_pykin_robot
    _update_pykin_robot_state = FetchMeshCuroboGO._update_pykin_robot_state
    _load_mesh = FetchMeshCuroboGO._load_mesh
    _get_pykin_world_config = FetchMeshCuroboGO._get_pykin_world_config
    save_pc = FetchMeshCuroboGO.save_pc

    def __init__(self, cfg, rl_device, sim_device, graphics_device_id,
                 headless, virtual_screen_capture, force_render):
        super().__init__(cfg, rl_device, sim_device, graphics_device_id,
                         headless, virtual_screen_capture, force_render)
        sc = self.cfg["solution"]["search"]
        self.search_cfg = sc

        # --- point cloud settings (GO attribute names, read by gen_pc_from_camera) ---
        pc = sc["pc"]
        self.pc_bound_option = pc["bound_option"]
        self.pc_voxel_size = float(pc["voxel_size"])
        self.pc_downscale = int(pc.get("downscale", 1))
        self.pc_new_id_method = pc.get("new_id_method", "valid")
        self.pc_cam_idx = -1                       # all data cams merged
        # wrist cam box is never used here (GO attrs read by gen_pc_from_pykin_robot)
        self.cam_box_mode, self.cam_box_on, self.cam_box_link = "off", False, "panda_hand"
        self._cam_box_h_mat = None

        # --- pykin robot (GT labels / fcl robot / robot point clouds) ---
        robot_path = get_franka_panda_asset(type='franka_r3_cvx_pykin')
        self.pykin_robot = SingleArm(os.path.join(robot_path['asset_root'], robot_path['urdf_file']),
                                     offset=Transform(pos=(0, 0, 0), rot=(1, 0, 0, 0)),
                                     has_gripper=True, gripper_name="panda_r3_gripper")
        self.pykin_robot.setup_link_name(base_name='panda_link0', eef_name='panda_link7')
        self.pykin_robot_collision = CollisionManager(is_robot=True)
        self.pykin_robot_collision.setup_robot_collision(self.pykin_robot, geom="collision")
        self._pykin_robot_geom = "collision"          # read by GORun.kb_plan_vis_debug
        self.collision_link_names = list(self.pykin_robot_collision._objs)
        self.mesh_points = int(sc["robot_pc"]["points"])
        self.mesh_links = list(ROBOT_PLY_SAMPLE['links'])
        # 2026-11-22: robot_pc.mode 'sample' (default, == GO: merge posed link meshes, sample `points` on the surface, voxel)
        # or 'cached' (sample the same area-proportional point budget ONCE per link in the link frame, then per row only
        # FK-transform + voxel; 29 -> ~4 ms/row, voxelised cloud statistically identical to a fresh draw: NN 1.2 mm mean).
        self.robot_pc_mode = str(sc["robot_pc"].get("mode", "sample"))
        assert self.robot_pc_mode in ("sample", "cached", "batched"), self.robot_pc_mode
        self._batch_fk = None              # robot_pc_batch: numpy batched FK built from the pykin chain (2026-11-27)
        self._robot_pc_cache = None        # (cam_box_on, [(link | CAM_BOX, (k,4) homogeneous points)])
        self.collision_mask_links = set(self.mesh_links)

        # --- empty-world IK solver for expansions (== GO: self collision only) ---
        ik = sc["ik"]
        ik_config = IKSolverConfig.load_from_robot_config(
            self._get_cuRobo_robot_config(),
            [WorldConfig()] * self.num_envs,
            rotation_threshold=float(ik["rot_th"]),
            position_threshold=float(ik["pos_th"]),
            num_seeds=int(ik["num_seed"]),
            self_collision_check=True,
            self_collision_opt=True,
            tensor_args=self.tensor_args,
            use_cuda_graph=False,
            collision_checker_type=CollisionCheckerType.MESH,
            collision_activation_distance=self.cfg["solution"]["cuRobo"]["collision_activation_dist"],
        )
        self.ik_solver_free = IKSolver(ik_config)

        # --- plan_check motion-gen config (short timeout) ---
        v = sc["verify"]
        cu = self.cfg["solution"]["cuRobo"]
        graph_first = bool(v.get("graph_first", True))
        ik_fail_return = v.get("ik_fail_return", None)
        ik_fail_return = None if ik_fail_return in (None, "null", "None") else int(ik_fail_return)
        # First plan_check call. graph_first False -> trajopt only, and cuRobo's
        # own "enable graph after N failed attempts" is switched off so the
        # explicit retry below is the only graph pass.
        self.verify_plan_config = MotionGenPlanConfig(
            enable_graph=bool(cu["enable_graph"]) and graph_first,
            enable_opt=cu["enable_opt"],
            max_attempts=int(v["motion_gen_max_attempts"]),
            timeout=float(v["motion_gen_timeout"]),
            enable_graph_attempt=(3 if graph_first else None),
            ik_fail_return=ik_fail_return,
            enable_finetune_trajopt=False)
        # Retry call (verify.retry_on_opt_fail): graph on, own timeout.
        self.verify_retry_config = MotionGenPlanConfig(
            enable_graph=bool(cu["enable_graph"]),
            enable_opt=cu["enable_opt"],
            max_attempts=int(v["motion_gen_max_attempts"]),
            timeout=float(v.get("retry_timeout", v["motion_gen_timeout"])),
            ik_fail_return=ik_fail_return,
            enable_finetune_trajopt=False)
        self._mp_t = {"ik": 0.0, "graph": 0.0, "opt": 0.0, "retry": 0}

        self._backend = None
        self._gt_backend = None
        self._collision_enabled = {}
        self._lkb = None
        # sticky gripper state (see _execute_plan_step_sticky); None = off
        self._sticky = None
        self._geom_cache = {}
        self._attach_stats = {'n_retry': 0, 'n_fail': 0}
        self._geom_stats = {'n_checked': 0, 'n_filtered': 0}
        self._replay_trajs = None
        self._replay_stats = {'n_steps': 0, 'n_fallback': 0}
        self._stage_stats = {'n_replay_carry_replan': 0}
        # pre/post-grasp stages (2026-11-15). Two independent switch groups:
        #   solution.approach  -> what ② plans / ③ executes (pre-grasp reach +
        #                         straight-in, vertical post-grasp lift)
        #   search.stages      -> what the KB expansion IK-checks / labels
        # Both read the SAME offsets (approach.pre_offset / post_offset).
        ap = self.cfg["solution"].get("approach") or {}
        self._approach = {"pre": bool(ap.get("pre", False)),
                          "pre_offset": float(ap.get("pre_offset", 0.03)),
                          "post": bool(ap.get("post", False)),
                          "post_offset": float(ap.get("post_offset", 0.03)),
                          "ik_q_tol": float(ap.get("ik_q_tol", 0.6)),
                          "carry_q_tol": float(ap.get("replay_carry_q_tol", 0.3))}
        if self._approach["pre"]:
            # GORun.sample_plan_step_grasp_pose derives the pre-grasp IK goals from
            # solution.pre_grasp_offset: keep both offsets identical.
            self.cfg["solution"]["pre_grasp_offset"] = self._approach["pre_offset"]
        print(f"[approach] pre={self._approach['pre']} ({self._approach['pre_offset'] * 100:.1f} cm back along hand z) "
              f"post={self._approach['post']} ({self._approach['post_offset'] * 100:.1f} cm up along world z); "
              f"kb stages={sc.get('stages')}")
        assert self.num_envs == 1, "FetchMeshCuroboGORunLazy assumes num_envs == 1"
        if bool(sc.get("warmup", True)):
            self._warmup_curobo()

    def _warmup_curobo(self):
        """One throw-away IK batch on both solvers + MotionGen.warmup so the
        first task's timings exclude CUDA kernel / allocator warm-up."""
        t0 = time.perf_counter()
        bs = int(self.search_cfg["ik"].get("batch_size", 64))
        pos = torch.tensor([[0.4, 0.0, 0.4]], device=self.tensor_args.device).repeat(bs, 1)
        quat = torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=self.tensor_args.device).repeat(bs, 1)
        for solver in (self.ik_solver_free, self.ik_solver):
            try:
                solver.solve_batch(Pose(pos.clone(), quat.clone()))
                torch.cuda.synchronize()
            except Exception as e:  # noqa: BLE001
                print(f"[warmup] IK warm-up skipped: {type(e).__name__}: {e}")
        for m in self.motion_generators:
            try:
                m.warmup(enable_graph=bool(self.cfg["solution"]["cuRobo"]["enable_graph"]))
                m.reset()
            except Exception as e:  # noqa: BLE001
                print(f"[warmup] MotionGen warm-up skipped: {type(e).__name__}: {e}")
        print(f"[warmup] cuRobo warm-up done in {time.perf_counter() - t0:.1f}s")

    # ======================================================================
    # backends
    # ======================================================================
    def _get_backends(self):
        sc = self.search_cfg
        if self._gt_backend is None:
            self._gt_backend = GTBackend(self, sc.get("gt", {}))
        if self._backend is None:
            name = str(sc["backend"]).lower()
            self._backend = self._gt_backend if name == "gt" else make_backend(name, self, sc)
        return self._backend, self._gt_backend

    # ======================================================================
    # per-task scene snapshot (== GO.set_task_snapshot, single env, no extras)
    # ======================================================================
    def _capture_task_snapshot(self):
        t = self.get_task_idx()
        pc_gym = self.gen_pc_from_camera(env_idx=0)          # ids: isaac (3 scene, 4+ objects)
        cand = sorted(int(c) for c in self.task_cand_obj_index[0][t])
        seen = set(int(x) for x in np.asarray(pc_gym['id']).reshape(-1))
        valid = sorted(x - IsaacGymId.OBJECT_START for x in seen if x >= IsaacGymId.OBJECT_START)
        assert set(valid) <= set(cand), "visible objects must be a subset of the task candidates"
        ids = cand if self.pc_new_id_method == 'all' else valid
        new_id_map = {old: new for new, old in enumerate(ids)}
        scene_id = len(ids)

        pc_id = np.asarray(pc_gym['id']).copy()
        pc_id[np.asarray(pc_gym['id']) == IsaacGymId.SCENE] = scene_id
        for old, new in new_id_map.items():
            pc_id[np.asarray(pc_gym['id']) == old + IsaacGymId.OBJECT_START] = new
        self._pc_cam = {'xyz': np.asarray(pc_gym['xyz'], np.float32).copy(),
                        'rgb': np.asarray(pc_gym['rgb']).copy(), 'id': pc_id.astype(np.int32)}

        pose = self._get_pose_in_robot_frame()
        self.ts = {'pose': pose, 'pc_cams': [self._pc_cam]}
        self.obs_ids = [ids]
        self.new_id_map = [new_id_map]
        self.new_scene_id = [scene_id]
        self._obs_ids = np.asarray(ids, dtype=np.int64)   # new_id -> old_id
        print(f"[search] task {t}: candidates {cand} -> visible {valid} -> obs_ids {ids} (scene col {scene_id})")

    # ======================================================================
    # expansion primitives (SimExpander contract)
    # ======================================================================
    def sample_object_grasps(self, old_id):
        """Sample of the object's annotated grasps -> robot frame, wxyz.
        sampling.method: 'uniform' (seeded random subset, the pre-2026-11-16 behaviour) or
        'fps' (farthest-point sample over the object-frame poses, distance =
        |dp| + fps_rot_w * quaternion angle, started at the grasp nearest the grasp
        centroid; deterministic). The geometric sticky filter is applied after."""
        sc = self.search_cfg["sampling"]
        gp = self.obj_grasp_poses[0][int(old_id)]
        if gp is None or len(gp) == 0:
            return np.zeros((0, 7), np.float32), np.zeros((0,), np.int64)
        gp = gp.to(self.tensor_args.device)
        n_all = int(gp.shape[0])
        n = min(n_all, int(sc["max_grasp_pose_per_object"]))
        method = str(sc.get("method", "uniform")).lower()
        if method == "fps":
            g_obj = gp.detach().cpu().numpy().astype(np.float64)          # object frame, xyz + quat xyzw
            start = int(np.argmin(np.linalg.norm(g_obj[:, :3] - g_obj[:, :3].mean(axis=0), axis=1)))
            idx = np.sort(self._fps_grasps(g_obj, n, pos_w=1.0, rot_w=float(sc.get("fps_rot_w", 0.1)), start=start))
        else:
            rng = np.random.default_rng([int(sc.get("seed", 42)), int(self.get_task_idx()), int(old_id)])
            idx = np.sort(rng.choice(n_all, size=n, replace=False))
        sk = self.cfg["solution"].get("sticky") or {}
        if bool(sk.get("enable", False)) and bool(sk.get("geom_filter", True)):
            ok = self._geom_grasp_ok(old_id, idx)
            self._geom_stats['n_checked'] += int(len(idx))
            self._geom_stats['n_filtered'] += int((~ok).sum())
            idx = idx[ok]
            if len(idx) == 0:
                return np.zeros((0, 7), np.float32), np.zeros((0,), np.int64)
            n = int(len(idx))
        sel = gp[torch.as_tensor(idx, device=gp.device)]
        pose = self.ts['pose']
        oq = pose['object']['quat'][0:1, int(old_id)].repeat(n, 1)      # xyzw
        ot = pose['object']['pos'][0:1, int(old_id)].repeat(n, 1)
        gq, gt = tf_combine(oq, ot, sel[..., 3:7], sel[..., :3])
        gq = torch.cat([gq[..., -1:], gq[..., :-1]], dim=-1)             # -> wxyz (cuRobo)
        grasp = torch.cat([gt, gq], dim=-1).detach().cpu().numpy().astype(np.float32)
        return grasp, idx.astype(np.int64)

    def _solve_ik_batch(self, solver, grasp_np):
        """Batched cuRobo IK (one solve_batch call per chunk of
        search.ik.batch_size grasps). Returns (success (n,), qpos (n, 9))."""
        grasp_np = np.asarray(grasp_np, np.float32).reshape(-1, 7)
        n = grasp_np.shape[0]
        bs = int(self.search_cfg["ik"].get("batch_size", 64) or n)
        default = self.robot_default_dof_pos.to(self.tensor_args.device)
        succ_all, q_all = [], []
        for s in range(0, n, bs):
            flat = torch.from_numpy(grasp_np[s:s + bs]).to(self.tensor_args.device)
            m = flat.shape[0]
            res = solver.solve_batch(Pose(flat[:, :3], flat[:, 3:7]))
            torch.cuda.synchronize()
            succ = res.success.reshape(m).bool()
            sol = res.solution.reshape(m, -1)
            arm = torch.where(succ.unsqueeze(-1), sol, default[:sol.shape[-1]][None].expand(m, -1))
            q_all.append(torch.cat([arm, default[sol.shape[-1]:][None].expand(m, -1)], dim=-1))
            succ_all.append(succ)
        if not succ_all:
            return np.zeros((0,), bool), np.zeros((0, 9), np.float32)
        return (torch.cat(succ_all).cpu().numpy(),
                torch.cat(q_all).detach().cpu().numpy().astype(np.float32))

    def solve_ik_free(self, grasp_np):
        return self._solve_ik_batch(self.ik_solver_free, grasp_np)

    def robot_pc(self, qpos):
        self._update_pykin_robot_state(np.asarray(qpos, np.float32)[:7])
        if self.robot_pc_mode == "cached":
            return self._robot_pc_cached()
        pc = self.gen_pc_from_pykin_robot(points=self.mesh_points, link_names=self.mesh_links)
        return np.asarray(pc['xyz'], np.float32)

    def robot_pc_batch(self, qpos_list):
        """mode 'batched' (2026-11-27): the cached per-link draw of mode 'cached', moved by a numpy batched FK over all rows and
        voxelised in one torch pass (utils/robot_pc_batch.py). Same bound / voxel rules as _filter_pc. Returns [(m_b,3) float32]."""
        if len(qpos_list) == 0:
            return []
        self._update_pykin_robot_state(np.asarray(qpos_list[0], np.float32)[:7])     # open-gripper state for the cache / FK offsets
        box_on = bool(self.cam_box_on and self.cam_box_link in self.mesh_links)
        if self._robot_pc_cache is None or self._robot_pc_cache[0] != box_on:
            self._robot_pc_cached()                                                   # builds self._robot_pc_cache
        if self._batch_fk is None:
            self._batch_fk = BatchFK(self.pykin_robot, self.mesh_links, geom=self.pykin_robot_collision.geom)
        Q = np.asarray([np.asarray(q, np.float64)[:7] for q in qpos_list])
        poses = self._batch_fk(Q)
        if box_on:
            poses[CAM_BOX_NAME] = poses[self.cam_box_link] @ self.cam_box_T_link
        dev = torch.device("cuda")
        # 2026-11-28: process the rows in chunks (robot_pc.batch_rows, default 64) so the peak GPU footprint is fixed by the chunk,
        # not by the expansion size (a 308-row LargeShelf expansion OOM'd next to the sim + VORM server). Rows are independent, so
        # the voxelised output is identical to the single-pass result.
        n_rows = len(Q); chunk = int(self.cfg["solution"]["search"].get("robot_pc", {}).get("batch_rows", 64) or n_rows)
        parts = []
        for s in range(0, n_rows, max(chunk, 1)):
            sub = {k: v[s:s + chunk] for k, v in poses.items()}
            xyz, row, B = transform_batch(self._robot_pc_cache[1], sub, dev)
            m = bound_mask(xyz, PC_BOUND_TYPE[self.pc_bound_option])
            parts += voxel_batch(xyz[m], row[m], float(self.pc_voxel_size), B) if self.pc_voxel_size > 0 else list(torch.split(xyz[m], torch.bincount(row[m], minlength=B).tolist()))
            del xyz, row, m
        return [np.ascontiguousarray(p.cpu().numpy(), dtype=np.float32) for p in parts]

    def _robot_pc_link_meshes(self):
        out = []       # (link, trimesh in LINK frame) for the sampled links, same selection as gen_pc_from_pykin_robot
        for link, info in self.pykin_robot.info["collision"].items():
            if link not in self.mesh_links or info[1] != "mesh":
                continue
            md = info[2]; md = md if isinstance(md, list) else [md]
            for m in md:
                if isinstance(m, trimesh.Trimesh) and len(m.vertices) > 0:
                    out.append((link, m))
        return out

    def _robot_pc_cached(self):
        # Same point budget split as gen_pc_from_pykin_robot (one surface sampling over the merged mesh is
        # area-proportional per link, cam box included when it is on); the draw is fixed and only moved by FK.
        box_on = bool(self.cam_box_on and self.cam_box_link in self.mesh_links)
        if self._robot_pc_cache is None or self._robot_pc_cache[0] != box_on:
            parts = self._robot_pc_link_meshes()
            box = trimesh.creation.box(extents=self.cam_box_size) if box_on else None
            areas = np.array([m.area for _, m in parts] + ([box.area] if box_on else []), np.float64)
            k = np.maximum(1, np.round(self.mesh_points * areas / areas.sum()).astype(int))
            cache = []
            for (link, m), n in zip(parts, k):
                pts, _ = trimesh.sample.sample_surface(m, int(n))
                cache.append((link, np.c_[np.asarray(pts, np.float64), np.ones(len(pts))]))
            if box_on:
                pts, _ = trimesh.sample.sample_surface(box, int(k[-1]))
                cache.append((CAM_BOX_NAME, np.c_[np.asarray(pts, np.float64), np.ones(len(pts))]))
            self._robot_pc_cache = (box_on, cache)
        info = self.pykin_robot.info["collision"]
        xyz = []
        for link, ph in self._robot_pc_cache[1]:
            H = self._cam_box_h_mat if link == CAM_BOX_NAME else info[link][3]
            xyz.append((ph @ np.asarray(H, np.float64).T)[:, :3])
        xyz = np.concatenate(xyz).astype(np.float32)
        rgb = np.repeat(self._get_seg_color(1)[None, :], len(xyz), axis=0).astype(np.uint8)
        pc = self._filter_pc({"xyz": xyz, "rgb": rgb, "id": np.full((len(xyz), 1), 1, dtype=np.int32)})
        return np.asarray(pc["xyz"], np.float32)

    # ======================================================================
    # planner target cache (scalar marker from GORun + per-task mask)
    # ======================================================================
    def _load_planner_target(self, env_idx=0):
        path = self._scene_task_config_path(env_idx)
        data = np.load(path, allow_pickle=True)
        t = self.get_task_idx()
        target_old = int(np.asarray(data['task_obj_index'])[t])
        scalar = bool(data['planner_chosen'].item()) if 'planner_chosen' in data.files else False
        mask = (np.asarray(data['planner_chosen_mask'], dtype=bool)
                if 'planner_chosen_mask' in data.files else None)
        has = scalar or (mask is not None and t < len(mask) and bool(mask[t]))
        return target_old, has

    def _save_planner_target(self, target_old_id, target_label, env_idx=0):
        path = self._scene_task_config_path(env_idx)
        data = dict(np.load(path, allow_pickle=True))
        t = self.get_task_idx()
        idx_arr = np.asarray(data['task_obj_index']).copy()
        lbl_arr = np.asarray(data['task_obj_label']).copy()
        idx_arr[t] = int(target_old_id)
        lbl_arr[t] = str(target_label)
        n = len(idx_arr)
        mask = (np.asarray(data['planner_chosen_mask'], dtype=bool).copy()
                if 'planner_chosen_mask' in data else np.zeros(n, dtype=bool))
        if len(mask) != n:
            mask = np.zeros(n, dtype=bool)
        mask[t] = True
        data['task_obj_index'] = idx_arr
        data['task_obj_label'] = lbl_arr
        data['planner_chosen_mask'] = mask
        scalar = bool(data['planner_chosen'].item()) if 'planner_chosen' in data else False
        data['planner_chosen'] = np.array(bool(scalar or mask.all()))
        np.savez(path, **data)
        print(f"[save_planner_target] {path} task_idx={t} -> obj_old={target_old_id} "
              f"label='{target_label}' (mask {int(mask.sum())}/{n}, scalar={bool(data['planner_chosen'])})")

    # ======================================================================
    # hypothetical collision world for plan_check
    # ======================================================================
    def _set_obj_collision(self, col, enable):
        col = int(col)
        if self._collision_enabled.get(col, True) == bool(enable):
            return
        self._enable_goal_obj_collision_checking(bool(enable), obs_obj_id=col)
        self._collision_enabled[col] = bool(enable)

    def _set_removed(self, removed):
        removed = {int(c) for c in removed}
        for col in range(len(self._obs_ids)):
            self._set_obj_collision(col, col not in removed)

    # ======================================================================
    # pre/post-grasp stage helpers (2026-11-15)
    # ======================================================================
    @staticmethod
    def _quat_rotate_np(q_wxyz, v):
        """Rotate the vector v (3,) by each quaternion of q_wxyz (n, 4) -> (n, 3)."""
        q = np.asarray(q_wxyz, np.float64).reshape(-1, 4)
        w, u = q[:, :1], q[:, 1:]
        v = np.asarray(v, np.float64).reshape(1, 3)
        uv = np.cross(u, v)
        return v + 2.0 * w * uv + 2.0 * np.cross(u, uv)

    def offset_poses(self, grasp_np, stage):
        """Stage pose of every grasp (robot frame, wxyz):
             pre  = grasp shifted -pre_offset along the hand z (approach) axis
             post = grasp shifted +post_offset along the robot/world z axis (vertical lift)"""
        g = np.asarray(grasp_np, np.float32).reshape(-1, 7).copy()
        if stage == "pre":
            g[:, :3] += self._quat_rotate_np(g[:, 3:7], [0.0, 0.0, -self._approach["pre_offset"]]).astype(np.float32)
        elif stage == "post":
            g[:, 2] += np.float32(self._approach["post_offset"])
        else:
            raise ValueError(stage)
        return g

    def _nearest_pose_idx(self, q_arm, poses_np):
        """FK of q_arm (1, 7) -> index of the nearest pose in poses_np (M, 7) and its errors."""
        dev = self.tensor_args.device
        st = self.ik_solver.fk(q_arm.reshape(1, -1).to(dev))
        p = st.ee_position.reshape(1, 3)
        q = st.ee_quaternion.reshape(1, 4)
        P = torch.from_numpy(np.asarray(poses_np[:, :3], np.float32)).to(dev)
        Q = torch.from_numpy(np.asarray(poses_np[:, 3:7], np.float32)).to(dev)
        dpos = torch.norm(P - p, dim=-1)
        drot = 2.0 * torch.acos(torch.clamp(torch.abs((Q * q).sum(-1)), 0.0, 1.0))
        j = int(torch.argmin(dpos + 0.1 * drot))
        return j, float(dpos[j]), float(drot[j])

    def _ik_near(self, pose_np, q_seed, tol=None):
        """Empty-world IK for ONE pose, seeded from q_seed (1, 7); among the successful
        seeds the solution nearest to q_seed is returned. ok requires that joint
        distance (L-inf) <= tol: the kinematic stand-in for the straight Cartesian
        moves of ③ (pre -> grasp, grasp -> post). Returns (ok, q (1, 7) | None, dq)."""
        dev = self.tensor_args.device
        tol = self._approach["ik_q_tol"] if tol is None else float(tol)
        flat = torch.from_numpy(np.asarray(pose_np, np.float32).reshape(1, 7)).to(dev)
        q0 = q_seed.reshape(1, -1).to(dev)
        n_seed = int(self.search_cfg["ik"].get("num_seed", 32))
        seeds = q0.reshape(1, 1, -1).expand(1, max(1, n_seed // 2), -1).contiguous()
        res = self.ik_solver_free.solve_batch(Pose(flat[:, :3], flat[:, 3:7]),
                                              seed_config=seeds, return_seeds=n_seed)
        succ = res.success.reshape(-1).bool()
        sol = res.solution.reshape(-1, q0.shape[-1])
        if not bool(succ.any()):
            return False, None, float("inf")
        d = (sol - q0).abs().max(dim=-1).values
        d = torch.where(succ, d, torch.full_like(d, float("inf")))
        k = int(torch.argmin(d))
        return bool(d[k] <= tol), sol[k:k + 1].clone(), float(d[k])

    def _plan_goalset_from(self, q_start, target_poses, plan_config):
        """plan_goalset from an explicit arm configuration (1, 7) instead of
        the sim state. Returns (success, interpolated traj | None, result)."""
        q = JointState.from_position(q_start.reshape(1, -1).to(self.tensor_args.device),
                                     joint_names=self.robot_joint_names)
        result = self.motion_generators[0].plan_goalset(q, target_poses, plan_config.clone())
        success = bool(result.success.cpu().numpy().reshape(-1)[0])
        traj = result.get_interpolated_plan() if success else None
        return success, traj, result

    def _attach_fit_method(self, old_id):
        """O-1 guard (2026-11-14). cuRobo's voxel sphere fits derive the voxel
        pitch from mesh.volume; 27/150 Drawer_0 meshes are not watertight
        (volume ~1e-20), so the pitch collapses and the dense voxel grid
        explodes (host OOM / minutes of fitting). Those objects use the
        surface-sampling fit (method 0) with the same sphere budget."""
        cu = self.cfg["solution"]["cuRobo"]
        method = int(cu.get("sphere_approx_method", 0))
        if method == 0:
            return 0
        cache = getattr(self, "_fit_cache", None)
        if cache is None:
            cache = self._fit_cache = {}
        old_id = int(old_id)
        if old_id in cache:
            return cache[old_id]
        try:
            mesh = self.object_asset[0][old_id]['mesh']
            n = int(cu.get("attached_object_spheres") or 400)
            d = np.asarray(mesh.extents, dtype=np.float64)
            cube = float(np.prod(d))
            v = float(mesh.volume)
            occ = (v / cube) if (v > 0.0 and cube > 0.0) else 0.0
            pitch = (occ * cube / max(n, 1)) ** (1.0 / 3.0) if occ > 0.0 else 0.0
            cells = float(np.prod(np.ceil(d / pitch))) if pitch > 0.0 else float("inf")
            ok = (occ >= 1e-3) and (cells <= 2e5)
        except Exception as e:  # noqa: BLE001 - never let the guard break a run
            print(f"[attach] fit guard failed for obj old{old_id}: {type(e).__name__}: {e} -> method 0")
            ok = False
        use = method if ok else 0
        if use != method:
            print(f"[attach] obj old{old_id}: degenerate mesh (volume={v:.1e}, occupancy={occ:.1e}, "
                  f"voxel cells={cells:.1e}) -> sphere fit method 0 (surface sampling)")
        cache[old_id] = use
        return use

    def update_cuRobo_motion_gen_config(self, attach_goal_obj=True, obs_obj_id=None):
        """GORun's attach, with the O-1 fit guard applied per object."""
        if not attach_goal_obj or obs_obj_id is None:
            return super().update_cuRobo_motion_gen_config(attach_goal_obj, obs_obj_id)
        cu = self.cfg["solution"]["cuRobo"]
        prev = cu["sphere_approx_method"]
        cu["sphere_approx_method"] = self._attach_fit_method(int(self._obs_ids[int(obs_obj_id)]))
        try:
            return super().update_cuRobo_motion_gen_config(attach_goal_obj, obs_obj_id)
        finally:
            cu["sphere_approx_method"] = prev

    def _attach_obj_at(self, q_arm, obs_obj_id):
        """== update_cuRobo_motion_gen_config(attach_goal_obj=True) with the
        end-effector taken from `q_arm` (1, 7) instead of the sim state."""
        i = 0
        q = q_arm.reshape(1, -1).to(self.tensor_args.device)
        cu_js = JointState(position=q, velocity=q * 0.0, acceleration=q * 0.0, jerk=q * 0.0,
                           joint_names=self.robot_joint_names)
        goal_obj_idx = int(self._obs_ids[int(obs_obj_id)])
        ee_pose_inv = self.motion_generators[i].compute_kinematics(cu_js).ee_pose.inverse()
        mesh_idx = self.motion_generator_colliders[i].get_mesh_idx(f'env_{i}_obj_{goal_obj_idx}', 0)
        curr_mesh_pose_tensor = self.motion_generator_colliders[i].get_mesh_pose_tensor()[:, mesh_idx]
        curr_mesh_pose = Pose(curr_mesh_pose_tensor[:, :3], curr_mesh_pose_tensor[:, 3:7]).inverse()
        obj_init_pose = self.motion_generator_colliders[i].world_model.get_obstacle(f'env_{i}_obj_{goal_obj_idx}').pose
        obj_init_pose = Pose.from_list(obj_init_pose, self.tensor_args)
        offset_pos = to_torch([[0.0, 0.0, self.cfg["solution"]["cuRobo"]["attach_object_z_offset"]]],
                              device=self.tensor_args.device, dtype=torch.float)
        offset_quat = to_torch([[1.0, 0.0, 0.0, 0.0]], device=self.tensor_args.device, dtype=torch.float)
        offset_pose = Pose(offset_pos, offset_quat)
        pre_T = ee_pose_inv.multiply(offset_pose).multiply(curr_mesh_pose).multiply(obj_init_pose.inverse())
        self.motion_generators[i].attach_objects_to_robot_custom(
            pre_T, [f'env_{i}_obj_{goal_obj_idx}'],
            surface_sphere_radius=self.cfg["solution"]["cuRobo"]["surface_sphere_radius"],
            sphere_fit_type=SPHERE_TYPE[self._attach_fit_method(goal_obj_idx)])
        self.motion_generators[i].reset()

    def _detach_all(self):
        for m in self.motion_generators:
            try:
                m.detach_object_from_robot()
            except Exception:  # noqa: BLE001 - nothing attached
                pass
            m.reset()

    # Carry goals in the robot frame. All of them sit behind/above the robot
    # base (x <= -0.2) so a released object never lands on the scene (x > 0).
    # The first two are the legacy fixed drop poses (FetchMeshCurobo).
    _FREE_SPACE_GOALS = (
        ([-0.2, -0.25, 0.66], [0, 0.707, -0.707, 0]),
        ([-0.2,  0.25, 0.66], [0, 0.707,  0.707, 0]),
        ([-0.2, -0.35, 0.60], [0, 0.707, -0.707, 0]),
        ([-0.2,  0.35, 0.60], [0, 0.707,  0.707, 0]),
        ([-0.3, -0.15, 0.66], [0, 0.707, -0.707, 0]),
        ([-0.3,  0.15, 0.66], [0, 0.707,  0.707, 0]),
    )

    def _free_space_poses(self):
        n = int(self.cfg["solution"].get("free_space_goals", 2) or 2)
        goals = self._FREE_SPACE_GOALS[:max(1, min(n, len(self._FREE_SPACE_GOALS)))]
        target_pos = to_torch([[g[0] for g in goals]], device=self.tensor_args.device, dtype=torch.float)
        target_quat = to_torch([[g[1] for g in goals]], device=self.tensor_args.device, dtype=torch.float)
        return Pose(target_pos, target_quat)

    def motion_gen_to_free_space(self, mask):
        """Execution carry goals == plan_check goals (solution.free_space_goals;
        2 reproduces FetchMeshCurobo's fixed drop poses)."""
        end_pose = self._free_space_poses()
        target_poses = [end_pose.clone() if m else None for m in mask]
        return self.motion_gen_to_pose_goalset(target_poses)

    @staticmethod
    def _fps_grasps(grasp_np, k, pos_w=1.0, rot_w=0.1, start=0):
        """Farthest-point sample k of the grasp poses (quat in any consistent
        component order). Distance = pos_w * |dp| + rot_w * quaternion angle.
        Starts at row `start`. Returns the selected row indices (sorted)."""
        n = int(len(grasp_np))
        if k <= 0 or n <= k:
            return np.arange(n)
        g = np.asarray(grasp_np, np.float64)
        pos, quat = g[:, :3], g[:, 3:7]
        dpos = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
        dot = np.clip(np.abs(quat @ quat.T), 0.0, 1.0)
        drot = 2.0 * np.arccos(dot)
        D = pos_w * dpos + rot_w * drot
        sel = [int(start)]
        mind = D[int(start)].copy()
        for _ in range(k - 1):
            i = int(np.argmax(mind))
            sel.append(i)
            mind = np.minimum(mind, D[i])
        return np.array(sorted(sel))

    def _cap_plan(self, plan):
        """Apply verify.max_goalset to every step's grasp list (same subset for
        plan_check and execution)."""
        k = int(self.search_cfg["verify"].get("max_goalset", 0) or 0)
        if k <= 0:
            return [(int(o), list(g)) for o, g in plan]
        out = []
        for o, gids in plan:
            gids = [int(x) for x in gids]
            if len(gids) > k:
                keep = self._fps_grasps(np.asarray(self._obs_grasp)[np.asarray(gids)], k)
                gids = [gids[i] for i in keep]
            out.append((int(o), gids))
        return out

    def _plan_stage(self, q_start, goal, st, tag):
        """One plan_check stage (reach / carry): plan_goalset with the verify
        config, optional single retry with graph on when the status is an
        optimisation / graph failure, cuRobo time split into st."""
        v = self.search_cfg["verify"]
        t1 = time.perf_counter()
        ok, traj, res = self._plan_goalset_from(q_start, goal, self.verify_plan_config)
        for k_src, k_dst in (("ik_time", "ik"), ("graph_time", "graph"), ("trajopt_time", "opt")):
            val = float(getattr(res, k_src, 0.0) or 0.0)
            st[f"{tag}_{k_dst}"] = round(val, 4)
            self._mp_t[k_dst] += val
        status = str(getattr(res, "status", None))
        if (not ok and bool(v.get("retry_on_opt_fail", False))
                and ("Opt Fail" in status or "Graph Fail" in status)):
            self._mp_t["retry"] += 1
            st[f"{tag}_retry"] = True
            ok, traj, res = self._plan_goalset_from(q_start, goal, self.verify_retry_config)
            for k_src, k_dst in (("ik_time", "ik"), ("graph_time", "graph"), ("trajopt_time", "opt")):
                val = float(getattr(res, k_src, 0.0) or 0.0)
                st[f"{tag}_{k_dst}"] = round(st[f"{tag}_{k_dst}"] + val, 4)
                self._mp_t[k_dst] += val
        st[f"t_{tag}"] = time.perf_counter() - t1
        return ok, traj, res

    def _grasps_infeasible_anywhere(self, obj, gids):
        """verify.grasp_prune re-check: collision-aware IK for the step grasps
        with every movable object switched off (fixed scene + robot only).
        True -> no clearing can make these grasps reachable."""
        grasp_np = np.asarray(self._obs_grasp)[np.asarray(gids, dtype=np.int64)]
        try:
            self._set_removed(range(len(self._obs_ids)))
            succ, _ = self._solve_ik_batch(self.ik_solver, grasp_np)
        finally:
            self._set_removed([])
        return not bool(np.any(succ))

    # ======================================================================
    # 2D GT occlusion (2026-11-16): who hides whom in the data cameras?
    # ======================================================================
    @staticmethod
    def _quat_xyzw_to_mat(q):
        x, y, z, w = [float(v) for v in q]
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float64)

    def occlusion_data(self, world_info, cams="all", combine="max", dump_dir=None, edge_erode=0):
        """GT 2D occlusion from the data cameras (same cameras as the 3D point cloud).

        For every movable column o: amodal(o) = its true mesh at its true pose projected
        into the camera (cv2.fillPoly over the triangles), visible(o) = Isaac Gym's
        segmentation buffer == o. The hidden pixels amodal \ visible are read in the
        segmentation buffer: whatever is visible there is in front of o and hides it.
            ratio[o, j] = |hidden(o) & visible(j)| / |amodal(o)|      j = movable col or scene col K
        Cameras: "all" (every data cam, combined with `combine` = max | min over cams),
        "pc" (self.pc_cam_idx, falls back to all when -1) or an int index.
        Returns dict(ratio (K, K+1), amodal_px, visible_px, self_check (K,): fraction of
        visible pixels inside amodal -- ~1.0 when the projection is right, cams, t)."""
        import cv2
        t0 = time.perf_counter()
        K = int(len(self._obs_ids)); W = K + 1
        env_ptr = self.envs[0]
        handles = self.cameras[0][:-1]                       # data cams (last = render cam)
        if cams == "pc":
            cam_ids = [int(self.pc_cam_idx)] if int(self.pc_cam_idx) >= 0 else list(range(len(handles)))
        elif cams == "all" or cams is None:
            cam_ids = list(range(len(handles)))
        else:
            cam_ids = [int(c) for c in (cams if isinstance(cams, (list, tuple)) else [cams])]
        cam_data = self.get_camera_data(numpy_rgb=False, tensor_ptd=True, segmented_ptd=False, ptd_downscale=1)
        raw = cam_data['camera_pointcloud_raw'][0]
        origin = self.gym.get_env_origin(env_ptr)
        origin = np.array([origin.x, origin.y, origin.z], np.float64)
        base = self._robot_base_state[0].detach().cpu().numpy().astype(np.float64)
        R_base, t_base = self._quat_xyzw_to_mat(base[3:7]), base[:3]
        # robot-frame mesh -> env frame -> sim world (+ env origin)
        objs = {}
        for name, info in world_info.items():
            if info.get('category') != 'object':
                continue
            col = int(info['new_id'])
            if col < 0 or col >= K:
                continue
            mesh = info['gparam']; T = np.asarray(info['transform'], np.float64)
            v = np.asarray(mesh.vertices, np.float64)
            v = (T[:3, :3] @ v.T).T + T[:3, 3]
            v = (R_base @ v.T).T + t_base + origin
            objs[col] = (v, np.asarray(mesh.faces, np.int64), int(info['pykin_id']))
        ratios, amodal_px, visible_px, self_check = [], np.zeros(K), np.zeros(K), np.zeros(K)
        dumps = []
        for j in cam_ids:
            seg = raw['raw_segs'][j].detach().cpu().numpy().astype(np.int32)
            H, Wd = seg.shape
            proj = np.asarray(self.gym.get_camera_proj_matrix(self.sim, env_ptr, handles[j]), np.float64)
            view = np.asarray(self.gym.get_camera_view_matrix(self.sim, env_ptr, handles[j]), np.float64)
            FU = Wd / (2.0 / proj[0, 0]); FV = H / (2.0 / proj[1, 1]); cu, cv_ = Wd / 2.0, H / 2.0
            ratio = np.zeros((K, W), np.float32)
            amodal_all = np.zeros((H, Wd), np.int32) - 1
            hidden_all = np.zeros((H, Wd), np.int32) - 1
            for col, (v, f, old) in objs.items():
                pc = np.concatenate([v, np.ones((len(v), 1))], 1) @ view      # (n, 4), PointCloudGenerator convention
                x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]
                zc = np.where(np.abs(z) < 1e-6, -1e-6, z)
                u = -FU * x / zc + cu; vv = FV * y / zc + cv_
                front = z < 0
                ok_f = front[f].all(axis=1)
                tris = np.stack([u[f[ok_f]], vv[f[ok_f]]], axis=-1)           # (m, 3, 2)
                canvas = np.zeros((H, Wd), np.uint8)
                if len(tris):
                    # one fillPoly call per triangle: a single call over all faces uses the
                    # even-odd rule, and a closed mesh covers its interior an even number of
                    # times (front + back face) -> only the wireframe survived (smoke v0).
                    tris = np.clip(np.round(tris), -1e4, 1e4).astype(np.int32)
                    inside = (tris[..., 0] >= -2).any(axis=1) & (tris[..., 0] < Wd + 2).any(axis=1) & \
                             (tris[..., 1] >= -2).any(axis=1) & (tris[..., 1] < H + 2).any(axis=1)
                    for t_ in tris[inside]:
                        cv2.fillConvexPoly(canvas, t_, 1)
                if edge_erode > 0:
                    # silhouette edges of the seg buffer and of the projected mesh differ by
                    # ~1 px (rasterisation); without erosion every touching pair "hides" the
                    # other by 1-3 % and the AND-OR search dies on mutual-occlusion cycles
                    k = 2 * int(edge_erode) + 1
                    canvas = cv2.erode(canvas, np.ones((k, k), np.uint8))
                amodal = canvas.astype(bool)
                visible = seg == (IsaacGymId.OBJECT_START + old)
                a_px = int(amodal.sum()); v_px = int(visible.sum())
                amodal_px[col] = max(amodal_px[col], a_px); visible_px[col] += v_px
                self_check[col] = max(self_check[col], (visible & amodal).sum() / max(v_px, 1))
                amodal_all[amodal & (amodal_all < 0)] = col
                if a_px == 0:
                    continue
                hidden = amodal & ~visible
                ids, cnt = np.unique(seg[hidden], return_counts=True)
                for sid, c in zip(ids, cnt):
                    sid = int(sid)
                    if sid == IsaacGymId.SCENE:
                        ratio[col, K] += c / a_px
                    elif sid >= IsaacGymId.OBJECT_START:
                        other = self.new_id_map[0].get(sid - IsaacGymId.OBJECT_START, -1)
                        if 0 <= other < K and other != col:
                            ratio[col, other] += c / a_px
                            hidden_all[hidden & (seg == sid)] = other
            ratios.append(ratio)
            if dump_dir is not None:
                dumps.append((j, seg, amodal_all, hidden_all))
        ratio = np.max(ratios, axis=0) if combine == "max" else np.min(ratios, axis=0)
        out = {"ratio": ratio.astype(np.float32), "amodal_px": amodal_px, "visible_px": visible_px,
               "self_check": self_check, "cams": cam_ids, "t": time.perf_counter() - t0}
        if dump_dir is not None:
            os.makedirs(dump_dir, exist_ok=True)
            t = self.get_task_idx()
            pal = np.random.default_rng(0).integers(40, 255, size=(64, 3)).astype(np.uint8)
            for j, seg, amodal_all, hidden_all in dumps:
                def colour(lbl, base_seg=None):
                    img = np.zeros(lbl.shape + (3,), np.uint8)
                    if base_seg is not None:
                        img[base_seg == IsaacGymId.SCENE] = 60
                        img[base_seg == IsaacGymId.TABLE] = 30
                        img[base_seg == IsaacGymId.ROBOT] = (90, 90, 140)
                    m = lbl >= 0
                    img[m] = pal[lbl[m] % 64]
                    return img
                segc = np.full(seg.shape, -1, np.int32)
                for old, new in self.new_id_map[0].items():
                    segc[seg == IsaacGymId.OBJECT_START + old] = new
                panel = np.concatenate([colour(segc, seg), colour(amodal_all, seg), colour(hidden_all, seg)], axis=1)
                cv2.imwrite(os.path.join(dump_dir, f"occ2d_t{t}_c{j}.png"), panel[..., ::-1])
            np.savez(os.path.join(dump_dir, f"occ2d_t{t}.npz"), ratio=out["ratio"], amodal_px=amodal_px,
                     visible_px=visible_px, self_check=self_check, obs_ids=np.asarray(self._obs_ids), cams=np.asarray(cam_ids))
        print(f"[occ2d] cams={cam_ids} combine={combine} erode={edge_erode} K={K} self_check(min)={self_check.min() if K else 1:.2f} "
              f"amodal_px(min)={int(amodal_px.min()) if K else 0} pairs>0.01: {int((out['ratio'][:, :K] > 0.01).sum())} "
              f"scene>0.01: {int((out['ratio'][:, K] > 0.01).sum())} ({out['t']:.2f}s)")
        return out

    # ======================================================================
    # premise repair (2026-11-16): which movable did the planner really hit?
    # ======================================================================
    @property
    def _repair_on(self):
        return bool(self.search_cfg["verify"].get("premise_repair", False))

    def _curobo_blockers(self, q_np, exclude, with_attached=False):
        """Which movable objects make the configurations `q_np` (n, >=7)
        infeasible for cuRobo's OWN collision model (spheres + activation
        distance, the model whose IK / plan just failed)? Every movable is
        switched off, then each candidate j is switched on alone and
        ik_solver.check_constraints is evaluated on all rows at once.
        with_attached=True uses the motion generator's checker instead, whose
        robot model carries the attached (held) object spheres (carry stages).
        Returns (n, K) bool: row i infeasible with only j on."""
        K = len(self._obs_ids)
        q = torch.as_tensor(np.asarray(q_np, np.float32).reshape(-1, np.asarray(q_np).shape[-1])[:, :7],
                            device=self.tensor_args.device)
        js = JointState.from_position(q, joint_names=self.robot_joint_names)
        out = np.zeros((q.shape[0], K), bool)
        ex = {int(x) for x in exclude}
        for j in range(K):
            if j in ex:
                continue
            self._set_removed([c for c in range(K) if c != j])
            checker = self.motion_generators[0] if with_attached else self.ik_solver
            feas = checker.check_constraints(js).feasible.reshape(-1).detach().cpu().numpy().astype(bool)
            out[:, j] = ~feas
        self._set_removed(range(K))
        return out

    def _blockers_of(self, q_np, exclude, with_attached=False):
        m = self._curobo_blockers(q_np, exclude, with_attached=with_attached)
        return {int(c) for c in np.where(m.any(axis=0))[0]}, m

    def _repair_probe(self, kind, obj, gids, grasp_np, q_start, q_carry, removed, status):
        """Blocker attribution for a failed plan_check step. Runs with every
        movable switched off in the cuRobo world. Returns a dict:
            {"mode", "blockers": [cols], "per_grasp": {gid: [cols]} | None,
             "scene_gids": [gids infeasible even with all movables off], "t"}
        or None when nothing attributable was found."""
        t0 = time.perf_counter()
        exclude = set(int(x) for x in removed) | {int(obj)}
        out = {"mode": None, "blockers": [], "per_grasp": None, "scene_gids": [], "t": 0.0}
        st_tmp = {}
        try:
            self._set_removed(range(len(self._obs_ids)))
            if kind == "reach" and "IK Fail" in status:
                succ, q = self._solve_ik_batch(self.ik_solver, grasp_np)
                out["mode"] = "reach_ik"
                per = {}
                out["scene_gids"] = [int(g) for i, g in enumerate(gids) if not succ[i]]
                if succ.any():
                    _, m = self._blockers_of(q[succ], exclude)
                    for row, g in zip(m, [g for i, g in enumerate(gids) if succ[i]]):
                        b = [int(c) for c in np.where(row)[0]]
                        if b:
                            per[int(g)] = b
                out["per_grasp"] = per
                out["blockers"] = sorted(set(c for b in per.values() for c in b))
            elif kind == "reach" and "Invalid" in status:
                out["mode"] = "reach_start"
                b, _ = self._blockers_of(q_start.detach().cpu().numpy(), exclude)
                out["blockers"] = sorted(b)
            elif kind == "reach":
                out["mode"] = "reach_sweep"
                flat = torch.from_numpy(np.ascontiguousarray(grasp_np)).to(self.tensor_args.device)
                goal = Pose(flat[None, :, :3].contiguous(), flat[None, :, 3:7].contiguous())
                ok, traj, _ = self._plan_stage(q_start, goal, st_tmp, "repair")
                if ok and traj is not None:
                    wp = traj.position.detach().cpu().numpy()
                    stride = max(1, int(self.search_cfg["verify"].get("repair_sweep_stride", 3)))
                    b, _ = self._blockers_of(wp[::stride], exclude)
                    out["blockers"] = sorted(b)
                else:
                    out["mode"] = "reach_sweep_noplan"
            elif kind == "carry" and "Invalid" in status:
                out["mode"] = "carry_start"
                b, _ = self._blockers_of(q_carry.detach().cpu().numpy(), exclude, with_attached=True)
                out["blockers"] = sorted(b)
            elif kind == "carry":
                out["mode"] = "carry_sweep"
                ok, traj, _ = self._plan_stage(q_carry, self._free_space_poses(), st_tmp, "repair")
                if ok and traj is not None:
                    wp = traj.position.detach().cpu().numpy()
                    stride = max(1, int(self.search_cfg["verify"].get("repair_sweep_stride", 3)))
                    b, _ = self._blockers_of(wp[::stride], exclude, with_attached=True)
                    out["blockers"] = sorted(b)
                else:
                    out["mode"] = "carry_sweep_noplan"
        except Exception as e:                     # never let the probe kill the task
            print(f"[repair] probe failed ({type(e).__name__}: {e})")
            out["mode"] = f"error:{type(e).__name__}"
        finally:
            self._set_removed(removed)
        out["t"] = time.perf_counter() - t0
        self._mp_t.setdefault("repair", 0.0)
        self._mp_t["repair"] += out["t"]
        print(f"[repair] {kind} obj{obj} ({status}) -> mode={out['mode']} blockers={out['blockers']} "
              f"scene_gids={len(out['scene_gids'])} ({out['t']:.2f}s)")
        return out

    def _plan_check(self, plan):
        """Motion-plan every step of `plan` in order, without touching the
        sim: reach goalset (grasp IK with the step object switched off, like
        execution) -> attach -> carry to free space. Objects of earlier steps
        are hypothetically removed (collision off). Returns
        (ok, fail_step | None, reason | None, per-step dicts)."""
        sol = self.cfg["solution"]
        steps = []
        fail_step, reason = None, None
        self.update_cuRobo_world_collider_pose()
        self._refresh()
        q_start = self.states["q"][0:1, :-2].clone().to(self.tensor_args.device)
        removed = []
        # Replan prefix cache (reset per task in _plan_lazy_verified): a step
        # whose plan prefix (objects + goalsets of steps 0..k) was already
        # checked has the same q_start and removed set, so its verdict and
        # end configuration are reused instead of re-running cuRobo.
        cache = getattr(self, "_pc_cache", None)
        if cache is None or not bool(self.search_cfg["verify"].get("prefix_cache", True)):
            cache = self._pc_cache = {}       # prefix_cache False -> fresh dict, never hits
        # replay mode: the (reach, carry) interpolated plans of every checked
        # step, in plan order; handed to execution when the plan verifies.
        trajs = []
        self._last_check_trajs = None
        try:
            for k, (obj, gids) in enumerate(plan):
                st = {"obj": int(obj), "n_grasps": int(len(gids))}
                key = tuple((int(o), tuple(int(x) for x in g)) for o, g in plan[:k + 1])
                hit = cache.get(key)
                if hit is not None:
                    st = dict(hit["st"]); st["cached"] = True
                    steps.append(st)
                    if hit["fail"] is not None:
                        fail_step, reason = k, hit["fail"]
                        break
                    q_start = hit["q_next"].clone()
                    removed.append(int(obj))
                    trajs.append(hit.get("trajs"))
                    continue
                t0 = time.perf_counter()
                self._set_removed(removed)
                grasp_np = np.asarray(self._obs_grasp)[np.asarray(gids, dtype=np.int64)]
                if bool(self.search_cfg["verify"].get("pre_ik", False)):
                    # optional separate collision-aware IK (plan_goalset runs
                    # its own IK; this only adds the `no_ik` failure class)
                    if sol["disable_grasp_obj_ik_collision"]:
                        self._set_obj_collision(obj, False)
                    succ, _ = self._solve_ik_batch(self.ik_solver, grasp_np)
                    if sol["disable_grasp_obj_ik_collision"]:
                        self._set_obj_collision(obj, True)
                    st["n_ik"] = int(succ.sum())
                    st["t_ik"] = time.perf_counter() - t0
                    if not succ.any():
                        fail_step, reason = k, "no_ik"
                        st["fail"] = reason; st["t"] = time.perf_counter() - t0
                        cache[key] = {"st": st, "fail": reason, "q_next": None}
                        steps.append(st)
                        break
                    grasp_np = grasp_np[succ]
                # plan_goalset reaches the object with its collision on (the
                # motion-gen IK handles the grasp pose); same as execution.
                # approach.pre: the reach goalset is the PRE-grasp poses; the
                # straight-in to the grasp is a seeded IK (== ③'s Cartesian move).
                ap = self._approach
                reach_np = self.offset_poses(grasp_np, "pre") if ap["pre"] else grasp_np
                flat = torch.from_numpy(np.ascontiguousarray(reach_np)).to(self.tensor_args.device)
                # (1, M, ·) up front so Pose records batch=1 / n_goalset=M
                goal = Pose(flat[None, :, :3].contiguous(), flat[None, :, 3:7].contiguous())
                ok, traj, res = self._plan_stage(q_start, goal, st, "reach")
                st["grasp_plan"] = bool(ok)
                if not ok:
                    fail_step, reason = k, "grasp_motion_fail"
                    st["fail"] = reason; st["status"] = str(getattr(res, "status", None))
                    if self._repair_on:
                        st["repair"] = self._repair_probe("reach", obj, gids, grasp_np, q_start, None,
                                                          removed, st["status"])
                    st["t"] = time.perf_counter() - t0
                    cache[key] = {"st": st, "fail": reason, "q_next": None}
                    steps.append(st)
                    break
                q_grasp = traj.position[-1:].clone()
                j, dpj, drj = self._nearest_pose_idx(q_grasp, reach_np)   # which goalset pose was reached
                st["reach_gid"] = int(gids[j]); st["reach_goal_err"] = round(dpj, 4)
                if ap["pre"]:
                    t1 = time.perf_counter()
                    okj, q_g, dq = self._ik_near(grasp_np[j], q_grasp)
                    st["t_pre_in"] = time.perf_counter() - t1
                    st["pre_in_ik"] = bool(okj); st["pre_in_dq"] = round(dq, 3)
                    if not okj:
                        fail_step, reason = k, "grasp_motion_fail"
                        st["fail"] = reason; st["status"] = "Pre-in IK Fail"
                        st["t"] = time.perf_counter() - t0
                        cache[key] = {"st": st, "fail": reason, "q_next": None}
                        steps.append(st)
                        break
                    q_grasp = q_g
                attach = bool(sol["attach_goal_obj"])
                t1 = time.perf_counter()
                if attach:
                    self._attach_obj_at(q_grasp, obj)
                elif sol["disable_grasp_obj_motion_gen"]:
                    self._set_obj_collision(obj, False)
                st["t_attach"] = time.perf_counter() - t1
                q_carry = q_grasp
                if ap["post"]:
                    # approach.post: carry starts from the lifted (post-grasp) pose, like ③
                    t1 = time.perf_counter()
                    okp, q_p, dqp = self._ik_near(self.offset_poses(grasp_np[j:j + 1], "post")[0], q_grasp)
                    st["t_post"] = time.perf_counter() - t1
                    st["post_ik"] = bool(okp); st["post_dq"] = round(dqp, 3)
                    if not okp:
                        if attach:
                            self._detach_all()
                        elif sol["disable_grasp_obj_motion_gen"]:
                            self._set_obj_collision(obj, True)
                        fail_step, reason = k, "fetch_motion_fail"
                        st["fail"] = reason; st["status"] = "Post IK Fail"
                        st["t"] = time.perf_counter() - t0
                        cache[key] = {"st": st, "fail": reason, "q_next": None}
                        steps.append(st)
                        break
                    q_carry = q_p
                ok2, traj2, res2 = self._plan_stage(q_carry, self._free_space_poses(), st, "carry")
                t1 = time.perf_counter()
                if attach:
                    self._detach_all()
                elif sol["disable_grasp_obj_motion_gen"]:
                    self._set_obj_collision(obj, True)
                st["t_detach"] = time.perf_counter() - t1
                st["fetch_plan"] = bool(ok2)
                st["t"] = time.perf_counter() - t0
                if not ok2:
                    fail_step, reason = k, "fetch_motion_fail"
                    st["fail"] = reason; st["status"] = str(getattr(res2, "status", None))
                    if self._repair_on:
                        # carry probe: attached object stays attached in cuRobo (sweep plan
                        # with movables off); pykin FCL sees the robot links only.
                        self._attach_obj_at(q_grasp, obj) if attach else None
                        st["repair"] = self._repair_probe("carry", obj, gids, grasp_np, q_start, q_carry,
                                                          removed, st["status"])
                        if attach:
                            self._detach_all()
                    cache[key] = {"st": st, "fail": reason, "q_next": None}
                    steps.append(st)
                    break
                q_start = traj2.position[-1:].clone()
                removed.append(int(obj))
                cache[key] = {"st": st, "fail": None, "q_next": q_start.clone(),
                              "trajs": (traj, traj2)}
                trajs.append((traj, traj2))
                steps.append(st)
        finally:
            self._detach_all()
            self._set_removed([])
        if fail_step is None:
            self._last_check_trajs = trajs
        return fail_step is None, fail_step, reason, steps

    # ======================================================================
    # search on the LazyKB (+ optional verify / prune loop)
    # ======================================================================
    @staticmethod
    def _min_clear_of(entry):
        if entry is None or entry["status"] == "ungraspable":
            return None
        if entry["status"] == "graspable":
            return 0
        return min(len(c) for c in entry["clauses"])

    def _plan_lazy_verified(self, lkb, target, log, t_task0):
        sc = self.search_cfg
        v = sc["verify"]
        mode = v.get("mode", "off")
        # YAML / hydra parse a bare `off` as boolean False: treat it as "off".
        mode = "off" if mode in (False, None, "false", "False") else str(mode).lower()
        if mode == "log":
            mode = "once"          # 2026-11-28 rename: verify.mode log -> once (one plan_check, no prune/replan)
        assert mode in ("off", "once", "prune"), f"verify.mode must be off|once|prune, got {mode}"
        total_budget = float(self.cfg["solution"].get("plan_time_limit", 60.0))
        wall_limit = float(sc.get("task_wall_limit", 0.0) or 0.0)
        bc_used, n_replan, t_verify = 0.0, 0, 0.0
        attempts = []
        self._pc_cache = {}            # plan_check prefix cache lives for this task
        self._replay_trajs = None      # (reach, carry) plans of the verified plan (replay mode)
        self._mp_t = {"ik": 0.0, "graph": 0.0, "opt": 0.0, "retry": 0}
        kf = sc.get("kb_filter", {}) or {}
        fallback_used, n_grasp_prune, n_ik_fail, plan_min_usable = 0, 0, 0, None
        n_repair, n_repair_cells, n_repair_nofind = 0, 0, 0
        repair_hist = {}      # (obj, blockers, mode) -> times seen; a repeat generalises to every row of obj
        plan, final_plan, verified = None, None, False
        reason = ""
        incremental = bool(sc.get("incremental_search", False))
        searcher = IncrementalSearch(lkb, target) if incremental else None
        while True:
            t0 = time.time()
            te0 = lkb.t_expand
            if searcher is not None:
                ok, plan = searcher.plan(time_limit=max(total_budget - bc_used, 0.05))
            else:
                ok, plan = plan_with_grasps(lkb, target, time_limit=max(total_budget - bc_used, 0.05))
            dt = time.time() - t0 - (lkb.t_expand - te0)
            bc_used += dt
            if not ok:
                if lkb.g_min > 1 and not fallback_used and bool(kf.get("fallback", True)):
                    fallback_used = 1
                    print(f"[search] no plan with g_min={lkb.g_min} -> KB rebuilt without the filter")
                    lkb.set_g_min(1)
                    if searcher is not None:
                        searcher.reset()          # every entry was rebuilt
                    continue
                reason = "bc_failed" if n_replan == 0 else "bc_failed_after_prune"
                print(f"[search] BC failed for obj{target} ({reason}, bc_time={bc_used:.3f}s, "
                      f"expand={lkb.t_expand:.1f}s)")
                break
            self._obs_grasp = lkb.grasp
            plan_min_usable = min(len(g) for _, g in plan)   # smallest goalset before the cap
            plan = self._cap_plan(plan)              # verify.max_goalset (also used by execution)
            final_plan = plan
            print(f"[search] plan #{n_replan} ({len(plan)} steps, bc={dt:.3f}s): {plan}")
            if mode == "off":
                reason = "no_verify"            # plan executed without plan_check
                break
            t1 = time.perf_counter()
            ok_v, fail_step, fail_reason, steps = self._plan_check(plan)
            dv = time.perf_counter() - t1
            t_verify += dv
            attempts.append({"replan": n_replan, "plan": [[int(o), len(g)] for o, g in plan],
                             "ok": bool(ok_v), "fail_step": fail_step, "reason": fail_reason,
                             "t": dv, "steps": steps})
            print(f"[verify] plan #{n_replan}: {'OK' if ok_v else 'FAIL'} "
                  f"(step={fail_step}, {fail_reason}, {dv:.1f}s)")
            if ok_v:
                verified = True
                reason = "verified"
                self._replay_trajs = getattr(self, "_last_check_trajs", None)
                break
            if mode == "once":
                reason = "verify_failed"        # recorded only; plan executed anyway
                break
            if n_replan >= int(v.get("max_replan", 5)):
                reason = "verify_exhausted"
                break
            if wall_limit > 0 and (time.perf_counter() - t_task0) > wall_limit:
                reason = "wall_limit"
                print(f"[search] task wall limit {wall_limit:.0f}s hit; stop replanning")
                break
            obj = int(plan[fail_step][0])
            cleared = [int(o) for o, _ in plan[:fail_step]]
            st_fail = steps[fail_step] if (fail_step is not None and fail_step < len(steps)) else {}
            is_ik_fail = (fail_reason == "grasp_motion_fail"
                          and "IK Fail" in str(st_fail.get("status", "")))
            n_ik_fail += int(is_ik_fail)
            pruned_grasps = False
            # ---- premise repair: add the blockers the planner hit instead of deleting the clause
            rp = st_fail.get("repair") if self._repair_on else None
            if rp is not None:
                t2 = time.perf_counter()
                step_gids = [int(g) for g in plan[fail_step][1]]
                cells = 0
                # NOTE: a repeated (obj, blocker) lesson is NOT generalised to every grasp of
                # obj: carry collisions depend on the grasp (smoke v2: doing so killed the
                # grasp that later succeeded on task 53). Per-step grasps only.
                hkey = (int(obj), tuple(rp.get("blockers") or []), str(rp.get("mode")))
                repair_hist[hkey] = repair_hist.get(hkey, 0) + 1
                if rp.get("per_grasp"):
                    groups = {}
                    for g, b in rp["per_grasp"].items():
                        groups.setdefault(tuple(b), []).append(int(g))
                    for b, gs in groups.items():
                        cells += lkb.add_blockers(obj, gs, list(b))
                elif rp.get("blockers"):
                    cells += lkb.add_blockers(obj, step_gids, rp["blockers"])
                sg = [int(g) for g in rp.get("scene_gids") or []]
                if sg and len(sg) < len(step_gids):      # grasps unreachable even with all movables off
                    lkb.prune_grasps(obj, sg)
                    n_grasp_prune += 1
                elif sg and len(sg) == len(step_gids) and not cells:
                    lkb.prune_grasps(obj, sg); n_grasp_prune += 1; pruned_grasps = True
                attempts[-1]["repair"] = {"mode": rp.get("mode"), "blockers": rp.get("blockers"),
                                          "n_cells": int(cells), "n_scene_gids": len(sg),
                                          "t": round(rp.get("t", 0.0), 3)}
                t_verify += time.perf_counter() - t2
                if cells > 0:
                    n_repair += 1; n_repair_cells += int(cells)
                    print(f"[verify] premise repair obj{obj}: {rp.get('mode')} +{rp.get('blockers')} "
                          f"({cells} cells, scene-prune {len(sg)}) -> replan")
                    n_replan += 1
                    if searcher is not None:
                        attempts[-1]["search_invalidate"] = searcher.invalidate([obj])
                    continue
                n_repair_nofind += 1
                print(f"[verify] premise repair obj{obj}: nothing attributable ({rp.get('mode')}) -> old prune")
                if pruned_grasps:
                    n_replan += 1
                    if searcher is not None:
                        attempts[-1]["search_invalidate"] = searcher.invalidate([obj])
                    continue
            if is_ik_fail and bool(v.get("grasp_prune", False)):
                t2 = time.perf_counter()
                infeasible = self._grasps_infeasible_anywhere(obj, plan[fail_step][1])
                dt2 = time.perf_counter() - t2
                t_verify += dt2
                attempts[-1]["t_recheck"] = dt2
                attempts[-1]["grasp_prune"] = bool(infeasible)
                print(f"[verify] IK-fail re-check (all movables off) obj{obj} {len(plan[fail_step][1])} grasps: "
                      f"{'infeasible -> grasp prune' if infeasible else 'reachable -> clause prune'} ({dt2:.2f}s)")
                if infeasible:
                    lkb.prune_grasps(obj, plan[fail_step][1])
                    n_grasp_prune += 1
                    pruned_grasps = True
            if not pruned_grasps:
                lkb.prune_satisfied(obj, cleared)
            if searcher is not None:
                attempts[-1]["search_invalidate"] = searcher.invalidate([obj])
            n_replan += 1
        log['bc_search_time'] = float(bc_used)
        log['n_replan'] = int(n_replan)
        log['verify_time'] = float(t_verify)
        log['verify_mode'] = mode
        log['verify_ok'] = int(verified)
        log['n_plan_check'] = len(attempts)
        log['n_plan_check_fail'] = sum(1 for a in attempts if not a["ok"])
        log['verify_attempts'] = json.dumps(attempts)
        log['kb_filter_fallback'] = int(fallback_used)
        log['plan_min_usable'] = -1 if plan_min_usable is None else int(plan_min_usable)
        log['n_grasp_prune'] = int(n_grasp_prune)
        log['n_ik_fail_steps'] = int(n_ik_fail)
        log['incremental_search'] = int(incremental)
        log['search_n_pop'] = int(searcher.n_pop) if searcher is not None else -1
        log['search_n_dropped'] = int(searcher.n_dropped) if searcher is not None else -1
        log['search_n_reopened'] = int(searcher.n_reopened) if searcher is not None else -1
        log['premise_repair'] = int(self._repair_on)
        log['n_premise_repair'] = int(n_repair)
        log['n_repair_cells'] = int(n_repair_cells)
        log['n_repair_nofind'] = int(n_repair_nofind)
        log['mp_repair_time'] = float(self._mp_t.get("repair", 0.0))
        log['n_retry'] = int(self._mp_t["retry"])
        log['mp_ik_time'] = float(self._mp_t["ik"])
        log['mp_graph_time'] = float(self._mp_t["graph"])
        log['mp_opt_time'] = float(self._mp_t["opt"])
        log['search_reason'] = reason
        return final_plan, verified, reason

    def _select_target(self, lkb, log):
        """target_only mode: expand every candidate one level, rank hardest
        first (GORun's rank_final_targets + tiebreaks), first BC success wins
        (ranked[0] when all fail). Returns (new_id, min_clear, plan)."""
        K = lkb.K
        lkb.expand_many(range(K))
        old_volumes = self._compute_obj_volumes(env_idx=0)
        kb = lkb.snapshot()
        tie_signals = {}
        for col, entry in kb.items():
            if col >= K:
                continue
            if entry['status'] == 'graspable':
                amg = float(len(entry['grasp_indices'][0]))
            elif entry['status'] == 'obstructed':
                mc = min(len(c) for c in entry['clauses'])
                buckets = [g for c, g in zip(entry['clauses'], entry['grasp_indices']) if len(c) == mc]
                amg = float(np.mean([len(g) for g in buckets])) if buckets else 0.0
            else:
                amg = 0.0
            tie_signals[int(col)] = {'volume': float(old_volumes.get(int(self._obs_ids[col]), float('inf'))),
                                     'avg_min_grasps': amg}
        tiebreak = tuple(self.cfg["solution"].get("target_tiebreak_order", ["avg_min_grasps", "volume"]))
        ranked = [(o, mc) for o, mc in self.rank_final_targets(kb, tie_signals=tie_signals,
                                                               tiebreak_order=tiebreak) if o < K]
        if not ranked:
            print("[target] no graspable candidate")
            return None, None, None
        total_budget = float(self.cfg["solution"].get("plan_time_limit", 60.0))
        per_try = max(total_budget / len(ranked), 0.05)
        print(f"[target] candidates (hard->easy, {per_try:.2f}s/try): "
              + ", ".join(f"obj{o}(old {int(self._obs_ids[o])}, mc={mc})" for o, mc in ranked))
        chosen, chosen_mc, chosen_plan = None, None, None
        for i, (o, mc) in enumerate(ranked):
            t0, te0 = time.time(), lkb.t_expand
            ok, plan = plan_with_grasps(lkb, o, time_limit=per_try)
            dt = time.time() - t0 - (lkb.t_expand - te0)
            log['bc_search_time'] = float(log.get('bc_search_time', 0.0)) + dt
            print(f"[target] try {i}/{len(ranked) - 1}: obj{o} (mc={mc}) -> {'OK' if ok else 'FAIL'} "
                  f"in {dt:.3f}s")
            if ok:
                chosen, chosen_mc, chosen_plan = o, mc, plan
                break
        if chosen is None and lkb.g_min > 1:
            print(f"[target] all candidates failed BC under g_min={lkb.g_min} -> no target cached")
            log['target_fail_reason'] = 'target_no_plan'
            log['target_ranked'] = json.dumps([[int(o), int(mc)] for o, mc in ranked])
            return None, None, None
        if chosen is None:
            chosen, chosen_mc = ranked[0]
            print(f"[target] all candidates failed BC -> caching rank-top obj{chosen}")
        log['target_ranked'] = json.dumps([[int(o), int(mc)] for o, mc in ranked])
        return chosen, chosen_mc, chosen_plan

    # ======================================================================
    # dumps
    # ======================================================================
    def _dump_lazy_h5(self, lkb, plan, final_target, extra=None):
        if not bool(self.search_cfg.get("dump_h5", True)):
            return
        import h5py
        exp_root = os.path.join(self.cfg.get("runs_root", "runs"), self.cfg.get("experiment_name", "default"), "lazy")
        os.makedirs(exp_root, exist_ok=True)
        path = os.path.join(exp_root, f"obstruction_data_t{self.get_task_idx()}_pred.h5")
        r = lkb.infer_result()
        with h5py.File(path, "w") as f:
            f.create_dataset("grasp", data=r["grasp"].astype(np.float32))
            f.create_dataset("qpos", data=r["qpos"].astype(np.float32))
            f.create_dataset("collision_prob", data=r["collision_prob"].astype(np.float32))
            f.create_dataset("collision_pred", data=r["collision_pred"].astype(np.float32))
            if r["collision_label"] is not None:
                f.create_dataset("collision_label", data=r["collision_label"].astype(np.float32))
                f.create_dataset("collision", data=r["collision_label"].astype(np.bool_))
            f.create_dataset("target", data=r["target"].astype(np.int32))
            f.create_dataset("obs_ids", data=np.asarray(self._obs_ids, np.int32))
            f.create_dataset("src", data=r["src"].astype(np.int32))
            f.create_dataset("expand_batch", data=r["expand_batch"].astype(np.int32))
            for k_, v_ in (r.get("extra") or {}).items():      # pre/post stage rows (2026-11-15)
                v_ = np.asarray(v_)
                f.create_dataset(k_, data=v_.astype(np.bool_) if v_.dtype == bool else v_.astype(np.float32))
            f.attrs["expand_order"] = json.dumps([int(c) for c in r["expand_order"]])
            f.attrs["plan"] = json.dumps([[int(o), [int(g) for g in gs]] for o, gs in (plan or [])])
            f.attrs["final_target"] = -1 if final_target is None else int(final_target)
            f.attrs["pruned"] = json.dumps([[int(c), [int(x) for x in cl], [int(g) for g in gs]]
                                            for c, cl, gs in lkb.pruned])
            f.attrs["repaired"] = json.dumps([[int(c), [int(g) for g in gs], [int(b) for b in bl]]
                                              for c, gs, bl in getattr(lkb, "repaired", [])])
            f.attrs["backend"] = str(self.search_cfg["backend"])
            for k, v in (extra or {}).items():
                f.attrs[k] = v if isinstance(v, (int, float, str)) else json.dumps(v)
        print(f"[search] lazy h5 dump: {path}")


    # ======================================================================
    # sticky gripper + geometric grasp checks + cuRobo robot cfg override
    # (2026-11-14, see results/exp_261114_sticky/README.md)
    # ======================================================================
    @property
    def sticky_on(self):
        return bool((self.cfg["solution"].get("sticky") or {}).get("enable", False))

    def _get_cuRobo_robot_config(self):
        """== FetchMeshCurobo._get_cuRobo_robot_config plus an optional override
        of the attached-object sphere budget (solution.cuRobo.attached_object_spheres,
        franka_r3.yml ships 400). Read by the IK solvers and MotionGen alike."""
        robot_config = load_yaml(join_path(get_robot_configs_path(), "franka_r3.yml"))["robot_cfg"]
        cu = self.cfg["solution"]["cuRobo"]
        n_att = cu.get("attached_object_spheres", None)
        if n_att not in (None, "null"):
            extra = dict(robot_config["kinematics"].get("extra_collision_spheres", {}) or {})
            extra["attached_object"] = int(n_att)
            robot_config["kinematics"]["extra_collision_spheres"] = extra
        robot_cuRobo_cfg = RobotConfig.from_dict(robot_config)
        robot_cuRobo_cfg.cspace.velocity_scale *= cu['velocity_scale']
        robot_cuRobo_cfg.cspace.acceleration_scale *= cu['acceleration_scale']
        return robot_cuRobo_cfg

    def _geom_grasp_ok(self, old_id, src_idx):
        """check 1 (sampling): is there object material between the OPEN fingers?
        For each grasp (object frame, panda_hand convention) rays are cast from
        the TCP along +/- the closing axis (hand y); the grasp passes when either
        ray hits the mesh within `finger_reach` at any of `tcp_offsets`."""
        sk = self.cfg["solution"].get("sticky") or {}
        depths = [float(d) for d in sk.get("tcp_offsets", [0.090, 0.1034])]
        reach = float(sk.get("finger_reach", 0.04))
        cache = self._geom_cache.setdefault(int(old_id), {})
        todo = [int(x) for x in np.asarray(src_idx).reshape(-1) if int(x) not in cache]
        if todo:
            mesh = self.object_asset[0][int(old_id)]['mesh']
            gp = self.obj_grasp_poses[0][int(old_id)].detach().cpu().numpy()   # (n, 7) t + quat(xyzw)
            origins, dirs, owner = [], [], []
            for sidx in todo:
                t, q = gp[sidx, :3].astype(np.float64), gp[sidx, 3:7].astype(np.float64)
                R = trimesh.transformations.quaternion_matrix([q[3], q[0], q[1], q[2]])[:3, :3]
                y = R[:, 1]
                for d in depths:
                    p = t + R @ np.array([0.0, 0.0, d])
                    origins += [p, p]
                    dirs += [y, -y]
                    owner += [sidx, sidx]
            origins, dirs = np.asarray(origins), np.asarray(dirs)
            hit = np.full(len(origins), np.inf)
            try:
                locs, ray_idx, _ = mesh.ray.intersects_location(origins, dirs, multiple_hits=True)
                for loc, ri in zip(np.asarray(locs).reshape(-1, 3), np.asarray(ray_idx).reshape(-1)):
                    dist = float(np.dot(loc - origins[ri], dirs[ri]))
                    if 0.0 <= dist < hit[ri]:
                        hit[ri] = dist
            except Exception as e:  # noqa: BLE001 - never block sampling on a mesh issue
                print(f"[geom] ray query failed for obj {old_id}: {type(e).__name__}: {e} -> no filtering")
                hit[:] = 0.0
            ok = {sidx: False for sidx in todo}
            for k in range(0, len(owner), 2):
                # material anywhere on the closing segment (a pinch on a thin wall
                # has the TCP next to the wall, so one side may be empty)
                if hit[k] <= reach or hit[k + 1] <= reach:
                    ok[owner[k]] = True
            cache.update(ok)
        return np.array([cache[int(x)] for x in np.asarray(src_idx).reshape(-1)], dtype=bool)

    def _refresh_step_goalset(self, old_id, gids):
        """Re-express the step's grasps (canonical ids via LazyKB.src) with the
        CURRENT object pose, in place in self._obs_grasp (robot frame, wxyz)."""
        pose = self._get_pose_in_robot_frame()
        oq, ot = pose['object']['quat'][0:1, int(old_id)], pose['object']['pos'][0:1, int(old_id)]
        gp = self.obj_grasp_poses[0][int(old_id)].to(oq.device)
        src = self._obs_src[np.asarray(gids, dtype=np.int64)]
        sel = gp[torch.as_tensor(src, device=gp.device)]
        n = int(sel.shape[0])
        gq, gt = tf_combine(oq.repeat(n, 1), ot.repeat(n, 1), sel[:, 3:7], sel[:, :3])
        gq = torch.cat([gq[:, -1:], gq[:, :-1]], dim=-1)
        self._obs_grasp[np.asarray(gids, dtype=np.int64)] = (
            torch.cat([gt, gq], dim=-1).detach().cpu().numpy().astype(np.float32))

    def _attach_pose_error(self, old_id, gids):
        """check 2 (arrival): actual hand->object pose vs the planned one of
        every goalset grasp. Returns (pos err m, rot err rad, executed gid)
        for the best-matching grasp."""
        pose = self._get_pose_in_robot_frame()
        eq, et = pose['eef']['quat'][0:1], pose['eef']['pos'][0:1]
        oq, ot = pose['object']['quat'][0:1, int(old_id)], pose['object']['pos'][0:1, int(old_id)]
        iq, it = tf_inverse(eq, et)
        rq, rt = tf_combine(iq, it, oq, ot)                            # actual hand->obj (xyzw)
        gp = self.obj_grasp_poses[0][int(old_id)].to(rq.device)
        src = self._obs_src[np.asarray(gids, dtype=np.int64)]
        sel = gp[torch.as_tensor(src, device=gp.device)]
        pq, pt = tf_inverse(sel[:, 3:7], sel[:, :3])                   # planned hand->obj
        dpos = torch.norm(pt - rt, dim=-1)
        dq = quat_mul(rq.expand_as(pq), quat_conjugate(pq))
        drot = 2.0 * torch.acos(torch.clamp(torch.abs(dq[:, 3]), 0.0, 1.0))
        j = int(torch.argmin(dpos + 0.1 * drot))
        if bool((self.cfg["solution"].get("sticky") or {}).get("debug", False)):
            print(f"  [sticky dbg] rel_actual t={rt[0].cpu().numpy().round(3).tolist()} planned t={pt[j].cpu().numpy().round(3).tolist()} "
                  f"obj_robot={ot[0].cpu().numpy().round(3).tolist()} eef_robot={et[0].cpu().numpy().round(3).tolist()}")
        return float(dpos[j]), float(drot[j]), int(gids[j])

    def _sticky_attach(self, old_id):
        self._refresh()
        hq, hp = self._eef_state[0:1, 3:7].clone(), self._eef_state[0:1, :3].clone()
        oq, op = self._obj_state[0:1, int(old_id), 3:7].clone(), self._obj_state[0:1, int(old_id), :3].clone()
        iq, ip = tf_inverse(hq, hp)
        rq, rt = tf_combine(iq, ip, oq, op)
        self._sticky = {"old_id": int(old_id), "q": rq, "t": rt}

    def _sticky_release(self):
        self._sticky = None

    def _apply_sticky(self, st):
        """Pin the attached object to the hand: root state <- hand pose x rel pose."""
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        hq, hp = self._eef_state[0:1, 3:7].clone(), self._eef_state[0:1, :3].clone()
        oq, op = tf_combine(hq, hp, st["q"], st["t"])
        a = self._root_state.shape[1] - self.num_objs + int(st["old_id"])
        self._root_state[0, a, :3] = op[0]
        self._root_state[0, a, 3:7] = oq[0]
        self._root_state[0, a, 7:] = 0.0
        idx = self._global_indices[0:1, a].contiguous()
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self._root_state), gymtorch.unwrap_tensor(idx), 1)

    def env_physics_step(self):
        st = getattr(self, "_sticky", None)
        if st is not None:
            self._apply_sticky(st)
        super().env_physics_step()

    def reset_idx(self, env_ids):
        self._sticky = None                 # never carry a pin into the next task's reset
        super().reset_idx(env_ids)

    def repeat(self):
        """Hold phase before eval: sticky mode keeps the fingers as they are."""
        if not self.sticky_on:
            return super().repeat()
        curr = self.states["q"].clone()
        cmd = {"joint_state": curr[:, :-2], "gripper_state": None}
        for _ in range(self.cfg["solution"]["eval_steps"]):
            self.pre_phy_step(cmd)
            self.env_physics_step()
            self.post_phy_step()
            rgb, _ = self.get_camera_image(rgb=True, seg=False)
            self.log_video(rgb)

    def _execute_plan_step(self, step_idx, log, release_after, computing_time_ref):
        if self.sticky_on:
            return self._execute_plan_step_sticky(step_idx, log, release_after, computing_time_ref)
        return super()._execute_plan_step(step_idx, log, release_after, computing_time_ref)

    @property
    def replay_on(self):
        return self.sticky_on and bool((self.cfg["solution"].get("sticky") or {}).get("replay", False))

    def _replay_step(self, step_idx, old_id, gids, log, key, _snap, pos_tol, rot_tol):
        """Replay mode: follow the plan_check reach trajectory of this step,
        run check 2 against the CURRENT object pose, and return the stored
        carry trajectory on success. None -> caller falls back to re-planning
        from the current state (no verified plan, no stored step, or the
        reach did not arrive at a planned hand->object pose)."""
        log[key('replay')] = 0
        if not self.replay_on:
            return None
        trajs = getattr(self, "_replay_trajs", None)
        if not trajs or step_idx >= len(trajs) or trajs[step_idx] is None:
            print(f"  [replay step{step_idx}] no stored trajectory -> re-plan")
            return None
        reach_traj, carry_traj = trajs[step_idx]
        if reach_traj is None or carry_traj is None:
            return None
        self._replay_stats['n_steps'] += 1
        self._refresh_step_goalset(old_id, gids)       # check 2 uses the current object pose
        self.follow_motion_trajs(self._get_batch_joint_trajs([reach_traj]), gripper_state=0)
        if self._approach["pre"]:
            # stored reach ends at the pre-grasp pose: straight in along the hand z axis
            _snap('pregrasp')
            self.follow_cartesian_linear_motion(np.array([0.0, 0.0, self._approach["pre_offset"]]),
                                                gripper_state=0, eef_frame=True)
        _snap('reach')
        dpos, drot, gid_exec = self._attach_pose_error(old_id, gids)
        ok = (dpos <= pos_tol) and (drot <= rot_tol)
        print(f"  [replay step{step_idx}] attach check: dpos={dpos * 100:.1f}cm "
              f"drot={np.rad2deg(drot):.1f}deg gid={gid_exec} -> {'OK' if ok else 'MISMATCH -> re-plan'}")
        log[key('attach_err_pos')] = float(dpos)
        log[key('attach_err_rot')] = float(np.rad2deg(drot))
        if not ok:
            self._replay_stats['n_fallback'] += 1
            log[key('replay_fallback')] = f'attach_pose_mismatch(dpos={dpos:.3f},drot={np.rad2deg(drot):.1f})'
            return None
        log[key('replay')] = 1
        log[key('attach_ok')] = 1
        log[key('attach_retry')] = 0
        return carry_traj

    def _execute_plan_step_sticky(self, step_idx, log, release_after, computing_time_ref):
        """Sticky-gripper step: reach (fingers open) -> check 2 -> pin object to
        the hand -> retract -> cuRobo attach -> carry -> release (intermediate)
        or keep (final). No finger closing, no physical held check."""
        sk = self.cfg["solution"].get("sticky") or {}
        pos_tol = float(sk.get("attach_pos_tol", 0.015))
        rot_tol = float(np.deg2rad(float(sk.get("attach_rot_tol_deg", 15.0))))
        max_retry = int(sk.get("max_attach_retry", 2))
        obs_obj_id, gids = self._active_plan[step_idx]
        gids = [int(g) for g in gids]
        self._current_step_idx = step_idx
        key = lambda k: f'step{step_idx}_{k}'   # noqa: E731
        old_id = int(self._obs_ids[obs_obj_id])

        def _snap(stage):
            self._refresh()
            op = self.states['obj_pos'][0, old_id].clone()
            ep = self.states['eef_pos'][0].clone()
            d = float((op - ep).norm())
            log[key(f'dbg_{stage}_obj_pos')] = op.cpu().numpy()
            log[key(f'dbg_{stage}_eef_pos')] = ep.cpu().numpy()
            log[key(f'dbg_{stage}_dist')] = d
            print(f"  [dbg step{step_idx} {stage:>7}] obj={op.cpu().numpy().round(3).tolist()}  "
                  f"eef={ep.cpu().numpy().round(3).tolist()}  dist={d:.3f}")

        _snap('pre')
        if bool(sk.get("debug", False)):
            pr = self._get_pose_in_robot_frame()
            a = self._root_state.shape[1] - self.num_objs + old_id
            print(f"  [sticky dbg] old_id={old_id} root_idx={a} root_shape={tuple(self._root_state.shape)} num_objs={self.num_objs} "
                  f"obj_world={self.states['obj_pos'][0, old_id].cpu().numpy().round(3).tolist()} "
                  f"obj_root={self._root_state[0, a, :3].cpu().numpy().round(3).tolist()} "
                  f"obj_robot={pr['object']['pos'][0, old_id].cpu().numpy().round(3).tolist()} "
                  f"eef_robot={pr['eef']['pos'][0].cpu().numpy().round(3).tolist()}")
        n_retry = 0
        # ---- replay: execute the plan_check trajectories of this step ----
        rp = self._replay_step(step_idx, old_id, gids, log, key, _snap, pos_tol, rot_tol)
        if rp is not None:
            replay_carry = rp
        else:
            replay_carry = None
        while replay_carry is None:
            # 1. goalset from the CURRENT object pose (handles objects that moved
            #    since the search snapshot) + collision-aware IK
            self.update_cuRobo_world_collider_pose()
            self._refresh_step_goalset(old_id, gids)
            self._active_plan[step_idx] = (obs_obj_id, list(gids))
            t0 = time.time()
            ik_result = self.sample_plan_step_grasp_pose()
            computing_time_ref[0] += time.time() - t0
            if not bool(ik_result['grasp_success'].any()):
                log[key('plan_success')] = 0
                log[key('plan_failure')] = 'no_ik'
                log[key('attach_retry')] = n_retry
                return False
            # 2. reach the grasp pose (approach.pre: the pre-grasp pose), fingers untouched
            ik_success = ik_result['grasp_success']
            reach_poses = ik_result['grasp_poses']
            if self._approach["pre"]:
                ik_success = ik_success & ik_result['pre_grasp_success']
                reach_poses = ik_result['pre_grasp_poses']
                if not bool(ik_success.any()):
                    log[key('plan_success')] = 0
                    log[key('plan_failure')] = 'no_ik'
                    log[key('grasp_plan_failure')] = 'no pre-grasp IK'
                    log[key('attach_retry')] = n_retry
                    return False
            self.update_cuRobo_world_collider_pose()
            t0 = time.time()
            traj, success, poses, results = self.motion_gen_to_grasp_pose(reach_poses, mask=ik_success)
            computing_time_ref[0] += time.time() - t0
            log[key('grasp_plan_success')] = success
            if not bool(np.asarray(success).any()):
                log[key('plan_success')] = 0
                log[key('plan_failure')] = 'grasp_motion_fail'
                log[key('grasp_plan_failure')] = [None if r is None else r.status for r in results]
                log[key('attach_retry')] = n_retry
                return False
            self.follow_motion_trajs(traj, gripper_state=0)
            log[key('grasp_execute_error')] = self.get_end_effect_error(poses)
            if self._approach["pre"]:
                _snap('pregrasp')          # at the pre-grasp pose ('pre' = before the step)
                self.follow_cartesian_linear_motion(np.array([0.0, 0.0, self._approach["pre_offset"]]),
                                                    gripper_state=0, eef_frame=True)
            _snap('reach')
            # 3. check 2: did we arrive at a planned hand->object pose?
            dpos, drot, gid_exec = self._attach_pose_error(old_id, gids)
            ok = (dpos <= pos_tol) and (drot <= rot_tol)
            print(f"  [sticky step{step_idx}] attach check: dpos={dpos * 100:.1f}cm "
                  f"drot={np.rad2deg(drot):.1f}deg gid={gid_exec} -> {'OK' if ok else 'MISMATCH'}")
            log[key('attach_err_pos')] = float(dpos)
            log[key('attach_err_rot')] = float(np.rad2deg(drot))
            if ok:
                break
            n_retry += 1
            self._attach_stats['n_retry'] += 1
            if n_retry > max_retry or len(gids) <= 1:
                log[key('attach_ok')] = 0
                log[key('attach_retry')] = n_retry
                log[key('plan_success')] = 1
                log[key('execute_success')] = 0
                log[key('execute_failure')] = f'attach_pose_mismatch(dpos={dpos:.3f},drot={np.rad2deg(drot):.1f})'
                self._attach_stats['n_fail'] += 1
                return False
            gids = [g for g in gids if g != gid_exec]
            print(f"  [sticky step{step_idx}] retry {n_retry}/{max_retry} with {len(gids)} grasps "
                  f"(dropped gid {gid_exec})")
        log[key('attach_ok')] = 1
        log[key('attach_retry')] = n_retry

        # 4. pin the object to the hand (sim) + lift
        #    approach.post: vertical post-grasp lift (post_offset), the pose ② planned
        #    the carry from; otherwise the legacy retract_offset (skipped in replay,
        #    whose carry plan starts at the reach end).
        self._sticky_attach(old_id)
        _snap('attach')
        if self._approach["post"]:
            lift, lift_tag = self._approach["post_offset"], 'post'
        elif replay_carry is None:
            lift, lift_tag = float(self.cfg["solution"]["retract_offset"]), 'retract'
        else:
            lift, lift_tag = 0.0, None
        if lift > 0:
            self.follow_cartesian_linear_motion(np.array([0.0, 0.0, lift]), gripper_state=0, eef_frame=False)
            _snap(lift_tag)
        if replay_carry is not None:
            # the stored carry starts at ②'s (IK-estimated) configuration; the sim's
            # Cartesian moves (OSC) end in a slightly different posture. Small gap:
            # prepend a short joint-space bridge (linear interpolation) so the arm
            # does not jump onto the stored trajectory. Large gap (> carry_q_tol,
            # L-inf rad): re-plan the carry from the current state instead.
            self._refresh()
            q_now_t = self.states["q"][0:1, :7].clone().to(replay_carry.position.device)
            q_plan_t = replay_carry.position[0:1, :7]
            dq = float((q_now_t - q_plan_t).abs().max())
            log[key('replay_carry_dq')] = dq
            if dq > self._approach["carry_q_tol"]:
                print(f"  [replay step{step_idx}] carry start mismatch dq={dq:.3f} rad > "
                      f"{self._approach['carry_q_tol']:.2f} -> re-plan carry")
                self._stage_stats['n_replay_carry_replan'] += 1
                log[key('replay_carry_replan')] = 1
                replay_carry = None
                success = [True] * self.num_envs      # mask for motion_gen_to_free_space below
            elif dq > 1e-3:
                n_b = int(max(5, np.ceil(dq / 0.01)))   # ~0.01 rad per waypoint
                a = torch.linspace(0.0, 1.0, n_b + 1, device=q_now_t.device)[1:, None]
                bridge = q_now_t + a * (q_plan_t - q_now_t)
                z = torch.zeros_like(bridge)
                replay_carry = JointState(position=torch.cat([bridge, replay_carry.position]),
                                          velocity=torch.cat([z, replay_carry.velocity]),
                                          acceleration=torch.cat([z, replay_carry.acceleration]),
                                          jerk=torch.cat([z, replay_carry.jerk]),
                                          joint_names=self.robot_joint_names)
                print(f"  [replay step{step_idx}] carry start dq={dq:.3f} rad -> {n_b}-step joint bridge")
        if replay_carry is not None:
            # replay: no cuRobo attach / planning; fingers untouched.
            self.follow_motion_trajs(self._get_batch_joint_trajs([replay_carry]), gripper_state=0)
            _snap('carry')
            log[key('plan_success')] = 1
            log[key('execute_success')] = 1
            if release_after:
                self._sticky_release()
                self.open_gripper(num_steps=int(sk.get("release_settle_steps", 30)))
            return True

        # 5. cuRobo attach + carry to a free-space goal
        attach = self.cfg["solution"]["attach_goal_obj"]
        self.update_cuRobo_motion_gen_config(attach_goal_obj=attach, obs_obj_id=obs_obj_id)
        if self.cfg["solution"]["disable_grasp_obj_motion_gen"] and (not attach):
            self._enable_goal_obj_collision_checking(False, obs_obj_id=obs_obj_id)
        t0 = time.time()
        traj, success, poses, results = self.motion_gen_to_free_space(mask=success)
        computing_time_ref[0] += time.time() - t0
        self.update_cuRobo_motion_gen_config(attach_goal_obj=False, obs_obj_id=obs_obj_id)
        log[key('fetch_plan_success')] = success
        log[key('fetch_plan_failure')] = [None if r is None else r.status for r in results]
        if not bool(np.asarray(success).any()):
            log[key('plan_success')] = 0
            log[key('plan_failure')] = 'fetch_motion_fail'
            self._sticky_release()
            return False
        self.follow_motion_trajs(traj, gripper_state=0)
        log[key('fetch_execute_error')] = self.get_end_effect_error(poses)
        _snap('carry')
        log[key('plan_success')] = 1
        log[key('execute_success')] = 1

        # 6. intermediate object: drop it here and let it settle before the next step
        if release_after:
            self._sticky_release()
            self.open_gripper(num_steps=int(sk.get("release_settle_steps", 30)))
        return True

    _SEARCH_LOG_KEYS = ("self_col", "n_self_coll", 'backend', 'skipped', 'search_reason', 'target_exist', 'final_target_new',
                        'final_target_old', 'min_clear', 'bc_plan_exist', 'bc_plan_length',
                        'bc_plan_time', 'bc_sample_time', 'bc_ik_time', 'bc_infer_time',
                        'bc_infer_gpu_time', 'bc_infer_method_time', 'bc_pc_time', 'bc_search_time', 'bc_mplan_time',
                        'n_infer_calls', 'n_infer_rows', 'n_infer_batches',
                        'n_plan_check', 'n_plan_check_fail',
                        'verify_mode', 'verify_ok', 'n_replan', 'verify_time',
                        'expand_time', 'n_expand', 'n_rows', 'motion_plan_success',
                        'task_wall_time', 'target_ranked',
                        'g_min', 'kb_filter_fallback', 'plan_min_usable', 'n_grasp_prune',
                        'n_ik_fail_steps', 'n_retry', 'mp_ik_time', 'mp_graph_time', 'mp_opt_time',
                        'target_fail_reason', 'sticky', 'n_attach_retry', 'n_attach_fail',
                        'n_geom_checked', 'n_geom_filtered',
                        'replay', 'n_replay_steps', 'n_replay_fallback',
                        'approach', 'kb_stages', 'n_stage_drop', 'n_replay_carry_replan',
                        'premise_repair', 'n_premise_repair', 'n_repair_cells', 'n_repair_nofind',
                        'mp_repair_time', 'incremental_search', 'full_kb', 'search_n_pop', 'search_n_dropped',
                        'search_n_reopened')

    def _append_search_log(self, log):
        """Per-task search record -> runs/<exp>/search_log.jsonl (result.csv only
        keeps GORun's whitelisted keys; everything else lives in result.npy)."""
        exp_root = os.path.join(self.cfg.get("runs_root", "runs"), self.cfg.get("experiment_name", "default"))
        os.makedirs(exp_root, exist_ok=True)
        row = {"task_idx": int(self.get_task_idx())}
        for k in self._SEARCH_LOG_KEYS:
            if k in log:
                v = log[k]
                row[k] = v.item() if isinstance(v, np.generic) else v
        row["plan"] = [[int(o), len(g)] for o, g in (log.get('plan') or [])]
        row["step_failures"] = {k: str(v) for k, v in log.items()
                                if k.startswith("step") and k.endswith("_failure")}
        if 'verify_attempts' in log:
            row["verify_attempts"] = json.loads(log['verify_attempts'])
        if 'search_stats' in log:
            row["search_stats"] = json.loads(log['search_stats'])
        with open(os.path.join(exp_root, "search_log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")

    def _search_stats(self, lkb, expander, backend, gt):
        s = {"lazy": lkb.stats(), "expander": dict(expander.stats),
             "backend": {backend.name: backend.stats()}}
        if gt is not None and gt is not backend:
            s["backend"]["gt"] = gt.stats()
        return s

    # ======================================================================
    # solve
    # ======================================================================
    def solve(self):
        log = {}
        try:
            return self._solve(log)
        finally:
            try:
                log['sticky'] = int(self.sticky_on)
                log['n_attach_retry'] = int(self._attach_stats['n_retry'])
                log['n_attach_fail'] = int(self._attach_stats['n_fail'])
                log['n_geom_checked'] = int(self._geom_stats['n_checked'])
                log['n_geom_filtered'] = int(self._geom_stats['n_filtered'])
                log['replay'] = int(self.replay_on)
                rs = getattr(self, '_replay_stats', None) or {}
                log['n_replay_steps'] = int(rs.get('n_steps', 0))
                log['n_replay_fallback'] = int(rs.get('n_fallback', 0))
                ap = getattr(self, '_approach', {}) or {}
                log['approach'] = "+".join([s for s, on in (("pre", ap.get("pre")), ("post", ap.get("post"))) if on]) or "none"
                stg = (self.search_cfg.get("stages") or {})
                log['kb_stages'] = "+".join(f"{s}:{'ik' if (stg.get(s) or {}).get('ik') else ''}"
                                            f"{'label' if (stg.get(s) or {}).get('label') else ''}"
                                            for s in ("pre", "post") if (stg.get(s) or {}).get('ik') or (stg.get(s) or {}).get('label')) or "none"
                log['n_replay_carry_replan'] = int((getattr(self, '_stage_stats', None) or {}).get('n_replay_carry_replan', 0))
                self._append_search_log(log)
            except Exception as e:  # noqa: BLE001 - logging must never break a run
                print(f"[search] search_log.jsonl write failed: {type(e).__name__}: {e}")

    def _solve(self, log):
        self._solution_video = []
        self._video_frame = 0
        self._active_plan = None
        self._obs_grasp = None
        self._obs_ids = None
        self._current_step_idx = 0
        self._plan_success = False
        self._collision_enabled = {}
        self._lkb = None
        self._sticky = None
        self._attach_stats = {'n_retry': 0, 'n_fail': 0}
        self._geom_stats = {'n_checked': 0, 'n_filtered': 0}
        self._replay_trajs = None
        self._replay_stats = {'n_steps': 0, 'n_fallback': 0}
        self._stage_stats = {'n_replay_carry_replan': 0}
        sc = self.search_cfg
        tcfg = sc["target"]
        t_task0 = time.perf_counter()

        for _ in range(self._init_steps):
            self.env_physics_step()
            self.post_phy_step()
        rgb, _ = self.get_camera_image(rgb=True, seg=False)
        self.log_video(rgb)

        for k, v0 in (('target_exist', 0), ('bc_plan_exist', 0), ('motion_plan_success', 0),
                      ('bc_plan_length', 0), ('bc_plan_time', 0.0), ('n_replan', 0),
                      ('verify_time', 0.0), ('expand_time', 0.0), ('n_expand', 0), ('n_rows', 0),
                      ('skipped', 0), ('search_reason', ''), ('backend', str(sc["backend"]))):
            log[k] = v0

        # ---- 1. target cache ----
        target_only = bool(tcfg.get("target_only", False))
        target_old, has_marker = self._load_planner_target()
        if target_only:
            if has_marker and not bool(tcfg.get("overwrite", False)):
                print(f"[target] task {self.get_task_idx()} already has a planner target "
                      f"(obj_old={target_old}); skip (target.overwrite=False)")
                log['skipped'] = 1
                log['search_reason'] = 'has_target'
                return image_to_video(self._solution_video), log
        elif bool(tcfg.get("require_marker", True)) and not has_marker:
            print(f"[target] task {self.get_task_idx()}: no planner_chosen target in "
                  f"{self._scene_task_config_path()} -> skipped (run target_only first)")
            log['skipped'] = 1
            log['search_reason'] = 'no_target'
            return image_to_video(self._solution_video), log

        # ---- 2. scene snapshot + backends ----
        self._capture_task_snapshot()
        K = int(len(self._obs_ids))
        backend, gt = self._get_backends()
        if not bool(sc.get("compute_gt_labels", True)) and backend is not gt:
            gt = None
        world, world_info = self._get_pykin_world_config(add_collider=False)
        ctx = {'K': K, 'pc_cam': self._pc_cam, 'world': world[0], 'world_info': world_info[0],
               'task_idx': int(self.get_task_idx()),
               'dump_dir': os.path.join(self.cfg.get("runs_root", "runs"), self.cfg.get("experiment_name", "default"), "lazy")}
        if backend.name == "grn":
            _, cinfo = self._get_pykin_world_config(add_collider=True)
            ctx['world_collider_info'] = cinfo[0]
        if gt is not None:
            gt.begin_task(ctx)
        if backend is not gt:
            backend.begin_task(ctx)
        expander = SimExpander(self, backend, gt, self._obs_ids, log=print, stages=sc.get("stages"))
        kf = sc.get("kb_filter", {}) or {}
        g_min = 1
        if bool(kf.get("enable", False)):
            n_sample = int(sc["sampling"]["max_grasp_pose_per_object"])
            g_min = int(np.clip(np.ceil(float(kf.get("frac", 0.05)) * n_sample), 1, int(kf.get("g_max", 2))))
        log['g_min'] = int(g_min)
        lkb = LazyKB(expander, K, build_grasp_kb=self.build_grasp_kb,
                     use_full_obs=bool(self.cfg["solution"].get("use_full_obs", True)), log=print,
                     g_min=g_min, self_col=str(sc.get("self_col", "ignore")))
        self._lkb = lkb
        log['self_col'] = lkb.self_col
        old_to_new = {int(old): new for new, old in enumerate(self._obs_ids)}

        def _finish(final_target, plan, reason):
            log['search_reason'] = reason
            log['expand_time'] = float(lkb.t_expand)
            log['n_expand'] = int(len(lkb.order))
            log['n_rows'] = int(lkb.G)
            log['n_self_coll'] = lkb.n_self_coll()    # rows predicted to collide with their own target
            log['search_stats'] = json.dumps(self._search_stats(lkb, expander, backend, gt))
            # ---- result.csv timing breakdown ----
            #   bc_sample_time    grasp sampling (annotation -> robot frame)
            #   bc_ik_time        expansion IK (cuRobo, empty world)
            #   bc_infer_time     full method cost: input preparation (robot pc,
            #                     mc world, scene graph) + inference; RPC wait excluded
            #   bc_infer_gpu_time core computation only (GPU forward for grn/vorm,
            #                     FCL query for gt/fcl)
            #   bc_search_time    backward chaining (expansion time excluded)
            #   bc_mplan_time     plan_check (verify) cuRobo IK + motion planning
            #   bc_plan_time      sample + ik + infer_gpu + search + mplan
            es, bs = expander.stats, backend.stats()
            log['bc_sample_time'] = float(es['t_sample'])
            log['bc_ik_time'] = float(es['t_ik'])
            log['bc_infer_time'] = float(es['t_pc'] + bs['t_infer'])
            log['bc_infer_gpu_time'] = float(bs['t_core'])
            # 2026-11-20: split bc_infer_time = bc_pc_time + bc_infer_method_time.
            #   bc_infer_method_time  backend t_total = paper-eval basis (eval.py / test_fast.py):
            #                         fcl = MC world + FK + FCL, vorm = server encode+collate+forward,
            #                         grn = graph + forward, occ2d = projection + lookup. No file/RPC IO.
            #   bc_pc_time            robot point-cloud generation (pykin FK + mesh sampling), vorm only;
            #                         the paper eval read pre-generated pc_robot and never timed it.
            log['bc_infer_method_time'] = float(bs['t_infer'])
            log['bc_pc_time'] = float(es['t_pc'])
            log['bc_search_time'] = float(log.get('bc_search_time', 0.0))
            log['bc_mplan_time'] = float(log.get('verify_time', 0.0))
            log['bc_plan_time'] = (log['bc_sample_time'] + log['bc_ik_time'] + log['bc_infer_gpu_time']
                                   + log['bc_search_time'] + log['bc_mplan_time'])
            log['n_infer_calls'] = int(bs['n_calls'])        # backend calls (one per expansion batch)
            log['n_infer_rows'] = int(bs['n_rows'])          # grasp rows scored
            log['n_infer_batches'] = int(bs['n_batches'])    # GPU forward passes (grn/vorm) / FCL queries (gt/fcl)
            log['n_stage_drop'] = int(sum((es.get('n_stage_drop') or {}).values()))   # rows dropped by pre/post IK
            log.setdefault('n_plan_check_fail', 0)
            if final_target is not None:
                self._dump_kb_and_graph(lkb.snapshot(), int(final_target),
                                        self._min_clear_of(lkb.peek(final_target)), plan, log)
            self._dump_lazy_h5(lkb, plan, final_target, extra={"reason": reason})
            if backend is not gt:
                backend.end_task()
            if gt is not None:
                gt.end_task()

        # ---- 3a. target_only: select + cache, no execution ----
        if target_only:
            chosen, mc, plan = self._select_target(lkb, log)
            if chosen is None:
                _finish(None, None, log.get('target_fail_reason', 'no_candidate'))
                return image_to_video(self._solution_video), log
            target_old = int(self._obs_ids[chosen])
            self._save_planner_target(target_old, self._lookup_obj_label(target_old))
            log['target_exist'] = 1
            log['bc_plan_exist'] = int(plan is not None)
            log['bc_plan_length'] = 0 if plan is None else len(plan)
            log['final_target_new'] = int(chosen)
            log['final_target_old'] = target_old
            _finish(chosen, plan, 'target_selected' if plan is not None else 'target_selected_bc_failed')
            return image_to_video(self._solution_video), log

        # ---- 3b. normal run: cached target ----
        if target_old not in old_to_new:
            print(f"[search] cached target old_id={target_old} not visible / not a candidate "
                  f"(obs_ids={self._obs_ids.tolist()}) -> soft-fail (target_exist=0)")
            _finish(None, None, 'target_not_visible')
            return image_to_video(self._solution_video), log
        final_target = old_to_new[target_old]
        log['target_exist'] = 1
        log['final_target_new'] = int(final_target)
        log['final_target_old'] = int(target_old)
        print(f"[search] cached target obj_old={target_old} -> new_id={final_target}; backend={backend.name}")

        # full_kb (2026-11-27, "original LOBS"): complete KB before the search -- every
        # candidate column expanded up front, full_kb_chunk columns per backend call.
        log['full_kb'] = int(bool(sc.get("full_kb", False)))
        if log['full_kb']:
            chunk = max(1, int(sc.get("full_kb_chunk", 4) or K))
            t_fk = time.perf_counter()
            for i in range(0, K, chunk):
                lkb.expand_many(range(i, min(K, i + chunk)))
            print(f"[search] full_kb: expanded all {K} columns ({lkb.G} rows, {len(lkb.order)} entries) "
                  f"in {time.perf_counter() - t_fk:.1f}s")

        self._obs_grasp = lkb.grasp
        plan, verified, reason = self._plan_lazy_verified(lkb, final_target, log, t_task0)
        min_clear = self._min_clear_of(lkb.peek(final_target))
        log['min_clear'] = -1 if min_clear is None else int(min_clear)
        if plan is None:
            _finish(final_target, None, reason or 'bc_failed')
            return image_to_video(self._solution_video), log

        log['bc_plan_exist'] = 1
        log['bc_plan_length'] = len(plan)
        log['plan'] = plan
        print(f"[search] final_target=obj{final_target} (min_clear={min_clear}) plan "
              f"({len(plan)} steps, verified={verified}): {plan}")

        # ---- 4. stash for GORun's executor (LazyKB rows == obstruction h5) ----
        self._active_plan = plan
        self._obs_grasp = np.array(lkb.grasp, copy=True)   # per-step re-transform writes into it
        self._obs_src = np.asarray(lkb.src)
        self._obs_target = np.asarray(lkb.target)
        self._obs_collision = np.asarray(lkb.label if lkb.has_label else lkb.collision)
        self._obs_qpos = np.asarray(lkb.qpos[:, :7])
        self.gym.refresh_actor_root_state_tensor(self.sim)
        task_cams = list(self.task_camera_init_state[0][self._task_idx])
        cam_poses = [np.asarray(p, dtype=np.float64).reshape(-1) for p in task_cams]
        cam_poses.append(np.array([-2.0, 0.0, 2.5, 0.0, 0.0, 0.5], dtype=np.float64))
        self._plan_snapshot = {
            'robot': self._robot_base_state.detach().cpu().numpy().copy(),
            'qpos': self._q[:, :7].detach().cpu().numpy().copy(),
            'table': self._table_base_state.detach().cpu().numpy().copy(),
            'scene': self._scene_base_state.detach().cpu().numpy().copy(),
            'object': self._obj_state.detach().cpu().numpy().copy(),
            'cams': cam_poses,
        }
        self.set_target_color()
        _finish(final_target, plan, reason or ('verified' if verified else 'unverified'))

        # search_only (2026-11-18): KB + search (+ plan_check if verify.mode != off) only;
        # no kb_vis, no execution. Used to label every task's min_clear cheaply.
        if bool(self.search_cfg.get("search_only", False)):
            log['task_wall_time'] = float(time.perf_counter() - t_task0)
            print(f"[search] search_only: skipping execution (min_clear={min_clear}, plan={plan})")
            self.set_default_color()
            return image_to_video(self._solution_video), log

        # Plan visualization (== GORun): kb_vis/t<idx>.png from the LazyKB rows.
        if bool(self.cfg["solution"].get("kb_plan_vis", {}).get("enable", True)):
            try:
                self.kb_plan_vis_debug(plan, final_target, env_idx=0)
            except Exception as e:  # noqa: BLE001 - visualization must never break a run
                print(f"[planner] kb_plan_vis dump failed: {type(e).__name__}: {e}")

        # ---- 5. execute (GORun loop) ----
        computing_time_ref = [0.0]
        self.update_cuRobo_world_collider_pose()
        for step_idx, (obj_id, _) in enumerate(self._active_plan):
            is_final = (step_idx == len(self._active_plan) - 1)
            print(f"\n[step {step_idx}/{len(self._active_plan) - 1}] obj={obj_id} release_after={not is_final}")
            ok_step = self._execute_plan_step(step_idx, log, release_after=not is_final,
                                              computing_time_ref=computing_time_ref)
            if not ok_step:
                print(f"[step {step_idx}] FAILED - aborting plan")
                break
        else:
            log['motion_plan_success'] = 1
            self._plan_success = True

        log['traj_length'] = self._traj_length.cpu().numpy()
        log['computing_time'] = [computing_time_ref[0] / self.num_envs for _ in range(self.num_envs)]
        log['task_wall_time'] = float(time.perf_counter() - t_task0)
        self.repeat()
        log['end_finger_obj_contact'] = self.finger_goal_obj_contact()
        print("Eval Phase End")
        self.set_default_color()
        return image_to_video(self._solution_video), log
