"""Obstruction-prediction backends for the lazy in-sim search.

Every backend scores a batch of grasp rows against the CURRENT scene and
returns a per-row, per-column obstruction probability (n, K+1): columns
0..K-1 are the task's visible candidate objects (KB new ids, same order as
`obs_ids`), column K is the static scene aggregate. This is exactly the layout
of the obstruction h5 `collision` matrix the offline pipeline produced, so the
KB builder (`FetchMeshCuroboGORun.build_grasp_kb`) is reused unchanged.

    gt   : pykin FCL against the true object / scene meshes (= GO's GT labels)
    fcl  : marching-cubes meshes of the camera point cloud + URDF robot
           (= root eval.py --method fcl --robot_geom urdf)
    grn  : Geometric Reasoning Network on object bounding boxes
           (= root eval.py --method grn; GRN_models/GRN_panda.pt)
    vorm : VORM point-cloud model, served by vorm_server_mj.py in the `vorm`
           conda env over the file RPC of utils/sim_rpc.py

Per task the task calls `begin_task(ctx)` with
    ctx = {'K', 'pc_cam': {'xyz','id'(new ids)}, 'world': pykin CollisionManager
           (true meshes), 'world_info', 'world_collider_info', 'task_idx'}
and then `predict(rows)` for each expansion batch, rows =
    {'qpos' (n,9), 'grasp' (n,7), 'target' (n,), 'pc_robot' list|None}.
"""
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 5)))


def resolve_repo_path(p):
    """Relative paths in the yaml are relative to the FetchBench repo root."""
    p = os.path.expanduser(str(p))
    return p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)


class ObstructionBackend:
    name = "base"
    needs_robot_pc = False

    def __init__(self, task, cfg):
        self.task = task
        self.cfg = cfg or {}
        self.threshold = float(self.cfg.get("threshold", 0.5))
        self.ctx = None
        # t_total: full method cost (input preparation + inference; for vorm the
        #          RPC wait is excluded). t_core: core computation only — GPU
        #          forward (synchronize-wrapped) for grn/vorm, the FCL query for
        #          gt/fcl (world building excluded).
        self.t_total = 0.0
        self.t_core = 0.0
        self.n_rows = 0
        self.n_calls = 0      # predict() calls (one per expansion batch of objects)
        self.n_batches = 0    # core computations: GPU forward passes (grn/vorm) or FCL queries (gt/fcl)

    def begin_task(self, ctx):
        """Per-task reset: the backend object lives for the whole scene run,
        so every counter/timer is per task (result.csv rows are per task)."""
        self.ctx = ctx
        self.t_total = 0.0
        self.t_core = 0.0
        self.n_rows = 0
        self.n_calls = 0
        self.n_batches = 0
        self.t_wait = 0.0

    def end_task(self):
        pass

    def close(self):
        pass

    def predict(self, rows):
        t0 = time.perf_counter()
        out = self._predict(rows)
        self.t_total += time.perf_counter() - t0
        self.n_rows += int(len(rows["qpos"]))
        self.n_calls += 1
        return np.asarray(out, np.float32)

    def _predict(self, rows):
        raise NotImplementedError

    def stats(self):
        return {"t_infer": float(self.t_total), "t_core": float(self.t_core),
                "n_rows": int(self.n_rows), "n_calls": int(self.n_calls),
                "n_batches": int(self.n_batches)}


# --------------------------------------------------------------------------
# pykin FCL helpers (shared by gt / fcl)
# --------------------------------------------------------------------------
def _fcl_rows(task, world, name_to_col, rows, W, link_filter=None):
    """Robot (task.pykin_robot_collision at each row's qpos) vs `world`.
    Returns (mask (n, W), seconds spent inside the FCL queries)."""
    n = len(rows["qpos"])
    out = np.zeros((n, W), np.float32)
    t_fcl = 0.0
    for i in range(n):
        task._update_pykin_robot_state(np.asarray(rows["qpos"][i], np.float32)[:7])
        t0 = time.perf_counter()
        hit, names = task.pykin_robot_collision.in_collision_other(world, return_names=True)
        t_fcl += time.perf_counter() - t0
        if not hit:
            continue
        for link, wname in names:
            if link_filter is not None and link not in link_filter:
                continue
            col = name_to_col.get(wname)
            if col is not None and 0 <= col < W:
                out[i, col] = 1.0
    return out, t_fcl


class GTBackend(ObstructionBackend):
    """Ground truth: true meshes at their current poses (GO's collision_check:
    only wrist/gripper link contacts count, like the h5 `collision`)."""
    name = "gt"

    def begin_task(self, ctx):
        super().begin_task(ctx)
        self.world = ctx["world"]
        self.name_to_col = {k: int(v["new_id"]) for k, v in ctx["world_info"].items()}

    def _predict(self, rows):
        out, t_fcl = _fcl_rows(self.task, self.world, self.name_to_col, rows,
                               self.ctx["K"] + 1, link_filter=self.task.collision_mask_links)
        self.t_core += t_fcl
        self.n_batches += int(len(rows["qpos"]))      # one FCL query per row
        return out


class FCLBackend(ObstructionBackend):
    """Marching cubes over the camera point cloud (one mesh per seg id) +
    URDF robot; mirrors root eval.py build_fcl_arrays(robot_geom='urdf')."""
    name = "fcl"

    def __init__(self, task, cfg):
        super().__init__(task, cfg)
        self.pitch = float(self.cfg.get("pitch", 0.01))
        self.t_build = 0.0

    def begin_task(self, ctx):
        super().begin_task(ctx)
        import trimesh
        from pykin.collision.collision_manager import CollisionManager
        from pykin.kinematics.transform import Transform
        t0 = time.perf_counter()
        pc = ctx["pc_cam"]
        xyz = np.asarray(pc["xyz"], np.float32)
        pid = np.asarray(pc["id"], np.int32).reshape(-1)
        self.world = CollisionManager()
        self.name_to_col = {}
        h_mat = Transform().h_mat
        for obj_id in np.unique(pid):
            obj_id = int(obj_id)
            pts = xyz[pid == obj_id]
            if pts.shape[0] < 4:
                continue
            try:
                mesh = trimesh.voxel.ops.points_to_marching_cubes(
                    trimesh.PointCloud(pts).vertices, pitch=self.pitch)
                self.world.add_object(name=str(obj_id), gtype="mesh", gparam=mesh, h_mat=h_mat)
                self.name_to_col[str(obj_id)] = obj_id
            except Exception as exc:  # noqa: BLE001
                print(f"[fcl] marching cubes failed for id={obj_id}: {exc}")
        dt = time.perf_counter() - t0
        self.t_build += dt
        self.t_total += dt                    # world building is part of the method cost

    def _predict(self, rows):
        out, t_fcl = _fcl_rows(self.task, self.world, self.name_to_col, rows, self.ctx["K"] + 1)
        self.t_core += t_fcl
        self.n_batches += int(len(rows["qpos"]))
        return out

    def stats(self):
        s = super().stats()
        s["t_build"] = float(self.t_build)
        return s


# --------------------------------------------------------------------------
# GRN
# --------------------------------------------------------------------------
class GRNBackend(ObstructionBackend):
    """Geometric Reasoning Network (third_party/geometric_reasoning_networks).
    Scene graph built like FetchMeshCuroboGO.make_grn_data (yaw-only bounding
    boxes of the candidate objects + scene collider boxes); prediction mapped
    like root eval.py build_grn_arrays (grasp type -> go_preds edge column)."""
    name = "grn"

    def __init__(self, task, cfg):
        super().__init__(task, cfg)
        import torch
        grn_dir = resolve_repo_path(self.cfg.get("grn_path", "third_party/geometric_reasoning_networks"))
        model_path = resolve_repo_path(self.cfg.get("model_path", "third_party/geometric_reasoning_networks/GRN_models/GRN_panda.pt"))
        if grn_dir not in sys.path:
            sys.path.insert(0, grn_dir)
        from Network import GRN  # noqa: E402 (GRN repo module)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = GRN(device=self.device).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        self.torch = torch
        print(f"[grn] loaded {model_path} on {self.device}")

    @staticmethod
    def _yaw_only_box(mesh):
        import trimesh
        vertices = np.asarray(mesh.vertices)
        transform_2d, extent_xy = trimesh.bounds.oriented_bounds_2D(vertices[:, :2])
        transform_2d_inv = np.linalg.inv(transform_2d)
        z_min, z_max = vertices[:, 2].min(), vertices[:, 2].max()
        extents = np.array([extent_xy[0], extent_xy[1], z_max - z_min])
        transform = np.eye(4)
        transform[:2, :2] = transform_2d_inv[:2, :2]
        transform[:2, 3] = transform_2d_inv[:2, 2]
        transform[2, 3] = (z_min + z_max) * 0.5
        return extents, transform

    @staticmethod
    def _grasp_type(target_xyzth, grasp_wxyz):
        import trimesh.transformations as tr
        from isaacgymenvs.tasks.fetch.fetch_mesh_curobo_go import GraspType
        yaw = float(target_xyzth[3])
        qw, qx, qy, qz = [float(v) for v in grasp_wxyz[3:7]]
        R_obj = tr.rotation_matrix(yaw, [0, 0, 1])[:3, :3]
        R_grasp = tr.quaternion_matrix([qw, qx, qy, qz])[:3, :3]
        approach_obj = R_obj.T @ R_grasp[:, 2]
        cands = [(GraspType.directions[gt], gt) for gt in
                 [GraspType.TOP, GraspType.BOTTOM, GraspType.FRONT,
                  GraspType.REAR, GraspType.RIGHT, GraspType.LEFT]]
        return max(cands, key=lambda d: np.dot(approach_obj, d[0]))[1]

    def begin_task(self, ctx):
        super().begin_task(ctx)
        t_begin = time.perf_counter()
        import trimesh
        from torch_geometric.data import Data
        import isaacgymenvs.tasks.fetch.utils.grn_utils as grn_utils
        torch = self.torch
        info = ctx["world_collider_info"]      # objects first, then scene colliders
        features, poses, masks = [], [], []
        self.grn_to_col = []
        self.col_to_grn = {}
        for grn_id, (k, v) in enumerate(info.items()):
            if v["category"] == "object":
                mesh = v["gparam"].copy()
                mesh.apply_transform(v["transform"])
                ext, T = self._yaw_only_box(mesh)
                masks.append(True)
            else:
                ext, T = np.asarray(v["gparam"], float), np.asarray(v["transform"], float)
                masks.append(False)
            l, w, h = ext
            x, y, z = T[0, 3], T[1, 3], T[2, 3]
            th = np.arctan2(T[1, 0], T[0, 0])
            features.append([l, w, h, x, y, z, th])
            poses.append([x, y, z, th])
            col = int(v["new_id"])
            self.grn_to_col.append(col)
            if v["category"] == "object":
                self.col_to_grn[col] = grn_id
        edge_index, edge_attr, blocking = [], [], []
        for trg in range(len(features)):
            if not masks[trg]:
                continue
            for src in range(len(features)):
                if src == trg:
                    continue
                if grn_utils.is_neighbor(features[trg][:3], features[src][:3], poses[trg], poses[src]):
                    edge_index.append([src, trg]); edge_attr.append([1.0, 0.0]); blocking.append(True)
            edge_index.append([trg, trg]); edge_attr.append([0.0, 1.0]); blocking.append(False)
        self.num_movables = int(sum(masks))
        data = Data(
            x=torch.tensor(features, dtype=torch.float32),
            pos=torch.tensor(poses, dtype=torch.float32),
            mask=torch.tensor(masks, dtype=torch.bool),
            frame_id=torch.full((len(features),), -1, dtype=torch.int64),
            base_mask=torch.zeros(len(features), dtype=torch.bool),
            scene=torch.tensor([int(ctx.get("task_idx", 0))], dtype=torch.int64),
            edge_index=torch.tensor(edge_index, dtype=torch.int64).t().contiguous(),   # 2026-11-28: was .reshape(2, -1) = scrambled (src, trg) pairs
            edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
            blocking_mask=torch.tensor(blocking, dtype=torch.bool),
            IK_labels=torch.zeros((len(features), 5)), F_labels=torch.zeros((len(features), 6)),
            GO_labels=torch.zeros((len(edge_attr), 5)))
        self.poses = np.asarray(poses, np.float64)
        batch = data.to(self.device)
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            f_preds, _, go_preds = self.model(batch, "test")
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.t_scene = time.perf_counter() - t0       # GPU forward (whole scene graph, once per task)
        self.t_core += self.t_scene
        self.n_batches += 1                            # one forward per task; rows are table lookups
        self.t_total += time.perf_counter() - t_begin  # graph building + forward
        self.edge_index = batch.edge_index.cpu().numpy()
        self.blocking = batch.blocking_mask.cpu().numpy()
        self.go_preds = go_preds.detach().cpu().numpy()      # (num_edges, 5)
        self.f_preds = f_preds.detach().cpu().numpy()

    def _predict(self, rows):
        n = len(rows["qpos"])
        W = self.ctx["K"] + 1
        out = np.zeros((n, W), np.float32)
        for i in range(n):
            col = int(rows["target"][i])
            tgt = self.col_to_grn.get(col)
            if tgt is None:
                continue
            gtype = int(self._grasp_type(self.poses[tgt], rows["grasp"][i]))
            if gtype >= self.go_preds.shape[1]:
                continue                                      # bottom grasps: no GO prediction
            m = (self.edge_index[1] == tgt) & self.blocking
            for src, p in zip(self.edge_index[0, m], self.go_preds[m, gtype]):
                c = self.grn_to_col[int(src)]
                if c < self.num_movables:
                    out[i, c] = p
                else:
                    out[i, W - 1] = max(out[i, W - 1], p)
        return out


# --------------------------------------------------------------------------
# VORM over file RPC (server: vorm_pipeline/vorm_pipeline/vorm_server_mj.py)
# --------------------------------------------------------------------------
class VORMBackend(ObstructionBackend):
    name = "vorm"
    needs_robot_pc = True

    def __init__(self, task, cfg):
        super().__init__(task, cfg)
        from .sim_rpc import RpcClient
        inf = dict(self.cfg.get("inference", {}) or {})
        self.threshold = float(inf.get("threshold", self.threshold))
        for k in ("config_path", "checkpoint"):
            if inf.get(k):
                inf[k] = resolve_repo_path(inf[k])
        inf.setdefault("vorm_dir", resolve_repo_path(self.cfg.get("vorm_dir", "third_party/VORM")))
        self.inference_cfg = inf
        rpc_dir = str(self.cfg.get("rpc_dir", "/tmp/vorm_rpc"))
        self.client = RpcClient(rpc_dir, resp_timeout=float(self.cfg.get("resp_timeout", 600.0)),
                                fresh=False)
        self.tag = "%d_%d" % (os.getpid(), int(time.time()))
        resp = self.client.call("init", inference=inf)
        print(f"[vorm] server ready: {resp.get('info')}")
        self.t_wait = 0.0

    def begin_task(self, ctx):
        super().begin_task(ctx)
        pc = ctx["pc_cam"]
        name = "scene_%s_t%d.npz" % (self.tag, int(ctx.get("task_idx", 0)))
        path = self.client.payload_path(name)
        np.savez(path, xyz=np.asarray(pc["xyz"], np.float32),
                 id=np.asarray(pc["id"], np.int32).reshape(-1))
        resp = self.client.call("set_scene", scene=self.client.rel(path))
        self.scene_ids = [int(v) for v in resp.get("obs_ids", [])]
        self._req = 0
        # server-side scene encoding (synchronize-wrapped forward): method cost
        self.t_core += float(resp.get("t_encode", 0.0))
        self.t_total += float(resp.get("t_encode", 0.0))
        self.n_batches += 1

    def _predict(self, rows):
        pcs = rows.get("pc_robot")
        n = len(rows["qpos"])
        W = self.ctx["K"] + 1
        if pcs is None or any(p is None for p in pcs):
            raise RuntimeError("[vorm] rows without pc_robot (expander must set needs_robot_pc)")
        counts = np.asarray([len(p) for p in pcs], np.int64)
        offsets = np.concatenate([[0], np.cumsum(counts)])
        xyz = (np.concatenate([np.asarray(p, np.float32).reshape(-1, 3) for p in pcs])
               if n else np.zeros((0, 3), np.float32))
        name = "robot_%s_t%d_%d.npz" % (self.tag, int(self.ctx.get("task_idx", 0)), self._req)
        self._req += 1
        path = self.client.payload_path(name)
        np.savez(path, xyz=xyz, offsets=offsets.astype(np.int64))
        t0 = time.perf_counter()
        resp = self.client.call("infer", robot=self.client.rel(path))
        t_rpc = time.perf_counter() - t0
        # t_total excludes the RPC transport/wait: only what the server spent
        # (input building + forward) counts; t_core = the forward passes alone.
        t_server = float(resp.get("t_server", resp.get("t_infer", 0.0)))
        self.t_wait += t_rpc - t_server
        self.t_core += float(resp.get("t_infer", 0.0))
        self.n_batches += int(resp.get("n_batches", 0))   # forward passes of <= batch_size rows
        self._t_server_last = t_server
        res = np.load(self.client.abs(resp["result"]))
        prob = np.asarray(res["prob"], np.float32)              # (n, len(ids))
        ids = [int(v) for v in np.asarray(res["ids"]).reshape(-1)]
        out = np.zeros((n, W), np.float32)
        for j, sid in enumerate(ids):
            if 0 <= sid < W:
                out[:, sid] = prob[:, j]
        try:
            os.remove(path)
            os.remove(self.client.abs(resp["result"]))
        except OSError:
            pass
        return out

    def predict(self, rows):
        # Override the wall-clock accounting: t_total = server-side time only.
        out = self._predict(rows)
        self.t_total += float(self._t_server_last)
        self.n_rows += int(len(rows["qpos"]))
        self.n_calls += 1
        return np.asarray(out, np.float32)

    def stats(self):
        s = super().stats()
        s["t_rpc_wait"] = float(self.t_wait)
        return s

    def close(self):
        pass   # the server outlives sim processes; the shell closes it


class Occ2DBackend(ObstructionBackend):
    """GT 2D occlusion (2026-11-16): object j obstructs target o iff j hides o in
    the data camera(s) (amodal mask = true mesh projected, visible mask = seg
    buffer; see task.occlusion_data). Object-level: every grasp row of o gets
    the same blockers. prob = hidden-area ratio, collision = ratio > threshold
    (= cfg.min_ratio). Scene column: cfg.scene_mode
        'fcl' -> the robot-at-grasp vs fixed-scene GT label (what every 3D
                 backend uses; needs rows['label_gt'] from the expander, else
                 computed here with pykin FCL)
        'seg' -> occlusion of o by scene pixels, like the movables."""
    name = "occ2d"

    def __init__(self, task, cfg):
        super().__init__(task, cfg)
        self.min_ratio = float(self.cfg.get("min_ratio", 0.01))
        self.threshold = self.min_ratio
        self.scene_mode = str(self.cfg.get("scene_mode", "fcl")).lower()
        assert self.scene_mode in ("fcl", "seg"), self.scene_mode
        self.cams = self.cfg.get("cams", "all")
        self.combine = str(self.cfg.get("combine", "max"))
        self.dump = bool(self.cfg.get("dump_masks", False))
        self.edge_erode = int(self.cfg.get("edge_erode", 0))
        self.data = None

    def begin_task(self, ctx):
        super().begin_task(ctx)
        self.K = int(ctx["K"])
        self.world = ctx["world"]
        self.name_to_col = {k: int(v["new_id"]) for k, v in ctx["world_info"].items()}
        t0 = time.perf_counter()
        self.data = self.task.occlusion_data(ctx["world_info"], cams=self.cams, combine=self.combine,
                                             dump_dir=(ctx.get("dump_dir") if self.dump else None),
                                             edge_erode=self.edge_erode)
        dt = time.perf_counter() - t0
        self.t_core += dt
        self.t_total += dt          # 2026-11-20: projection is method cost too (was missing from t_total)
        self.n_batches += 1
        self.ratio = np.asarray(self.data["ratio"], np.float32)       # (K, K+1)

    def _predict(self, rows):
        tgt = np.asarray(rows["target"], np.int64)
        n = len(tgt); K = self.K; W = K + 1
        out = self.ratio[tgt].copy()                                    # (n, W) ratios
        if self.scene_mode == "fcl":
            lab = rows.get("label_gt")
            if lab is not None:
                out[:, K] = np.asarray(lab, np.float32)[:, K]
            else:
                m, _ = _fcl_rows(self.task, self.world, self.name_to_col, rows, W,
                                 link_filter=self.task.collision_mask_links)
                out[:, K] = m[:, K]
        out[np.arange(n), tgt] = 0.0
        return out

    def stats(self):
        d = super().stats()
        if self.data is not None:
            d.update({"occ2d_self_check_min": float(np.min(self.data["self_check"])) if len(self.data["self_check"]) else 1.0,
                      "occ2d_t": float(self.data["t"])})
        return d


BACKENDS = {"gt": GTBackend, "fcl": FCLBackend, "grn": GRNBackend, "vorm": VORMBackend, "occ2d": Occ2DBackend}


def make_backend(name, task, cfg):
    name = str(name).lower()
    if name not in BACKENDS:
        raise ValueError(f"unknown backend '{name}' (expected one of {sorted(BACKENDS)})")
    return BACKENDS[name](task, cfg.get(name, {}) if cfg else {})
