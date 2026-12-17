"""SimExpander: per-object expansion inside the Isaac Gym sim.

For every KB column the LazyKB asks for, this reproduces ONLINE what the
offline GO pipeline (fetch_mesh_curobo_go.py) did for all objects at once:

    annotated grasps of that object (uniform sample, fixed seed)
      -> empty-world cuRobo IK (self-collision only, like GO)
      -> [robot point cloud at the IK pose, when the backend needs it]
      -> GT collision labels (pykin FCL, true meshes) [optional]
      -> backend obstruction prediction (gt / fcl / grn / vorm)

The task object provides the sim-specific primitives:
    task.sample_object_grasps(old_id) -> (grasp (n,7) wxyz robot frame, src (n,))
    task.solve_ik_free(grasp)         -> (success (n,) bool, qpos (n,9))
    task.robot_pc(qpos9)              -> (m,3) float32
    task.offset_poses(grasp, stage)   -> (n,7) pre-/post-grasp poses (stages below)
All rows of one expand() call go through the backend in ONE batch.

Pre/post-grasp stages (2026-11-15, search.stages in the yaml):
    pre  = grasp pose shifted back along the approach axis (hand z)
    post = grasp pose lifted along world z (the retract position)
  stages[stage]['ik']    -> the grasp row is kept only if the empty-world IK
                            also solves at that stage pose
  stages[stage]['label'] -> the backend (and GT) also score the robot at that
                            stage configuration; the row's prob is the max and
                            its collision / label the OR over the scored poses.
                            With ik=False the stage IK is still solved for the
                            label, but a failure does not drop the row (the
                            row then just carries no extra label).
  Per-row extras (qpos_<stage>, ok_<stage>, collision_<stage>, prob_<stage>,
  label_<stage>) are handed to the LazyKB for the h5 dump.
"""
import time

import numpy as np

STAGES = ("pre", "post")


class SimExpander:
    def __init__(self, task, backend, gt_backend, obs_ids, log=print, stages=None):
        self.task = task
        self.backend = backend
        self.gt = gt_backend               # None -> no GT labels
        self.obs_ids = [int(o) for o in obs_ids]
        self.log = log
        self.stages = {}
        for s in STAGES:
            c = (stages or {}).get(s) or {}
            ik, lab = bool(c.get("ik", False)), bool(c.get("label", False))
            if ik or lab:
                self.stages[s] = {"ik": ik, "label": lab}
        self.stats = {"t_sample": 0.0, "t_ik": 0.0, "t_pc": 0.0, "t_gt": 0.0, "t_infer": 0.0,
                      "n_sampled": 0, "n_ik": 0, "n_objects": 0,
                      "n_stage_ik_fail": {s: 0 for s in self.stages},
                      "n_stage_drop": {s: 0 for s in self.stages},
                      "n_stage_rows": {s: 0 for s in self.stages}}

    # ------------------------------------------------------------------ stages
    def _stage_ik(self, stage, grasp):
        """Empty-world IK at the stage pose of every grasp. (ok (n,), qpos (n,9))."""
        t = self.stats
        poses = self.task.offset_poses(grasp, stage)
        t0 = time.perf_counter()
        ok, q = self.task.solve_ik_free(poses)
        t["t_ik"] += time.perf_counter() - t0
        t["n_stage_ik_fail"][stage] += int((~ok).sum())
        return ok, q, poses

    def _score(self, rows):
        """Backend (+GT) scores for one rows dict -> (prob (n,W), coll (n,W), label | None)."""
        t = self.stats
        if self.backend.needs_robot_pc:
            t0 = time.perf_counter()
            if getattr(self.task, "robot_pc_mode", "sample") == "batched":      # 2026-11-27: one FK + voxel pass for all rows
                rows["pc_robot"] = self.task.robot_pc_batch(rows["qpos"])
            else:
                rows["pc_robot"] = [self.task.robot_pc(q) for q in rows["qpos"]]
            t["t_pc"] += time.perf_counter() - t0
        label = None
        if self.gt is not None:
            t0 = time.perf_counter()
            label = self.gt.predict(rows) > 0.5
            t["t_gt"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        if self.backend is self.gt:
            prob = label.astype(np.float32)
        else:
            if label is not None:
                rows["label_gt"] = label          # e.g. occ2d scene column (robot vs fixed scene)
            prob = self.backend.predict(rows)
        t["t_infer"] += time.perf_counter() - t0
        coll = prob > float(self.backend.threshold)
        return prob, coll, label

    # ------------------------------------------------------------------ expand
    def expand(self, cols):
        t = self.stats
        per_col = {}
        parts = []                       # (col, grasp, qpos, src, stage_dict)
        for col in cols:
            old_id = self.obs_ids[int(col)]
            t0 = time.perf_counter()
            grasp, src = self.task.sample_object_grasps(old_id)
            t["t_sample"] += time.perf_counter() - t0
            n = int(len(grasp))
            t["n_sampled"] += n
            t["n_objects"] += 1
            if n == 0:
                per_col[int(col)] = None
                continue
            t0 = time.perf_counter()
            ok, qpos = self.task.solve_ik_free(grasp)
            t["t_ik"] += time.perf_counter() - t0
            keep = ok.copy()
            # pre/post stage IK on the rows that still stand
            stage_rows = {}
            for s, sc in self.stages.items():
                ok_s = np.zeros(n, bool)
                q_s = np.zeros((n, qpos.shape[1]), np.float32)
                idx = np.where(keep)[0]
                if len(idx):
                    o, q, _ = self._stage_ik(s, grasp[idx])
                    ok_s[idx] = o
                    q_s[idx] = q
                if sc["ik"]:
                    t["n_stage_drop"][s] += int((keep & ~ok_s).sum())
                    keep &= ok_s
                stage_rows[s] = (ok_s, q_s)
            kidx = np.where(keep)[0]
            t["n_ik"] += int(len(kidx))
            extra_msg = "".join(", %s IK ok %d" % (s, int(stage_rows[s][0][np.where(ok)[0]].sum()))
                                for s in self.stages)
            self.log("[expander] col %d (old %d): %d grasps, %d IK ok%s -> %d kept"
                     % (int(col), old_id, n, int(ok.sum()), extra_msg, len(kidx)))
            if len(kidx) == 0:
                per_col[int(col)] = None
                continue
            parts.append((int(col), grasp[kidx], qpos[kidx], src[kidx],
                          {s: (v[0][kidx], v[1][kidx]) for s, v in stage_rows.items()}))

        if not parts:
            return per_col

        rows = {
            "grasp": np.concatenate([p[1] for p in parts]).astype(np.float32),
            "qpos": np.concatenate([p[2] for p in parts]).astype(np.float32),
            "src": np.concatenate([p[3] for p in parts]).astype(np.int64),
            "target": np.concatenate([np.full(len(p[1]), p[0], np.int64) for p in parts]),
            "pc_robot": None,
        }
        prob, coll, label = self._score(rows)
        N, W = prob.shape
        extra = {}
        # ---- stage labels: score the robot at the stage configuration, OR into the row ----
        for s, sc in self.stages.items():
            ok_s = np.concatenate([p[4][s][0] for p in parts]).astype(bool)
            q_s = np.concatenate([p[4][s][1] for p in parts]).astype(np.float32)
            extra["ok_%s" % s] = ok_s
            extra["qpos_%s" % s] = q_s
            if not sc["label"]:
                continue
            prob_s = np.zeros((N, W), np.float32)
            coll_s = np.zeros((N, W), bool)
            label_s = None if label is None else np.zeros((N, W), bool)
            idx = np.where(ok_s)[0]
            if len(idx):
                srows = {"grasp": self.task.offset_poses(rows["grasp"][idx], s).astype(np.float32),
                         "qpos": q_s[idx], "src": rows["src"][idx], "target": rows["target"][idx],
                         "pc_robot": None}
                p_s, c_s, l_s = self._score(srows)
                prob_s[idx], coll_s[idx] = p_s, c_s
                if label_s is not None and l_s is not None:
                    label_s[idx] = l_s
                t["n_stage_rows"][s] += int(len(idx))
            prob = np.maximum(prob, prob_s)
            coll = coll | coll_s
            if label is not None and label_s is not None:
                label = label | label_s
            extra["prob_%s" % s] = prob_s
            extra["collision_%s" % s] = coll_s
            if label_s is not None:
                extra["label_%s" % s] = label_s

        off = 0
        for col, g, q, s_, _ in parts:
            n = len(g)
            sl = slice(off, off + n)
            per_col[col] = {"grasp": g, "qpos": q, "src": s_,
                            "prob": prob[sl], "collision": coll[sl],
                            "label": None if label is None else label[sl],
                            "pc_robot": None if rows["pc_robot"] is None else rows["pc_robot"][sl],
                            "extra": {k: v[sl] for k, v in extra.items()}}
            off += n
        return per_col
