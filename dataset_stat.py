#!/usr/bin/env python
"""Per-task / per-clutter-level dataset statistics from the GO obstruction h5 + Task npz (new file, 2026-12-02).

    python dataset_stat.py --task_root asset_release_v1.5/Task_261111_60_111 \
        --obstruction_root asset_release_v1.5/Obstruction_261111_60_111 --split benchmark_eval \
        --out plot/20261202_dataset_stat_v15

Writes <out>/<split>/task_stats.csv, clutter_summary.csv, clutter_summary.md, definitions.md.

Definitions (see definitions.md written next to the outputs):
  n_objects            = len(h5 obs_ids): movable candidate objects of the task (target included)
  scene_occlusion      = mean over those objects of (1 - visibility[j]); visibility[j] = seg pixels of object j in the
                         full scene / its pixels captured alone, from the data camera (h5 pc_cam_idx) -- same as the
                         paper figures (occlusion = 1 - visibility, task-level mean over objects)
  min_obstructions     = max min_clear over graspable/obstructed objects = min_clear of rank_final_targets()[0]
                         (the eval target rule, GORun GT mode), KB = build_grasp_kb(h5 collision, h5 target) semantics
                         re-implemented here 1:1 (scene-blocked grasps dropped; object w/o surviving grasp = ungraspable;
                         clause = colliding movable objects except the target itself). NaN when every object is ungraspable.
  min_obstructions_target = min_clear of the target stored in task_config.npz (planner_chosen, May GT run)
  n_grasp_*            = h5 grasp rows (IK-feasible annotated grasps, up to 100 sampled per object) of ALL movable
                         objects, classified by link_collision: gripper links = panda_hand/leftfinger/rightfinger
                         (+cam_box if present), arm links = panda_link0-7. Contacts with the furniture (scene) count
                         like object contacts (link_collision is per link vs any obstacle). n_grasp_scene_only = rows whose
                         only contact is the furniture (collision scene column only).
"""
import argparse, csv, glob, os, sys, datetime
import numpy as np
import h5py
import pandas as pd

GRIPPER_LINKS = {"panda_hand", "panda_leftfinger", "panda_rightfinger", "cam_box"}
LEVELS = ["low", "mid", "high"]


def min_clear_per_object(collision, target):
    """dict new_id -> min_clear (0 graspable, k obstructed) or None (ungraspable); objects without rows are absent."""
    collision = np.asarray(collision, bool); target = np.asarray(target, np.int64)
    scene_col = collision.shape[1] - 1
    keep = ~collision[:, scene_col]
    best = {}
    for g in np.where(keep)[0]:
        t = int(target[g])
        n_obs = int(sum(1 for j in np.where(collision[g])[0] if j != t and j != scene_col))
        best[t] = min(best.get(t, 10**9), n_obs)
    out = {}
    for t in np.unique(target):
        out[int(t)] = best.get(int(t))          # None -> ungraspable (every grasp scene-blocked)
    return out


def task_row(scene_rel, t, split, z, h5path):
    with h5py.File(h5path, "r") as h:
        col = h["collision"][:]; link = h["link_collision"][:]; tgt = h["target"][:]
        obs_ids = h["obs_ids"][:].astype(int); vis = h["visibility"][:]
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in h["link_names"][:]]
        cam_box = bool(h["cam_box"][()]) if "cam_box" in h else False
    K = len(obs_ids)
    assert col.shape[1] == K + 1 and len(vis) == K + 1, (h5path, col.shape, vis.shape, K)
    grip = np.array([n in GRIPPER_LINKS for n in names]); arm = ~grip
    g_hit = link[:, grip].any(1); a_hit = link[:, arm].any(1)
    mc = min_clear_per_object(col, tgt)
    vals = [v for v in mc.values() if v is not None]
    min_obs = max(vals) if vals else np.nan
    target_old = int(np.asarray(z["task_obj_index"])[t])
    if target_old in obs_ids:
        new = int(np.where(obs_ids == target_old)[0][0]); v = mc.get(new, None)
        mc_target = np.nan if v is None else v
    else:
        mc_target = np.nan
    lvl = str(np.asarray(z["task_clutter_level"])[t]) if "task_clutter_level" in z.files else ""
    lvl_tbin = LEVELS[min(t // 20, 2)]
    return {
        "scene": scene_rel, "task_idx": t, "split": split, "clutter": lvl, "clutter_tbin": lvl_tbin,
        "n_objects": K, "n_cand_npz": len(np.asarray(z["task_cand_obj_index"][t])),
        "task_clutter_count_npz": int(np.asarray(z["task_clutter_count"])[t]) if "task_clutter_count" in z.files else -1,
        "scene_occlusion": float(np.mean(1.0 - vis[:K])), "scene_col_occlusion": float(1.0 - vis[K]),
        "min_obstructions": min_obs, "min_obstructions_target": mc_target,
        "n_ungraspable": int(sum(1 for v in mc.values() if v is None)) + (K - len(mc)),
        "n_grasp_total": int(len(tgt)),
        "n_grasp_none": int((~g_hit & ~a_hit).sum()), "n_grasp_gripper_only": int((g_hit & ~a_hit).sum()),
        "n_grasp_arm_only": int((~g_hit & a_hit).sum()), "n_grasp_both": int((g_hit & a_hit).sum()),
        "n_grasp_scene_only": int((col[:, K] & ~col[:, :K].any(1)).sum()),
        "n_grasp_scene_hit": int(col[:, K].sum()), "cam_box": int(cam_box), "h5": os.path.relpath(h5path),
    }


def summarize(df):
    rows = []
    gcols = ["n_grasp_none", "n_grasp_gripper_only", "n_grasp_arm_only", "n_grasp_both"]
    for name, d in [(l, df[df.clutter == l]) for l in LEVELS] + [("all", df)]:
        r = {"clutter": name, "n_tasks": len(d), "n_scenes": d.scene.nunique()}
        for c in ["n_objects", "scene_occlusion"]:
            x = d[c].astype(float)
            r[f"{c}_mean"] = x.mean(); r[f"{c}_std"] = x.std(ddof=1); r[f"{c}_q1"] = x.quantile(.25)
            r[f"{c}_median"] = x.median(); r[f"{c}_q3"] = x.quantile(.75); r[f"{c}_min"] = x.min(); r[f"{c}_max"] = x.max()
        m = d.min_obstructions
        r["mo_0"] = (m == 0).mean(); r["mo_1"] = (m == 1).mean(); r["mo_ge2"] = (m >= 2).mean(); r["mo_nan"] = m.isna().mean()
        mt = d.min_obstructions_target
        r["mo_target_0"] = (mt == 0).mean(); r["mo_target_1"] = (mt == 1).mean(); r["mo_target_ge2"] = (mt >= 2).mean(); r["mo_target_nan"] = mt.isna().mean()
        r["mo_eq_target"] = (m == mt).mean()
        tot = d[gcols].sum().sum(); r["n_grasp_rows"] = int(tot); r["grasps_per_object"] = tot / d.n_objects.sum()
        for c in gcols:
            r[f"{c}_pooled"] = d[c].sum() / tot
            r[f"{c}_taskmean"] = (d[c] / d.n_grasp_total).mean()
        r["n_grasp_scene_hit_pooled"] = d.n_grasp_scene_hit.sum() / tot
        r["n_grasp_scene_only_pooled"] = d.n_grasp_scene_only.sum() / tot
        rows.append(r)
    return pd.DataFrame(rows)


def to_md(s, df, split):
    f = lambda v, p=2: ("nan" if pd.isna(v) else f"{v:.{p}f}")
    pc = lambda v: f"{100*v:.1f}"
    L = [f"## Dataset statistics: {split} ({len(df)} tasks, {df.scene.nunique()} scenes)", "",
         "| clutter | tasks | n_objects mean ± std | Q1 / med / Q3 | scene_occlusion mean ± std | Q1 / med / Q3 |", "|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        L.append(f"| {r.clutter} | {r.n_tasks} | {f(r.n_objects_mean)} ± {f(r.n_objects_std)} | {f(r.n_objects_q1,1)} / {f(r.n_objects_median,1)} / {f(r.n_objects_q3,1)} | "
                 f"{f(r.scene_occlusion_mean,3)} ± {f(r.scene_occlusion_std,3)} | {f(r.scene_occlusion_q1,3)} / {f(r.scene_occlusion_median,3)} / {f(r.scene_occlusion_q3,3)} |")
    L += ["", "min. obstructions of the rank-top object (eval target rule) and of the stored target, % of tasks", "",
          "| clutter | rank-top: 0 | 1 | ≥2 | none graspable | stored target: 0 | 1 | ≥2 | n/a | rank-top == stored |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        L.append(f"| {r.clutter} | {pc(r.mo_0)} | {pc(r.mo_1)} | {pc(r.mo_ge2)} | {pc(r.mo_nan)} | {pc(r.mo_target_0)} | {pc(r.mo_target_1)} | {pc(r.mo_target_ge2)} | {pc(r.mo_target_nan)} | {pc(r.mo_eq_target)} |")
    L += ["", "grasp candidates (GO h5 rows of all movable objects = IK-feasible, FPS-capped, furniture-only grasps dropped, clean grasps <= 50 %; see definitions.md) by 3D GT collision, % of rows pooled over the level (task-mean in parentheses)", "",
          "| clutter | rows | rows/object | none | gripper only | arm only | both | any furniture contact | furniture only |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        cell = lambda c: f"{pc(r[c+'_pooled'])} ({pc(r[c+'_taskmean'])})"
        L.append(f"| {r.clutter} | {int(r.n_grasp_rows)} | {f(r.grasps_per_object,1)} | {cell('n_grasp_none')} | {cell('n_grasp_gripper_only')} | {cell('n_grasp_arm_only')} | {cell('n_grasp_both')} | {pc(r.n_grasp_scene_hit_pooled)} | {pc(r.n_grasp_scene_only_pooled)} |")
    return "\n".join(L) + "\n"


DEFS = """# Definitions (dataset_stat.py)

- clutter: task_clutter_level from task_config.npz (low/mid/high); equals the task-index block t 0-19 / 20-39 / 40-59 (checked: {tbin_ok}).
- n_objects: movable candidate objects of the task = len(h5 obs_ids), target included.
- scene_occlusion: mean over those objects of object occlusion = 1 - visibility[j]; visibility[j] = segmentation pixels of object j in the full scene divided by its pixels when captured alone, from the task's data camera (h5 pc_cam_idx) -- identical to the paper figures (occlusion = 1 - visibility; task-level mean over objects).
- min_obstructions: 3D GT min. obstructions of the rank-top object under the eval target rule (GORun GT mode: build_grasp_kb on h5 collision/target, rank_final_targets, no replanning) = max over graspable/obstructed objects of min_clear. min_clear(o) = 0 if some grasp of o collides with nothing but the furniture-free world (graspable), else the minimum number of movable objects a surviving grasp collides with; grasps colliding with the furniture (scene column) are dropped; an object whose every grasp hits the furniture is ungraspable and excluded (NaN when all are).
- min_obstructions_target: min_clear of the target stored in task_config.npz (planner_chosen by the May GT GORun run; can differ from rank-top when backward chaining failed for the harder candidates).
- grasp classes: every h5 grasp row (IK-feasible annotated grasps, up to 100 sampled per object, all movable objects) classified by link_collision (pykin FCL, per robot link vs any obstacle): gripper links = panda_hand, panda_leftfinger, panda_rightfinger (+cam_box when present); arm links = panda_link0..7. none / gripper only / arm only / both. Furniture (fixed scene) contacts are included in these counts; n_grasp_scene_hit / n_grasp_scene_only report furniture contacts separately (collision scene column).
- IMPORTANT, grasp rows are a CURATED subset (FetchMeshCuroboGO data generation, not the natural grasp distribution): per object up to 100 annotated grasps sampled -> IK-feasible only -> global FPS cap (filter_global_max_per_obj 25, 75..200 per task) -> grasps whose ONLY contact is the furniture are DROPPED entirely -> per collision-pattern group FPS cap 8 -> clean (no-collision) grasps capped at 50 % of the rows (filter_clean_max_ratio). Consequences: 'none' is bounded at ~50 %, 'furniture only' is 0 by construction, 'any furniture contact' only counts furniture contacts that co-occur with an object contact, there is no fixed N_g = 64 per object (rows/object is reported). min_obstructions is unaffected (every collision pattern keeps >= 1 grasp; scene-only grasps are dropped by build_grasp_kb anyway).
- Unfiltered alternative (not used here): the LOBS full_kb runs (results/final_v1.4/vorm64_t01_sd_lobs_pcb_v15, lazy/*.h5 collision_label) hold the GT labels of the 64 fps-sampled grasps of every object (IK-feasible subset, no pattern filter) but no per-link information, so they can give none-vs-collision and furniture-only ratios, not arm/gripper.

Inputs: task_root={task_root}  obstruction_root={obstruction_root}  split={split}  generated {now}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_root", required=True); ap.add_argument("--obstruction_root", required=True)
    ap.add_argument("--split", default="benchmark_eval"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    splits = [x for x in a.split.split(",") if x]          # 2026-12-03: comma list -> one combined table under <out>/all/
    out = os.path.join(a.out, splits[0] if len(splits) == 1 else "all"); os.makedirs(out, exist_ok=True)
    rows = []; missing = 0
    for split in splits:
        for p in sorted(glob.glob(os.path.join(a.task_root, split, "**", "task_config.npz"), recursive=True)):
            z = np.load(p, allow_pickle=True)
            scene_rel = os.path.relpath(os.path.dirname(p), os.path.join(a.task_root, split))
            for t in range(len(z["task_obj_index"])):
                h5p = os.path.join(a.obstruction_root, split, scene_rel, f"obstruction_data_t{t}.h5")
                if not os.path.exists(h5p):
                    missing += 1; continue
                rows.append(task_row(scene_rel, t, split, z, h5p))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "task_stats.csv"), index=False)
    tbin_ok = bool((df.clutter == df.clutter_tbin).all())
    s = summarize(df); s.to_csv(os.path.join(out, "clutter_summary.csv"), index=False)
    open(os.path.join(out, "clutter_summary.md"), "w").write(to_md(s, df, a.split))
    open(os.path.join(out, "definitions.md"), "w").write(DEFS.format(tbin_ok=tbin_ok, task_root=a.task_root, obstruction_root=a.obstruction_root, split=a.split, now=datetime.datetime.now().isoformat(timespec="minutes")))
    print(f"{len(df)} tasks, {df.scene.nunique()} scenes, missing h5: {missing}, clutter==t-bin: {tbin_ok} -> {out}")
    print(to_md(s, df, a.split))


if __name__ == "__main__":
    main()
