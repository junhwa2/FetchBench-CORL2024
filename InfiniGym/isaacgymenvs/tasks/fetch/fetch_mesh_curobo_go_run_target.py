"""FetchMeshCuroboGORunTarget: GORun GT-mode target selection ONLY (new file, 2026-12-02).

Reproduces exactly how the eval targets were chosen by the May-2026 GT GORun runs
(results/sim_260526, task=FetchMeshCuroboGORun pred_folder=null): the KB is the full GO
KB from the obstruction h5 (every IK-feasible annotated grasp with its GT collision row),
`rank_final_targets` orders the candidates (min_clear desc, tiebreak avg_min_grasps ->
volume), the first candidate whose backward chaining succeeds within
plan_time_limit/len(ranked) wins (rank-top when all fail), and the choice is written to the
scene's task_config.npz by `save_planner_target_to_config`. This subclass raises right after
that write, so nothing is executed and a task takes seconds instead of ~1 min.

Bookkeeping differences to the May runs (the selection itself is the untouched GORun code):
  * `planner_chosen_mask[t]` is kept next to the scalar `planner_chosen`; the scalar is set
    only once every task of the scene has a target (the May code set it on the first task,
    which with 15-task chunks would flag half-done scenes as complete).
  * tasks whose mask bit is set are skipped (resumable); solution.target_overwrite=True re-selects.
Config: isaacgymenvs/config/task/FetchMeshCuroboGORunTarget.yaml (inherits FetchMeshCuroboGORun.yaml).
"""
import numpy as np

from isaacgymenvs.tasks.fetch.fetch_mesh_curobo_go_run import FetchMeshCuroboGORun, image_to_video


class _TargetSaved(Exception):
    """Raised by save_planner_target_to_config to leave GORun.solve before execution."""


class FetchMeshCuroboGORunTarget(FetchMeshCuroboGORun):

    def _planner_mask(self, env_idx=0):
        data = np.load(self._scene_task_config_path(env_idx), allow_pickle=True)
        n = len(np.asarray(data['task_obj_index']))
        m = (np.asarray(data['planner_chosen_mask'], dtype=bool).copy()
             if 'planner_chosen_mask' in data.files else np.zeros(n, dtype=bool))
        if len(m) != n:
            m = np.zeros(n, dtype=bool)
        return m

    def save_planner_target_to_config(self, target_old_id, target_label, env_idx=0):
        # May code path first (writes task_obj_index / task_obj_label / scalar planner_chosen=True) ...
        super().save_planner_target_to_config(target_old_id, target_label, env_idx)
        # ... then per-task mask; scalar True only when the whole scene is done.
        path = self._scene_task_config_path(env_idx)
        data = dict(np.load(path, allow_pickle=True))
        m = self._planner_mask(env_idx)
        m[self.get_task_idx()] = True
        data['planner_chosen_mask'] = m
        data['planner_chosen'] = np.array(bool(m.all()))
        np.savez(path, **data)
        print(f"[target] {path}: mask {int(m.sum())}/{len(m)} scalar={bool(m.all())}")
        self._saved_target = (int(target_old_id), str(target_label))
        raise _TargetSaved()

    def solve(self):
        t = self.get_task_idx()
        self._saved_target = None
        self._solution_video = []
        if self._planner_mask()[t] and not bool(self.cfg["solution"].get("target_overwrite", False)):
            print(f"[target] task {t} already has a planner target -> skip (solution.target_overwrite=False)")
            return image_to_video(self._solution_video), {'skipped': 1, 'target_exist': 1, 'target_saved': 0}
        try:
            rgb, log = super().solve()          # returns normally only when no candidate is graspable (nothing saved)
            log['target_saved'] = 0
            return rgb, log
        except _TargetSaved:
            old, lbl = self._saved_target
            return image_to_video(self._solution_video), {'target_exist': 1, 'target_saved': 1,
                                                          'final_target_old': old, 'final_target_label': lbl}
