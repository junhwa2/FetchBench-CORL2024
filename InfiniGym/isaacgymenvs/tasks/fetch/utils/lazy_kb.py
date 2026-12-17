"""LazyKB: the singulation KB built object by object DURING the search.

The backward-chaining search (utils/singulation_search.py) reads the KB one
literal at a time (kb.get(obj) / kb[obj]). LazyKB answers those reads: the
first time an object (KB column) is asked for, the *expander* produces its
rows (grasp sampling -> IK -> inference / GT labels, see utils/sim_expander.py)
and `build_grasp_kb` turns them into that object's KB entry. The objects named
in its clauses (the children the search checks next) are expanded right after
in ONE batch. Static scene columns / forced no-go columns are never expanded.

Rows of every expansion are appended to one growing table; the grasp ids in
the KB / plan are GLOBAL row indices into that table (so the executor can read
`grasp[g]` exactly like it reads the obstruction h5 rows).

Clause-level pruning (`prune` / `prune_satisfied`) removes clauses whose grasps
failed motion planning; an entry left without clauses becomes ungraspable.

Expander contract:
    expander.expand(cols) -> {col: rows}
    rows = {
        'grasp':     (n, 7)   float32, robot frame, wxyz
        'qpos':      (n, 9)   float32, arm(7) + fingers(2)
        'prob':      (n, K+1) float32, backend obstruction probability per column
        'collision': (n, K+1) bool,    backend decision (prob > threshold)
        'label':     (n, K+1) bool or None, GT collision (pykin) when computed
        'src':       (n,)     int64, index into the object's grasp annotation
        'pc_robot':  list of (m, 3) float32 or None
    }
    n == 0 -> the object has no usable grasp (no IK success).
"""
import time

import numpy as np

from .singulation_search import satisfied_clauses

_UNGRASPABLE = {"status": "ungraspable", "clauses": [], "grasp_indices": [],
                "full_clauses": [], "full_grasp_indices": []}


def _ungraspable():
    return {k: (list(v) if isinstance(v, list) else v) for k, v in _UNGRASPABLE.items()}


class LazyKB:
    def __init__(self, expander, num_obj_cols, build_grasp_kb, no_go_cols=(),
                 use_full_obs=True, log=print, g_min=1, self_col="ignore"):
        """num_obj_cols: K movable columns (0..K-1); column K is the static
        scene aggregate (last column of the collision arrays, never expanded).
        build_grasp_kb(collision, target) -> KB dict (FetchMeshCuroboGORun's).
        self_col (2026-11-19): what a backend's prediction in a grasp's own
        target column means. 'ignore' = original behaviour (build_grasp_kb
        skips j == target[g], the column never reaches a clause); 'drop' = the
        grasp is treated like a scene-blocked one (dropped; object ungraspable
        when no grasp survives)."""
        self.exp = expander
        self.K = int(num_obj_cols)
        self.scene_col = self.K
        self.no_go = {int(c) for c in no_go_cols} | {self.scene_col}
        self.use_full_obs = bool(use_full_obs)
        # g_min clause filter: a clause (set of objects to remove) is kept only
        # when the grasps usable after removing it -- every bucket whose
        # blocker set is a subset of the clause -- number >= g_min. g_min=1
        # keeps the plain build_grasp_kb entries (no filter).
        self.g_min = max(1, int(g_min))
        assert self_col in ("ignore", "drop"), self_col
        self.self_col = str(self_col)
        self._build = build_grasp_kb
        self.log = log

        self.entries = {}
        self.order = []            # columns in expansion order
        self.pruned = []           # (col, clause, grasp_ids) removed by prune()
        self.repaired = []         # (col, grasp_ids, blockers) added by add_blockers() (premise repair)
        self.t_expand = 0.0        # wall time inside expansions (excluded from search time)
        self.n_batch = 0

        W = self.K + 1
        self.grasp = np.zeros((0, 7), np.float32)
        self.qpos = np.zeros((0, 9), np.float32)
        self.prob = np.zeros((0, W), np.float32)
        self.collision = np.zeros((0, W), bool)
        self.label = np.zeros((0, W), bool)
        self.has_label = True
        self.target = np.zeros((0,), np.int64)
        self.src = np.zeros((0,), np.int64)
        self.expand_batch = np.zeros((0,), np.int64)
        self.pc_robot = []
        # per-row extras from the expander (pre/post stage IK + labels, 2026-11-15):
        # name -> (G, ...) array, appended row-aligned with `grasp`.
        self.extra = {}

    # ------------------------------------------------------------------ reads
    @property
    def G(self):
        return int(self.grasp.shape[0])

    def get(self, col, default=None):
        col = int(col)
        if col not in self.entries:
            self._expand(col)
        return self.entries.get(col, default)

    def __getitem__(self, col):
        e = self.get(col)
        if e is None:
            raise KeyError(col)
        return e

    def __contains__(self, col):
        return self.get(col) is not None

    def peek(self, col):
        """Entry if already expanded, else None (never expands)."""
        return self.entries.get(int(col))

    def snapshot(self):
        return dict(sorted(self.entries.items()))

    # -------------------------------------------------------------- expansion
    def _expand(self, col):
        t0 = time.perf_counter()
        self._expand_cols([col])
        e = self.entries[col]
        more = sorted({int(x) for c in e.get("clauses") or [] for x in c} - set(self.entries))
        if more:
            self._expand_cols(more)
        self.t_expand += time.perf_counter() - t0

    def expand_many(self, cols):
        """Expand the given columns (no children). Used by target selection
        (one level) and by callers that want a batch up front."""
        t0 = time.perf_counter()
        todo = [int(c) for c in cols if int(c) not in self.entries]
        if todo:
            self._expand_cols(todo)
        self.t_expand += time.perf_counter() - t0

    def _expand_cols(self, cols):
        live = []
        for c in cols:
            c = int(c)
            if c in self.no_go or not 0 <= c < self.K:
                self.entries[c] = _ungraspable()
                self.order.append(c)
            else:
                live.append(c)
        if not live:
            return
        self.order.extend(live)
        rows = self.exp.expand(live)
        for c in live:
            r = rows.get(c)
            n = 0 if r is None else int(len(r["grasp"]))
            if n == 0:
                self.entries[c] = _ungraspable()
                continue
            off = self.G
            self._append_rows(c, r)
            self.entries[c] = self._build_entry(c, off, n)
        self.n_batch += 1
        self.log("[lazy] expanded cols %s -> %s"
                 % (live, {c: self.entries[c]["status"] for c in live}))

    def _append_rows(self, col, r):
        n = int(len(r["grasp"]))
        W = self.K + 1
        prob = np.asarray(r["prob"], np.float32).reshape(n, W)
        coll = np.asarray(r["collision"], bool).reshape(n, W)
        if r.get("label") is None:
            self.has_label = False
            label = np.zeros((n, W), bool)
        else:
            label = np.asarray(r["label"], bool).reshape(n, W)
        self.grasp = np.concatenate([self.grasp, np.asarray(r["grasp"], np.float32).reshape(n, 7)])
        self.qpos = np.concatenate([self.qpos, np.asarray(r["qpos"], np.float32).reshape(n, -1)])
        self.prob = np.concatenate([self.prob, prob])
        self.collision = np.concatenate([self.collision, coll])
        self.label = np.concatenate([self.label, label])
        self.target = np.concatenate([self.target, np.full(n, int(col), np.int64)])
        src = r.get("src")
        self.src = np.concatenate([self.src, (np.full(n, -1, np.int64) if src is None
                                              else np.asarray(src, np.int64).reshape(n))])
        self.expand_batch = np.concatenate([self.expand_batch, np.full(n, self.n_batch, np.int64)])
        pcs = r.get("pc_robot")
        self.pc_robot.extend(list(pcs) if pcs is not None else [None] * n)
        for k, v in (r.get("extra") or {}).items():
            v = np.asarray(v)
            assert v.shape[0] == n, (k, v.shape, n)
            prev = self.extra.get(k)
            if prev is None:
                prev = np.zeros((self.G - n,) + v.shape[1:], v.dtype)   # rows before this extra appeared
            self.extra[k] = np.concatenate([prev, v])

    def _kb_coll(self, loc):
        """Collision rows as the KB builders see them (see self_col in __init__):
        'drop' copies the rows and ORs each grasp's own target column into the
        scene column, so both builders' `keep = ~coll[:, scene_col]` drop it."""
        coll = self.collision[loc]
        if self.self_col == "drop":
            coll = coll.copy()
            coll[:, self.scene_col] |= coll[np.arange(len(loc)), self.target[loc]]
        return coll

    def n_self_coll(self):
        """Rows whose backend marks the grasp's own target column (all rows so far)."""
        return int(self.collision[np.arange(self.G), self.target].sum()) if self.G else 0

    def _build_entry(self, col, off, n):
        if self.g_min > 1:
            return self._build_entry_filtered(col, off, n)
        loc = np.arange(off, off + n)
        kb = self._build(self._kb_coll(loc), self.target[loc])
        e = kb.get(int(col))
        if e is None:
            return _ungraspable()
        gmap = lambda gs: sorted(int(off + int(g)) for g in gs)
        entry = {"status": e["status"],
                 "clauses": [list(c) for c in e["clauses"]],
                 "grasp_indices": [gmap(b) for b in e["grasp_indices"]],
                 "full_clauses": [list(c) for c in e.get("full_clauses", e["clauses"])],
                 "full_grasp_indices": [gmap(b) for b in e.get("full_grasp_indices", e["grasp_indices"])]}
        if self.use_full_obs:
            entry["clauses"] = [list(c) for c in entry["full_clauses"]]
            entry["grasp_indices"] = [list(b) for b in entry["full_grasp_indices"]]
        return entry

    def _build_entry_filtered(self, col, off, n):
        """g_min variant of _build_entry, built from the raw rows so that a
        small clean bucket does not hide the other buckets (build_grasp_kb
        drops them for graspable objects). Clause grasp lists hold the
        usable grasps = union over subset buckets (what plan_with_grasps
        would collect once the clause objects are cleared)."""
        loc = np.arange(off, off + n)
        coll = self._kb_coll(loc)
        keep = ~coll[:, self.scene_col]
        buckets = {}
        for j in np.where(keep)[0]:
            obs = frozenset(int(x) for x in np.where(coll[j])[0]
                            if x != int(col) and x != self.scene_col)
            buckets.setdefault(obs, []).append(int(off + j))
        if not buckets:
            return _ungraspable()
        closure = {c: sorted({g for c2, gs in buckets.items() if c2 <= c for g in gs})
                   for c in buckets}
        kept = [c for c in buckets if len(closure[c]) >= self.g_min]
        if not kept:
            return _ungraspable()
        if frozenset() in kept:
            g = closure[frozenset()]
            return {"status": "graspable", "clauses": [], "grasp_indices": [g],
                    "full_clauses": [], "full_grasp_indices": [list(g)]}
        kept.sort(key=lambda c: (len(c), -len(closure[c]), tuple(sorted(c))))
        full_clauses = [sorted(c) for c in kept]
        full_grasps = [list(closure[c]) for c in kept]
        if self.use_full_obs:
            clauses, grasps = [list(c) for c in full_clauses], [list(g) for g in full_grasps]
        else:   # absorption: drop strict supersets
            sets = [set(c) for c in kept]
            idx = [i for i, si in enumerate(sets)
                   if not any(j != i and sets[j] < si for j in range(len(sets)))]
            clauses, grasps = [full_clauses[i] for i in idx], [list(full_grasps[i]) for i in idx]
        return {"status": "obstructed", "clauses": clauses, "grasp_indices": grasps,
                "full_clauses": full_clauses, "full_grasp_indices": full_grasps}

    def set_g_min(self, g_min):
        """Rebuild every expanded entry with another g_min from the stored
        rows (no new expansion); earlier prunes are re-applied. Used as the
        no-filter fallback when the filtered KB has no plan."""
        self.g_min = max(1, int(g_min))
        old_pruned, self.pruned = list(self.pruned), []
        for c in list(self.entries):
            loc = np.where(self.target == int(c))[0]
            if len(loc) == 0:
                continue                         # no_go / empty expansion: unchanged
            self.entries[c] = self._build_entry(int(c), int(loc[0]), int(len(loc)))
        for col, clause, gids in old_pruned:
            if list(clause) == [-1]:
                self.prune_grasps(col, gids)
            else:
                e = self.entries.get(int(col))
                if e is None or e["status"] == "ungraspable":
                    continue
                if e["status"] == "graspable":
                    if not clause:
                        self.prune(col, [0])
                    continue
                idx = [i for i, cl in enumerate(e["clauses"]) if sorted(cl) == sorted(clause)]
                if idx:
                    self.prune(col, idx)
        self.log("[lazy] rebuilt %d entries with g_min=%d (re-applied %d prunes)"
                 % (len(self.entries), self.g_min, len(old_pruned)))

    def prune_grasps(self, col, gids):
        """Grasp-level prune: drop the given grasp ids from every clause of
        `col` (verification showed them unreachable whatever is removed).
        Clauses left without grasps are dropped; no clause left -> ungraspable.
        Recorded in `pruned` with the clause sentinel [-1]."""
        col = int(col)
        gids = {int(g) for g in gids}
        e = self.entries.get(col)
        if e is None or e["status"] == "ungraspable" or not gids:
            return 0
        removed = 0
        for key_c, key_g in (("clauses", "grasp_indices"), ("full_clauses", "full_grasp_indices")):
            new_c, new_g = [], []
            for cl, gs in zip(e[key_c] if e[key_c] else [[]] * len(e[key_g]), e[key_g]):
                rest = [g for g in gs if int(g) not in gids]
                removed += len(gs) - len(rest)
                if rest:
                    new_c.append(list(cl)); new_g.append(rest)
            if e["status"] == "graspable":
                e[key_g] = new_g
            else:
                e[key_c], e[key_g] = new_c, new_g
        if (e["status"] == "graspable" and not e["grasp_indices"]) or \
           (e["status"] == "obstructed" and not e["clauses"]):
            self.entries[col] = _ungraspable()
        self.pruned.append((col, [-1], sorted(gids)))
        self.log("[lazy] grasp-pruned col %d: %d ids -> status %s"
                 % (col, len(gids), self.entries[col]["status"]))
        return removed

    # ---------------------------------------------------------------- pruning
    def prune(self, col, clause_indices):
        """Remove the given clauses of `col` (indices into entry['clauses']).
        A graspable entry has a single implicit empty clause: pruning it (any
        index list, or [0]) makes the object ungraspable. Returns the removed
        (clause, grasp_ids) pairs."""
        col = int(col)
        e = self.entries.get(col)
        if e is None or e["status"] == "ungraspable":
            return []
        removed = []
        if e["status"] == "graspable":
            removed.append(([], list(e["grasp_indices"][0]) if e["grasp_indices"] else []))
            self.entries[col] = _ungraspable()
        else:
            drop = sorted({int(i) for i in clause_indices}, reverse=True)
            for i in drop:
                if 0 <= i < len(e["clauses"]):
                    removed.append((list(e["clauses"][i]), list(e["grasp_indices"][i])))
                    del e["clauses"][i]
                    del e["grasp_indices"][i]
            if not e["clauses"]:
                self.entries[col] = _ungraspable()
        for clause, gids in removed:
            self.pruned.append((col, clause, gids))
        self.log("[lazy] pruned col %d: %s -> status %s"
                 % (col, [c for c, _ in removed], self.entries[col]["status"]))
        return removed

    def prune_satisfied(self, col, cleared):
        """Clause-level prune: drop every clause of `col` whose obstacles are
        already in `cleared` (exactly the clauses whose grasps the planner just
        tried)."""
        e = self.entries.get(int(col))
        if e is None:
            return []
        if e["status"] == "graspable":
            return self.prune(col, [0])
        return self.prune(col, satisfied_clauses(e, cleared))

    # ---------------------------------------------------------- premise repair
    def _reapply_prunes(self, col):
        """Re-apply this column's recorded prunes after its entry was rebuilt."""
        col = int(col)
        mine = [p for p in self.pruned if int(p[0]) == col]
        self.pruned = [p for p in self.pruned if int(p[0]) != col]
        for c, clause, gids in mine:
            if list(clause) == [-1]:
                self.prune_grasps(c, gids)
                continue
            e = self.entries.get(col)
            if e is None or e["status"] == "ungraspable":
                self.pruned.append((c, clause, gids))
                continue
            if e["status"] == "graspable":
                if not clause:
                    self.prune(c, [0])
                else:
                    self.pruned.append((c, clause, gids))
                continue
            idx = [i for i, cl in enumerate(e["clauses"]) if sorted(cl) == sorted(clause)]
            if idx:
                self.prune(c, idx)
            else:
                self.pruned.append((c, clause, gids))   # clause no longer exists; keep the record

    def add_blockers(self, col, gids, blockers):
        """Premise repair (2026-11-16): the motion planner found that rows
        `gids` of `col` collide with movable `blockers` (cols) although the
        KB said they do not. Mark those cells, rebuild the entry from its rows
        (clauses grow: C -> C u blockers) and re-apply the column's earlier
        prunes. Returns the number of cells that were newly set (0 = the KB
        already knew; the caller then falls back to clause pruning)."""
        col = int(col)
        gids = np.asarray(sorted({int(g) for g in gids}), np.int64)
        bl = sorted({int(b) for b in blockers if 0 <= int(b) < self.K and int(b) != col})
        if len(gids) == 0 or not bl:
            return 0
        ix = np.ix_(gids, bl)
        n_new = int((~self.collision[ix]).sum())
        if n_new == 0:
            return 0
        self.collision[ix] = True
        self.prob[ix] = np.maximum(self.prob[ix], 1.0)
        loc = np.where(self.target == col)[0]
        if len(loc):
            self.entries[col] = self._build_entry(col, int(loc[0]), int(len(loc)))
            self._reapply_prunes(col)
        self.repaired.append((col, gids.tolist(), bl))
        e = self.entries.get(col) or {}
        self.log("[lazy] repaired col %d: +blockers %s on %d grasps (%d new cells) -> status %s, %d clauses"
                 % (col, bl, len(gids), n_new, e.get("status"), len(e.get("clauses") or [])))
        return n_new

    # ------------------------------------------------------------------ dumps
    def infer_result(self):
        return {"grasp": self.grasp.copy(), "qpos": self.qpos.copy(),
                "collision_prob": self.prob.copy(), "collision_pred": self.collision.copy(),
                "collision_label": (self.label.copy() if self.has_label else None),
                "target": self.target.copy(), "src": self.src.copy(),
                "expand_batch": self.expand_batch.copy(), "expand_order": list(self.order),
                "extra": {k: v.copy() for k, v in self.extra.items()}}

    def stats(self):
        return {"t_expand": float(self.t_expand), "n_expand": len(self.order),
                "n_rows": self.G, "n_batch": int(self.n_batch), "n_pruned": len(self.pruned),
                "n_repaired": len(self.repaired)}
