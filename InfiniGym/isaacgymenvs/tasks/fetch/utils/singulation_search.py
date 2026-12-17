"""Backward-chaining singulation search, "move-down" variant.

Same KB schema and the same (ok, plan) contract as `singulation_planner.py`
(`kb[obj] = {'status', 'clauses', 'grasp_indices', ...}`), with three changes
that the lazy in-sim search needs:

  * move-down instead of loop-drop: when a child clause needs an object that is
    already committed at a shallower level and is still obstructed, the original
    search drops the branch as a "loop". That also kills valid plans in which
    objects of one level depend on each other, e.g.
        8: (6 AND 9 AND 10),  9: (6 AND 10),  6: (10) OR (9)
    -> level {6, 9, 10}; 9 needs 6 again -> "loop" -> search fails, although
       10 -> 6 -> 9 -> 8 works. Here the object is moved to the new (deeper =
    executed earlier) level and expanded again there. A true cycle (A needs B,
    B needs A) only revisits states and is cut by the closed list.
  * the KB may be a `LazyKB` (utils/lazy_kb.py): reads expand objects on
    demand. Time spent inside expansions (`kb.t_expand`) is NOT search time,
    so the time limit is applied to (wall - expansion) time.
  * `order_key`: tie-break of the execution order inside one level (objects of
    one level are mutually independent). None keeps the original order.

`plan_with_grasps` attaches, per step, the union of the grasps of every clause
whose obstacle set is already cleared (identical to the original).
`satisfied_clauses` exposes that clause lookup for clause-level pruning.
"""
import time
from itertools import product


class Node:
    """Search node: literals still owed (`current`) + already committed
    (`parents`); `levels` = parents split by expansion depth (goal first)."""

    def __init__(self, current, parents, levels=()):
        self.current = list(current)
        self.parents = list(parents)
        self.levels = [list(l) for l in levels]
        self.cost = len(current) + len(parents)

    def __eq__(self, other):
        return self.current == other.current and self.parents == other.parents

    def __lt__(self, other):
        return self.cost < other.cost

    def __repr__(self):
        return str(tuple(self.current))


def _clauses_of(kb, obj_id):
    """AND-clauses of `obj_id`, or None when it is a dead end (ungraspable /
    unknown). On a LazyKB this read may expand the object."""
    entry = kb.get(obj_id)
    if entry is None or entry.get('status') == 'ungraspable':
        return None
    return entry.get('clauses', [])


def conjugate_dnfs(dnfs):
    """Distribute-law product of several DNFs into one DNF (duplicates merged
    inside each clause)."""
    if not dnfs:
        return []
    tmp = []
    for combo in product(*[range(len(d)) for d in dnfs]):
        tmp.append([d[combo[j]] for j, d in enumerate(dnfs)])
    out = []
    for d in tmp:
        merged = set()
        for sub in d:
            merged |= set(sub)
        out.append(list(merged))
    return out


def _ordered_sequence(node, order_key):
    """Execution order of a solved node: deepest level first, goal last."""
    if order_key is None:
        return (node.parents + node.current)[::-1]
    seq = []
    for lvl in reversed(node.levels + [node.current]):
        seq.extend(sorted(lvl, key=order_key))
    return seq


def _node_key(node):
    """Canonical state id: which objects are still owed and which are already
    committed. Order inside either set is irrelevant for the search."""
    return (frozenset(int(x) for x in node.current), frozenset(int(x) for x in node.parents))


def goal_unreachable(kb, goal):
    """Sound early-exit test (2026-11-20): least fixpoint of 'removable' over
    the KB entries that are ALREADY expanded (LazyKB.entries, or the dict
    itself). graspable -> removable; obstructed -> removable once some clause
    is all-removable; ungraspable (scene column) -> never; an id with no entry
    yet is treated as removable (optimistic), so a True answer is exact: no
    removal order can ever free the goal (e.g. a blocking cycle, or every
    clause containing the scene). Costs O(#entries^2); no expansion."""
    entries = getattr(kb, "entries", None)
    if entries is None:
        entries = kb
    rem = set()
    changed = True
    while changed:
        changed = False
        for o, e in entries.items():
            o = int(o)
            if o in rem or e is None or e.get("status") == "ungraspable":
                continue
            if e.get("status") == "graspable" or any(
                    all((int(x) in rem) or (int(x) not in entries) for x in c) for c in (e.get("clauses") or [])):
                rem.add(o)
                changed = True
    return any((int(g) in entries) and (int(g) not in rem) for g in goal)


def backward_chaining(kb, goal, time_limit=2.0, debug=False, order_key=None):
    """Best-first backward chaining.

    Returns (ok, failed, sequence, expansions):
        ok=False, failed=True  -> goal ungraspable or time-out
        ok=True,  failed=False -> sequence is the execution order (leaves
                                  first, goal last)
        ok=True,  failed=True  -> search exhausted without a plan

    2026-11-20: (a) duplicate states are detected on (set(current), set(parents))
    instead of order-sensitive list equality + O(n) list scans (the old check
    almost never hit, so a KB with a blocking cycle was re-expanded thousands
    of times: 4-60 s before giving up); (b) `goal_unreachable` is tested on the
    expanded entries before the loop and every 16 expansions, so a KB with no
    plan fails in O(1) instead of exhausting the tree. Plans found are
    unchanged (same best-first order and cost).
    """
    for g in goal:
        if _clauses_of(kb, g) is None:
            return False, True, [], 0
    if goal_unreachable(kb, goal):
        return True, True, [], 0

    open_list = [Node(set(goal), [], [])]
    seen = {_node_key(open_list[0])}
    cnt = 0
    start_t = time.time()
    t_expand0 = float(getattr(kb, "t_expand", 0.0))

    while open_list:
        cnt += 1
        cur_node = min(open_list)
        open_list.remove(cur_node)
        if cnt % 16 == 0 and goal_unreachable(kb, goal):
            return True, True, [], cnt
        if debug:
            print(f"[bc] cur={cur_node} parents={cur_node.parents} cost={cur_node.cost}")

        cur_node_lhs = []
        for lit in cur_node.current:
            clauses = _clauses_of(kb, lit)
            if clauses is None:
                cur_node_lhs = None
                break
            if clauses:
                cur_node_lhs.append(clauses)
        if cur_node_lhs is None:
            continue
        if not cur_node_lhs:
            return True, False, _ordered_sequence(cur_node, order_key), cnt

        spent = time.time() - start_t - (float(getattr(kb, "t_expand", 0.0)) - t_expand0)
        if spent > time_limit:
            return False, True, [], cnt

        for child in conjugate_dnfs(cur_node_lhs):
            child_current = set(child)
            if any(_clauses_of(kb, lit) is None for lit in child_current):
                if debug:
                    print(f"[bc]   drop (ungraspable literal) {child_current}")
                continue
            child_parents = cur_node.parents + cur_node.current
            child_levels = [list(l) for l in cur_node.levels] + [list(cur_node.current)]
            # Already committed -> move it down to the new level: it must be
            # removed before whoever needs it now.
            for lit in child_current:
                if lit in child_parents:
                    child_parents.remove(lit)
                    for lvl in child_levels:
                        if lit in lvl:
                            lvl.remove(lit)
                            break
            child_node = Node(child_current, child_parents, child_levels)
            k = _node_key(child_node)
            if k in seen:
                if debug:
                    print(f"[bc]   skip (seen) {child_current} parents={child_parents}")
                continue
            seen.add(k)
            open_list.append(child_node)

    return True, True, [], cnt


def satisfied_clauses(entry, cleared):
    """Indices of the clauses of a KB entry whose obstacle set is a subset of
    `cleared` (the objects already removed by earlier steps)."""
    cleared = {int(x) for x in cleared}
    return [i for i, clause in enumerate(entry.get('clauses', []))
            if {int(x) for x in clause}.issubset(cleared)]


def sequence_to_plan(kb, sequence, debug=False):
    """Attach per-step grasp ids to an execution sequence: the union of the
    grasps of every clause already satisfied at that step. (False, []) when a
    step has no satisfied clause."""
    cleared = set()
    plan = []
    for o in sequence:
        entry = kb[o]
        if entry['status'] == 'graspable':
            grasp_ids = sorted({int(g) for g in entry['grasp_indices'][0]})
        else:
            feasible = set()
            for ci in satisfied_clauses(entry, cleared):
                feasible.update(int(g) for g in entry['grasp_indices'][ci])
            if not feasible:
                if debug:
                    print(f"[bc] sequence {sequence}: obj {o} has no cleared clause")
                return False, []
            grasp_ids = sorted(feasible)
        plan.append((int(o), grasp_ids))
        cleared.add(int(o))
    return True, plan


def plan_with_grasps(kb, goal_id, time_limit=2.0, debug=False, order_key=None):
    """Backward chaining + per-step grasp ids.

    Returns (ok, plan): plan = [(obj_id, [grasp_id, ...])] in execution order,
    grasps unioned over every clause already satisfied at that step.
    """
    ok, failed, sequence, _ = backward_chaining(
        kb, [goal_id], time_limit=time_limit, debug=debug, order_key=order_key)
    if not ok or failed:
        return False, []
    return sequence_to_plan(kb, sequence, debug=debug)


class IncrementalSearch:
    """Best-first backward chaining whose open/closed lists SURVIVE across
    replans (2026-11-16). Same node expansion as `backward_chaining`; in
    addition every node records its derivation: the (object, clause) choices
    that produced it (clause () = the object was taken as graspable).

    After the KB changed for some objects (`invalidate(cols)` -- clause prune,
    grasp prune or premise repair of those columns):
      * nodes whose derivation used a clause of a changed object are dropped
        (open and closed): the assumption they encode is no longer in the KB;
      * closed nodes that still hold a changed object in `current` are moved
        back to open so they are expanded again with the object's new clauses.
    Everything else (nodes, their order, the closed set) is kept, so the next
    `plan()` continues where the previous search stopped instead of
    re-deriving the tree from the goal.
    """

    def __init__(self, kb, goal, order_key=None):
        self.kb = kb
        self.goal = [int(goal)]
        self.order_key = order_key
        self.open = [Node(set(self.goal), [], [])]
        self.open[0].deriv = []
        self.closed = []
        self.n_pop = 0
        self.n_dropped = 0
        self.n_reopened = 0
        self.last_plan_node = None

    # ---------------------------------------------------------------- KB change
    def invalidate(self, cols):
        cols = {int(c) for c in cols}
        if not cols:
            return 0, 0

        def uses(node):
            return any(int(c) in cols for c, _ in getattr(node, "deriv", []))

        n_open = len(self.open)
        self.open = [n for n in self.open if not uses(n)]
        dropped = n_open - len(self.open)
        keep, reopen = [], []
        for n in self.closed:
            if uses(n):
                dropped += 1
                continue
            if cols & {int(x) for x in n.current}:
                reopen.append(n)
            else:
                keep.append(n)
        self.closed = keep
        self.open.extend(reopen)
        self.n_dropped += dropped
        self.n_reopened += len(reopen)
        return dropped, len(reopen)

    def reset(self):
        self.__init__(self.kb, self.goal[0], self.order_key)

    # ---------------------------------------------------------------- search
    def plan(self, time_limit=2.0, debug=False):
        """(ok, plan) like `plan_with_grasps`; continues from the stored lists."""
        ok, failed, sequence = self._search(time_limit, debug)
        if not ok or failed:
            return False, []
        return sequence_to_plan(self.kb, sequence, debug=debug)

    def _search(self, time_limit, debug):
        kb = self.kb
        for g in self.goal:
            if _clauses_of(kb, g) is None:
                return False, True, []
        start_t = time.time()
        t_expand0 = float(getattr(kb, "t_expand", 0.0))
        while self.open:
            self.n_pop += 1
            cur = min(self.open)
            self.open.remove(cur)
            self.closed.append(cur)
            lhs, choices, dead = [], [], False
            for lit in cur.current:
                clauses = _clauses_of(kb, lit)
                if clauses is None:
                    dead = True
                    break
                if clauses:
                    lhs.append(clauses)
                    choices.append(int(lit))
            if dead:
                continue
            if not lhs:
                # goal: every literal of `current` is graspable. Not recorded in
                # deriv: if one of them changes later the node is re-opened
                # (changed object in `current`), not dropped.
                self.last_plan_node = cur
                return True, False, _ordered_sequence(cur, self.order_key)
            spent = time.time() - start_t - (float(getattr(kb, "t_expand", 0.0)) - t_expand0)
            if spent > time_limit:
                return False, True, []
            graspable_lits = [int(l) for l in cur.current if int(l) not in choices]
            for combo in product(*[range(len(d)) for d in lhs]):
                child_current = set()
                deriv = list(getattr(cur, "deriv", [])) + [(l, ()) for l in graspable_lits]
                for j, d in enumerate(lhs):
                    child_current |= set(d[combo[j]])
                    deriv.append((choices[j], tuple(sorted(int(x) for x in d[combo[j]]))))
                if any(_clauses_of(kb, lit) is None for lit in child_current):
                    continue
                child_parents = cur.parents + cur.current
                child_levels = [list(l) for l in cur.levels] + [list(cur.current)]
                for lit in child_current:
                    if lit in child_parents:
                        child_parents.remove(lit)
                        for lvl in child_levels:
                            if lit in lvl:
                                lvl.remove(lit)
                                break
                child = Node(child_current, child_parents, child_levels)
                child.deriv = deriv
                if child in self.closed or child in self.open:
                    continue
                self.open.append(child)
        return True, True, []
