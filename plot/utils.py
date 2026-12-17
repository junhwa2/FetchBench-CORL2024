#!/usr/bin/env python3
"""Shared helpers for the CoRL paper results pipeline (plot/20260916).

Data loading, per-task oracle-pitch selection, and display constants (labels,
colors, markers). Imported as `mp` by compute_mAP.py and make_paper_result.py.
Not run directly.
"""
from __future__ import annotations

import csv
import glob
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))    # plot/ (scripts live here)
DATA_NAME = os.environ.get("DATA_DIR", "20260916")   # input eval-dump folder under plot/
DATA = os.path.join(HERE, DATA_NAME)                 # metrics csv + <DATA_NAME>_* run folders


def resolve_out(tag):
    """Deliverables folder plot/<DATA_NAME>_result_<tag>/ (tag = 'oracle' or a
    pitch value like '0.015'); an explicit OUT_DIR env overrides the name."""
    out = os.path.join(HERE, os.environ.get("OUT_DIR", f"{DATA_NAME}_result_{tag}"))
    os.makedirs(out, exist_ok=True)
    return out

BATCH = 128  # rows per batch for Time (s/batch)
MIN_PITCH = float(os.environ.get("MIN_PITCH", "0.01"))  # exclude pitches below this; env-overridable

# ---- display / style -------------------------------------------------------
# base method key -> display label. MC/OM/SAM3D differ only in scene input;
# all do collision checking with FCL, hence the "+FCL" suffix.
LABEL = {
    "vorm": "VORM (ours)",
    "fcl": "MC+FCL",       # marching cubes + FCL
    "occ": "OM+FCL",       # occupancy mapping + FCL
    "sam3d": "SAM3D+FCL",
    "grn": "GRN",
    "cbn": "CabiNet",
}
MAIN_ORDER = ["vorm", "fcl", "occ", "sam3d", "grn", "cbn"]
ANALYTIC = ["fcl", "occ", "sam3d"]
CONTINUOUS = {"vorm", "grn", "cbn"}  # continuous scores (real ranking); analytic are binary -> dagger mAP

COLOR = {
    "vorm": "#d1495b",   # ours - warm red, stands out
    "fcl": "#2a78d6",
    "occ": "#2e8b57",
    "sam3d": "#e08e0b",
    "grn": "#9467bd",    # purple (distinct from the gray iso-F1/grid lines)
    "cbn": "#c0c0c0",
}
MARKER = {"vorm": "*", "fcl": "o", "occ": "s", "sam3d": "^", "grn": "x", "cbn": "d"}
# marker edge width (default 1.0): stroke markers ('x') need extra weight to
# match the visual heft of the filled ones, in plots and legends alike
MARKER_EW = {"grn": 2.2}
INK, GRID = "#1f1f1e", "#e3e3e1"


# ---- parsing helpers -------------------------------------------------------
def parse_method(m: str):
    """'fcl_urdf_0.01' -> ('fcl','urdf',0.01); 'vorm'->('vorm',None,None)."""
    mm = re.match(r"^(fcl|occ|sam3d)_(urdf|pc)_([0-9.]+)$", m)
    if mm:
        return mm.group(1), mm.group(2), float(mm.group(3))
    return m, None, None


def read_csv_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_totals(csv_name):
    """method-string -> {'f1':float, 'wall_per_row':float or None}."""
    path = os.path.join(DATA, csv_name)
    out = {}
    for r in read_csv_rows(path):
        wpr = r.get("wall_per_row", "")
        out[r["method"]] = {
            "f1": float(r["f1"]),
            "wall_per_row": float(wpr) if wpr not in ("", None) else None,
        }
    return out


def run_dirs():
    """Return list of run folder paths (all subdirectories) under DATA."""
    return [d for d in sorted(glob.glob(os.path.join(DATA, "*"))) if os.path.isdir(d)]


def method_of_dir(d):
    """Read the method string from any per-category csv inside the run dir."""
    for name in ("collision_per_category_metrics.csv", "feasibility_per_category_metrics.csv"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            rows = read_csv_rows(p)
            if rows:
                return rows[0]["method"]
    return None


def dir_for_method(method_str):
    for d in run_dirs():
        if method_of_dir(d) == method_str:
            return d
    return None


def bin_f1(run_dir, kind, bin_col, bin_val, want_col="f1"):
    """Pull f1 for a given bin from a per_* csv. kind in {collision,feasibility},
    file inferred by bin_col ('vis_bin' or 't_bin')."""
    fname = {
        "vis_bin": f"{kind}_per_visibility_metrics.csv",
        "t_bin": f"{kind}_per_t_bin_metrics.csv",
    }[bin_col]
    p = os.path.join(run_dir, fname)
    if not os.path.exists(p):
        return None
    for r in read_csv_rows(p):
        if r.get(bin_col) == bin_val:
            v = r.get(want_col, "")
            return float(v) if v not in ("", None) else None
    return None


# ---- select oracle pitch ---------------------------------------------------
def select_oracle(totals_obs, totals_feas):
    """For each analytic base method (urdf geom, pitch >= MIN_PITCH), pick the
    pitch maximizing F1, separately for obstruction and feasibility. Returns:
    base -> {'obs':(method_str,pitch,f1), 'feas':(method_str,pitch,f1)}."""
    best = {b: {"obs": None, "feas": None} for b in ANALYTIC}
    for task, totals in (("obs", totals_obs), ("feas", totals_feas)):
        cand = defaultdict(list)  # base -> [(pitch, f1, method_str)]
        for mstr, d in totals.items():
            base, geom, pitch = parse_method(mstr)
            if base in ANALYTIC and geom == "urdf" and pitch >= MIN_PITCH:
                cand[base].append((pitch, d["f1"], mstr))
        for base, lst in cand.items():
            pitch, f1, mstr = max(lst, key=lambda x: x[1])
            best[base][task] = (mstr, pitch, f1)
    return best
