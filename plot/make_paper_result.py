#!/usr/bin/env python3
"""Generate the CoRL paper deliverables for the FetchBench obstruction benchmark.

Usage
-----
    cd plot && python make_paper_result.py            # tables + figures @ oracle pitch
    python make_paper_result.py --pitch 0.015         # tables + breakdown figures @ fixed pitch
    python make_paper_result.py --figs separate       # figures: separate | combined | both (default)
    DATA_DIR=<name> python make_paper_result.py       # use plot/<name>/ -> plot/<name>_result/
    OUT_DIR=<name> python make_paper_result.py        # write deliverables to plot/<name>/ instead
    MIN_PITCH=0.005 python make_paper_result.py       # widen the oracle/sweep pitch range

Reads the eval-pipeline CSVs in plot/<DATA_DIR>/ (collision_metrics.csv incl. the
per-grasp `map` column written by pred_stat, feasibility_metrics.csv, and the
per-run <DATA_DIR>_* folders; DATA_DIR defaults to 20260916) and writes to
plot/<DATA_DIR>_result_<mode>/ — the FOLDER records the --pitch mode
(oracle | pitch value, e.g. 20260918_result_oracle / 20260918_result_0.015):

    results_main_table.{md,tex}             two tables: A = Obs/Feas P/R/F1/AP + Time,
                                            B = Obs F1 by occlusion/clutter (fig_breakdown)
    results_main_table_flat.tex             table A with a flat header (alternative)
    fig_breakdown.png                       F1 across occlusion | clutter (broken y-axis)
    fig_pitch.png                           F1 across pitch | PR curve (full sweep, mode-invariant)
    fig_combined.png                        1x3: occlusion | clutter | F1 across pitch

Methods: VORM (ours) vs analytic MC+FCL/OM+FCL/SAM3D+FCL (per-task oracle pitch)
and learning baselines GRN/CabiNet. Shared data/oracle helpers live in utils.py.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import utils as mp        # noqa: E402  data/oracle/style helpers

OUT = None  # per-run output folder, set by _set_out(mode) in main()
BATCH = mp.BATCH
L, C, MK, EW = mp.LABEL, mp.COLOR, mp.MARKER, mp.MARKER_EW
ORDER, ANALYTIC = mp.MAIN_ORDER, mp.ANALYTIC
INK, GRID = mp.INK, mp.GRID

# Font sizes (pt), tuned so the 13 in separate figures stay legible when printed
# full-width (~7 in, ~54%) in a 2-column paper. fig_combined draws at the same
# pt sizes (COMB_S=1.0); being 1.5x wider, its printed text is correspondingly
# smaller at the same page width.
FONT = dict(base=17, label=20, caption=18, clabel=14, annot=13)
COMB_S = 1.0
DPI = 300  # PNG export resolution; layout is inch/pt/fraction-based, so dpi only scales pixels


def _apply_rc(s=1.0):
    plt.rcParams.update({
        "font.size": FONT["base"] * s, "axes.labelsize": FONT["label"] * s,
        "xtick.labelsize": FONT["base"] * s, "ytick.labelsize": FONT["base"] * s,
        "legend.fontsize": FONT["base"] * s,
    })

# occlusion = 1 - visibility, so occlusion quartile Qk = csv vis_bin Q(5-k):
# VIS lists the csv visibility bins in occlusion order, ticks label occlusion ranges
VIS = ["Q4", "Q3", "Q2", "Q1"]
CLUT = ["low", "mid", "high"]
VIS_TICKS = ["Q1 (0-.25)", "Q2 (.25-.5)", "Q3 (.5-.75)", "Q4 (.75-1)"]
CLUT_TICKS = ["Low", "Mid", "High"]

# shared, compact layout so fig_pitch and fig_breakdown have identical panel boxes
FIGSIZE = (13.0, 5.0)
GS = dict(left=0.095, right=0.99, top=0.875, bottom=0.20, wspace=0.20)
LEGEND_Y = 0.975   # legend above the panels
CAPTION_Y = 0.03   # caption below the panels
# combined 1x3 figure (breakdown a,b + broken pitch panel): 1.5x wider. top/bottom
# leave ~30 px to the legend and ~42 px ticks-to-caption at dpi 200 (measured).
FIGSIZE_COMB = (19.5, 5.0)
GS_COMB = dict(left=0.048, right=0.995, top=0.855, bottom=0.16, wspace=0.17)
CAPTION_Y_COMB = 0.04


def _top_legend(fig, bases, ncol, s=1.0, y=LEGEND_Y):
    """Common horizontal legend just above the panels."""
    handles = [Line2D([0], [0], color=C[b], marker=("*" if b == "vorm" else MK[b]),
                      linewidth=(3.0 if b == "vorm" else 2.0) * s,
                      markeredgewidth=EW.get(b, 1.0) * s,
                      markersize=(17 if b == "vorm" else 10) * s, label=L[b]) for b in bases]
    fig.legend(handles=handles, loc="upper center", ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, y))


def _bottom_caption(fig, ax, text, y=CAPTION_Y, s=1.0):
    """Panel caption centered just below the panel (uses the axis x-extent)."""
    pos = ax.get_position()
    fig.text((pos.x0 + pos.x1) / 2, y, text, ha="center", va="center",
             fontsize=FONT["caption"] * s)


# ------------------------------- loaders ------------------------------------
def load_full(csv_name):
    """Per-method metrics from an eval-pipeline CSV. `map` (per-grasp mAP,
    written by pred_stat for collision) is optional — absent in feasibility."""
    out = {}
    with open(os.path.join(mp.DATA, csv_name), newline="") as f:
        for r in csv.DictReader(f):
            wpr = r.get("wall_per_row", "")
            out[r["method"]] = {
                "p": float(r["precision"]), "r": float(r["recall"]),
                "f1": float(r["f1"]), "ap": float(r["ap"]),
                "map": float(r["map"]) if r.get("map") not in ("", None) else None,
                "wpr": float(wpr) if wpr not in ("", None) else None,
            }
    return out


def oracle_mstr(base, oracle, task):
    if base in ("vorm", "grn", "cbn"):
        return base
    key = "obs" if task == "obs" else "feas"
    return oracle[base][key][0] if oracle[base][key] else None


# ------------------------------- table --------------------------------------
def fnum(v, nd=3):
    return "" if v is None or v == "" else f"{float(v):.{nd}f}"


def build_rows(obs, feas, oracle):
    rows = {}
    for b in ORDER:
        e = {"obs": None, "feas": None, "obs_map": "", "feas_map": "",
             "map_bin": b not in mp.CONTINUOUS, "time": None,
             "obs_pitch": None, "feas_pitch": None}
        om, fm = oracle_mstr(b, oracle, "obs"), oracle_mstr(b, oracle, "feas")
        if om and om in obs:
            e["obs"] = obs[om]
            if b in ANALYTIC:
                e["obs_pitch"] = mp.parse_method(om)[2]
            wpr = obs[om]["wpr"]
            e["time"] = wpr * BATCH if wpr else None
            # obstruction ranking metric = dataset AP (`ap` column), same as feas
            e["obs_map"] = obs[om]["ap"]
        if fm and fm in feas:
            e["feas"] = feas[fm]
            if b in ANALYTIC:
                e["feas_pitch"] = mp.parse_method(fm)[2]
            # feasibility ranking metric = dataset AP (`ap` column)
            e["feas_map"] = feas[fm]["ap"]
        # time fallback for cbn/grn from timing.json
        if e["time"] is None:
            e["time"] = _timing_fallback(b)
        rows[b] = e
    return rows


def _timing_fallback(base):
    import json
    import glob
    for d in mp.run_dirs():
        if mp.method_of_dir(d) == base:
            for tj in glob.glob(os.path.join(d, "timing.json")):
                try:
                    with open(tj) as f:
                        wpr = json.load(f).get("wall_per_row")
                        return wpr * BATCH if wpr else None
                except Exception:
                    return None
    return None


# cell formatting shared by tables A and B ------------------------------------
def _best(rows, task, key):
    """Best value of a fair column (P/R/F1) among all methods present."""
    vals = [rows[b][task][key] for b in ORDER if rows[b][task]]
    return max(vals) if vals else None


def _md_cell(v, best, bold_row):
    if v is None or v == "":
        return "—"
    s = fnum(v)
    if best is not None and abs(float(v) - best) < 1e-9:
        s = f"<u>{s}</u>"
    if bold_row:
        s = f"**{s}**"
    return s


def _md_map(e, v, bold_row, best=None):
    if v is None or v == "":
        return "—"
    s = fnum(v)
    if best is not None and abs(float(v) - best) < 1e-9:
        s = f"<u>{s}</u>"
    s += "†" if e["map_bin"] else ""
    return f"**{s}**" if bold_row else s


def _tex_cell(v, best, bold):
    if v is None or v == "":
        return "--"
    s = fnum(v)
    if best is not None and abs(float(v) - best) < 1e-9:
        s = r"\underline{" + s + "}"
    return (r"\textbf{" + s + "}") if bold else s


def _tex_map(e, v, bold, best=None):
    if v is None or v == "":
        return "--"
    s = fnum(v)
    if best is not None and abs(float(v) - best) < 1e-9:
        s = r"\underline{" + s + "}"
    s += r"$^\dagger$" if e["map_bin"] else ""
    return (r"\textbf{" + s + "}") if bold else s


def _col_bests(rows):
    """Best per main-table column: max for P/R/F1 and mAP/AP, min for Time."""
    mo = [rows[b]["obs_map"] for b in ORDER if rows[b]["obs_map"] not in (None, "")]
    mf = [rows[b]["feas_map"] for b in ORDER if rows[b]["feas_map"] not in (None, "")]
    ts = [rows[b]["time"] for b in ORDER if rows[b]["time"] is not None]
    return dict(bo={k: _best(rows, "obs", k) for k in ("p", "r", "f1")},
                bf={k: _best(rows, "feas", k) for k in ("p", "r", "f1")},
                bmo=max(mo) if mo else None, bmf=max(mf) if mf else None,
                bt=min(ts) if ts else None)


def _main_md_rows(rows):
    """Markdown body rows of the 10-column main table."""
    bb = _col_bests(rows)
    bo, bf = bb["bo"], bb["bf"]
    lines = []
    for b in ORDER:
        e = rows[b]
        o, fe = e["obs"], e["feas"]
        bold = (b == "vorm")
        name = f"**{L[b]}**" if bold else L[b]
        lines.append("| " + name + " | "
                     + _md_cell(o["p"] if o else None, bo["p"], bold) + " | "
                     + _md_cell(o["r"] if o else None, bo["r"], bold) + " | "
                     + _md_cell(o["f1"] if o else None, bo["f1"], bold) + " | "
                     + _md_map(e, e["obs_map"], bold, bb["bmo"]) + " | "
                     + _md_cell(fe["p"] if fe else None, bf["p"], bold) + " | "
                     + _md_cell(fe["r"] if fe else None, bf["r"], bold) + " | "
                     + _md_cell(fe["f1"] if fe else None, bf["f1"], bold) + " | "
                     + _md_map(e, e["feas_map"], bold, bb["bmf"]) + " | "
                     + _md_cell(e["time"], bb["bt"], bold) + " |\n")
    return lines


def _main_tex_rows(rows):
    """LaTeX body rows of the 10-column main table."""
    bb = _col_bests(rows)
    bo, bf = bb["bo"], bb["bf"]
    body = []
    for b in ORDER:
        e = rows[b]
        o, fe = e["obs"], e["feas"]
        bold = (b == "vorm")
        cells = [_tex_cell(o["p"] if o else None, bo["p"], bold),
                 _tex_cell(o["r"] if o else None, bo["r"], bold),
                 _tex_cell(o["f1"] if o else None, bo["f1"], bold),
                 _tex_map(e, e["obs_map"], bold, bb["bmo"]),
                 _tex_cell(fe["p"] if fe else None, bf["p"], bold),
                 _tex_cell(fe["r"] if fe else None, bf["r"], bold),
                 _tex_cell(fe["f1"] if fe else None, bf["f1"], bold),
                 _tex_map(e, e["feas_map"], bold, bb["bmf"]),
                 _tex_cell(e["time"], bb["bt"], bold)]
        name = (r"\textbf{" + L[b] + "}") if bold else L[b]
        body.append(name + " & " + " & ".join(cells) + " \\\\\n")
    return body


# grouped 2-row header + midrules of the 10-column main table (tex)
MAIN_TEX_GROUP_HEADER = (
    "\\multirow{2}{*}{Method} & \\multicolumn{4}{c}{Obstruction} & "
    "\\multicolumn{4}{c}{Feasibility} & \\multirow{2}{*}{Time (s/b)} \\\\\n"
    "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
    " & P & R & F1 & AP & P & R & F1 & AP & \\\\\n\\midrule\n")


def _mode_tag(mode):
    """Output-FOLDER suffix recording the --pitch mode: 'oracle' or the pitch
    value (e.g. '0.015') — plot/<DATA_DIR>_result_<tag>/."""
    return "oracle" if mode == "oracle" else f"{mode:g}"


def _set_out(mode):
    """Resolve and set the per-run output folder for this module's writers."""
    global OUT
    OUT = mp.resolve_out(_mode_tag(mode))
    return OUT


def write_table(rows, brk, mode):
    """results_main_table.{md,tex} (+ _flat.tex) — always TWO tables:
    (A) the 10-column main table, (B) the fig_breakdown content as a table.
    mode == "oracle": analytic baselines at their per-task oracle pitch;
    mode == float:    both tasks pinned to that pitch. The mode lives in the
    output FOLDER name (and the captions), not in the filenames."""
    fixed = mode != "oracle"
    p = f"{mode:g}" if fixed else None
    base = "results_main_table"
    bases_b = [b for b in ("vorm", "fcl", "occ", "sam3d", "grn") if b in brk]  # fig set (no cbn)

    def col_best(key, i):
        vals = [brk[b][key][i] for b in bases_b if brk[b][key][i] is not None]
        return max(vals) if vals else None

    bests_b = ([col_best("vis", i) for i in range(len(VIS))]
               + [col_best("clutter", i) for i in range(len(CLUT))])
    pitch_md = (f"MC/OM/SAM3D use a fixed pitch of {p} m for both tasks."
                if fixed else
                "Analytic baselines use their per-task oracle (best-F1) pitch.")

    md_path = os.path.join(OUT, base + ".md")
    with open(md_path, "w") as f:
        f.write("# Main Results — analytic pitch: "
                + (f"fixed {p} m" if fixed else "per-task oracle") + "\n\n")
        f.write("## Table A — Main results\n\n")
        f.write("**P/R/F1** are the primary comparison at a fixed operating point (threshold 0.5), "
                "micro-averaged over per-object collision decisions — fully comparable across methods. "
                "**AP** additionally reports threshold-free ranking (Obs: micro AP over per-object "
                "collision decisions; Feas: AP over grasps). VORM/GRN output continuous scores; "
                "**† geometric baselines are binary, so their AP equals the operating-point value "
                "R·P+(1−R)·prevalence, not score ranking**. " + pitch_md + " "
                "Time is per batch of 128 rows. **bold**=VORM (ours), <u>underline</u>=best "
                "per column (min for Time).\n\n")
        f.write("| Method | Obs P | Obs R | Obs F1 | Obs AP | Feas P | Feas R | Feas F1 | Feas AP | Time (s/b) |\n")
        f.write("|" + "---|" * 10 + "\n")
        f.writelines(_main_md_rows(rows))
        f.write("\n## Table B — Obstruction matched F1 by occlusion / clutter\n\n")
        f.write("Tabular form of fig_breakdown (CabiNet excluded as in the figure). "
                "Occlusion = 1 − visibility. "
                "**Prevalence-matched F1**: each bin is resampled to a common target "
                "prevalence (10-seed mean), so values are comparable across bins.\n\n")
        f.write("| Method | " + " | ".join(VIS_TICKS) + " | " + " | ".join(CLUT_TICKS) + " |\n")
        f.write("|" + "---|" * (1 + len(VIS) + len(CLUT)) + "\n")
        for b in bases_b:
            bold = (b == "vorm")
            name = f"**{L[b]}**" if bold else L[b]
            vals = brk[b]["vis"] + brk[b]["clutter"]
            f.write("| " + name + " | "
                    + " | ".join(_md_cell(v, bb, bold) for v, bb in zip(vals, bests_b)) + " |\n")

    # LaTeX (booktabs+multirow), two header variants of table A; BOTH files also
    # carry table B, so include only ONE of the two .tex files:
    #   <base>.tex       table A with grouped 2-row header (multirow Method/Time)
    #   <base>_flat.tex  table A with flat single-row header (like the md)
    body = _main_tex_rows(rows)

    note = ("P/R/F1: fixed-threshold (0.5) operating point. AP: threshold-free "
            "ranking; $^\\dagger$ = binary baseline (operating-point value, not "
            "ranking). bold = VORM (ours); underline = best per column (min for Time). "
            + (f"Analytic baselines fixed at pitch {p} m in both tables."
               if fixed else
               "Analytic baselines at their per-task oracle (best-F1) pitch.")
            + "\n")
    cap_a = (f"Main results with analytic baselines at a fixed mesh/voxel pitch of {p}\\,m."
             if fixed else "Main results for the Obstruction and Feasibility tasks.")
    preamble = ("\\begin{table*}[t]\n\\centering\n"
                "\\caption{" + cap_a + "}\n"
                "\\label{tab:main}\n\\begin{tabular}{l cccc cccc c}\n\\toprule\n")
    closing = "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"

    cap_b = ("Obstruction prevalence-matched F1 (each bin resampled to a common "
             "target prevalence; 10-seed mean) across object occlusion quartiles "
             "(occlusion = 1 - visibility; Q1--Q4 = 0--.25, .25--.5, .5--.75, .75--1) "
             "and clutter levels; "
             "analytic baselines at "
             + (f"pitch {p}\\,m." if fixed else "their obstruction oracle pitch."))
    table_b = ["\\begin{table*}[t]\n\\centering\n",
               "\\caption{" + cap_b + "}\n",
               "\\label{tab:breakdown}\n\\begin{tabular}{l cccc ccc}\n\\toprule\n",
               "\\multirow{2}{*}{Method} & \\multicolumn{4}{c}{Occlusion quartile} & "
               "\\multicolumn{3}{c}{Clutter} \\\\\n",
               "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}\n",
               " & Q1 & Q2 & Q3 & Q4 & Low & Mid & High \\\\\n\\midrule\n"]
    for b in bases_b:
        bold = (b == "vorm")
        name = (r"\textbf{" + L[b] + "}") if bold else L[b]
        vals = brk[b]["vis"] + brk[b]["clutter"]
        table_b.append(name + " & "
                       + " & ".join(_tex_cell(v, bb, bold) for v, bb in zip(vals, bests_b))
                       + " \\\\\n")
    table_b.append(closing)

    tex_path = os.path.join(OUT, base + ".tex")
    with open(tex_path, "w") as f:
        f.write("% requires \\usepackage{booktabs} and \\usepackage{multirow}. " + note)
        f.write(preamble)
        f.write(MAIN_TEX_GROUP_HEADER)
        f.writelines(body)
        f.write(closing)
        f.write("\n")
        f.writelines(table_b)

    flat_path = os.path.join(OUT, base + "_flat.tex")
    with open(flat_path, "w") as f:
        f.write("% requires \\usepackage{booktabs} and \\usepackage{multirow}. Flat-header "
                "alternative of " + base + ".tex (include only one). " + note)
        f.write(preamble)
        f.write("Method & Obs P & Obs R & Obs F1 & Obs AP & "
                "Feas P & Feas R & Feas F1 & Feas AP & Time (s/b) \\\\\n\\midrule\n")
        f.writelines(body)
        f.write(closing)
        f.write("\n")
        f.writelines(table_b)
    return md_path, tex_path, flat_path


# --------------------------- fixed-pitch selector ---------------------------
def fixed_pitch_oracle(tot_obs, tot_feas, pitch):
    """oracle-shaped selector pinning every analytic base to `pitch` for both
    tasks — drop-in for select_oracle's result in build_rows/breakdown_data."""
    best = {b: {"obs": None, "feas": None} for b in ANALYTIC}
    for task, totals in (("obs", tot_obs), ("feas", tot_feas)):
        for b in ANALYTIC:
            mstr = f"{b}_urdf_{pitch:g}"
            if mstr in totals:
                best[b][task] = (mstr, pitch, totals[mstr]["f1"])
    return best


# ------------------------------- breakdown fig ------------------------------
def breakdown_data(sel, task):
    """base -> {'vis':[...], 'clutter':[...]} of PREVALENCE-MATCHED F1 per bin
    (`f1_matched`: each bin resampled to the CSV's common target prevalence,
    10-seed mean — comparable across bins, unlike the natural f1).
    `sel` is a pitch selector: select_oracle's result or fixed_pitch_oracle's."""
    kind = "collision" if task == "obs" else "feasibility"
    out = {}
    for b in ORDER:
        mstr = oracle_mstr(b, sel, task)
        if not mstr:
            continue
        d = mp.dir_for_method(mstr)
        if not d:
            continue
        vis = [mp.bin_f1(d, kind, "vis_bin", q, want_col="f1_matched") for q in VIS]
        clut = [mp.bin_f1(d, kind, "t_bin", c, want_col="f1_matched") for c in CLUT]
        if any(v is not None for v in vis) or any(v is not None for v in clut):
            out[b] = {"vis": vis, "clutter": clut}
    return out


def _plot_series(a, data, key, ticks, s=1.0):
    x = list(range(len(ticks)))
    for b in ORDER:
        if b not in data:
            continue
        y = data[b][key]
        xs = [i for i, v in enumerate(y) if v is not None]
        ys = [v for v in y if v is not None]
        if not ys:
            continue
        lw = (3.2 if b == "vorm" else 1.8) * s
        ms = (13 if b == "vorm" else 7) * s
        z = 5 if b == "vorm" else 2
        a.plot(xs, ys, marker=MK[b], color=C[b], linewidth=lw, markersize=ms,
               markeredgewidth=EW.get(b, 1.0) * s, zorder=z, label=L[b])
    return x


def _break_style(ax_t, ax_b, s=1.0):
    """Shared broken-y-axis cosmetics: grids, hidden joint spines, diagonal marks."""
    ax_t.tick_params(labelbottom=False, bottom=False)
    for a in (ax_t, ax_b):
        a.grid(True, color=GRID, linewidth=0.9 * s)
        a.set_axisbelow(True)
    ax_t.spines["bottom"].set_visible(False)
    ax_b.spines["top"].set_visible(False)
    # diagonal axis-break marks (bottom axis ~1/3 height → 3x vertical extent)
    d = 0.015
    kw = dict(transform=ax_t.transAxes, color=INK, clip_on=False, lw=1.2 * s)
    ax_t.plot((-d, +d), (-d, +d), **kw)
    ax_t.plot((1 - d, 1 + d), (-d, +d), **kw)
    db = d * 3
    kw.update(transform=ax_b.transAxes)
    ax_b.plot((-d, +d), (1 - db, 1 + db), **kw)
    ax_b.plot((1 - d, 1 + d), (1 - db, 1 + db), **kw)


def _broken_panel(fig, gsc, data, key, ticks, s=1.0):
    """Broken y-axis panel: top = main methods, bottom = GRN, with axis-break marks."""
    ax_t = fig.add_subplot(gsc[0])
    ax_b = fig.add_subplot(gsc[1], sharex=ax_t)
    _plot_series(ax_t, data, key, ticks, s=s)
    x = _plot_series(ax_b, data, key, ticks, s=s)
    main = [v for b in ORDER if b != "grn" and b in data for v in data[b][key] if v is not None]
    grn = [v for v in (data["grn"][key] if "grn" in data else []) if v is not None]
    ax_t.set_ylim(min(main) - 0.02, max(main) + 0.02)
    ax_b.set_ylim((min(grn) - 0.02, max(grn) + 0.02) if grn else (0.28, 0.42))
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(ticks)
    _break_style(ax_t, ax_b, s=s)
    return ax_t, ax_b


def fig_breakdown(sel):
    """Obstruction-only robustness breakdown with broken y-axis (main vs GRN).
    Analytic pitch follows `sel` (--pitch, recorded in the folder name).

    No x-axis label (categorical ticks), so the figure is a touch shorter and the
    caption sits closer to the ticks — matching fig_pitch's xlabel-to-caption gap.
    """
    _apply_rc()
    obs = breakdown_data(sel, "obs")
    fig = plt.figure(figsize=(13.0, 4.75))
    outer = fig.add_gridspec(1, 2, left=0.095, right=0.99, top=0.87, bottom=0.165, wspace=0.20)
    gs0 = outer[0, 0].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
    gs1 = outer[0, 1].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
    t0, _ = _broken_panel(fig, gs0, obs, "vis", VIS_TICKS)
    t1, _ = _broken_panel(fig, gs1, obs, "clutter", CLUT_TICKS)
    t0.set_ylabel("Obs F1")
    t1.set_ylabel("Obs F1")
    _top_legend(fig, ["vorm", "fcl", "occ", "sam3d", "grn"], ncol=5)
    _bottom_caption(fig, t0, "(a) F1 across object occlusion quartiles", y=0.05)
    _bottom_caption(fig, t1, "(b) F1 across clutter levels", y=0.05)
    p = os.path.join(OUT, "fig_breakdown.png")
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    return p


# ------------------------------- pitch fig ----------------------------------
def sweep_pr(metrics):
    """base -> sorted list of dict(pitch, p, r, f1) for analytic urdf."""
    out = {b: [] for b in ANALYTIC}
    for mstr, d in metrics.items():
        base, geom, pitch = mp.parse_method(mstr)
        if base in ANALYTIC and geom == "urdf" and pitch >= mp.MIN_PITCH:
            out[base].append({"pitch": pitch, "p": d["p"], "r": d["r"], "f1": d["f1"]})
    for b in out:
        out[b].sort(key=lambda x: x["pitch"])
    return out


def _draw_iso_f1(a, levels, xlim, ylim, s=1.0):
    """Draw iso-F1 contours (F1=2PR/(P+R)) with inline rotated labels on the curves."""
    R = np.linspace(max(xlim[0], 1e-3), xlim[1], 400)
    P = np.linspace(max(ylim[0], 1e-3), ylim[1], 400)
    RR, PP = np.meshgrid(R, P)
    with np.errstate(divide="ignore", invalid="ignore"):
        F = 2 * RR * PP / (RR + PP)
    cs = a.contour(RR, PP, F, levels=levels, colors="#9a9a9a", linewidths=1.0 * s,
                   linestyles="dashed", zorder=1)
    a.clabel(cs, inline=True, inline_spacing=8, fontsize=FONT["clabel"] * s,
             fmt={lv: f"F1={lv:.2f}" for lv in levels})


PITCH_TICKS = (0.01, 0.015, 0.02, 0.025, 0.03)


def _panel_pitch_curves(ax, swo, rows, s=1.0):
    """Analytic F1-vs-pitch sweep curves + VORM horizontal line (no pitch param)."""
    for b in ANALYTIC:
        pts = swo[b]
        ax.plot([p["pitch"] for p in pts], [p["f1"] for p in pts], marker=MK[b], color=C[b],
                linewidth=2.2 * s, markersize=8 * s)
    ax.axhline(rows["vorm"]["obs"]["f1"], color=C["vorm"], linewidth=3.0 * s)


def _panel_pitch_f1(ax, swo, rows, s=1.0):
    """Single-axis pitch panel (fig_pitch a): curves + VORM line, no GRN."""
    _panel_pitch_curves(ax, swo, rows, s=s)
    ax.set_xticks(list(PITCH_TICKS))
    ax.set_xticklabels([f"{t:.3f}" for t in PITCH_TICKS])
    ax.set_xlabel("pitch (m)")
    ax.set_ylabel("Obs F1")
    ax.grid(True, color=GRID, linewidth=0.9 * s)
    ax.set_axisbelow(True)


def _panel_pitch_broken(fig, gsc, swo, rows, s=1.0):
    """Broken-y-axis pitch panel (fig_combined c): top = analytic curves + VORM
    line, bottom = GRN line (VORM/GRN have no pitch parameter)."""
    ax_t = fig.add_subplot(gsc[0])
    ax_b = fig.add_subplot(gsc[1], sharex=ax_t)
    _panel_pitch_curves(ax_t, swo, rows, s=s)
    grn = rows["grn"]["obs"]["f1"]
    ax_b.axhline(grn, color=C["grn"], linewidth=1.8 * s)
    f1s = [p["f1"] for b in ANALYTIC for p in swo[b]] + [rows["vorm"]["obs"]["f1"]]
    ax_t.set_ylim(min(f1s) - 0.02, max(f1s) + 0.02)
    ax_b.set_ylim(grn - 0.02, grn + 0.02)
    ax_b.set_xticks(list(PITCH_TICKS))
    ax_b.set_xticklabels([f"{t:.3f}" for t in PITCH_TICKS])
    _break_style(ax_t, ax_b, s=s)
    return ax_t, ax_b


def fig_pitch(obs_metrics, rows):
    """Obstruction-only pitch analysis: (a) F1 vs pitch, (b) PR operating points with iso-F1.
    Each PR marker is annotated with its pitch (m)."""
    _apply_rc()
    swo = sweep_pr(obs_metrics)
    fig = plt.figure(figsize=FIGSIZE)
    gs = fig.add_gridspec(1, 2, **GS)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # (a) F1 vs pitch
    _panel_pitch_f1(ax_a, swo, rows)

    # (b) PR operating points (analytic solid lines = pitch sweep; VORM single point)
    rs, ps = [], []
    for b in ANALYTIC:
        pts = swo[b]
        xr = [p["r"] for p in pts]
        yp = [p["p"] for p in pts]
        ax_b.plot(xr, yp, marker=MK[b], color=C[b], linewidth=2.0, markersize=9,
                  linestyle="-", zorder=3)
        rs += xr
        ps += yp
    vr, vp = rows["vorm"]["obs"]["r"], rows["vorm"]["obs"]["p"]
    rs.append(vr)
    ps.append(vp)
    rm = (max(rs) - min(rs)) * 0.14 + 0.008
    pm = (max(ps) - min(ps)) * 0.14 + 0.008
    xlim = (min(rs) - rm, max(rs) + rm)
    ylim = (min(ps) - pm, max(ps) + pm)
    # 0.95 omitted: its curve only clips the top-right corner, so its enlarged
    # label cannot fit inside the axes
    _draw_iso_f1(ax_b, [0.80, 0.85, 0.90], xlim, ylim)
    # annotate only min/max pitch per curve, offset outward (fine→up-left, coarse→down-right)
    # min/max pitch labels; per-method offsets so SAM3D clears the MC/OM cluster
    # min labels go down-left (curves run down-right, so that side is empty and
    # clear of the VORM star / iso-F1 labels in both the 20260916 and 20260918 data)
    lab_off = {
        "fcl":   ((-6, -8, "right", "top"),  (8, -12, "left", "top")),
        "occ":   ((-6, -12, "right", "top"), (8, -12, "left", "top")),
        "sam3d": ((0, -17, "center", "top"), (14, 1, "left", "center")),
    }
    for b in ANALYTIC:
        pts = swo[b]
        if not pts:
            continue
        for pt, (dx, dy, ha, va) in zip((pts[0], pts[-1]), lab_off[b]):
            ax_b.annotate(f"{pt['pitch']:g}", (pt["r"], pt["p"]), textcoords="offset points",
                          xytext=(dx, dy), fontsize=FONT["annot"], color=C[b], ha=ha, va=va,
                          zorder=5, clip_on=True)
    ax_b.scatter([vr], [vp], color=C["vorm"], marker="*", s=300, zorder=6)
    ax_b.set_xlim(*xlim)
    ax_b.set_ylim(*ylim)
    ax_b.set_xlabel("Obs Recall")
    ax_b.set_ylabel("Obs Precision")
    ax_b.grid(True, color=GRID, linewidth=0.9)
    ax_b.set_axisbelow(True)

    _top_legend(fig, ["vorm", "fcl", "occ", "sam3d"], ncol=4)
    _bottom_caption(fig, ax_a, "(a) F1 across mesh/voxel pitch")
    _bottom_caption(fig, ax_b, "(b) PR curve across mesh/voxel pitch")
    p = os.path.join(OUT, "fig_pitch.png")
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    return p


# ------------------------------- combined fig -------------------------------
def fig_combined(sel, obs_metrics, rows):
    """Combined 1x3 main figure: breakdown (a) visibility, (b) clutter + (c) F1 vs
    pitch, all with a broken y-axis (main methods on top, GRN below). Panels
    (a)/(b) follow `sel` (--pitch, recorded in the folder name); (c) is the full
    pitch sweep and mode-invariant."""
    s = COMB_S
    _apply_rc(s)
    obs = breakdown_data(sel, "obs")
    swo = sweep_pr(obs_metrics)
    fig = plt.figure(figsize=FIGSIZE_COMB)
    outer = fig.add_gridspec(1, 3, **GS_COMB)
    gs0 = outer[0, 0].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
    gs1 = outer[0, 1].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
    gs2 = outer[0, 2].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
    t0, b0 = _broken_panel(fig, gs0, obs, "vis", VIS_TICKS, s=s)
    t1, _ = _broken_panel(fig, gs1, obs, "clutter", CLUT_TICKS, s=s)
    t2, _ = _panel_pitch_broken(fig, gs2, swo, rows, s=s)
    # y quantity is Obs F1 in all three panels -> label the leftmost one only,
    # centered over the full broken extent (top axis ceiling .. GRN axis floor)
    t0.set_ylabel("Obs F1")
    pos_t, pos_b = t0.get_position(), b0.get_position()
    y_mid = ((pos_b.y0 + pos_t.y1) / 2 - pos_t.y0) / pos_t.height
    t0.yaxis.set_label_coords(-0.108, y_mid)
    _top_legend(fig, ["vorm", "fcl", "occ", "sam3d", "grn"], ncol=5, s=s)
    _bottom_caption(fig, t0, "(a) F1 across object occlusion quartiles", y=CAPTION_Y_COMB, s=s)
    _bottom_caption(fig, t1, "(b) F1 across clutter levels", y=CAPTION_Y_COMB, s=s)
    _bottom_caption(fig, t2, "(c) F1 across mesh/voxel pitch [m]", y=CAPTION_Y_COMB, s=s)
    p = os.path.join(OUT, "fig_combined.png")
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser(description="Generate paper tables and figures.")
    ap.add_argument("--pitch", default="oracle",
                    help="analytic pitch for the tables AND breakdown figures: "
                         "'oracle' (per-task best-F1 pitch, default) or a float like "
                         "0.015 (both tasks pinned); output filenames record the "
                         "choice. fig_pitch shows the full sweep and is mode-invariant.")
    ap.add_argument("--figs", choices=["separate", "combined", "both"], default="both",
                    help="separate = fig_breakdown + fig_pitch; combined = 1x3 fig_combined; "
                         "tables are always written (default: both)")
    args = ap.parse_args()

    obs = load_full("collision_metrics.csv")
    feas = load_full("feasibility_metrics.csv")
    tot_obs = mp.load_totals("collision_metrics.csv")
    tot_feas = mp.load_totals("feasibility_metrics.csv")
    oracle = mp.select_oracle(tot_obs, tot_feas)

    mode = "oracle" if args.pitch == "oracle" else float(args.pitch)
    _set_out(mode)
    sel = oracle if mode == "oracle" else fixed_pitch_oracle(tot_obs, tot_feas, mode)
    rows = build_rows(obs, feas, sel)  # figures only read the vorm row -> mode-invariant

    outputs = [*write_table(rows, breakdown_data(sel, "obs"), mode)]
    if args.figs in ("separate", "both"):
        outputs += [fig_breakdown(sel), fig_pitch(obs, rows)]
    if args.figs in ("combined", "both"):
        outputs.append(fig_combined(sel, obs, rows))
    print("Written to", os.path.relpath(OUT, HERE) + "/:")
    for p in outputs:
        print("  ", os.path.basename(p))


if __name__ == "__main__":
    main()
