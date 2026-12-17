#!/usr/bin/env python3
"""Generate only the paper TABLES (no figures) from a plot/<DATA_DIR> eval dump.

Thin wrapper around make_paper_result.py — same loaders, pitch selection and
cell formatting, so the outputs are byte-identical to a full run. Use it to
iterate on table content/captions without re-rendering the figures.

Usage
-----
    cd plot && python make_paper_result_table.py          # tables @ oracle pitch
    python make_paper_result_table.py --pitch 0.015       # tables @ fixed pitch
    DATA_DIR=<name> python make_paper_result_table.py     # plot/<name>/ -> plot/<name>_result/
    OUT_DIR=<name> python make_paper_result_table.py      # write tables to plot/<name>/ instead
    MIN_PITCH=0.005 python make_paper_result_table.py     # widen the oracle pitch range

Writes to plot/<DATA_DIR>_result_<mode>/ — the FOLDER records the --pitch mode
(oracle | pitch value, e.g. 20260918_result_oracle / 20260918_result_0.015):

    results_main_table.{md,tex}             two tables: A = Obs/Feas P/R/F1/AP + Time,
                                            B = Obs F1 by visibility/clutter (fig_breakdown)
    results_main_table_flat.tex             table A with a flat header (alternative)
"""
import argparse
import os

import make_paper_result as mpr
import utils as mp


def main():
    ap = argparse.ArgumentParser(description="Generate paper tables only.")
    ap.add_argument("--pitch", default="oracle",
                    help="analytic pitch for the tables: 'oracle' (per-task best-F1 "
                         "pitch, default) or a float like 0.015 (both tasks pinned); "
                         "the output filename records the choice.")
    args = ap.parse_args()

    obs = mpr.load_full("collision_metrics.csv")
    feas = mpr.load_full("feasibility_metrics.csv")
    tot_obs = mp.load_totals("collision_metrics.csv")
    tot_feas = mp.load_totals("feasibility_metrics.csv")

    mode = "oracle" if args.pitch == "oracle" else float(args.pitch)
    mpr._set_out(mode)
    sel = (mp.select_oracle(tot_obs, tot_feas) if mode == "oracle"
           else mpr.fixed_pitch_oracle(tot_obs, tot_feas, mode))
    rows = mpr.build_rows(obs, feas, sel)

    outputs = [*mpr.write_table(rows, mpr.breakdown_data(sel, "obs"), mode)]
    print("Written to", os.path.relpath(mpr.OUT, mpr.HERE) + "/:")
    for p in outputs:
        print("  ", os.path.basename(p))


if __name__ == "__main__":
    main()
