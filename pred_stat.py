# python pred_stat.py --pred_root logs/20260910_214259_fcl_urdf_0.025 --label fcl_urdf_0.025
# python pred_stat.py --pred_root asset_release_v1.3/vorm_obstruction_260516 --label vorm
"""Metric computation over prediction h5 files (*_pred.h5).

Used two ways:
- imported by eval.py right after a prediction run (same CSV outputs as before)
- standalone CLI: recompute metrics from a folder of already-saved *_pred.h5
  files (e.g. an eval.py log_dir or an external VORM output folder)

Overall CSVs append to logs/{collision,feasibility}_metrics.csv; the
per-category / per-t-bin / per-visibility CSVs are written next to the pred
h5 files themselves.

Collision CSVs (overall / per-category / per-t-bin) carry a `map` column after
`ap`: mean per-grasp AP over each grasp's real object columns (padding
excluded). Do not append post-change runs to CSV files created before the
`map` column existed — the columns would misalign.
"""
import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
from torchmetrics.classification import (
    BinaryAveragePrecision,
    BinaryF1Score,
    BinaryPrecision,
    BinaryRecall,
    MultilabelAveragePrecision,
    MultilabelF1Score,
    MultilabelPrecision,
    MultilabelRecall,
)

# Result type alias: (label, pred, time, category, t_idx, n_cols)
# category: per-row str array; t_idx: per-row int array (parsed from filename obstruction_data_t<N>.h5)
# n_cols: per-row original column count before pad_and_concat zero-padding
ArrayTriple = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]

_T_RE = re.compile(r"_t(\d+)(?:_pred)?\.(?:h5|pt)$")

# Default visibility bins: quartile ranges of [0, 1] (same as plot_visibility_stat.py)
DEFAULT_VIS_BINS: List[float] = [0.0, 0.25, 0.5, 0.75, 1.0]


def _scene_category(h5_path: Path, root: Path) -> str:
    rel_parts = h5_path.resolve().relative_to(root).parts
    return rel_parts[0] if len(rel_parts) > 1 else "<root>"


def _t_index(h5_path: Path) -> int:
    m = _T_RE.search(h5_path.name)
    if m is None:
        raise ValueError(f"Cannot parse t-index from filename: {h5_path.name}")
    return int(m.group(1))


def _parse_t_ratio(spec: str, total: int) -> List[Tuple[str, int, int]]:
    """Parse a 3-digit ratio like '111' or '123' and split [0..total-1] into
    (low, mid, high) bins proportionally. Returns [(name, lo, hi)] inclusive."""
    if len(spec) != 3 or not spec.isdigit():
        raise ValueError(f"--t-ratio must be 3 digits (e.g., '111' or '123'), got: {spec!r}")
    ratios = [int(d) for d in spec]
    total_ratio = sum(ratios)
    if total_ratio == 0:
        raise ValueError("--t-ratio sum must be positive")
    boundaries = [0]
    acc = 0
    for r in ratios:
        acc += r
        boundaries.append(round(total * acc / total_ratio))
    boundaries[-1] = total
    names = ["low", "mid", "high"]
    return [(names[i], boundaries[i], boundaries[i + 1] - 1) for i in range(3)]


def pad_and_concat(
    all_labels: List[np.ndarray],
    all_preds: List[np.ndarray],
    all_times: List[np.ndarray],
    all_categories: List[np.ndarray],
    all_t_idx: List[np.ndarray],
) -> ArrayTriple:
    # per-row original width, recorded before zero-padding so row-level metrics
    # (per-grasp mAP) can exclude the padded columns
    all_n_cols = [np.full(x.shape[0], x.shape[1], dtype=np.int32) for x in all_labels]
    max_cols = max(x.shape[1] for x in all_labels)
    for i in range(len(all_labels)):
        if all_labels[i].shape[1] < max_cols:
            out = np.zeros((all_labels[i].shape[0], max_cols), dtype=np.bool_)
            out[:, :all_labels[i].shape[1]] = all_labels[i]
            all_labels[i] = out
        if all_preds[i].shape[1] < max_cols:
            out = np.zeros((all_preds[i].shape[0], max_cols), dtype=all_preds[i].dtype)
            out[:, :all_preds[i].shape[1]] = all_preds[i]
            all_preds[i] = out
    return (
        np.concatenate(all_labels),
        np.concatenate(all_preds),
        np.concatenate(all_times),
        np.concatenate(all_categories),
        np.concatenate(all_t_idx),
        np.concatenate(all_n_cols),
    )


# f1-centered reduced set: prevalence gives the data context, precision/recall
# decompose f1, ap is the only threshold-free score-quality metric kept.
_METRIC_KEYS: List[str] = [
    "prevalence", "precision", "recall", "f1", "ap",
]
# collision adds `map`: mean per-grasp AP over each grasp's real object columns
# (query = grasp, items = objects; padding excluded). Feasibility has a single
# column per grasp, so per-grasp AP is undefined there and the key is omitted.
_C_METRIC_KEYS: List[str] = _METRIC_KEYS + ["map"]


def _fmt_metrics_msg(m: Dict[str, float], keys: List[str] = _METRIC_KEYS) -> str:
    parts = []
    for k in keys:
        v = m[k]
        parts.append(f"{k}={v}" if isinstance(v, int) else f"{k}={v:.6f}")
    return ", ".join(parts)


def _metric_row_values(m: Dict[str, float], keys: List[str] = _METRIC_KEYS) -> List:
    return [m[k] if isinstance(m[k], int) else f"{m[k]:.6f}" for k in keys]


def _pergrasp_map(c_label: np.ndarray, c_pred: np.ndarray, n_cols: np.ndarray) -> float:
    """Mean per-grasp AP: for each grasp row, rank its real object columns
    (row[:n_cols], padding excluded) by score and compute AP; average over rows
    with >= 1 positive (all-positive rows contribute AP=1).

    AP follows the sklearn/torchmetrics definition: PR points at unique score
    thresholds (ties grouped), AP = sum over threshold groups of
    (recall increment) * precision."""
    vals: List[float] = []
    for i in range(c_label.shape[0]):
        n = int(n_cols[i])
        y = c_label[i, :n].astype(np.int64)
        pos = int(y.sum())
        if pos == 0:
            continue
        if pos == n:
            vals.append(1.0)
            continue
        s = c_pred[i, :n].astype(np.float64)
        order = np.argsort(-s, kind="stable")
        y_sorted = y[order]
        s_sorted = s[order]
        tp_cum = np.cumsum(y_sorted)
        # last index of each tie group = one PR point per unique threshold
        distinct = np.r_[np.nonzero(np.diff(s_sorted))[0], n - 1]
        precision = tp_cum[distinct] / (distinct + 1)
        recall = tp_cum[distinct] / pos
        vals.append(float(np.sum(np.diff(np.r_[0.0, recall]) * precision)))
    return float(np.mean(vals)) if vals else float("nan")


def _collision_metrics_subset(c_label: np.ndarray, c_pred: np.ndarray, threshold: float,
                              n_cols: Optional[np.ndarray] = None) -> Dict[str, float]:
    num_labels = c_label.shape[1]
    target = torch.from_numpy(c_label.astype(np.int64))
    pred_float = torch.from_numpy(c_pred.astype(np.float32))
    kwargs = {"num_labels": num_labels, "average": "micro"}
    kwargs_t = {**kwargs, "threshold": threshold}
    metrics = {
        "prevalence":  float(target.float().mean().item()),
        "precision":   float(MultilabelPrecision(**kwargs_t)(pred_float, target).item()),
        "recall":      float(MultilabelRecall(**kwargs_t)(pred_float, target).item()),
        "f1":          float(MultilabelF1Score(**kwargs_t)(pred_float, target).item()),
        "ap":          float(MultilabelAveragePrecision(**kwargs)(pred_float, target).item()),
        # counts kept dict-only ("n" CSV columns; recoverable as n * prevalence)
        "n_positive":  int(target.sum().item()),
        "n_total":     int(target.numel()),
    }
    if n_cols is not None:
        metrics["map"] = _pergrasp_map(c_label, c_pred, n_cols)
    return metrics


_MATCHED_KEYS: List[str] = [
    "precision", "recall", "f1",
]


def _binary_metrics_on_flat(
    flat_label: np.ndarray, flat_pred: np.ndarray, threshold: float
) -> Dict[str, float]:
    target = torch.from_numpy(flat_label.astype(np.int64))
    pred_float = torch.from_numpy(flat_pred.astype(np.float32))
    return {
        "precision":   float(BinaryPrecision(threshold=threshold)(pred_float, target).item()),
        "recall":      float(BinaryRecall(threshold=threshold)(pred_float, target).item()),
        "f1":          float(BinaryF1Score(threshold=threshold)(pred_float, target).item()),
    }


def _collision_metrics_matched(
    c_label: np.ndarray,
    c_pred: np.ndarray,
    threshold: float,
    target_prevalence: float,
    n_seeds: int = 10,
) -> Dict[str, float]:
    """Cell-level flatten then resample a single class so the flat prevalence matches
    target_prevalence. If target_prevalence is at or above the natural prevalence,
    negatives are downsampled (raises prevalence); if below, positives are
    downsampled (lowers prevalence). Repeat with n_seeds RNG seeds and return, for
    each metric in _MATCHED_KEYS, the across-seed mean ('<metric>_matched') and std
    ('<metric>_matched_std'), plus the post-resample sample counts
    ('matched_n_positive', 'matched_n_total').
    Raises ValueError if a class is empty or too small to reach target_prevalence."""
    flat_label = c_label.flatten().astype(np.int64)
    flat_pred = c_pred.flatten().astype(np.float32)
    pos_idx = np.where(flat_label == 1)[0]
    neg_idx = np.where(flat_label == 0)[0]
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)

    if n_pos == 0:
        raise ValueError("No positive samples in this subset; cannot match prevalence.")
    if n_neg == 0:
        raise ValueError("No negative samples in this subset; cannot match prevalence.")
    if not (0.0 < target_prevalence < 1.0):
        raise ValueError(f"target_prevalence must be in (0, 1), got {target_prevalence}")

    natural_prevalence = n_pos / (n_pos + n_neg)
    if target_prevalence >= natural_prevalence:
        # downsample negatives to raise prevalence toward the target
        n_pos_keep = n_pos
        n_neg_keep = int(round(n_pos * (1.0 - target_prevalence) / target_prevalence))
        if n_neg_keep > n_neg:
            raise ValueError(
                f"Not enough negatives to reach target_prevalence={target_prevalence:.6f}: "
                f"need {n_neg_keep}, have {n_neg}."
            )
        resample_neg = True
    else:
        # downsample positives to lower prevalence toward the target
        n_neg_keep = n_neg
        n_pos_keep = int(round(n_neg * target_prevalence / (1.0 - target_prevalence)))
        if n_pos_keep > n_pos:
            raise ValueError(
                f"Not enough positives to reach target_prevalence={target_prevalence:.6f}: "
                f"need {n_pos_keep}, have {n_pos}."
            )
        resample_neg = False

    per_seed: List[Dict[str, float]] = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        if resample_neg:
            sampled_neg = rng.choice(neg_idx, size=n_neg_keep, replace=False)
            keep_idx = np.concatenate([pos_idx, sampled_neg])
        else:
            sampled_pos = rng.choice(pos_idx, size=n_pos_keep, replace=False)
            keep_idx = np.concatenate([sampled_pos, neg_idx])
        per_seed.append(_binary_metrics_on_flat(
            flat_label[keep_idx], flat_pred[keep_idx], threshold
        ))

    out: Dict[str, float] = {}
    for k in _MATCHED_KEYS:
        vals = [m[k] for m in per_seed]
        out[f"{k}_matched"] = float(np.mean(vals))
        out[f"{k}_matched_std"] = float(np.std(vals))
    out["matched_n_positive"] = int(n_pos_keep)
    out["matched_n_total"] = int(n_pos_keep + n_neg_keep)
    return out


def _feasibility_metrics_matched(
    f_label: np.ndarray,
    f_pred: np.ndarray,
    threshold: float,
    target_prevalence: float,
    n_seeds: int = 10,
) -> Dict[str, float]:
    """Same flatten-and-downsample procedure as `_collision_metrics_matched`,
    but spelled with the feasibility name for clarity at call sites."""
    return _collision_metrics_matched(f_label, f_pred, threshold, target_prevalence, n_seeds)


def _matched_csv_header_cols() -> List[str]:
    # only f1 carries a std column — one representative of the resampling noise
    return (
        ["target_prevalence"]
        + [f"{k}_matched" for k in _MATCHED_KEYS]
        + ["f1_matched_std"]
    )


def _matched_csv_row_values(target_p: Optional[float], matched: Optional[Dict[str, float]]) -> List[str]:
    n_cols = 1 + len(_MATCHED_KEYS) + 1
    if matched is None or target_p is None:
        return [""] * n_cols
    return (
        [f"{target_p:.6f}"]
        + [f"{matched[f'{k}_matched']:.6f}" for k in _MATCHED_KEYS]
        + [f"{matched['f1_matched_std']:.6f}"]
    )


def _fmt_optional(v: Optional[float]) -> str:
    return "" if v is None else f"{v:.6f}"


_TIMING_COLS: List[str] = [
    "wall_per_scene",
    "wall_per_batch",
    "wall_per_row",
]


def _timing_row_values(timing: Optional[Dict[str, Optional[float]]]) -> List[str]:
    timing = timing or {}
    return [_fmt_optional(timing.get(k)) for k in _TIMING_COLS]


def _fmt_matched_msg(matched: Dict[str, float]) -> str:
    parts = [
        f"{k}={matched[f'{k}_matched']:.4f}±{matched[f'{k}_matched_std']:.4f}"
        for k in _MATCHED_KEYS
    ]
    parts.append(f"matched_n_positive={matched['matched_n_positive']}")
    parts.append(f"matched_n_total={matched['matched_n_total']}")
    return ", ".join(parts)


def compute_collision_metrics(
    c_result: ArrayTriple,
    run_id: str,
    obstruction_root: str,
    method_str: str,
    no_save: bool,
    t_bins: List[Tuple[str, int, int]],
    threshold: float,
    log_dir: Optional[Path] = None,
    timing: Optional[Dict[str, Optional[float]]] = None,
) -> None:
    c_label, c_pred, c_time, c_cat, c_tidx, c_ncols = c_result

    metrics = _collision_metrics_subset(c_label, c_pred, threshold, n_cols=c_ncols)
    print(
        f"[collision][overall] n={metrics['n_total']} {_fmt_metrics_msg(metrics, _C_METRIC_KEYS)}, "
        f"collision_time={c_time.mean()*1000:.6f}ms"
    )

    # Per-category natural metrics (also keep label/pred slices for matched eval)
    per_cat: List[Dict] = []
    for cat in sorted(set(c_cat.tolist())):
        mask = c_cat == cat
        sub_label = c_label[mask]
        sub_pred = c_pred[mask]
        m = _collision_metrics_subset(sub_label, sub_pred, threshold, n_cols=c_ncols[mask])
        t_mean = float(c_time[mask].mean())
        per_cat.append({
            "name": cat,
            "natural": m,
            "t_mean": t_mean,
            "n": int(mask.sum()),
            "label": sub_label,
            "pred": sub_pred,
        })
        print(
            f"[collision][{cat}] n={int(mask.sum())} {_fmt_metrics_msg(m, _C_METRIC_KEYS)}, "
            f"collision_time={t_mean*1000:.6f}ms"
        )

    # Matched metrics across categories (target = overall pooled prevalence)
    cat_target_p: Optional[float] = metrics["prevalence"] if per_cat else None
    for b in per_cat:
        b["target_prevalence"] = cat_target_p
        b["matched"] = None
        if cat_target_p is None:
            continue
        try:
            b["matched"] = _collision_metrics_matched(
                b["label"], b["pred"], threshold, cat_target_p, n_seeds=10,
            )
            print(
                f"[collision][{b['name']}] matched (target_p={cat_target_p:.6f}): "
                f"{_fmt_matched_msg(b['matched'])}"
            )
        except ValueError as e:
            print(f"[WARN] matched skipped for category={b['name']}: {e}")

    # Per-tbin natural metrics
    per_tbin: List[Dict] = []
    for name, lo, hi in t_bins:
        mask = (c_tidx >= lo) & (c_tidx <= hi)
        n = int(mask.sum())
        if n == 0:
            print(f"[collision][t:{name}({lo}-{hi})] n=0 (no rows)")
            continue
        sub_label = c_label[mask]
        sub_pred = c_pred[mask]
        m = _collision_metrics_subset(sub_label, sub_pred, threshold, n_cols=c_ncols[mask])
        t_mean = float(c_time[mask].mean())
        per_tbin.append({
            "name": name,
            "lo": lo,
            "hi": hi,
            "natural": m,
            "t_mean": t_mean,
            "n": n,
            "label": sub_label,
            "pred": sub_pred,
        })
        print(
            f"[collision][t:{name}({lo}-{hi})] n={n} {_fmt_metrics_msg(m, _C_METRIC_KEYS)}, "
            f"collision_time={t_mean*1000:.6f}ms"
        )

    # Matched metrics across t-bins (target = overall pooled prevalence)
    tbin_target_p: Optional[float] = metrics["prevalence"] if per_tbin else None
    for b in per_tbin:
        b["target_prevalence"] = tbin_target_p
        b["matched"] = None
        if tbin_target_p is None:
            continue
        try:
            b["matched"] = _collision_metrics_matched(
                b["label"], b["pred"], threshold, tbin_target_p, n_seeds=10,
            )
            print(
                f"[collision][t:{b['name']}({b['lo']}-{b['hi']})] matched "
                f"(target_p={tbin_target_p:.6f}): {_fmt_matched_msg(b['matched'])}"
            )
        except ValueError as e:
            print(f"[WARN] matched skipped for t_bin={b['name']}: {e}")

    if no_save:
        return

    # Overall CSV: single pooled row; wall-time averages (per scene / batch /
    # row) are blank when no timing source is available.
    csv_path = Path("logs") / "collision_metrics.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["run_id", "obstruction_root", "method", "n",
                             *_C_METRIC_KEYS, *_TIMING_COLS])
        writer.writerow([
            run_id, obstruction_root, method_str, metrics["n_total"],
            *_metric_row_values(metrics, _C_METRIC_KEYS), *_timing_row_values(timing),
        ])
    print(f"[INFO] Saved collision metrics CSV to {csv_path}")

    per_xx_dir = log_dir if log_dir is not None else Path("logs")

    # Per-category CSV (existing columns kept; matched columns appended at end)
    per_cat_csv = per_xx_dir / "collision_per_category_metrics.csv"
    write_header = not per_cat_csv.exists() or per_cat_csv.stat().st_size == 0
    with per_cat_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["run_id", "obstruction_root", "method", "category", "n",
                             *_C_METRIC_KEYS,
                             *_matched_csv_header_cols()])
        for b in per_cat:
            writer.writerow([
                run_id, obstruction_root, method_str, b["name"], b["n"],
                *_metric_row_values(b["natural"], _C_METRIC_KEYS),
                *_matched_csv_row_values(b["target_prevalence"], b["matched"]),
            ])
        # 'total' row: natural metrics on the full pooled data (matched cols blank)
        writer.writerow([
            run_id, obstruction_root, method_str, "total", c_label.shape[0],
            *_metric_row_values(metrics, _C_METRIC_KEYS),
            *_matched_csv_row_values(None, None),
        ])
    print(f"[INFO] Saved per-category collision metrics CSV to {per_cat_csv}")

    # Per-t-bin CSV (existing columns kept; matched columns appended at end)
    per_tbin_csv = per_xx_dir / "collision_per_t_bin_metrics.csv"
    write_header = not per_tbin_csv.exists() or per_tbin_csv.stat().st_size == 0
    with per_tbin_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["run_id", "obstruction_root", "method", "t_bin", "t_lo", "t_hi", "n",
                             *_C_METRIC_KEYS,
                             *_matched_csv_header_cols()])
        for b in per_tbin:
            writer.writerow([
                run_id, obstruction_root, method_str, b["name"], b["lo"], b["hi"], b["n"],
                *_metric_row_values(b["natural"], _C_METRIC_KEYS),
                *_matched_csv_row_values(b["target_prevalence"], b["matched"]),
            ])
        # 'total' row: natural metrics on the full pooled data, t range = all bins
        t_lo_all = t_bins[0][1] if t_bins else 0
        t_hi_all = t_bins[-1][2] if t_bins else 0
        writer.writerow([
            run_id, obstruction_root, method_str, "total", t_lo_all, t_hi_all, c_label.shape[0],
            *_metric_row_values(metrics, _C_METRIC_KEYS),
            *_matched_csv_row_values(None, None),
        ])
    print(f"[INFO] Saved per-t-bin collision metrics CSV to {per_tbin_csv}")


def _feasibility_metrics_subset(f_label: np.ndarray, f_pred: np.ndarray, threshold: float) -> Dict[str, float]:
    target = torch.from_numpy(f_label.reshape(-1).astype(np.int64))
    pred_float = torch.from_numpy(f_pred.reshape(-1).astype(np.float32))
    metrics = {
        "prevalence":  float(target.float().mean().item()),
        "precision":   float(BinaryPrecision(threshold=threshold)(pred_float, target).item()),
        "recall":      float(BinaryRecall(threshold=threshold)(pred_float, target).item()),
        "f1":          float(BinaryF1Score(threshold=threshold)(pred_float, target).item()),
        "ap":          float(BinaryAveragePrecision()(pred_float, target).item()),
        # counts kept dict-only ("n" CSV columns; recoverable as n * prevalence)
        "n_positive":  int(target.sum().item()),
        "n_total":     int(target.numel()),
    }
    return metrics


def compute_feasibility_metrics(
    f_result: ArrayTriple,
    run_id: str,
    obstruction_root: str,
    method_str: str,
    no_save: bool,
    t_bins: List[Tuple[str, int, int]],
    threshold: float,
    log_dir: Optional[Path] = None,
) -> None:
    f_label, f_pred, f_time, f_cat, f_tidx = f_result[:5]  # n_cols (6th) unused: single column

    metrics = _feasibility_metrics_subset(f_label, f_pred, threshold)
    print(
        f"[feasibility][overall] n={metrics['n_total']} {_fmt_metrics_msg(metrics)}, "
        f"feasibility_time={f_time.mean()*1000:.6f}ms"
    )

    # Per-category natural metrics (also keep label/pred slices for matched eval)
    per_cat: List[Dict] = []
    for cat in sorted(set(f_cat.tolist())):
        mask = f_cat == cat
        sub_label = f_label[mask]
        sub_pred = f_pred[mask]
        m = _feasibility_metrics_subset(sub_label, sub_pred, threshold)
        t_mean = float(f_time[mask].mean())
        per_cat.append({
            "name": cat,
            "natural": m,
            "t_mean": t_mean,
            "n": int(mask.sum()),
            "label": sub_label,
            "pred": sub_pred,
        })
        print(
            f"[feasibility][{cat}] n={int(mask.sum())} {_fmt_metrics_msg(m)}, "
            f"feasibility_time={t_mean*1000:.6f}ms"
        )

    # Matched metrics across categories (target = overall pooled prevalence)
    cat_target_p: Optional[float] = metrics["prevalence"] if per_cat else None
    for b in per_cat:
        b["target_prevalence"] = cat_target_p
        b["matched"] = None
        if cat_target_p is None:
            continue
        try:
            b["matched"] = _feasibility_metrics_matched(
                b["label"], b["pred"], threshold, cat_target_p, n_seeds=10,
            )
            print(
                f"[feasibility][{b['name']}] matched (target_p={cat_target_p:.6f}): "
                f"{_fmt_matched_msg(b['matched'])}"
            )
        except ValueError as e:
            print(f"[WARN] matched skipped for category={b['name']}: {e}")

    # Per-tbin natural metrics
    per_tbin: List[Dict] = []
    for name, lo, hi in t_bins:
        mask = (f_tidx >= lo) & (f_tidx <= hi)
        n = int(mask.sum())
        if n == 0:
            print(f"[feasibility][t:{name}({lo}-{hi})] n=0 (no rows)")
            continue
        sub_label = f_label[mask]
        sub_pred = f_pred[mask]
        m = _feasibility_metrics_subset(sub_label, sub_pred, threshold)
        t_mean = float(f_time[mask].mean())
        per_tbin.append({
            "name": name,
            "lo": lo,
            "hi": hi,
            "natural": m,
            "t_mean": t_mean,
            "n": n,
            "label": sub_label,
            "pred": sub_pred,
        })
        print(
            f"[feasibility][t:{name}({lo}-{hi})] n={n} {_fmt_metrics_msg(m)}, "
            f"feasibility_time={t_mean*1000:.6f}ms"
        )

    # Matched metrics across t-bins (target = overall pooled prevalence)
    tbin_target_p: Optional[float] = metrics["prevalence"] if per_tbin else None
    for b in per_tbin:
        b["target_prevalence"] = tbin_target_p
        b["matched"] = None
        if tbin_target_p is None:
            continue
        try:
            b["matched"] = _feasibility_metrics_matched(
                b["label"], b["pred"], threshold, tbin_target_p, n_seeds=10,
            )
            print(
                f"[feasibility][t:{b['name']}({b['lo']}-{b['hi']})] matched "
                f"(target_p={tbin_target_p:.6f}): {_fmt_matched_msg(b['matched'])}"
            )
        except ValueError as e:
            print(f"[WARN] matched skipped for t_bin={b['name']}: {e}")

    if no_save:
        return

    # Overall CSV: single pooled row.
    csv_path = Path("logs") / "feasibility_metrics.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["run_id", "obstruction_root", "method", "n",
                             *_METRIC_KEYS])
        writer.writerow([
            run_id, obstruction_root, method_str, metrics["n_total"],
            *_metric_row_values(metrics),
        ])
    print(f"[INFO] Saved feasibility metrics CSV to {csv_path}")

    per_xx_dir = log_dir if log_dir is not None else Path("logs")

    # Per-category CSV
    per_cat_csv = per_xx_dir / "feasibility_per_category_metrics.csv"
    write_header = not per_cat_csv.exists() or per_cat_csv.stat().st_size == 0
    with per_cat_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["run_id", "obstruction_root", "method", "category", "n",
                             *_METRIC_KEYS,
                             *_matched_csv_header_cols()])
        for b in per_cat:
            writer.writerow([
                run_id, obstruction_root, method_str, b["name"], b["n"],
                *_metric_row_values(b["natural"]),
                *_matched_csv_row_values(b["target_prevalence"], b["matched"]),
            ])
        # 'total' row: natural metrics on the full pooled data (matched cols blank)
        writer.writerow([
            run_id, obstruction_root, method_str, "total", f_label.shape[0],
            *_metric_row_values(metrics),
            *_matched_csv_row_values(None, None),
        ])
    print(f"[INFO] Saved per-category feasibility metrics CSV to {per_cat_csv}")

    # Per-t-bin CSV
    per_tbin_csv = per_xx_dir / "feasibility_per_t_bin_metrics.csv"
    write_header = not per_tbin_csv.exists() or per_tbin_csv.stat().st_size == 0
    with per_tbin_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["run_id", "obstruction_root", "method", "t_bin", "t_lo", "t_hi", "n",
                             *_METRIC_KEYS,
                             *_matched_csv_header_cols()])
        for b in per_tbin:
            writer.writerow([
                run_id, obstruction_root, method_str, b["name"], b["lo"], b["hi"], b["n"],
                *_metric_row_values(b["natural"]),
                *_matched_csv_row_values(b["target_prevalence"], b["matched"]),
            ])
        # 'total' row: natural metrics on the full pooled data, t range = all bins
        t_lo_all = t_bins[0][1] if t_bins else 0
        t_hi_all = t_bins[-1][2] if t_bins else 0
        writer.writerow([
            run_id, obstruction_root, method_str, "total", t_lo_all, t_hi_all, f_label.shape[0],
            *_metric_row_values(metrics),
            *_matched_csv_row_values(None, None),
        ])
    print(f"[INFO] Saved per-t-bin feasibility metrics CSV to {per_tbin_csv}")


def _vis_bins_from_edges(edges: List[float]) -> List[Tuple[str, float, float]]:
    """[(name, lo, hi)] from monotonically increasing edges; last bin includes hi."""
    if len(edges) < 2 or any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError(f"vis bins must be increasing edges, got: {edges}")
    return [(f"Q{i+1}", edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def compute_visibility_metrics(
    pred_root: Path,
    run_id: str,
    obstruction_root: str,
    method_str: str,
    no_save: bool,
    threshold: float,
    vis_bins: Optional[List[float]] = None,
    exclude_scene: bool = False,
    out_dir: Optional[Path] = None,
) -> None:
    """Per-visibility metrics from *_pred.h5 files that carry a passthrough
    `visibility` dataset (len = num objects + 1; the trailing element is the
    scene aggregate).

    - collision: element-wise bucketing — each (grasp, object) cell is assigned
      the visibility of that object, then flat binary metrics per bin. This
      attributes prediction difficulty to the occlusion of the object itself.
    - feasibility: row-wise bucketing by the task's MEAN object visibility
      (feasibility depends on every object, so overall scene occlusion is the
      task-difficulty proxy).
    - exclude_scene: drop the trailing scene element (by default it participates:
      collision uses the scene column with the scene visibility; feasibility
      includes the scene value in the mean).
    - out_dir: where the CSVs are written (default: pred_root, the scanned dir).
    """
    pred_root = Path(pred_root)
    out_dir = Path(out_dir) if out_dir is not None else pred_root
    bins = _vis_bins_from_edges(vis_bins if vis_bins is not None else DEFAULT_VIS_BINS)

    pred_files = sorted(pred_root.rglob("obstruction_data_t*_pred.h5"))
    elem_label, elem_pred, elem_vis = [], [], []   # collision cells
    row_label, row_pred, row_vis = [], [], []      # feasibility rows
    n_no_vis = 0
    for h5_path in pred_files:
        with h5py.File(h5_path, "r") as f:
            if "visibility" not in f:
                n_no_vis += 1
                continue
            vis = np.asarray(f["visibility"], dtype=np.float32)

            if "collision_label" in f:
                c_label = np.asarray(f["collision_label"], dtype=np.float32)
                c_pred_key = "collision_prob" if "collision_prob" in f else "collision_pred"
                c_pred = np.asarray(f[c_pred_key], dtype=np.float32)
                if c_label.shape[1] != len(vis):
                    print(f"[WARN] visibility len {len(vis)} != collision cols "
                          f"{c_label.shape[1]} at {h5_path}; skipping for per-visibility")
                else:
                    n_cols = len(vis) - 1 if exclude_scene else len(vis)
                    elem_label.append(c_label[:, :n_cols].ravel())
                    elem_pred.append(c_pred[:, :n_cols].ravel())
                    elem_vis.append(np.tile(vis[:n_cols], c_label.shape[0]))

            if "feasibility_label" in f:
                f_label = np.asarray(f["feasibility_label"], dtype=np.float32).reshape(-1)
                f_pred_key = "feasibility_prob" if "feasibility_prob" in f else "feasibility_pred"
                f_pred = np.asarray(f[f_pred_key], dtype=np.float32).reshape(-1)
                mean_vis = float(vis[:-1].mean() if exclude_scene else vis.mean())
                row_label.append(f_label)
                row_pred.append(f_pred)
                row_vis.append(np.full(len(f_label), mean_vis, dtype=np.float32))

    if n_no_vis:
        print(f"[INFO] per-visibility: {n_no_vis}/{len(pred_files)} pred h5 without "
              f"`visibility` were skipped")
    if not elem_label and not row_label:
        print("[INFO] per-visibility: no usable data (no visibility passthrough); skipping")
        return

    def _bin_mask(values: np.ndarray, lo: float, hi: float, is_last: bool) -> np.ndarray:
        return (values >= lo) & ((values <= hi) if is_last else (values < hi))

    scope = "obj" if exclude_scene else "obj+scene"
    for kind, labels, preds, vises in [
        ("collision", elem_label, elem_pred, elem_vis),
        ("feasibility", row_label, row_pred, row_vis),
    ]:
        if not labels:
            continue
        flat_label = np.concatenate(labels)
        flat_pred = np.concatenate(preds)
        flat_vis = np.concatenate(vises)

        per_bin: List[Dict] = []
        for i, (name, lo, hi) in enumerate(bins):
            mask = _bin_mask(flat_vis, lo, hi, is_last=(i == len(bins) - 1))
            n = int(mask.sum())
            if n == 0:
                print(f"[{kind}][vis:{name}({lo:.2f}-{hi:.2f})] n=0 (no samples)")
                continue
            sub_label = flat_label[mask]
            sub_pred = flat_pred[mask]
            m = _feasibility_metrics_subset(sub_label, sub_pred, threshold)
            per_bin.append({"name": name, "lo": lo, "hi": hi, "n": n, "natural": m,
                            "label": sub_label, "pred": sub_pred})
            print(f"[{kind}][vis:{name}({lo:.2f}-{hi:.2f})] n={n} {_fmt_metrics_msg(m)}")

        total_m = _feasibility_metrics_subset(flat_label, flat_pred, threshold)

        # Matched metrics across vis bins (target = overall pooled prevalence)
        vis_target_p: Optional[float] = total_m["prevalence"] if per_bin else None
        for b in per_bin:
            b["target_prevalence"] = vis_target_p
            b["matched"] = None
            if vis_target_p is None:
                continue
            try:
                b["matched"] = _feasibility_metrics_matched(
                    b["label"], b["pred"], threshold, vis_target_p, n_seeds=10,
                )
                print(
                    f"[{kind}][vis:{b['name']}({b['lo']:.2f}-{b['hi']:.2f})] matched "
                    f"(target_p={vis_target_p:.6f}): {_fmt_matched_msg(b['matched'])}"
                )
            except ValueError as e:
                print(f"[WARN] matched skipped for vis_bin={b['name']} ({kind}): {e}")

        if no_save or not per_bin:
            continue
        csv_path = out_dir / f"{kind}_per_visibility_metrics.csv"
        write_header = not csv_path.exists() or csv_path.stat().st_size == 0
        with csv_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["run_id", "obstruction_root", "method", "vis_scope",
                                 "vis_bin", "vis_lo", "vis_hi", "n", *_METRIC_KEYS,
                                 *_matched_csv_header_cols()])
            for b in per_bin:
                writer.writerow([
                    run_id, obstruction_root, method_str, scope,
                    b["name"], f"{b['lo']:.2f}", f"{b['hi']:.2f}", b["n"],
                    *_metric_row_values(b["natural"]),
                    *_matched_csv_row_values(b["target_prevalence"], b["matched"]),
                ])
            writer.writerow([
                run_id, obstruction_root, method_str, scope,
                "total", f"{bins[0][1]:.2f}", f"{bins[-1][2]:.2f}", len(flat_label),
                *_metric_row_values(total_m),
                *_matched_csv_row_values(None, None),
            ])
        print(f"[INFO] Saved per-visibility {kind} metrics CSV to {csv_path}")


def load_run_timing(run_root: Path, timing_json_arg: Optional[str] = None) -> Optional[Dict[str, Optional[float]]]:
    """Wall-time averages (per scene / batch / row) for a run.

    Sources, in order: an explicit --timing_json path; `timing.json` written by
    eval.py; a single `metrics_*.json` written by VORM test.py / test_fast.py.
    A json may carry the wall_per_* keys directly, or the raw totals
    (eval_total_time_sec, num_h5_files, num_chunks, num_rows) from which the
    averages are derived. Returns None (columns left blank) when no usable
    source is found.
    """
    if timing_json_arg:
        candidates = [Path(timing_json_arg)]
    else:
        tj = run_root / "timing.json"
        candidates = [tj] if tj.is_file() else sorted(run_root.glob("metrics_*.json"))
    if not candidates:
        print(f"[INFO] no timing.json / metrics_*.json under {run_root}; "
              f"wall_per_* columns left blank")
        return None
    if len(candidates) > 1:
        print(f"[WARN] multiple metrics_*.json under {run_root}; pass --timing_json "
              f"to pick one. wall_per_* columns left blank")
        return None
    path = candidates[0]
    if not path.is_file():
        print(f"[WARN] timing json not found: {path}; wall_per_* columns left blank")
        return None
    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    if any(k in data for k in _TIMING_COLS):
        timing = {k: (float(data[k]) if data.get(k) is not None else None)
                  for k in _TIMING_COLS}
    else:
        total = data.get("eval_total_time_sec")
        if total is None:
            print(f"[WARN] eval_total_time_sec missing in {path}; "
                  f"wall_per_* columns left blank")
            return None

        def _avg(count_key: str) -> Optional[float]:
            count = data.get(count_key)
            return float(total) / count if count else None

        timing = {
            "wall_per_scene": _avg("num_h5_files"),
            "wall_per_batch": _avg("num_chunks"),
            "wall_per_row": _avg("num_rows"),
        }
    print(f"[INFO] wall timing from {path.name}: "
          + ", ".join(f"{k}={_fmt_optional(timing[k])}" for k in _TIMING_COLS))
    return timing


def build_results_from_pred(pred_root: Path) -> Tuple[Optional[ArrayTriple], Optional[ArrayTriple]]:
    """Reconstruct (c_result, f_result) from saved *_pred.h5 files.

    The pred column carries collision_prob / feasibility_prob (continuous
    scores; the metric layer thresholds internally and uses the raw scores for
    AP/AUROC), falling back to *_pred when prob is absent. Timing is not stored
    in pred h5, so time arrays are zero."""
    pred_root = Path(pred_root).resolve()
    pred_files = sorted(pred_root.rglob("obstruction_data_t*_pred.h5"))
    if not pred_files:
        raise FileNotFoundError(f"No obstruction_data_t*_pred.h5 found under: {pred_root}")

    all_c = {"label": [], "pred": [], "time": [], "cat": [], "tidx": []}
    all_f = {"label": [], "pred": [], "time": [], "cat": [], "tidx": []}
    for h5_path in pred_files:
        category = _scene_category(h5_path, pred_root)
        t_idx = _t_index(h5_path)
        with h5py.File(h5_path, "r") as f:
            if "collision_label" in f:
                # read in the stored dtype first; h5py cannot convert float32->bool on read
                c_label = np.asarray(f["collision_label"]).astype(np.bool_)
                c_pred_key = "collision_prob" if "collision_prob" in f else "collision_pred"
                c_pred = np.asarray(f[c_pred_key], dtype=np.float32)
                all_c["label"].append(c_label)
                all_c["pred"].append(c_pred)
                all_c["time"].append(np.zeros(c_label.shape[0], dtype=np.float32))
                all_c["cat"].append(np.full(c_label.shape[0], category, dtype=object))
                all_c["tidx"].append(np.full(c_label.shape[0], t_idx, dtype=np.int32))
            if "feasibility_label" in f:
                f_label = np.asarray(f["feasibility_label"], dtype=np.float32).reshape(-1, 1)
                f_pred_key = "feasibility_prob" if "feasibility_prob" in f else "feasibility_pred"
                f_pred = np.asarray(f[f_pred_key], dtype=np.float32).reshape(-1, 1)
                all_f["label"].append(f_label)
                all_f["pred"].append(f_pred)
                all_f["time"].append(np.zeros(f_label.shape[0], dtype=np.float32))
                all_f["cat"].append(np.full(f_label.shape[0], category, dtype=object))
                all_f["tidx"].append(np.full(f_label.shape[0], t_idx, dtype=np.int32))

    c_result = (
        pad_and_concat(all_c["label"], all_c["pred"], all_c["time"], all_c["cat"], all_c["tidx"])
        if all_c["label"] else None
    )
    f_result = (
        pad_and_concat(all_f["label"], all_f["pred"], all_f["time"], all_f["cat"], all_f["tidx"])
        if all_f["label"] else None
    )
    print(f"[INFO] Loaded {len(pred_files)} pred h5 files "
          f"(collision: {'yes' if c_result is not None else 'no'}, "
          f"feasibility: {'yes' if f_result is not None else 'no'})")
    return c_result, f_result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_root", type=str, required=True,
                        help="Prediction run root (the folder holding the split wrapper, "
                             "e.g. logs/<run_id>); the scanned split is selected via --split. "
                             "CSVs are written here.")
    parser.add_argument("--split", type=str, default="benchmark_eval",
                        help="Split folder under pred_root to scan (default: benchmark_eval).")
    parser.add_argument("--method", type=str, default=None,
                        help="Method label for CSV rows, same role as eval.py's method_str "
                             "(default: pred_root folder name).")
    parser.add_argument("--no-save", dest="no_save", action="store_true", default=False,
                        help="If set, skip writing CSVs (still prints to stdout).")
    parser.add_argument("--t-ratio", dest="t_ratio", type=str, default="111",
                        help="3-digit ratio for low:mid:high t-index bins, e.g. '111' (1:1:1) "
                             "or '123' (1:2:3). Total t-index range is split proportionally.")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Decision threshold for binarizing float predictions in "
                             "accuracy/precision/recall/f1 metrics. AP uses the raw scores. Default: 0.5.")
    parser.add_argument("--vis-bins", dest="vis_bins", type=float, nargs="+",
                        default=DEFAULT_VIS_BINS,
                        help="Visibility bin edges in [0, 1] (default: 0 0.25 0.5 0.75 1.0).")
    parser.add_argument("--exclude-scene", dest="exclude_scene",
                        action="store_true", default=False,
                        help="Exclude the trailing scene-aggregate visibility element from "
                             "per-visibility computation (collision cells and feasibility mean); "
                             "included by default.")
    parser.add_argument("--timing_json", type=str, default=None,
                        help="Explicit path to a timing/metrics json for the wall_per_* "
                             "columns (default: auto-detect timing.json or a single "
                             "metrics_*.json under pred_root).")
    args = parser.parse_args()

    pred_root = Path(args.pred_root).resolve()
    method_str = args.method if args.method is not None else pred_root.name
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_stat_{method_str}"

    # Scan <pred_root>/<split> (same wrapper as eval.py / VORM test.py outputs).
    # A pred_root that already points at the split folder is accepted with a warning.
    scan_root = pred_root / args.split
    if not scan_root.is_dir():
        if pred_root.name == args.split and pred_root.is_dir():
            print(f"[WARN] pred_root already points at '{args.split}'; scanning it "
                  f"directly. Pass the run root and select the split via --split.")
            scan_root = pred_root
        else:
            raise FileNotFoundError(
                f"Split folder not found: {scan_root} "
                f"(--pred_root must be the run root; choose the split via --split)")

    c_result, f_result = build_results_from_pred(scan_root)

    tidx_source = f_result if f_result is not None else c_result
    total_tasks = int(tidx_source[4].max()) + 1
    t_bins = _parse_t_ratio(args.t_ratio, total_tasks)
    print(f"[INFO] t-bins (ratio={args.t_ratio}, total={total_tasks}): "
          + ", ".join(f"{n}:[{lo}-{hi}]" for n, lo, hi in t_bins))

    timing = load_run_timing(pred_root, args.timing_json)

    if c_result is not None:
        compute_collision_metrics(c_result, run_id, str(pred_root), method_str,
                                  args.no_save, t_bins, args.threshold, log_dir=pred_root,
                                  timing=timing)
    if f_result is not None:
        compute_feasibility_metrics(f_result, run_id, str(pred_root), method_str,
                                    args.no_save, t_bins, args.threshold, log_dir=pred_root)
    compute_visibility_metrics(scan_root, run_id, str(pred_root), method_str,
                               args.no_save, args.threshold,
                               vis_bins=args.vis_bins,
                               exclude_scene=args.exclude_scene,
                               out_dir=pred_root)


if __name__ == "__main__":
    main()
