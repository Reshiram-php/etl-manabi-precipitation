from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
TASK13I_DIR = PROJECT_ROOT / "reports" / "task_13i_training_matrix"
if str(TASK13I_DIR) not in sys.path:
    sys.path.insert(0, str(TASK13I_DIR))

import task13i_matrix as t13i  # noqa: E402

OUT_DIR = SCRIPT_DIR
BLOCKS_CSV = PROJECT_ROOT / "reports" / "task_10e" / "spatial_blocks_4.csv"

EXPECTED_CKPTS = {
    "T11-CNN-M": {
        "path": TASK13I_DIR / "runs" / "T11-CNN-M" / "best.pt",
        "result_path": TASK13I_DIR / "runs" / "T11-CNN-M" / "result.json",
        "sha256": "112ed8c19e8ea9b7c74398b694bc5bca6698a57f22785bfd7ac3c0f3c604e1f1",
        "seed": 42,
        "batch_size": 256,
    },
    "T11-MLP-M": {
        "path": TASK13I_DIR / "runs" / "T11-MLP-M" / "best.pt",
        "result_path": TASK13I_DIR / "runs" / "T11-MLP-M" / "result.json",
        "sha256": "70bb162b607fb12aca930728f181111d391162316cde929d27c3726a6f0ddc88",
        "seed": 42,
        "batch_size": 512,
    },
}

COST_RATIOS = [1, 2, 5, 10, 20]
ECE_BINS_LIST = [10, 15, 20]
BOOTSTRAP_B = 1000
BOOTSTRAP_L = 28
BOOTSTRAP_SEED = 42
EPS = 1e-7


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def log_loss_np(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier_np(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def fit_platt(logits: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    z = np.asarray(logits, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    a = 1.0
    p_bar = float(np.clip(yv.mean(), EPS, 1.0 - EPS))
    b = math.log(p_bar / (1.0 - p_bar)) - float(z.mean())
    n = float(z.size)
    converged = False
    warnings: list[str] = []
    grad_norm = float("inf")
    iters = 0
    for it in range(1, 201):
        iters = it
        eta = a * z + b
        p = sigmoid_np(eta)
        w = np.maximum(p * (1.0 - p), 1e-12)
        g_a = float(np.dot(p - yv, z) / n)
        g_b = float(np.sum(p - yv) / n)
        grad_norm = math.hypot(g_a, g_b)
        if grad_norm < 1e-11:
            converged = True
            break
        h_aa = float(np.dot(w * z, z) / n) + 1e-12
        h_ab = float(np.dot(w, z) / n)
        h_bb = float(np.sum(w) / n) + 1e-12
        det = h_aa * h_bb - h_ab * h_ab
        if det <= 1e-24:
            warnings.append("near-singular Hessian in Platt fit")
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        cur_loss = log_loss_np(yv, p)
        step = 1.0
        while step > 1e-8:
            na = a - step * da
            nb = b - step * db
            if na > 1e-6 and log_loss_np(yv, sigmoid_np(na * z + nb)) <= cur_loss + 1e-12:
                a, b = na, nb
                break
            step *= 0.5
        else:
            warnings.append("line search terminated early in Platt fit")
            break
    if a <= 0.0:
        warnings.append("non-positive Platt slope")
    return {
        "method": "platt",
        "a": float(a),
        "b": float(b),
        "iterations": int(iters),
        "grad_norm": float(grad_norm),
        "converged": bool(converged),
        "warnings": warnings,
    }


def apply_platt(logits: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    return sigmoid_np(params["a"] * np.asarray(logits, dtype=np.float64) + params["b"])


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    z = np.asarray(logits, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    beta = 1.0  # beta = 1 / T > 0
    n = float(z.size)
    converged = False
    warnings: list[str] = []
    grad = float("inf")
    iters = 0
    for it in range(1, 201):
        iters = it
        p = sigmoid_np(beta * z)
        w = np.maximum(p * (1.0 - p), 1e-12)
        grad = float(np.dot(p - yv, z) / n)
        if abs(grad) < 1e-11:
            converged = True
            break
        hess = float(np.dot(w * z, z) / n) + 1e-12
        d_beta = grad / hess
        cur_loss = log_loss_np(yv, p)
        step = 1.0
        while step > 1e-8:
            nb = beta - step * d_beta
            if nb > 1e-6 and log_loss_np(yv, sigmoid_np(nb * z)) <= cur_loss + 1e-12:
                beta = nb
                break
            step *= 0.5
        else:
            warnings.append("line search terminated early in Temperature fit")
            break
    T = 1.0 / beta
    return {
        "method": "temperature",
        "T": float(T),
        "inv_T": float(beta),
        "iterations": int(iters),
        "grad_norm": float(abs(grad)),
        "converged": bool(converged),
        "warnings": warnings,
    }


def apply_temperature(logits: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    return sigmoid_np(np.asarray(logits, dtype=np.float64) / params["T"])


def fit_isotonic(logits: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    z = np.asarray(logits, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    order = np.argsort(z, kind="mergesort")
    zs = z[order]
    ys = yv[order]
    # Aggregate exact ties first
    unique_z, idx_start, counts = np.unique(zs, return_index=True, return_counts=True)
    sums = np.add.reduceat(ys, idx_start)
    # Pool Adjacent Violators Algorithm (PAVA)
    blk_sum: list[float] = []
    blk_cnt: list[int] = []
    blk_zmin: list[float] = []
    blk_zmax: list[float] = []
    for zv, s, c in zip(unique_z, sums, counts):
        blk_sum.append(float(s))
        blk_cnt.append(int(c))
        blk_zmin.append(float(zv))
        blk_zmax.append(float(zv))
        while len(blk_sum) >= 2 and (blk_sum[-2] / blk_cnt[-2]) > (blk_sum[-1] / blk_cnt[-1]):
            s2 = blk_sum.pop()
            c2 = blk_cnt.pop()
            zmax2 = blk_zmax.pop()
            blk_zmin.pop()
            blk_sum[-1] += s2
            blk_cnt[-1] += c2
            blk_zmax[-1] = zmax2
    # Build piecewise-linear knots at block boundaries
    knot_x: list[float] = []
    knot_y: list[float] = []
    for s, c, zmin, zmax in zip(blk_sum, blk_cnt, blk_zmin, blk_zmax):
        val = s / c
        knot_x.append(zmin)
        knot_y.append(val)
        if zmax > zmin:
            knot_x.append(zmax)
            knot_y.append(val)
    return {
        "method": "isotonic",
        "num_blocks": len(blk_sum),
        "knot_x": knot_x,
        "knot_y": knot_y,
        "y_min": float(knot_y[0]),
        "y_max": float(knot_y[-1]),
        "converged": True,
        "warnings": [],
    }


def apply_isotonic(logits: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    p = np.interp(z, np.asarray(params["knot_x"], dtype=np.float64), np.asarray(params["knot_y"], dtype=np.float64))
    return np.clip(p, 0.0, 1.0)


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int, mode: str) -> tuple[float, list[dict[str, Any]]]:
    yv = np.asarray(y, dtype=np.float64)
    pv = np.asarray(p, dtype=np.float64)
    n = yv.size
    if mode == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif mode == "quantile":
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(pv, qs)
        edges[0] = 0.0
        edges[-1] = 1.0
    else:
        raise ValueError(mode)
    ece = 0.0
    bins_info: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i < n_bins - 1:
            mask = (pv >= lo) & (pv < hi)
        else:
            mask = (pv >= lo) & (pv <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins_info.append({"bin": i, "lo": lo, "hi": hi, "count": 0, "mean_pred": None, "emp_freq": None, "gap": None})
            continue
        mp = float(pv[mask].mean())
        ef = float(yv[mask].mean())
        gap = abs(mp - ef)
        ece += (cnt / n) * gap
        bins_info.append({"bin": i, "lo": lo, "hi": hi, "count": cnt, "mean_pred": mp, "emp_freq": ef, "gap": gap})
    return float(ece), bins_info


def threshold_metrics(y: np.ndarray, p: np.ndarray, thr: float, R: float | None = None) -> dict[str, Any]:
    yv = np.asarray(y, dtype=np.int8)
    pred = (np.asarray(p, dtype=np.float64) >= thr).astype(np.int8)
    tp = int(np.sum((pred == 1) & (yv == 1)))
    fp = int(np.sum((pred == 1) & (yv == 0)))
    fn = int(np.sum((pred == 0) & (yv == 1)))
    tn = int(np.sum((pred == 0) & (yv == 0)))
    n = int(yv.size)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    f2 = (5 * prec * rec / (4 * prec + rec)) if (4 * prec + rec) > 0 else 0.0
    out = {
        "threshold": float(thr),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "f2": float(f2),
        "alert_rate": float((tp + fp) / n),
    }
    if R is not None:
        out["cost_ratio_R"] = float(R)
        out["expected_cost"] = float((R * fn + fp) / n)
    return out


def select_best_fbeta_threshold(y: np.ndarray, scores: np.ndarray, beta: float) -> float:
    yv = np.asarray(y, dtype=np.int8)
    sv = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-sv, kind="mergesort")
    ys = yv[order]
    ss = sv[order]
    ends = t13i.group_ends(ss)
    tps = np.cumsum(ys, dtype=np.int64)[ends]
    preds = ends + 1
    total_pos = int(yv.sum())
    prec = tps / preds
    rec = tps / total_pos
    b2 = beta * beta
    denom = b2 * prec + rec
    fbeta = np.where(denom > 0, (1.0 + b2) * prec * rec / denom, 0.0)
    best_i = int(np.argmax(fbeta))
    return float(ss[ends[best_i]])


def select_min_cost_threshold(y: np.ndarray, scores: np.ndarray, R: float) -> float:
    yv = np.asarray(y, dtype=np.int8)
    sv = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-sv, kind="mergesort")
    ys = yv[order]
    ss = sv[order]
    ends = t13i.group_ends(ss)
    tps = np.cumsum(ys, dtype=np.int64)[ends]
    preds = ends + 1
    fps = preds - tps
    total_pos = int(yv.sum())
    fns = total_pos - tps
    costs = R * fns + fps
    # Also check predicting all negative (thr > max)
    all_neg_cost = R * total_pos
    best_i = int(np.argmin(costs))
    if all_neg_cost < costs[best_i]:
        return float(ss[0] + 1.0)
    return float(ss[ends[best_i]])


def evaluate_predictions(y: np.ndarray, p: np.ndarray, block_ids: np.ndarray) -> dict[str, Any]:
    ap = t13i.average_precision(y, p)
    auc = t13i.roc_auc(y, p)
    br = brier_np(y, p)
    ll = log_loss_np(y, p)
    ece_res: dict[str, Any] = {}
    rel_diagrams: dict[str, Any] = {}
    for m in ECE_BINS_LIST:
        eu, bu = compute_ece(y, p, m, "uniform")
        eq, bq = compute_ece(y, p, m, "quantile")
        ece_res[f"uniform_M{m}"] = eu
        ece_res[f"quantile_M{m}"] = eq
        if m == 15:
            rel_diagrams["uniform_M15"] = bu
            rel_diagrams["quantile_M15"] = bq
    # Upper-tail diagnostics
    q90 = float(np.quantile(p, 0.90))
    top10_mask = p >= q90
    ge010_mask = p >= 0.10
    upper_tail = {
        "top_10pct_cutoff": q90,
        "top_10pct_count": int(top10_mask.sum()),
        "top_10pct_mean_pred": float(p[top10_mask].mean()),
        "top_10pct_emp_freq": float(y[top10_mask].mean()),
        "ge_010_count": int(ge010_mask.sum()),
        "ge_010_mean_pred": float(p[ge010_mask].mean()) if ge010_mask.any() else None,
        "ge_010_emp_freq": float(y[ge010_mask].mean()) if ge010_mask.any() else None,
    }
    by_block: dict[str, Any] = {}
    for bid in ("B1", "B2", "B3", "B4"):
        bm = block_ids == bid
        eq_b, _ = compute_ece(y[bm], p[bm], 15, "quantile")
        by_block[bid] = {
            "n": int(bm.sum()),
            "positives": int(y[bm].sum()),
            "prevalence": float(y[bm].mean()),
            "mean_pred": float(p[bm].mean()),
            "brier": brier_np(y[bm], p[bm]),
            "log_loss": log_loss_np(y[bm], p[bm]),
            "ece_quantile_M15": eq_b,
            "ap": t13i.average_precision(y[bm], p[bm]),
        }
    return {
        "ap": float(ap),
        "roc_auc": float(auc),
        "brier": float(br),
        "log_loss": float(ll),
        "mean_pred": float(p.mean()),
        "prevalence": float(y.mean()),
        "ece": ece_res,
        "upper_tail": upper_tail,
        "by_block": by_block,
        "reliability_diagrams": rel_diagrams,
    }


def moving_block_bootstrap(
    dates: np.ndarray,
    y: np.ndarray,
    p_cnn: np.ndarray,
    p_mlp: np.ndarray,
    B: int = BOOTSTRAP_B,
    L: int = BOOTSTRAP_L,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    unique_dates = np.unique(dates)
    n_days = unique_dates.size
    # Map each day to its slice of indices (all 157 cells kept together)
    day_indices = [np.flatnonzero(dates == d) for d in unique_dates]
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n_days / L)
    # Pre-allocate metric arrays
    keys = ["cnn_ap", "mlp_ap", "diff_ap", "cnn_brier", "mlp_brier", "diff_brier",
            "cnn_ll", "mlp_ll", "diff_ll", "cnn_ece_q15", "mlp_ece_q15", "diff_ece_q15"]
    draws = {k: np.empty(B, dtype=np.float64) for k in keys}
    for b in range(B):
        starts = rng.integers(0, n_days, size=n_blocks)
        sampled_days = np.concatenate([(np.arange(L) + s) % n_days for s in starts])[:n_days]
        idx = np.concatenate([day_indices[d] for d in sampled_days])
        yb = y[idx]
        pc = p_cnn[idx]
        pm = p_mlp[idx]
        c_ap = t13i.average_precision(yb, pc)
        m_ap = t13i.average_precision(yb, pm)
        c_br = brier_np(yb, pc)
        m_br = brier_np(yb, pm)
        c_ll = log_loss_np(yb, pc)
        m_ll = log_loss_np(yb, pm)
        c_ec, _ = compute_ece(yb, pc, 15, "quantile")
        m_ec, _ = compute_ece(yb, pm, 15, "quantile")
        draws["cnn_ap"][b] = c_ap
        draws["mlp_ap"][b] = m_ap
        draws["diff_ap"][b] = c_ap - m_ap
        draws["cnn_brier"][b] = c_br
        draws["mlp_brier"][b] = m_br
        draws["diff_brier"][b] = c_br - m_br
        draws["cnn_ll"][b] = c_ll
        draws["mlp_ll"][b] = m_ll
        draws["diff_ll"][b] = c_ll - m_ll
        draws["cnn_ece_q15"][b] = c_ec
        draws["mlp_ece_q15"][b] = m_ec
        draws["diff_ece_q15"][b] = c_ec - m_ec
    summary: dict[str, Any] = {"B": B, "L_days": L, "seed": seed, "n_days": int(n_days), "metrics": {}}
    for k, arr in draws.items():
        summary["metrics"][k] = {
            "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)),
            "ci_95_lo": float(np.quantile(arr, 0.025)),
            "ci_95_hi": float(np.quantile(arr, 0.975)),
        }
    return summary


def infer_validation_logits(run_id: str, val_indices: np.ndarray, val_y: np.ndarray, device: torch.device) -> np.ndarray:
    spec = t13i.RUN_SPECS[run_id]
    ckpt_info = EXPECTED_CKPTS[run_id]
    ckpt = torch.load(ckpt_info["path"], map_location=device, weights_only=False)
    model = t13i.build_model(spec).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    if spec["family"] == "MLP":
        dataset = t13i.MLPFileDataset(t13i.VALIDATION_NPZ, t13i.GLOBAL_VALIDATION_SAMPLES)
    else:
        dataset = t13i.CNNDataset(
            val_indices,
            val_y,
            scope="global",
            split="validation",
            fold_id=None,
            input_mode="normal",
        )
    loader = DataLoader(dataset, batch_size=int(spec["batch_size"]), shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device, non_blocking=False)
            out = model(xb).detach().cpu().numpy().astype(np.float64).reshape(-1)
            chunks.append(out)
    return np.concatenate(chunks, axis=0)


def write_reliability_svg(out_path: Path, eval_results: dict[str, Any]) -> None:
    W, H = 920, 440
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>',
        '  text { font-family: "Segoe UI", Arial, sans-serif; fill: #1f2937; }',
        '  .title { font-size: 15px; font-weight: 700; }',
        '  .sub { font-size: 11px; fill: #4b5563; }',
        '  .ax { font-size: 10.5px; fill: #374151; }',
        '  .leg { font-size: 11px; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2:.1f}" y="24" text-anchor="middle" class="title">{escape("Reliability Diagrams on VAL-CAL-EVAL (2020-01-08 to 2021-12-31, 15 Quantile Bins)")}</text>',
        f'<text x="{W/2:.1f}" y="42" text-anchor="middle" class="sub">{escape("Calibrators fitted strictly on VAL-CAL-FIT (2018-2019); 7-day purge applied; Test (2022-2025) sealed")}</text>',
    ]
    panels = [
        ("T11-CNN-M", 65, 72, 370, 300),
        ("T11-MLP-M", 505, 72, 370, 300),
    ]
    series_cfg = [
        ("raw", "Raw (Uncalibrated)", "#dc2626"),
        ("platt", "Platt (Primary)", "#1d4ed8"),
        ("isotonic", "Isotonic (Secondary)", "#0f766e"),
        ("temperature", "Temperature (Diag.)", "#d97706"),
    ]
    for model_id, px, py, pw, ph in panels:
        svg.append(f'<text x="{px+pw/2:.1f}" y="{py-10}" text-anchor="middle" class="title" font-size="13">{model_id}</text>')
        svg.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>')
        # Diagonal y=x
        svg.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py}" stroke="#9ca3af" stroke-dasharray="4,4" stroke-width="1.2"/>')
        for t in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            gx = px + t * pw
            gy = py + ph - t * ph
            svg.append(f'<line x1="{gx:.1f}" y1="{py}" x2="{gx:.1f}" y2="{py+ph}" stroke="#e5e7eb" stroke-width="0.8"/>')
            svg.append(f'<line x1="{px}" y1="{gy:.1f}" x2="{px+pw}" y2="{gy:.1f}" stroke="#e5e7eb" stroke-width="0.8"/>')
            svg.append(f'<text x="{gx:.1f}" y="{py+ph+16}" text-anchor="middle" class="ax">{t:.1f}</text>')
            svg.append(f'<text x="{px-6}" y="{gy+4:.1f}" text-anchor="end" class="ax">{t:.1f}</text>')
        svg.append(f'<text x="{px+pw/2:.1f}" y="{py+ph+34}" text-anchor="middle" class="ax">Mean Predicted Probability</text>')
        svg.append(f'<text x="{px-38}" y="{py+ph/2:.1f}" text-anchor="middle" class="ax" transform="rotate(-90 {px-38} {py+ph/2:.1f})">Empirical Positive Frequency</text>')
        for mkey, _, color in series_cfg:
            bins = eval_results[model_id][mkey]["reliability_diagrams"]["quantile_M15"]
            pts = [(px + b["mean_pred"] * pw, py + ph - b["emp_freq"] * ph) for b in bins if b["count"] > 0]
            if pts:
                pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
                svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.0" points="{pstr}"/>')
                for x, y in pts:
                    svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.8" fill="{color}"/>')
    lx = 160
    for _, label, color in series_cfg:
        svg.append(f'<line x1="{lx}" y1="{H-18}" x2="{lx+18}" y2="{H-18}" stroke="{color}" stroke-width="2.5"/>')
        svg.append(f'<text x="{lx+24}" y="{H-14}" class="leg">{escape(label)}</text>')
        lx += 165
    svg.append('</svg>')
    out_path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Pre-inference audit
    audit: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "test_accessed": False,
        "spatial_holdout_accessed": False,
        "checkpoints_before": {},
    }
    for run_id, info in EXPECTED_CKPTS.items():
        actual_sha = sha256_file(info["path"])
        if actual_sha != info["sha256"]:
            raise RuntimeError(f"Checkpoint SHA mismatch for {run_id}: {actual_sha} != {info['sha256']}")
        res_json = json.loads(info["result_path"].read_text(encoding="utf-8"))
        if int(res_json["config"]["seed"]) != info["seed"]:
            raise RuntimeError(f"Seed mismatch for {run_id}")
        audit["checkpoints_before"][run_id] = {
            "path": str(info["path"].relative_to(PROJECT_ROOT).as_posix()),
            "sha256": actual_sha,
            "seed": info["seed"],
            "batch_size": info["batch_size"],
            "recorded_val_ap": float(res_json["summary"]["best_validation_ap"]),
            "recorded_val_roc_auc": float(res_json["summary"]["best_validation_metrics"]["roc_auc"]),
            "recorded_val_brier": float(res_json["summary"]["best_validation_metrics"]["brier"]),
            "recorded_val_log_loss": float(res_json["summary"]["best_validation_metrics"]["log_loss_unweighted"]),
        }

    # Load validation indices and metadata (strictly validation, never test)
    with np.load(t13i.VALIDATION_NPZ, allow_pickle=False) as val_npz:
        val_y = val_npz["y"].astype(np.int8, copy=True)
        val_indices = val_npz["sample_index"].astype(np.int64, copy=True)

    with np.load(t13i.SAMPLE_INDEX_PATH, allow_pickle=False) as sidx:
        val_splits = sidx["split"][val_indices].astype(str)
        val_dates = sidx["label_date"][val_indices].astype(str)
        val_cell_ids = sidx["cell_ids"][val_indices].astype(str)
        val_labels_check = sidx["labels"][val_indices].astype(np.int8)

    if not np.all(val_splits == "validation"):
        raise RuntimeError("Non-validation split detected!")
    if not np.array_equal(val_y, val_labels_check):
        raise RuntimeError("Validation labels mismatch with sample_index.npz!")
    if int(val_y.size) != 228278 or int(val_y.sum()) != 8508:
        raise RuntimeError(f"Unexpected validation counts: N={val_y.size}, pos={val_y.sum()}")

    # Map cell_id -> spatial block B1-B4 (global temporal validation cells grouped by block label)
    cell_to_block: dict[str, str] = {}
    with BLOCKS_CSV.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            cell_to_block[r["cell_id"]] = r["block_id"]
    val_block_ids = np.asarray([cell_to_block[c] for c in val_cell_ids], dtype="<U2")

    audit["validation_data"] = {
        "n_samples": int(val_y.size),
        "positives": int(val_y.sum()),
        "prevalence": float(val_y.mean()),
        "date_min": str(min(val_dates)),
        "date_max": str(max(val_dates)),
        "unique_dates": int(np.unique(val_dates).size),
        "unique_cells": int(np.unique(val_cell_ids).size),
        "all_split_validation": True,
    }

    # 2. Single inference pass for validation logits
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    audit["inference_device"] = str(device)
    logits_by_model: dict[str, np.ndarray] = {}
    repro_check: dict[str, Any] = {}
    for run_id in ("T11-CNN-M", "T11-MLP-M"):
        t_inf = time.perf_counter()
        logits = infer_validation_logits(run_id, val_indices, val_y, device)
        elapsed_inf = time.perf_counter() - t_inf
        probs = sigmoid_np(logits)
        rep_ap = t13i.average_precision(val_y, probs)
        rep_auc = t13i.roc_auc(val_y, probs)
        rep_br = brier_np(val_y, probs)
        rep_ll = log_loss_np(val_y, probs)
        rec = audit["checkpoints_before"][run_id]
        max_diff = max(
            abs(rep_ap - rec["recorded_val_ap"]),
            abs(rep_auc - rec["recorded_val_roc_auc"]),
            abs(rep_br - rec["recorded_val_brier"]),
            abs(rep_ll - rec["recorded_val_log_loss"]),
        )
        if max_diff > 1e-4:
            raise RuntimeError(f"Reproduced metrics diverge for {run_id}: max_diff={max_diff}")
        logits_by_model[run_id] = logits
        repro_check[run_id] = {
            "inference_seconds": float(elapsed_inf),
            "reproduced_ap": float(rep_ap),
            "reproduced_roc_auc": float(rep_auc),
            "reproduced_brier": float(rep_br),
            "reproduced_log_loss": float(rep_ll),
            "max_abs_diff_vs_result_json": float(max_diff),
        }

    np.savez_compressed(
        OUT_DIR / "validation_logits.npz",
        sample_index=val_indices,
        y=val_y,
        label_date=val_dates,
        cell_id=val_cell_ids,
        block_id=val_block_ids,
        cnn_m_logits=logits_by_model["T11-CNN-M"],
        mlp_m_logits=logits_by_model["T11-MLP-M"],
    )

    # 3. Main chronological partition
    fit_mask = (val_dates >= "2018-01-08") & (val_dates <= "2019-12-31")
    purge_mask = (val_dates >= "2020-01-01") & (val_dates <= "2020-01-07")
    eval_mask = (val_dates >= "2020-01-08") & (val_dates <= "2021-12-31")
    if int(fit_mask.sum() + purge_mask.sum() + eval_mask.sum()) != int(val_y.size):
        raise RuntimeError("Partition does not cover all validation samples cleanly!")

    partition_info = {
        "VAL_CAL_FIT": {"start": "2018-01-08", "end": "2019-12-31", "n": int(fit_mask.sum()), "pos": int(val_y[fit_mask].sum()), "prev": float(val_y[fit_mask].mean()), "days": int(np.unique(val_dates[fit_mask]).size)},
        "PURGE": {"start": "2020-01-01", "end": "2020-01-07", "n": int(purge_mask.sum()), "pos": int(val_y[purge_mask].sum()), "days": int(np.unique(val_dates[purge_mask]).size)},
        "VAL_CAL_EVAL": {"start": "2020-01-08", "end": "2021-12-31", "n": int(eval_mask.sum()), "pos": int(val_y[eval_mask].sum()), "prev": float(val_y[eval_mask].mean()), "days": int(np.unique(val_dates[eval_mask]).size)},
    }

    y_fit, y_eval = val_y[fit_mask], val_y[eval_mask]
    dates_eval = val_dates[eval_mask]
    blocks_eval = val_block_ids[eval_mask]

    # Reference climatology on VAL-CAL-EVAL
    clim_train_p = np.full(y_eval.size, 57302.0 / 1145786.0, dtype=np.float64)
    clim_fit_p = np.full(y_eval.size, float(y_fit.mean()), dtype=np.float64)
    clim_eval = {
        "train_prev_0.050011": {"brier": brier_np(y_eval, clim_train_p), "log_loss": log_loss_np(y_eval, clim_train_p)},
        "val_cal_fit_prev": {"prevalence": float(y_fit.mean()), "brier": brier_np(y_eval, clim_fit_p), "log_loss": log_loss_np(y_eval, clim_fit_p)},
    }

    # 4. Fit calibrators on VAL-CAL-FIT and evaluate on VAL-CAL-EVAL
    calibrators_fitted: dict[str, Any] = {}
    eval_results: dict[str, Any] = {}
    thresholds_eval: dict[str, Any] = {}
    platt_eval_probs: dict[str, np.ndarray] = {}

    for run_id in ("T11-CNN-M", "T11-MLP-M"):
        z_fit = logits_by_model[run_id][fit_mask]
        z_eval = logits_by_model[run_id][eval_mask]

        platt_p = fit_platt(z_fit, y_fit)
        iso_p = fit_isotonic(z_fit, y_fit)
        temp_p = fit_temperature(z_fit, y_fit)
        calibrators_fitted[run_id] = {
            "platt": platt_p,
            "isotonic": {k: v for k, v in iso_p.items() if k not in ("knot_x", "knot_y")},
            "temperature": temp_p,
        }

        probs_fit = {
            "raw": sigmoid_np(z_fit),
            "platt": apply_platt(z_fit, platt_p),
            "isotonic": apply_isotonic(z_fit, iso_p),
            "temperature": apply_temperature(z_fit, temp_p),
        }
        probs_eval = {
            "raw": sigmoid_np(z_eval),
            "platt": apply_platt(z_eval, platt_p),
            "isotonic": apply_isotonic(z_eval, iso_p),
            "temperature": apply_temperature(z_eval, temp_p),
        }
        platt_eval_probs[run_id] = probs_eval["platt"]

        eval_results[run_id] = {
            mkey: evaluate_predictions(y_eval, probs_eval[mkey], blocks_eval)
            for mkey in ("raw", "platt", "isotonic", "temperature")
        }

        # Operating thresholds & cost sensitivity (selected on VAL-CAL-FIT, evaluated on VAL-CAL-EVAL)
        thr_block: dict[str, Any] = {}
        for mkey in ("raw", "platt", "isotonic"):
            pf, pe = probs_fit[mkey], probs_eval[mkey]
            t_f1 = select_best_fbeta_threshold(y_fit, pf, beta=1.0)
            t_f2 = select_best_fbeta_threshold(y_fit, pf, beta=2.0)
            cost_rows = []
            for R in COST_RATIOS:
                t_bayes = 1.0 / (1.0 + R)
                t_emp = select_min_cost_threshold(y_fit, pf, R=float(R))
                cost_rows.append({
                    "R": R,
                    "bayes_threshold": threshold_metrics(y_eval, pe, t_bayes, R=float(R)),
                    "empirical_fit_threshold": threshold_metrics(y_eval, pe, t_emp, R=float(R)),
                })
            thr_block[mkey] = {
                "f1_max_fit_eval": threshold_metrics(y_eval, pe, t_f1),
                "f2_max_fit_eval": threshold_metrics(y_eval, pe, t_f2),
                "cost_sensitivity": cost_rows,
            }
        thresholds_eval[run_id] = thr_block

    # 5. Rolling-origin complementary analysis
    rolling_windows = [
        ("W1_2018_to_2019", "2018-01-08", "2018-12-31", "2019-01-08", "2019-12-31"),
        ("W2_2018-2019_to_2020", "2018-01-08", "2019-12-31", "2020-01-08", "2020-12-31"),
        ("W3_2018-2020_to_2021", "2018-01-08", "2020-12-31", "2021-01-08", "2021-12-31"),
    ]
    rolling_results: list[dict[str, Any]] = []
    for wname, f0, f1, e0, e1 in rolling_windows:
        fm = (val_dates >= f0) & (val_dates <= f1)
        em = (val_dates >= e0) & (val_dates <= e1)
        yf, ye = val_y[fm], val_y[em]
        for run_id in ("T11-CNN-M", "T11-MLP-M"):
            zf, ze = logits_by_model[run_id][fm], logits_by_model[run_id][em]
            pp = fit_platt(zf, yf)
            ip = fit_isotonic(zf, yf)
            p_raw = sigmoid_np(ze)
            p_platt = apply_platt(ze, pp)
            p_iso = apply_isotonic(ze, ip)
            ece_raw, _ = compute_ece(ye, p_raw, 15, "quantile")
            ece_platt, _ = compute_ece(ye, p_platt, 15, "quantile")
            ece_iso, _ = compute_ece(ye, p_iso, 15, "quantile")
            rolling_results.append({
                "window": wname,
                "model": run_id,
                "fit_n": int(fm.sum()),
                "fit_prev": float(yf.mean()),
                "eval_n": int(em.sum()),
                "eval_prev": float(ye.mean()),
                "platt_a": pp["a"],
                "platt_b": pp["b"],
                "platt_converged": pp["converged"],
                "raw_brier": brier_np(ye, p_raw),
                "platt_brier": brier_np(ye, p_platt),
                "iso_brier": brier_np(ye, p_iso),
                "raw_logloss": log_loss_np(ye, p_raw),
                "platt_logloss": log_loss_np(ye, p_platt),
                "iso_logloss": log_loss_np(ye, p_iso),
                "raw_ece_q15": ece_raw,
                "platt_ece_q15": ece_platt,
                "iso_ece_q15": ece_iso,
                "ap_platt": t13i.average_precision(ye, p_platt),
                "roc_auc_platt": t13i.roc_auc(ye, p_platt),
            })

    # 6. Moving-block temporal bootstrap on VAL-CAL-EVAL (Platt calibrated)
    bootstrap_platt = moving_block_bootstrap(
        dates_eval, y_eval, platt_eval_probs["T11-CNN-M"], platt_eval_probs["T11-MLP-M"]
    )

    # 7. Verify checkpoints unchanged after inference
    audit["checkpoints_after"] = {
        run_id: sha256_file(info["path"]) for run_id, info in EXPECTED_CKPTS.items()
    }
    audit["checkpoints_unchanged"] = all(
        audit["checkpoints_after"][r] == EXPECTED_CKPTS[r]["sha256"] for r in EXPECTED_CKPTS
    )

    # 8. Write deliverables
    write_reliability_svg(OUT_DIR / "reliability_diagrams.svg", eval_results)

    summary_rows = []
    for run_id in ("T11-CNN-M", "T11-MLP-M"):
        for mkey in ("raw", "platt", "isotonic", "temperature"):
            er = eval_results[run_id][mkey]
            summary_rows.append({
                "model": run_id,
                "calibrator": mkey,
                "ap": er["ap"],
                "roc_auc": er["roc_auc"],
                "brier": er["brier"],
                "log_loss": er["log_loss"],
                "mean_pred": er["mean_pred"],
                "prevalence": er["prevalence"],
                "ece_unif_M10": er["ece"]["uniform_M10"],
                "ece_unif_M15": er["ece"]["uniform_M15"],
                "ece_unif_M20": er["ece"]["uniform_M20"],
                "ece_quant_M10": er["ece"]["quantile_M10"],
                "ece_quant_M15": er["ece"]["quantile_M15"],
                "ece_quant_M20": er["ece"]["quantile_M20"],
                "top10_mean_pred": er["upper_tail"]["top_10pct_mean_pred"],
                "top10_emp_freq": er["upper_tail"]["top_10pct_emp_freq"],
            })
    with (OUT_DIR / "calibration_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    thr_rows = []
    for run_id in ("T11-CNN-M", "T11-MLP-M"):
        for mkey in ("raw", "platt", "isotonic"):
            tb = thresholds_eval[run_id][mkey]
            for label_k in ("f1_max_fit_eval", "f2_max_fit_eval"):
                m = tb[label_k]
                thr_rows.append({"model": run_id, "calibrator": mkey, "rule": label_k, "R": "", "expected_cost": "", **m})
            for crow in tb["cost_sensitivity"]:
                for subk in ("bayes_threshold", "empirical_fit_threshold"):
                    m = crow[subk]
                    thr_rows.append({"model": run_id, "calibrator": mkey, "rule": subk, "R": crow["R"], **{k: v for k, v in m.items() if k != "cost_ratio_R"}})
    with (OUT_DIR / "thresholds_and_costs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "calibrator", "rule", "R", "threshold", "precision", "recall", "f1", "f2", "tp", "fp", "fn", "tn", "alert_rate", "expected_cost"])
        w.writeheader()
        w.writerows(thr_rows)

    with (OUT_DIR / "rolling_origin.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rolling_results[0].keys()))
        w.writeheader()
        w.writerows(rolling_results)

    payload = {
        "task": "Task 13J.8D — Controlled Calibration and Temporal Evaluation",
        "elapsed_seconds": float(time.perf_counter() - t0),
        "audit": audit,
        "repro_check_full_val_2018_2021": repro_check,
        "partition": partition_info,
        "climatology_eval": clim_eval,
        "calibrators_fitted": calibrators_fitted,
        "eval_results": eval_results,
        "thresholds_eval": thresholds_eval,
        "rolling_origin": rolling_results,
        "bootstrap_platt_eval": bootstrap_platt,
    }
    (OUT_DIR / "calibration_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Write checksums.sha256
    created = sorted([p for p in OUT_DIR.iterdir() if p.is_file() and p.name != "checksums.sha256"])
    lines = [f"{sha256_file(p)}  {p.name}" for p in created]
    (OUT_DIR / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"TASK_13J_8D_DONE in {payload['elapsed_seconds']:.2f}s")
    for r in ("T11-CNN-M", "T11-MLP-M"):
        print(f"  {r} repro max_diff={repro_check[r]['max_abs_diff_vs_result_json']:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
