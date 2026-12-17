"""
eas_pinn.py — Physics-Informed Neural Networks (PINN) Training & Evaluation CLI
for EAS Sistem Pengolahan Sinyal 2026/2027.

Starter-kit compatible interface:
  - CLI:
      python eas_pinn.py --part 2   (P1: differentiable ODE system identification)
      python eas_pinn.py --part 3   (P2: inverse concentration estimation, Phase 3)
      python eas_pinn.py --part 4   (P3: continuous-time autograd PINN UCI 308, Phase 4)
  - Public functions:
      part2(...)
      part3(...)
      part4(...)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import eas_data
from eas_physics import MOXArray, chamber_response
from src import dsp_core as dc

RESULTS_DIR = ROOT_DIR / "results"
DAT_DIR = RESULTS_DIR / "dat"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DAT_DIR.mkdir(parents=True, exist_ok=True)


def set_all_seeds(seed: int = eas_data.SEED) -> None:
    """Fix Python, NumPy, and PyTorch RNG seeds for strict reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _save_dat(path: Path, header_cols: List[str], arrays: List[np.ndarray], fmt: str = "%.8g") -> None:
    mat = np.column_stack([np.asarray(a, dtype=np.float64) for a in arrays])
    np.savetxt(path, mat, fmt=fmt, header=" ".join(header_cols), comments="# ")


# ===========================================================================
# Part 2 (P1) — Differentiable Multiple-Shooting System Identification
# ===========================================================================
@torch.no_grad()
def evaluate_free_run_chunks(
    model: MOXArray,
    y_meas: torch.Tensor,
    c_x: torch.Tensor,
    c_e: torch.Tensor,
    chunk_len: int = 1000,
    dt: float = 1.0,
) -> Dict[str, Any]:
    """Evaluate open-loop free-run simulation re-initialized every `chunk_len` seconds.

    Returns per-sensor R^2, RMSE, debiased (mean-centered) R^2, Pearson r^2,
    mean residual bias, and the full concatenated simulated trajectory `y_sim`.
    """
    model.eval()
    n_total, n_s = y_meas.shape
    sim_chunks: List[torch.Tensor] = []

    # Batch equal-length full chunks together for fast CPU execution
    n_full = n_total // chunk_len
    if n_full > 0:
        starts = torch.arange(n_full, dtype=torch.long) * chunk_len
        idx = starts[:, None] + torch.arange(chunk_len, dtype=torch.long)[None, :]  # (n_full, chunk_len)
        y0_b = y_meas[starts]           # (n_full, S)
        cx_b = c_x[idx]                 # (n_full, chunk_len)
        ce_b = c_e[idx]                 # (n_full, chunk_len)
        y_sim_b = model.simulate(y0_b, cx_b, ce_b, dt=dt)  # (n_full, chunk_len, S)
        sim_chunks.append(y_sim_b.reshape(n_full * chunk_len, n_s))

    rem_start = n_full * chunk_len
    if rem_start < n_total:
        y_sim_rem = model.simulate(
            y_meas[rem_start],
            c_x[rem_start:],
            c_e[rem_start:],
            dt=dt,
        )
        sim_chunks.append(y_sim_rem)

    y_sim = torch.cat(sim_chunks, dim=0)  # (n_total, S)
    y_true_np = y_meas.cpu().numpy().astype(np.float64)
    y_sim_np = y_sim.cpu().numpy().astype(np.float64)

    err = y_true_np - y_sim_np
    mse = np.mean(err ** 2, axis=0)
    rmse = np.sqrt(mse)
    bias = np.mean(err, axis=0)
    var_y = np.var(y_true_np, axis=0)
    r2 = 1.0 - mse / np.maximum(var_y, 1e-12)

    # Debiased R^2 (after subtracting constant baseline shift between train and eval segment)
    mse_debiased = np.mean((err - bias[None, :]) ** 2, axis=0)
    r2_debiased = 1.0 - mse_debiased / np.maximum(var_y, 1e-12)
    bias_mse_frac = (bias ** 2) / np.maximum(mse, 1e-12)

    # Pearson r^2 per sensor (measures pure waveform/dynamics correlation independent of offset/scale)
    r_vals = np.empty(n_s, dtype=np.float64)
    for i in range(n_s):
        if np.std(y_sim_np[:, i]) > 1e-12 and np.std(y_true_np[:, i]) > 1e-12:
            r_vals[i] = float(np.corrcoef(y_true_np[:, i], y_sim_np[:, i])[0, 1])
        else:
            r_vals[i] = 0.0

    return {
        "y_sim": y_sim_np,
        "r2": r2,
        "r2_debiased": r2_debiased,
        "pearson_r": r_vals,
        "pearson_r2": r_vals ** 2,
        "rmse": rmse,
        "mse": mse,
        "bias": bias,
        "bias_mse_frac": bias_mse_frac,
        "r2_mean": float(np.mean(r2)),
        "r2_median": float(np.median(r2)),
        "rmse_mean": float(np.mean(rmse)),
    }


def train_mox_multiple_shooting(
    y_train_fit: torch.Tensor,
    cx_train_fit: torch.Tensor,
    ce_train_fit: torch.Tensor,
    y_val: torch.Tensor,
    cx_val: torch.Tensor,
    ce_val: torch.Tensor,
    channels_1based: List[int],
    window_len: int = 300,
    batch_size: int = 64,
    n_steps: int = 900,
    lr: float = 0.05,
    symmetric: bool = False,
    tau_min: float = 1.0,
    seed: int = eas_data.SEED,
    eval_every: int = 30,
    patience_evals: int = 12,
    verbose: bool = False,
) -> Tuple[MOXArray, Dict[str, Any]]:
    """Train MOXArray parameters with batched multiple shooting on `train_fit`.

    Strict anti-leakage:
      - Gradient updates sample windows ONLY inside `train_fit` ([1200, 19440) s).
      - Model checkpoint & early stopping use ONLY `val` ([19440, 24000) s) free-run 1000 s.
      - Test data is NEVER passed to this function.
    """
    set_all_seeds(seed)
    n_tr, n_s = y_train_fit.shape
    if window_len >= n_tr:
        raise ValueError(f"window_len ({window_len}) must be < train_fit length ({n_tr})")

    # Initialize clean-air baseline y_offset purely from train_fit clean-air samples
    clean_mask = (cx_train_fit < 1.0) & (ce_train_fit < 0.1)
    if int(clean_mask.sum().item()) >= 50:
        y_init_base = torch.quantile(y_train_fit[clean_mask], 0.5, dim=0)
    else:
        y_init_base = torch.quantile(y_train_fit, 0.10, dim=0)

    # Per-sensor variance on train_fit for balanced variance-normalized MSE
    y_var_tr = torch.var(y_train_fit, dim=0, unbiased=False).clamp(min=1e-4)  # (S,)

    model = MOXArray(
        n_sensors=n_s,
        channels=channels_1based,
        tau_min=tau_min,
        symmetric=symmetric,
        scale_x=500.0,
        scale_e=20.0,
        y_offset=y_init_base,
        init_tau_up=15.0,
        init_tau_down=40.0 if not symmetric else 25.0,
        init_beta=0.35,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps, eta_min=lr * 0.02)

    max_start = n_tr - window_len
    w_offsets = torch.arange(window_len, dtype=torch.long)

    best_val_r2 = -float("inf")
    best_val_nmse = float("inf")
    best_step = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: List[Dict[str, float]] = []

    for step in range(1, n_steps + 1):
        model.train()
        starts = torch.randint(0, max_start + 1, (batch_size,))
        idx = starts[:, None] + w_offsets[None, :]  # (B, W)

        y0 = y_train_fit[starts]          # (B, S)
        y_win = y_train_fit[idx]          # (B, W, S)
        cx_win = cx_train_fit[idx]        # (B, W)
        ce_win = ce_train_fit[idx]        # (B, W)

        y_hat = model.simulate(y0, cx_win, ce_win, dt=1.0)
        sq_err = (y_hat - y_win) ** 2
        # Variance-normalized MSE averaged across windows, time, and sensors
        loss = torch.mean(sq_err / y_var_tr[None, None, :])

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        scheduler.step()

        if step % eval_every == 0 or step == n_steps:
            val_eval = evaluate_free_run_chunks(model, y_val, cx_val, ce_val, chunk_len=1000, dt=1.0)
            val_nmse = float(np.mean(val_eval["mse"] / y_var_tr.cpu().numpy()))
            val_r2_mean = val_eval["r2_mean"]
            history.append(
                {
                    "step": int(step),
                    "train_loss": float(loss.item()),
                    "val_nmse": val_nmse,
                    "val_r2_mean": val_r2_mean,
                    "val_r2_median": val_eval["r2_median"],
                }
            )
            # Select best checkpoint purely on validation mean R^2 (after initial warmup steps)
            if step >= 90 and val_r2_mean > best_val_r2 + 1e-5:
                best_val_r2 = val_r2_mean
                best_val_nmse = val_nmse
                best_step = step
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            elif step >= 90:
                no_improve += 1

            if verbose and (step % (eval_every * 3) == 0 or step == n_steps):
                print(
                    f"      step {step:4d}/{n_steps} | train_loss={loss.item():.4f} | "
                    f"val_nmse={val_nmse:.4f} | val_R2_mean={val_r2_mean:.4f} | "
                    f"val_R2_med={val_eval['r2_median']:.4f}",
                    flush=True,
                )

            if step >= 300 and no_improve >= patience_evals:
                break

    model.load_state_dict(best_state)
    return model, {
        "best_step": int(best_step),
        "best_val_r2_mean": float(best_val_r2),
        "best_val_nmse": float(best_val_nmse),
        "total_steps_run": int(step),
        "window_len": int(window_len),
        "symmetric": bool(symmetric),
        "history": history,
    }


def _build_chamber_signals(
    co_1hz: np.ndarray,
    eth_1hz: np.ndarray,
    use_chamber: bool,
    tau_c: float,
    t_d: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if use_chamber:
        cx_np = chamber_response(co_1hz, tau_c=tau_c, t_d=t_d, dt=1.0)
        ce_np = chamber_response(eth_1hz, tau_c=tau_c, t_d=t_d, dt=1.0)
    else:
        cx_np = co_1hz.copy()
        ce_np = eth_1hz.copy()
    return (
        torch.tensor(cx_np, dtype=torch.float32),
        torch.tensor(ce_np, dtype=torch.float32),
    )


def _eval_model_all_splits(
    model: MOXArray,
    y_all: torch.Tensor,
    cx_all: torch.Tensor,
    ce_all: torch.Tensor,
    splits: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Evaluate a frozen model on train_fit, val, train_all ([1200,24000)), and test ([24000,end])."""
    out: Dict[str, Any] = {}
    for key in ("train_fit", "val", "train_all", "test"):
        m = splits[key]
        out[key] = evaluate_free_run_chunks(
            model, y_all[m], cx_all[m], ce_all[m], chunk_len=1000, dt=1.0
        )
    return out


def part2(
    seed: int = eas_data.SEED,
    tau_c: float = 12.0,
    w_main: int = 240,
    w_short: int = 60,
) -> Dict[str, Any]:
    """Execute Part 2 (P1): system identification, 3 ablations, diagnostics, JSON + .dat."""
    t0_all = time.perf_counter()
    # Optimal thread count for small (64, 15) CPU tensors (avoids OpenMP barrier overhead)
    torch.set_num_threads(2)
    set_all_seeds(seed)

    print("=" * 78, flush=True)
    print("EAS SPS 2026/2027 — BAGIAN 2 (P1): IDENTIFIKASI SISTEM TERDIFERENSIASI", flush=True)
    print("=" * 78, flush=True)

    # 1. Load 1 Hz anti-aliased cache of UCI 322 (ethylene_CO)
    cache = eas_data.cache_322("ethylene_CO")
    t_1hz = cache["t"]
    co_1hz = cache["gas_x"]
    eth_1hz = cache["ethylene"]
    sens_1hz = cache["sensors"]
    valid_idx = cache["valid_channels"]              # 0-based (15 healthy channels, ch2 excluded)
    channels_1based = [i + 1 for i in valid_idx]     # 1-based [1, 3, 4, ..., 16]

    splits = eas_data.get_uci322_splits(t_1hz)
    m_tr = splits["train_fit"]
    m_va = splits["val"]
    m_tall = splits["train_all"]
    m_te = splits["test"]

    # Log-conductance y_i = ln(G_i); post-warmup values are all strictly positive (>232)
    y_all_np = np.log(np.maximum(sens_1hz[:, valid_idx], 1e-6))
    y_all = torch.tensor(y_all_np, dtype=torch.float32)

    print(
        f"[2.1] Cache 1 Hz dimuat: {len(t_1hz):,} titik, {len(channels_1based)} kanal sehat "
        f"(ch2 dikeluarkan)."
    )
    print(
        f"      Split anti-kebocoran: train_fit={int(m_tr.sum()):,} s [1200, 19440) | "
        f"val={int(m_va.sum()):,} s [19440, 24000) | test={int(m_te.sum()):,} s [24000, end]"
    )

    # -----------------------------------------------------------------------
    # 2.2 Data-driven selection of transport delay t_d strictly on train_fit -> val
    # -----------------------------------------------------------------------
    print(f"\n[2.2] Seleksi tunda transport t_d (tau_c={tau_c:.1f} s) KHUSUS pada train_fit -> val ...", flush=True)
    td_candidates = [0, 4, 8, 10, 12, 14, 16]
    td_sweep: List[Dict[str, float]] = []

    for td_cand in td_candidates:
        cx_c, ce_c = _build_chamber_signals(co_1hz, eth_1hz, use_chamber=True, tau_c=tau_c, t_d=float(td_cand))
        mdl_c, info_c = train_mox_multiple_shooting(
            y_all[m_tr], cx_c[m_tr], ce_c[m_tr],
            y_all[m_va], cx_c[m_va], ce_c[m_va],
            channels_1based=channels_1based,
            window_len=120,
            batch_size=64,
            n_steps=260,
            lr=0.05,
            symmetric=False,
            seed=seed,
            eval_every=40,
            patience_evals=10,
            verbose=False,
        )
        tr_ev = evaluate_free_run_chunks(mdl_c, y_all[m_tr], cx_c[m_tr], ce_c[m_tr], chunk_len=1000)
        va_ev = evaluate_free_run_chunks(mdl_c, y_all[m_va], cx_c[m_va], ce_c[m_va], chunk_len=1000)
        row = {
            "t_d_s": float(td_cand),
            "train_r2_mean": tr_ev["r2_mean"],
            "train_r2_median": tr_ev["r2_median"],
            "val_nmse": info_c["best_val_nmse"],
            "val_r2_mean": va_ev["r2_mean"],
            "val_r2_median": va_ev["r2_median"],
            "val_rmse_mean": va_ev["rmse_mean"],
        }
        td_sweep.append(row)
        print(
            f"      t_d={td_cand:2d} s -> tr_R2_med={row['train_r2_median']:.4f} | "
            f"val_R2_mean={row['val_r2_mean']:.4f} | val_R2_median={row['val_r2_median']:.4f} | "
            f"val_nmse={row['val_nmse']:.4f}",
            flush=True,
        )

    best_td_row = max(td_sweep, key=lambda r: r["val_r2_mean"])
    t_d_best = float(best_td_row["t_d_s"])
    print(f"      => Terpilih t_d = {t_d_best:.1f} s (berdasarkan val_R2_mean tertinggi pada [19440, 24000) s).", flush=True)

    _save_dat(
        DAT_DIR / "part2_td_val_sweep.dat",
        ["t_d_s", "train_r2_mean", "train_r2_median", "val_nmse", "val_r2_mean", "val_r2_median", "val_rmse_mean"],
        [
            np.array([r["t_d_s"] for r in td_sweep]),
            np.array([r["train_r2_mean"] for r in td_sweep]),
            np.array([r["train_r2_median"] for r in td_sweep]),
            np.array([r["val_nmse"] for r in td_sweep]),
            np.array([r["val_r2_mean"] for r in td_sweep]),
            np.array([r["val_r2_median"] for r in td_sweep]),
            np.array([r["val_rmse_mean"] for r in td_sweep]),
        ],
    )

    # Build chamber signals for the selected t_d_best
    cx_ch, ce_ch = _build_chamber_signals(co_1hz, eth_1hz, use_chamber=True, tau_c=tau_c, t_d=t_d_best)
    cx_noch, ce_noch = _build_chamber_signals(co_1hz, eth_1hz, use_chamber=False, tau_c=0.0, t_d=0.0)

    # -----------------------------------------------------------------------
    # 2.3 Main Model (Asymmetric tau+ / tau-, With Chamber, W = w_main = 240 s)
    # -----------------------------------------------------------------------
    print(f"\n[2.3] Melatih model utama P1 (asimetris, chamber tau_c={tau_c}s t_d={t_d_best}s, W={w_main} s) ...", flush=True)
    model_main, train_info_main = train_mox_multiple_shooting(
        y_all[m_tr], cx_ch[m_tr], ce_ch[m_tr],
        y_all[m_va], cx_ch[m_va], ce_ch[m_va],
        channels_1based=channels_1based,
        window_len=w_main,
        batch_size=64,
        n_steps=500,
        lr=0.04,
        symmetric=False,
        seed=seed,
        eval_every=30,
        patience_evals=12,
        verbose=True,
    )
    eval_main = _eval_model_all_splits(model_main, y_all, cx_ch, ce_ch, splits)
    params_main = model_main.to_parameter_dict()
    print(
        f"      => Utama: R2_train={eval_main['train_all']['r2_mean']:.4f} (med {eval_main['train_all']['r2_median']:.4f}) | "
        f"R2_val={eval_main['val']['r2_mean']:.4f} (med {eval_main['val']['r2_median']:.4f}) | "
        f"R2_test={eval_main['test']['r2_mean']:.4f} (med {eval_main['test']['r2_median']:.4f})",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 2.4 Three Mandatory Ablations
    # -----------------------------------------------------------------------
    print("\n[2.4] Menjalankan 3 eksperimen ablasi wajib ...", flush=True)

    # Ablation (a): Symmetric tau (tau_up == tau_down)
    print("  (a) Ablasi tau simetris (tau+ = tau-) ...", flush=True)
    model_sym, info_sym = train_mox_multiple_shooting(
        y_all[m_tr], cx_ch[m_tr], ce_ch[m_tr],
        y_all[m_va], cx_ch[m_va], ce_ch[m_va],
        channels_1based=channels_1based,
        window_len=w_main,
        batch_size=64,
        n_steps=500,
        lr=0.04,
        symmetric=True,
        seed=seed,
        eval_every=30,
        patience_evals=12,
        verbose=False,
    )
    eval_sym = _eval_model_all_splits(model_sym, y_all, cx_ch, ce_ch, splits)
    params_sym = model_sym.to_parameter_dict()
    print(
        f"      => Simetris: R2_train={eval_sym['train_all']['r2_mean']:.4f} | "
        f"R2_val={eval_sym['val']['r2_mean']:.4f} | R2_test={eval_sym['test']['r2_mean']:.4f} "
        f"(med {eval_sym['test']['r2_median']:.4f})",
        flush=True,
    )

    # Ablation (b): No chamber (c_ch = c_in directly, no tau_c and no t_d)
    print("  (b) Ablasi tanpa chamber (c_ch = c_in, tanpa tunda & filter chamber) ...", flush=True)
    model_nc, info_nc = train_mox_multiple_shooting(
        y_all[m_tr], cx_noch[m_tr], ce_noch[m_tr],
        y_all[m_va], cx_noch[m_va], ce_noch[m_va],
        channels_1based=channels_1based,
        window_len=w_main,
        batch_size=64,
        n_steps=500,
        lr=0.04,
        symmetric=False,
        seed=seed,
        eval_every=30,
        patience_evals=12,
        verbose=False,
    )
    eval_nc = _eval_model_all_splits(model_nc, y_all, cx_noch, ce_noch, splits)
    params_nc = model_nc.to_parameter_dict()
    print(
        f"      => Tanpa chamber: R2_train={eval_nc['train_all']['r2_mean']:.4f} | "
        f"R2_val={eval_nc['val']['r2_mean']:.4f} | R2_test={eval_nc['test']['r2_mean']:.4f} "
        f"(med {eval_nc['test']['r2_median']:.4f})",
        flush=True,
    )

    # Ablation (c): Two shooting window lengths W (w_short=60 s vs w_main=240 s)
    print(f"  (c) Ablasi panjang jendela multiple shooting W={w_short} s vs W={w_main} s ...", flush=True)
    model_ws, info_ws = train_mox_multiple_shooting(
        y_all[m_tr], cx_ch[m_tr], ce_ch[m_tr],
        y_all[m_va], cx_ch[m_va], ce_ch[m_va],
        channels_1based=channels_1based,
        window_len=w_short,
        batch_size=64,
        n_steps=500,
        lr=0.04,
        symmetric=False,
        seed=seed,
        eval_every=30,
        patience_evals=12,
        verbose=False,
    )
    eval_ws = _eval_model_all_splits(model_ws, y_all, cx_ch, ce_ch, splits)
    params_ws = model_ws.to_parameter_dict()
    print(
        f"      => W={w_short} s: R2_train={eval_ws['train_all']['r2_mean']:.4f} | "
        f"R2_val={eval_ws['val']['r2_mean']:.4f} | R2_test={eval_ws['test']['r2_mean']:.4f} "
        f"(med {eval_ws['test']['r2_median']:.4f})",
        flush=True,
    )

    def _ablation_summary(ev: Dict[str, Any], prm: Dict[str, Any], tr_inf: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "r2_train": [float(x) for x in ev["train_all"]["r2"]],
            "r2_train_fit": [float(x) for x in ev["train_fit"]["r2"]],
            "r2_val": [float(x) for x in ev["val"]["r2"]],
            "r2_test": [float(x) for x in ev["test"]["r2"]],
            "r2_train_mean": ev["train_all"]["r2_mean"],
            "r2_train_median": ev["train_all"]["r2_median"],
            "r2_val_mean": ev["val"]["r2_mean"],
            "r2_val_median": ev["val"]["r2_median"],
            "r2_test_mean": ev["test"]["r2_mean"],
            "r2_test_median": ev["test"]["r2_median"],
            "rmse_test_mean": ev["test"]["rmse_mean"],
            "tau_up": prm["tau_up"],
            "tau_down": prm["tau_down"],
            "best_step": tr_inf["best_step"],
        }

    # -----------------------------------------------------------------------
    # 2.5 Quantitative Failure Diagnosis & Comparison with Part 1.5
    # -----------------------------------------------------------------------
    print("\n[2.5] Diagnostik fisis kegagalan/drift & ekspor berkas .dat GNUplot ...")

    # Compare tau_up / tau_down with Part 1.5 (if results/part1_metrics.json exists)
    p1_path = RESULTS_DIR / "part1_metrics.json"
    p1_tau_up = [float("nan")] * len(channels_1based)
    p1_tau_down = [float("nan")] * len(channels_1based)
    p1_td = [float("nan")] * len(channels_1based)
    p1_dom_gas = [""] * len(channels_1based)
    comparison_p15: Dict[str, Any] = {}

    if p1_path.is_file():
        with p1_path.open("r", encoding="utf-8") as fh:
            p1 = json.load(fh)
        by_ch = {int(r["channel"]): r for r in p1["part1_5_step_response"]["per_sensor"]}
        for j, ch in enumerate(channels_1based):
            if ch in by_ch:
                p1_tau_up[j] = float(by_ch[ch]["tau_up_median_s"])
                p1_tau_down[j] = float(by_ch[ch]["tau_down_median_s"])
                p1_td[j] = float(by_ch[ch]["td_step_median_s"])
                p1_dom_gas[j] = str(by_ch[ch]["dominant_gas"])
        tu_p2 = np.array(params_main["tau_up"])
        td_p2 = np.array(params_main["tau_down"])
        tu_p1 = np.array(p1_tau_up)
        td_p1 = np.array(p1_tau_down)
        comparison_p15 = {
            "part1_5_tau_up_median_s": p1_tau_up,
            "part1_5_tau_down_median_s": p1_tau_down,
            "part1_5_td_median_s": p1_td,
            "dominant_gas": p1_dom_gas,
            "pearson_r_tau_up": float(np.corrcoef(tu_p2, tu_p1)[0, 1]),
            "pearson_r_tau_down": float(np.corrcoef(td_p2, td_p1)[0, 1]),
            "median_ratio_p2_over_p1_tau_up": float(np.median(tu_p2 / tu_p1)),
            "median_ratio_p2_over_p1_tau_down": float(np.median(td_p2 / td_p1)),
            "median_asymmetry_ratio_p2": float(np.median(td_p2 / tu_p2)),
            "median_asymmetry_ratio_p1": float(np.median(td_p1 / tu_p1)),
        }

    # Per-sensor drift & error decomposition diagnostics across train_fit, val, test
    t_te = t_1hz[m_te]
    y_te_meas = y_all_np[m_te]
    y_te_sim = eval_main["test"]["y_sim"]
    err_te = y_te_meas - y_te_sim  # (N_te, 15)

    # Zero-gas (clean air: CO==0 and C2H4==0 for at least 30 s) baseline in train_fit vs val vs test
    zero_gas = (co_1hz == 0.0) & (eth_1hz == 0.0)
    # Require >= 30 s into clean air so sensors have partially recovered
    zero_clean = np.zeros_like(zero_gas)
    run_z = 0
    for k in range(len(zero_gas)):
        run_z = (run_z + 1) if zero_gas[k] else 0
        if run_z >= 30:
            zero_clean[k] = True

    base_tr = np.median(y_all_np[m_tr & zero_clean], axis=0)
    base_va = np.median(y_all_np[m_va & zero_clean], axis=0)
    base_te = np.median(y_all_np[m_te & zero_clean], axis=0)
    # In-train drift: first half [1200, 10320) vs second half [10320, 19440) of train_fit
    m_tr_early = (t_1hz >= 1200.0) & (t_1hz < 10320.0)
    m_tr_late = (t_1hz >= 10320.0) & (t_1hz < 19440.0)
    in_train_shift = np.mean(y_all_np[m_tr_late], axis=0) - np.mean(y_all_np[m_tr_early], axis=0)

    # Linear residual drift slope on test (ln G per hour)
    t_te_h = (t_te - t_te[0]) / 3600.0
    tc = t_te_h - np.mean(t_te_h)
    denom_t = float(np.dot(tc, tc))
    slope_te_per_h = (tc @ (err_te - np.mean(err_te, axis=0, keepdims=True))) / denom_t

    per_sensor_diag: List[Dict[str, Any]] = []
    for j, ch in enumerate(channels_1based):
        r2_tr = float(eval_main["train_all"]["r2"][j])
        r2_va = float(eval_main["val"]["r2"][j])
        r2_te = float(eval_main["test"]["r2"][j])
        r2_te_deb = float(eval_main["test"]["r2_debiased"][j])
        pr2_te = float(eval_main["test"]["pearson_r2"][j])
        bias_te = float(eval_main["test"]["bias"][j])
        bfrac = float(eval_main["test"]["bias_mse_frac"][j])
        d_base = float(base_te[j] - base_tr[j])

        # Classify root cause quantitatively
        if r2_te >= 0.80:
            cause = "high_fidelity"
        elif bfrac >= 0.50 and r2_te_deb >= 0.70:
            cause = "baseline_drift_dominant"
        elif r2_tr < 0.75 and abs(float(in_train_shift[j])) >= 0.25:
            cause = "severe_intratrain_drift_causing_tau_inflation"
        elif bfrac >= 0.35 and pr2_te >= 0.75:
            cause = "baseline_drift_plus_gain_shift"
        elif r2_tr < 0.75:
            cause = "model_underfit_or_nonlinearity"
        else:
            cause = "mixed_drift_and_model_mismatch"

        per_sensor_diag.append(
            {
                "channel": ch,
                "dominant_gas": p1_dom_gas[j],
                "r2_train": r2_tr,
                "r2_val": r2_va,
                "r2_test": r2_te,
                "r2_test_debiased": r2_te_deb,
                "pearson_r2_test": pr2_te,
                "rmse_test": float(eval_main["test"]["rmse"][j]),
                "test_bias_lnG": bias_te,
                "bias_fraction_of_test_mse": bfrac,
                "in_train_half_shift_lnG": float(in_train_shift[j]),
                "zero_gas_baseline_train": float(base_tr[j]),
                "zero_gas_baseline_val": float(base_va[j]),
                "zero_gas_baseline_test": float(base_te[j]),
                "zero_gas_drift_train_to_test": d_base,
                "test_residual_slope_lnG_per_h": float(slope_te_per_h[j]),
                "primary_diagnosis": cause,
            }
        )

    # Identify worst 3 and best 3 sensors on test R^2
    order_r2 = np.argsort(eval_main["test"]["r2"])
    worst_3_chs = [channels_1based[i] for i in order_r2[:3]]
    best_3_chs = [channels_1based[i] for i in order_r2[-3:][::-1]]

    # Pick a 1000 s free-run test chunk (aligned to chunk boundaries 0, 1000, 2000, ...)
    # with strong activity in BOTH CO and C2H4 for mandatory Figure (Bagian 2.5)
    co_te = co_1hz[m_te]
    eth_te = eth_1hz[m_te]
    n_te_chunks = len(t_te) // 1000
    best_chunk_k = 1
    best_activity = -1.0
    for k in range(min(n_te_chunks, 15)):
        sl = slice(k * 1000, (k + 1) * 1000)
        act = float(np.std(co_te[sl]) / 200.0 + np.std(eth_te[sl]) / 8.0)
        if act > best_activity:
            best_activity = act
            best_chunk_k = k

    sl_plot = slice(best_chunk_k * 1000, (best_chunk_k + 1) * 1000)
    t_chunk_start = float(t_te[sl_plot.start])
    t_rel_1000 = t_te[sl_plot] - t_chunk_start

    # Choose 4 channels to export in part2_test_1000s.dat:
    # best CO-dominant, best C2H4-dominant, and 2 lowest test-R^2 channels
    ch_co_best = max(
        [j for j, g in enumerate(p1_dom_gas) if g == "CO"] or [3],
        key=lambda j: eval_main["test"]["r2"][j],
    )
    ch_eth_best = max(
        [j for j, g in enumerate(p1_dom_gas) if g == "C2H4"] or [2],
        key=lambda j: eval_main["test"]["r2"][j],
    )
    ch_low1 = int(order_r2[0])
    ch_low2 = int(order_r2[1])
    plot_indices = []
    for idx_j in [ch_eth_best, ch_co_best, ch_low2, ch_low1]:
        if idx_j not in plot_indices:
            plot_indices.append(idx_j)
    plot_chs = [channels_1based[j] for j in plot_indices]

    cols_1000 = ["t_rel_s", "CO_ppm", "C2H4_ppm"]
    arrs_1000 = [t_rel_1000, co_te[sl_plot], eth_te[sl_plot]]
    for j in plot_indices:
        ch = channels_1based[j]
        cols_1000.extend([f"ch{ch}_meas", f"ch{ch}_sim"])
        arrs_1000.extend([y_te_meas[sl_plot, j], y_te_sim[sl_plot, j]])
    _save_dat(DAT_DIR / "part2_test_1000s.dat", cols_1000, arrs_1000)

    # Export per-sensor R^2 & parameter comparison .dat
    _save_dat(
        DAT_DIR / "part2_r2_per_sensor.dat",
        [
            "channel", "r2_train", "r2_val", "r2_test", "r2_test_debiased",
            "pearson_r2_test", "test_bias_lnG", "zero_gas_drift",
            "tau_up_p2", "tau_down_p2", "tau_up_p15", "tau_down_p15",
        ],
        [
            np.array(channels_1based, dtype=float),
            eval_main["train_all"]["r2"],
            eval_main["val"]["r2"],
            eval_main["test"]["r2"],
            eval_main["test"]["r2_debiased"],
            eval_main["test"]["pearson_r2"],
            eval_main["test"]["bias"],
            base_te - base_tr,
            np.array(params_main["tau_up"]),
            np.array(params_main["tau_down"]),
            np.array(p1_tau_up),
            np.array(p1_tau_down),
        ],
    )

    # Export half-hourly binned residual drift trajectory over entire post-warmup [1200, end] s
    y_post_all = y_all[t_1hz >= eas_data.UCI322_WARMUP_S]
    cx_post_all = cx_ch[t_1hz >= eas_data.UCI322_WARMUP_S]
    ce_post_all = ce_ch[t_1hz >= eas_data.UCI322_WARMUP_S]
    t_post_all = t_1hz[t_1hz >= eas_data.UCI322_WARMUP_S]
    ev_post = evaluate_free_run_chunks(model_main, y_post_all, cx_post_all, ce_post_all, chunk_len=1000)
    res_post = y_post_all.cpu().numpy() - ev_post["y_sim"]

    bin_s = 1800.0  # 30-min bins
    t_edges = np.arange(1200.0, float(t_post_all[-1]), bin_s)
    t_mids_h: List[float] = []
    drift_rows: List[List[float]] = []
    diag_chs = [channels_1based[j] for j in plot_indices]
    for t_a in t_edges:
        bm = (t_post_all >= t_a) & (t_post_all < t_a + bin_s)
        if int(bm.sum()) < 300:
            continue
        t_mids_h.append(float((t_a + 0.5 * bin_s) / 3600.0))
        drift_rows.append([float(np.mean(res_post[bm, j])) for j in plot_indices])
    drift_arr = np.asarray(drift_rows, dtype=np.float64)
    _save_dat(
        DAT_DIR / "part2_drift_diagnostic.dat",
        ["t_h"] + [f"res_ch{ch}" for ch in diag_chs],
        [np.array(t_mids_h)] + [drift_arr[:, k] for k in range(len(diag_chs))],
    )

    # -----------------------------------------------------------------------
    # Assemble Appendix-A compliant JSON + complete supporting fields
    # -----------------------------------------------------------------------
    elapsed = time.perf_counter() - t0_all
    results: Dict[str, Any] = {
        # --- Mandatory Appendix A top-level keys ---
        "channels": channels_1based,
        "r2_train": [float(x) for x in eval_main["train_all"]["r2"]],
        "r2_test": [float(x) for x in eval_main["test"]["r2"]],
        "tau_up": params_main["tau_up"],
        "tau_down": params_main["tau_down"],
        "beta": params_main["beta"],
        "ablation": {
            "symmetric": _ablation_summary(eval_sym, params_sym, info_sym),
            "no_chamber": _ablation_summary(eval_nc, params_nc, info_nc),
            "W": {
                f"W_{w_short}": _ablation_summary(eval_ws, params_ws, info_ws),
                f"W_{w_main}": _ablation_summary(eval_main, params_main, train_info_main),
            },
        },
        # --- Supporting physical parameters (enables Phase 3 reload without .pt) ---
        "g0": params_main["g0"],
        "k_x": params_main["k_x"],
        "k_e": params_main["k_e"],
        "scale_x": params_main["scale_x"],
        "scale_e": params_main["scale_e"],
        "tau_min": params_main["tau_min"],
        "tau_c": float(tau_c),
        "t_d": float(t_d_best),
        "seed": int(seed),
        "window_len_main": int(w_main),
        "best_step": train_info_main["best_step"],
        # --- Detailed split metrics ---
        "r2_train_fit": [float(x) for x in eval_main["train_fit"]["r2"]],
        "r2_val": [float(x) for x in eval_main["val"]["r2"]],
        "r2_train_mean": eval_main["train_all"]["r2_mean"],
        "r2_train_median": eval_main["train_all"]["r2_median"],
        "r2_val_mean": eval_main["val"]["r2_mean"],
        "r2_val_median": eval_main["val"]["r2_median"],
        "r2_test_mean": eval_main["test"]["r2_mean"],
        "r2_test_median": eval_main["test"]["r2_median"],
        "rmse_train": [float(x) for x in eval_main["train_all"]["rmse"]],
        "rmse_val": [float(x) for x in eval_main["val"]["rmse"]],
        "rmse_test": [float(x) for x in eval_main["test"]["rmse"]],
        # --- Validation sweep, Part 1.5 comparison, and failure diagnostics ---
        "td_val_sweep": td_sweep,
        "comparison_part1_5": comparison_p15,
        "diagnostics": {
            "best_3_test_channels": best_3_chs,
            "worst_3_test_channels": worst_3_chs,
            "test_1000s_slice_start_s": t_chunk_start,
            "test_1000s_exported_channels": plot_chs,
            "per_sensor": per_sensor_diag,
        },
        "runtime_seconds": float(elapsed),
    }

    out_path = RESULTS_DIR / "part2_metrics.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"\n[SELESAI] Bagian 2 selesai dalam {elapsed:.1f} s.")
    print(f"          Metrics JSON : {out_path}")
    print(f"          Best 3 test  : {best_3_chs} | Worst 3 test: {worst_3_chs}")
    print(f"          1000s slice  : t=[{t_chunk_start:.0f}, {t_chunk_start + 1000:.0f}) s, kanal={plot_chs}")
    return results


# ===========================================================================
# Part 3 (P2) — Inverse Concentration Estimation PINN & Baselines
# ===========================================================================
class InverseGasCNN(nn.Module):
    """Lightweight 1D-CNN mapping a (2H+1)-second sensor window -> [c_CO, c_C2H4] >= 0.

    Input:  (B, n_sensors, 2H+1) standardized ln(G) window
    Output: (B, 2) normalized non-negative chamber concentrations (c_hat / c_scale)
    """

    def __init__(self, n_sensors: int = 15, half_window: int = 15, hidden: int = 24) -> None:
        super().__init__()
        self.half_window = int(half_window)
        self.conv = nn.Sequential(
            nn.Conv1d(n_sensors, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)  # (B, hidden, 2H+1)
        feat = torch.cat([h.mean(dim=-1), h[:, :, self.half_window]], dim=-1)
        raw = self.head(feat)
        # Smooth non-negativity (beta=2.0 allows clean convergence close to 0 ppm)
        return F.softplus(raw, beta=2.0)


def _build_split_windows(y_norm: np.ndarray, half_window: int) -> torch.Tensor:
    """Create zero-leakage (N, S, 2H+1) window tensor strictly inside one split via edge padding."""
    # y_norm: (N, S) -> transpose (S, N) -> edge pad H on each side -> unfold -> (N, S, 2H+1)
    y_t = torch.tensor(y_norm.T, dtype=torch.float32)  # (S, N)
    y_pad = F.pad(y_t.unsqueeze(0), (half_window, half_window), mode="replicate").squeeze(0)  # (S, N+2H)
    win = y_pad.unfold(dimension=1, size=2 * half_window + 1, step=1)  # (S, N, 2H+1)
    return win.permute(1, 0, 2).contiguous()  # (N, S, 2H+1)


def _sample_contiguous_blocks(
    n_total: int,
    frac: float,
    block_len: int,
    c_true: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, List[int]]:
    """Sample contiguous `block_len`-second labeled blocks (NOT random points) from train_fit.

    Returns (sorted_labeled_indices, chosen_block_start_offsets).
    """
    n_blocks_all = n_total // block_len
    if frac >= 0.999:
        return np.arange(n_total, dtype=np.int64), [b * block_len for b in range(n_blocks_all)]

    n_pick = max(1, int(round(frac * n_blocks_all)))
    rng = np.random.default_rng(seed)

    # Ensure sampled blocks contain non-trivial excitation of both CO and C2H4
    for _ in range(50):
        chosen_blocks = sorted(rng.choice(n_blocks_all, size=n_pick, replace=False).tolist())
        idx_list = [np.arange(b * block_len, (b + 1) * block_len, dtype=np.int64) for b in chosen_blocks]
        idx = np.concatenate(idx_list)
        if np.std(c_true[idx, 0]) > 20.0 and np.std(c_true[idx, 1]) > 1.0:
            return idx, [int(b * block_len) for b in chosen_blocks]

    return idx, [int(b * block_len) for b in chosen_blocks]


@torch.no_grad()
def _predict_in_batches(net: nn.Module, windows: torch.Tensor, batch_size: int = 1024) -> torch.Tensor:
    net.eval()
    outs: List[torch.Tensor] = []
    for i0 in range(0, windows.shape[0], batch_size):
        outs.append(net(windows[i0 : i0 + batch_size]))
    return torch.cat(outs, dim=0)


def _eval_concentration_metrics(c_true_ppm: np.ndarray, c_pred_ppm: np.ndarray) -> Dict[str, List[float]]:
    """Compute RMSE (ppm), R^2, and cross-correlation lag_s (via custom dsp_core) for [CO, C2H4]."""
    rmse_list: List[float] = []
    r2_list: List[float] = []
    lag_list: List[float] = []
    for g in range(2):
        yt = c_true_ppm[:, g]
        yp = c_pred_ppm[:, g]
        mse = float(np.mean((yt - yp) ** 2))
        rmse = float(np.sqrt(mse))
        var_y = float(np.var(yt))
        r2 = float(1.0 - mse / max(var_y, 1e-12))
        lag_res = dc.estimate_lag_xcorr(yt, yp, fs=1.0, max_lag_s=120.0)
        rmse_list.append(rmse)
        r2_list.append(r2)
        lag_list.append(float(lag_res["lag_s"]))
    return {"rmse_ppm": rmse_list, "r2": r2_list, "lag_s": lag_list}


def solve_physics_only_inversion(
    mox: MOXArray,
    y_test: torch.Tensor,
    dy_test: torch.Tensor,
    sigma_dy: torch.Tensor,
    n_grid: int = 31,
    n_refine_steps: int = 150,
    lr: float = 0.03,
) -> Tuple[np.ndarray, float]:
    """Baseline (a): Pointwise physics inversion min_{c >= 0} sum_i (r_i(c)/sigma_dy_i)^2.

    Two-stage global vectorized solver (no neural network, no SciPy):
      1. Exact 2D grid search (31 x 31 = 961 candidates) finds global basin per point.
      2. 150 steps of vectorized projected Adam refines all test points continuously.
    """
    mox.eval()
    n_pts = y_test.shape[0]
    co_grid = torch.linspace(0.0, 620.0, n_grid, dtype=torch.float32)
    eth_grid = torch.linspace(0.0, 24.0, n_grid, dtype=torch.float32)
    gx, ge = torch.meshgrid(co_grid, eth_grid, indexing="ij")
    c_cand = torch.stack([gx.reshape(-1), ge.reshape(-1)], dim=-1)  # (G, 2), G=961

    # Precompute equilibrium y_eq(c_cand) once: shape (G, S)
    with torch.no_grad():
        yeq_cand = mox.equilibrium(c_cand[:, 0], c_cand[:, 1])  # (G, S)
        tau_u = mox.tau_up[None, None, :]    # (1, 1, S)
        tau_d = mox.tau_down[None, None, :]  # (1, 1, S)
        s_dy = sigma_dy[None, None, :]       # (1, 1, S)

        best_idx = torch.empty(n_pts, dtype=torch.long)
        chunk = 512
        for i0 in range(0, n_pts, chunk):
            i1 = min(i0 + chunk, n_pts)
            yb = y_test[i0:i1, None, :]      # (B, 1, S)
            dyb = dy_test[i0:i1, None, :]    # (B, 1, S)
            diff = yeq_cand[None, :, :] - yb # (B, G, S)
            tau = torch.where(diff >= 0.0, tau_u, tau_d)
            r_norm = (dyb - diff / tau) / s_dy
            obj = torch.sum(r_norm * r_norm, dim=-1)  # (B, G)
            best_idx[i0:i1] = torch.argmin(obj, dim=1)

        c_init = c_cand[best_idx]  # (N, 2)

    # Stage 2: Vectorized continuous non-negative refinement
    scale_inv = torch.tensor([500.0, 20.0], dtype=torch.float32)
    c_norm_var = (c_init / scale_inv).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([c_norm_var], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_refine_steps, eta_min=1e-3)

    for _ in range(n_refine_steps):
        opt.zero_grad()
        c_ppm = c_norm_var * scale_inv
        r_norm = mox.residual(y_test, dy_test, c_ppm, scale=sigma_dy)
        loss = torch.mean(r_norm * r_norm)
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            c_norm_var.clamp_(min=0.0, max=3.0)  # non-negative, generous cap (1500 ppm CO, 60 ppm C2H4)

    with torch.no_grad():
        c_final = (c_norm_var * scale_inv).cpu().numpy().astype(np.float64)
        final_res_sq = float(torch.mean(mox.residual(y_test, dy_test, c_norm_var * scale_inv, scale=sigma_dy) ** 2).item())
    return c_final, final_res_sq


def _train_one_part3_run(
    win_tr: torch.Tensor,
    y_tr: torch.Tensor,
    dy_tr: torch.Tensor,
    c_tr_norm: torch.Tensor,
    labeled_idx: np.ndarray,
    win_va: torch.Tensor,
    c_va_norm: torch.Tensor,
    mox_frozen: MOXArray,
    c_scale: torch.Tensor,
    sigma_dy: torch.Tensor,
    lam: float,
    half_window: int,
    seed: int,
    n_steps: int = 500,
    batch_data: int = 256,
    batch_phys: int = 256,
    lr: float = 3e-3,
    eval_every: int = 25,
    patience_evals: int = 8,
) -> Tuple[InverseGasCNN, Dict[str, Any]]:
    """Train one P2 inverse PINN configuration with strict inductive collocation on train_fit."""
    set_all_seeds(seed)
    n_tr = win_tr.shape[0]
    n_lab = len(labeled_idx)
    lab_idx_t = torch.tensor(labeled_idx, dtype=torch.long)

    net = InverseGasCNN(n_sensors=y_tr.shape[1], half_window=half_window, hidden=24)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)

    best_val_loss = float("inf")
    best_step = 0
    best_state = copy.deepcopy(net.state_dict())
    no_improve = 0

    b_d = min(batch_data, n_lab)
    for step in range(1, n_steps + 1):
        net.train()
        # Sample labeled mini-batch from the contiguous 200 s labeled blocks
        perm_d = torch.randint(0, n_lab, (b_d,))
        idx_d = lab_idx_t[perm_d]
        pred_d = net(win_tr[idx_d])  # (b_d, 2) normalized
        l_data = torch.mean((pred_d - c_tr_norm[idx_d]) ** 2)

        if lam > 0.0:
            # Collocation points R sampled strictly from train_fit (NO test inputs!)
            idx_r = torch.randint(0, n_tr, (batch_phys,))
            pred_r_norm = net(win_tr[idx_r])
            pred_r_ppm = pred_r_norm * c_scale
            r_norm = mox_frozen.residual(y_tr[idx_r], dy_tr[idx_r], pred_r_ppm, scale=sigma_dy)
            l_phys = torch.mean(r_norm * r_norm)
            loss = l_data + lam * l_phys
        else:
            l_phys = torch.tensor(0.0)
            loss = l_data

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == n_steps:
            val_pred = _predict_in_batches(net, win_va)
            val_loss = float(torch.mean((val_pred - c_va_norm) ** 2).item())
            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_step = step
                best_state = copy.deepcopy(net.state_dict())
                no_improve = 0
            else:
                no_improve += 1

            if step >= 150 and no_improve >= patience_evals:
                break

    net.load_state_dict(best_state)
    return net, {
        "best_step": int(best_step),
        "best_val_loss": float(best_val_loss),
        "steps_run": int(step),
    }


def part3(
    seeds: Tuple[int, ...] = eas_data.SEEDS_PART3,
    half_window: int = 15,
    block_len_s: int = 200,
    savgol_window: int = 11,
    savgol_poly: int = 3,
    n_steps: int = 500,
) -> Dict[str, Any]:
    """Execute Part 3 (P2): Inverse concentration PINN grid (frac x lambda x 3 seeds) + baselines."""
    t0_all = time.perf_counter()
    torch.set_num_threads(4)

    print("=" * 78, flush=True)
    print("EAS SPS 2026/2027 — BAGIAN 3 (P2): MASALAH BALIK MENAKSIR KONSENTRASI", flush=True)
    print("=" * 78, flush=True)

    # 1. Load frozen Part 2 physics parameters directly from results/part2_metrics.json
    p2_path = RESULTS_DIR / "part2_metrics.json"
    if not p2_path.is_file():
        raise FileNotFoundError(f"Required Part 2 parameters not found: {p2_path}. Run --part 2 first.")
    with p2_path.open("r", encoding="utf-8") as fh:
        p2 = json.load(fh)

    mox_frozen = MOXArray.from_parameter_dict(p2)
    mox_frozen.eval()
    for p in mox_frozen.parameters():
        p.requires_grad_(False)

    tau_c = float(p2["tau_c"])
    t_d = float(p2["t_d"])
    channels_1based = list(p2["channels"])

    # 2. Load 1 Hz anti-aliased UCI 322 cache & construct strict zero-leakage splits
    cache = eas_data.cache_322("ethylene_CO")
    t_1hz = cache["t"]
    co_1hz = cache["gas_x"]
    eth_1hz = cache["ethylene"]
    sens_1hz = cache["sensors"]
    valid_idx = cache["valid_channels"]
    splits = eas_data.get_uci322_splits(t_1hz)
    m_tr, m_va, m_te = splits["train_fit"], splits["val"], splits["test"]

    # Target: chamber concentration c_ch = [CO_ch, C2H4_ch] from Part 2 chamber_response
    cx_ch = chamber_response(co_1hz, tau_c=tau_c, t_d=t_d, dt=1.0)
    ce_ch = chamber_response(eth_1hz, tau_c=tau_c, t_d=t_d, dt=1.0)
    c_ch_all = np.column_stack([cx_ch, ce_ch])  # (N, 2)

    # Log-conductance per split + custom Savitzky-Golay derivative computed strictly within each split
    y_tr_np = np.log(np.maximum(sens_1hz[m_tr][:, valid_idx], 1e-6))
    y_va_np = np.log(np.maximum(sens_1hz[m_va][:, valid_idx], 1e-6))
    y_te_np = np.log(np.maximum(sens_1hz[m_te][:, valid_idx], 1e-6))

    dy_tr_np = dc.savgol_filter(y_tr_np, savgol_window, savgol_poly, deriv=1, delta=1.0, axis=0, mode="interp")
    dy_va_np = dc.savgol_filter(y_va_np, savgol_window, savgol_poly, deriv=1, delta=1.0, axis=0, mode="interp")
    dy_te_np = dc.savgol_filter(y_te_np, savgol_window, savgol_poly, deriv=1, delta=1.0, axis=0, mode="interp")

    c_tr_np = c_ch_all[m_tr]
    c_va_np = c_ch_all[m_va]
    c_te_np = c_ch_all[m_te]

    # Standardization statistics computed STRICTLY on train_fit
    y_mean_tr = np.mean(y_tr_np, axis=0)
    y_std_tr = np.std(y_tr_np, axis=0)
    sigma_dy_np = np.std(dy_tr_np, axis=0)          # per-sensor residual normalization scale
    c_scale_np = np.std(c_tr_np, axis=0)            # [std_CO, std_C2H4] so L_data is O(1)

    win_tr = _build_split_windows((y_tr_np - y_mean_tr) / y_std_tr, half_window)
    win_va = _build_split_windows((y_va_np - y_mean_tr) / y_std_tr, half_window)
    win_te = _build_split_windows((y_te_np - y_mean_tr) / y_std_tr, half_window)

    y_tr_t = torch.tensor(y_tr_np, dtype=torch.float32)
    dy_tr_t = torch.tensor(dy_tr_np, dtype=torch.float32)
    y_te_t = torch.tensor(y_te_np, dtype=torch.float32)
    dy_te_t = torch.tensor(dy_te_np, dtype=torch.float32)

    c_scale_t = torch.tensor(c_scale_np, dtype=torch.float32)
    sigma_dy_t = torch.tensor(sigma_dy_np, dtype=torch.float32)
    c_tr_norm_t = torch.tensor(c_tr_np / c_scale_np, dtype=torch.float32)
    c_va_norm_t = torch.tensor(c_va_np / c_scale_np, dtype=torch.float32)

    # Check initial O(1) balance of L_fisika at true vs zero concentrations on train_fit
    with torch.no_grad():
        r_true_sq = float(
            torch.mean(mox_frozen.residual(y_tr_t, dy_tr_t, torch.tensor(c_tr_np, dtype=torch.float32), scale=sigma_dy_t) ** 2).item()
        )
        r_zero_sq = float(
            torch.mean(mox_frozen.residual(y_tr_t, dy_tr_t, torch.zeros((len(y_tr_t), 2), dtype=torch.float32), scale=sigma_dy_t) ** 2).item()
        )

    print(
        f"[3.1] Parameter Bagian 2 dibekukan (tau_c={tau_c:.1f}s, t_d={t_d:.1f}s, 15 kanal) | "
        f"Jendela 2H+1={2*half_window+1} s | SG W={savgol_window} s",
        flush=True,
    )
    print(
        f"      Skala c_scale (std train_fit): CO={c_scale_np[0]:.2f} ppm, C2H4={c_scale_np[1]:.2f} ppm | "
        f"L_fisika(c_true)={r_true_sq:.3f}, L_fisika(0)={r_zero_sq:.3f}",
        flush=True,
    )
    print(
        "      Pengaturan kolokasi: INDUKTIF MURNI (R = train_fit [1200, 19440) s; masukan uji TIDAK dipakai).",
        flush=True,
    )

    # 3. Baseline (a): Pointwise physics inversion on test set
    print("\n[3.2] Baseline (a): Inversi fisika titik demi titik (physics_only) pada data uji ...", flush=True)
    t_po = time.perf_counter()
    c_pred_po, po_res_sq = solve_physics_only_inversion(mox_frozen, y_te_t, dy_te_t, sigma_dy_t)
    po_metrics = _eval_concentration_metrics(c_te_np, c_pred_po)
    print(
        f"      => physics_only ({time.perf_counter()-t_po:.1f}s): "
        f"RMSE=[{po_metrics['rmse_ppm'][0]:.2f}, {po_metrics['rmse_ppm'][1]:.3f}] ppm | "
        f"R2=[{po_metrics['r2'][0]:.3f}, {po_metrics['r2'][1]:.3f}] | "
        f"lag=[{po_metrics['lag_s'][0]:.1f}, {po_metrics['lag_s'][1]:.1f}] s",
        flush=True,
    )

    # 4. Full Grid: frac in {1.0, 0.1, 0.03} x lambda in {0, 1e-3, 1e-2, 1e-1, 1} x 3 seeds
    frac_specs = [(1.0, "1.0"), (0.1, "0.1"), (0.03, "0.03")]
    lam_specs = [(0.0, "0"), (1e-3, "0.001"), (1e-2, "0.01"), (1e-1, "0.1"), (1.0, "1")]

    print("\n[3.3] Menjalankan grid lengkap: 3 fraksi x 5 lambda x 3 seed = 45 run ...", flush=True)
    results: Dict[str, Any] = {}
    # Store seed=2026 test predictions for plotting the 1200 s comparison figure
    saved_preds_seed0: Dict[str, np.ndarray] = {}
    val_losses_by_key: Dict[str, float] = {}
    blocks_per_frac: Dict[str, int] = {}

    run_counter = 0
    total_runs = len(frac_specs) * len(lam_specs) * len(seeds)

    for frac_val, frac_str in frac_specs:
        # Pre-sample paired contiguous 200 s blocks per seed so all lambdas share identical labeled blocks!
        seed_blocks: Dict[int, Tuple[np.ndarray, List[int]]] = {}
        for sd in seeds:
            idx_lab, b_starts = _sample_contiguous_blocks(
                len(y_tr_np), frac_val, block_len_s, c_tr_np, seed=sd + int(round(frac_val * 1000))
            )
            seed_blocks[sd] = (idx_lab, b_starts)
        blocks_per_frac[frac_str] = len(seed_blocks[seeds[0]][1])

        for lam_val, lam_str in lam_specs:
            key = f"{frac_str}_{lam_str}"
            per_seed_list: List[Dict[str, Any]] = []

            for sd in seeds:
                run_counter += 1
                idx_lab, b_starts = seed_blocks[sd]
                net, tr_info = _train_one_part3_run(
                    win_tr=win_tr,
                    y_tr=y_tr_t,
                    dy_tr=dy_tr_t,
                    c_tr_norm=c_tr_norm_t,
                    labeled_idx=idx_lab,
                    win_va=win_va,
                    c_va_norm=c_va_norm_t,
                    mox_frozen=mox_frozen,
                    c_scale=c_scale_t,
                    sigma_dy=sigma_dy_t,
                    lam=lam_val,
                    half_window=half_window,
                    seed=sd,
                    n_steps=n_steps,
                )
                with torch.no_grad():
                    c_pred_te = (_predict_in_batches(net, win_te) * c_scale_t).cpu().numpy().astype(np.float64)

                met = _eval_concentration_metrics(c_te_np, c_pred_te)
                per_seed_list.append(
                    {
                        "seed": int(sd),
                        "rmse_ppm": met["rmse_ppm"],
                        "r2": met["r2"],
                        "lag_s": met["lag_s"],
                        "best_val_loss": tr_info["best_val_loss"],
                        "best_step": tr_info["best_step"],
                        "n_labeled_points": int(len(idx_lab)),
                        "n_blocks_200s": int(len(b_starts)),
                        "block_starts_rel_s": b_starts if len(b_starts) <= 15 else [b_starts[0], b_starts[-1]],
                    }
                )
                if sd == seeds[0]:
                    saved_preds_seed0[key] = c_pred_te

            rmses = np.array([d["rmse_ppm"] for d in per_seed_list], dtype=np.float64)
            r2s = np.array([d["r2"] for d in per_seed_list], dtype=np.float64)
            lags = np.array([d["lag_s"] for d in per_seed_list], dtype=np.float64)
            vlosses = np.array([d["best_val_loss"] for d in per_seed_list], dtype=np.float64)
            val_losses_by_key[key] = float(np.mean(vlosses))

            results[key] = {
                "rmse_ppm": [float(rmses[:, 0].mean()), float(rmses[:, 1].mean())],
                "rmse_ppm_std": [float(rmses[:, 0].std(ddof=0)), float(rmses[:, 1].std(ddof=0))],
                "r2": [float(r2s[:, 0].mean()), float(r2s[:, 1].mean())],
                "r2_std": [float(r2s[:, 0].std(ddof=0)), float(r2s[:, 1].std(ddof=0))],
                "lag_s": [float(lags[:, 0].mean()), float(lags[:, 1].mean())],
                "lag_s_std": [float(lags[:, 0].std(ddof=0)), float(lags[:, 1].std(ddof=0))],
                "val_loss_mean": float(vlosses.mean()),
                "seeds": [int(s) for s in seeds],
                "per_seed": per_seed_list,
            }
            print(
                f"      [{run_counter:2d}/{total_runs}] {key:10s} | "
                f"CO RMSE={rmses[:,0].mean():6.2f}±{rmses[:,0].std(ddof=0):5.2f} (R2={r2s[:,0].mean():+.3f}, lag={lags[:,0].mean():+4.1f}s) | "
                f"C2H4 RMSE={rmses[:,1].mean():5.3f}±{rmses[:,1].std(ddof=0):5.3f} (R2={r2s[:,1].mean():+.3f}, lag={lags[:,1].mean():+4.1f}s) | "
                f"val={vlosses.mean():.4f}",
                flush=True,
            )

    results["physics_only"] = {
        "rmse_ppm": po_metrics["rmse_ppm"],
        "r2": po_metrics["r2"],
        "lag_s": po_metrics["lag_s"],
        "mean_norm_residual_sq_test": po_res_sq,
        "method": "pointwise_2d_grid_31x31_plus_150_projected_adam_nonnegative",
    }

    # Select best PINN lambda (lam > 0) at frac=0.03 and frac=0.1 STRICTLY by val_loss (zero test leakage!)
    best_pinn_003_key = min(
        [f"0.03_{ls}" for lv, ls in lam_specs if lv > 0.0],
        key=lambda k: val_losses_by_key[k],
    )
    best_pinn_010_key = min(
        [f"0.1_{ls}" for lv, ls in lam_specs if lv > 0.0],
        key=lambda k: val_losses_by_key[k],
    )

    # 5. Export GNUplot .dat files (Heatmap RMSE + 1200 s Test Snippet)
    print("\n[3.4] Mengekspor berkas .dat GNUplot untuk heatmap RMSE & plot 1200 s ...", flush=True)

    # (a) Grid summary flat .dat
    summary_rows = []
    for f_i, (fv, fs) in enumerate(frac_specs):
        for l_i, (lv, ls) in enumerate(lam_specs):
            d = results[f"{fs}_{ls}"]
            summary_rows.append([
                fv, lv,
                d["rmse_ppm"][0], d["rmse_ppm_std"][0],
                d["rmse_ppm"][1], d["rmse_ppm_std"][1],
                d["r2"][0], d["r2"][1],
                d["lag_s"][0], d["lag_s"][1],
                d["val_loss_mean"],
            ])
    sum_arr = np.asarray(summary_rows, dtype=np.float64)
    _save_dat(
        DAT_DIR / "part3_grid_summary.dat",
        [
            "frac", "lambda",
            "rmse_co", "rmse_co_std", "rmse_c2h4", "rmse_c2h4_std",
            "r2_co", "r2_c2h4", "lag_co", "lag_c2h4", "val_loss",
        ],
        [sum_arr[:, k] for k in range(sum_arr.shape[1])],
    )

    # (b) Heatmap matrix .dat files with blank-line block separators for GNUplot `with image` / `pm3d`
    for gas_idx, gas_tag in [(0, "co"), (1, "c2h4")]:
        hpath = DAT_DIR / f"part3_heatmap_{gas_tag}.dat"
        with hpath.open("w", encoding="utf-8") as fh:
            fh.write("# lam_idx frac_idx lambda frac rmse_mean rmse_std r2_mean lag_mean\n")
            for f_i, (fv, fs) in enumerate(frac_specs):
                for l_i, (lv, ls) in enumerate(lam_specs):
                    d = results[f"{fs}_{ls}"]
                    fh.write(
                        f"{l_i} {f_i} {lv:.6g} {fv:.6g} "
                        f"{d['rmse_ppm'][gas_idx]:.6f} {d['rmse_ppm_std'][gas_idx]:.6f} "
                        f"{d['r2'][gas_idx]:.6f} {d['lag_s'][gas_idx]:.4f}\n"
                    )
                fh.write("\n")

    # (c) 1200 s test snippet [31000, 32200) s (same rich test segment as Part 2!)
    t_te = t_1hz[m_te]
    sl_1200 = (t_te >= 31000.0) & (t_te < 32200.0)
    t_rel_1200 = t_te[sl_1200] - 31000.0

    pred_003_data = saved_preds_seed0["0.03_0"]
    pred_003_pinn = saved_preds_seed0[best_pinn_003_key]
    pred_010_data = saved_preds_seed0["0.1_0"]
    pred_010_pinn = saved_preds_seed0[best_pinn_010_key]
    pred_100_data = saved_preds_seed0["1.0_0"]

    _save_dat(
        DAT_DIR / "part3_test_1200s.dat",
        [
            "t_rel_s", "CO_true", "C2H4_true",
            "CO_data_0p03", "C2H4_data_0p03",
            "CO_pinn_0p03", "C2H4_pinn_0p03",
            "CO_data_0p1", "C2H4_data_0p1",
            "CO_pinn_0p1", "C2H4_pinn_0p1",
            "CO_data_1p0", "C2H4_data_1p0",
            "CO_phys_only", "C2H4_phys_only",
        ],
        [
            t_rel_1200, c_te_np[sl_1200, 0], c_te_np[sl_1200, 1],
            pred_003_data[sl_1200, 0], pred_003_data[sl_1200, 1],
            pred_003_pinn[sl_1200, 0], pred_003_pinn[sl_1200, 1],
            pred_010_data[sl_1200, 0], pred_010_data[sl_1200, 1],
            pred_010_pinn[sl_1200, 0], pred_010_pinn[sl_1200, 1],
            pred_100_data[sl_1200, 0], pred_100_data[sl_1200, 1],
            c_pred_po[sl_1200, 0], c_pred_po[sl_1200, 1],
        ],
    )

    elapsed = time.perf_counter() - t0_all
    results["metadata"] = {
        "seeds": [int(s) for s in seeds],
        "fractions": [fv for fv, _ in frac_specs],
        "lambdas": [lv for lv, _ in lam_specs],
        "channels": channels_1based,
        "half_window_H_s": int(half_window),
        "window_len_s": int(2 * half_window + 1),
        "label_block_len_s": int(block_len_s),
        "n_total_200s_blocks_train_fit": int(len(y_tr_np) // block_len_s),
        "blocks_per_frac": blocks_per_frac,
        "savgol_window_s": int(savgol_window),
        "savgol_polyorder": int(savgol_poly),
        "chamber_tau_c_s": tau_c,
        "chamber_t_d_s": t_d,
        "collocation_uses_test_inputs": False,
        "collocation_regime": "strictly_inductive_train_fit_only",
        "train_fit_range_s": [1200.0, 19440.0],
        "val_range_s": [19440.0, 24000.0],
        "test_range_s": [24000.0, float(t_1hz[-1])],
        "c_target_scale_std_ppm": [float(c_scale_np[0]), float(c_scale_np[1])],
        "residual_normalization_formula": "r_norm_i[n] = r_i[n] / sigma_dy_i, with sigma_dy_i = std(dy_i/dt) over train_fit [1200, 19440) s",
        "residual_scale_sigma_dy": [float(v) for v in sigma_dy_np.tolist()],
        "train_fit_mean_r_norm_sq_at_true_c": r_true_sq,
        "train_fit_mean_r_norm_sq_at_zero_c": r_zero_sq,
        "val_selected_best_pinn_0p03": best_pinn_003_key,
        "val_selected_best_pinn_0p1": best_pinn_010_key,
        "test_1200s_slice_s": [31000.0, 32200.0],
        "runtime_seconds": float(elapsed),
    }

    out_path = RESULTS_DIR / "part3_results.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"\n[SELESAI] Bagian 3 selesai dalam {elapsed:.1f} s.", flush=True)
    print(f"          Results JSON    : {out_path}", flush=True)
    print(f"          Val-best (0.03) : {best_pinn_003_key} | Val-best (0.1): {best_pinn_010_key}", flush=True)
    return results


# ===========================================================================
# Part 4 (P3) — Continuous-Time Autograd PINN on UCI 308 Flow Modulation
# ===========================================================================
class FourierNet(nn.Module):
    """Continuous-time Fourier-feature PINN mapping t_norm in [0, 1] -> [y_hat_1..16, u].

    Simultaneously learns shared non-negative latent chamber input u(t) >= 0 and
    per-sensor first-order ODE parameters (tau_i >= tau_min, K_i > 0) for Eq. (4):
        tau_i * dy_i/dt = K_i * u(t) - y_i
    with exact time derivatives computed via `torch.autograd.grad`.
    """

    def __init__(self, n_sensors: int = 16, tau_min: float = 2.0, init_tau: float = 25.0) -> None:
        super().__init__()
        self.n_sensors = int(n_sensors)
        self.tau_min = float(tau_min)

        # Multi-scale Fourier frequencies (cycles per 300 s):
        # covers slow exposure/recovery envelope (0.5..10), breathing fb*300 ~ 22.5,
        # and harmonics 2*fb (~45), 3*fb (~67.5), 4*fb (~90).
        freqs = torch.cat(
            [
                torch.linspace(0.5, 10.0, 12, dtype=torch.float32),
                torch.linspace(12.0, 48.0, 20, dtype=torch.float32),
                torch.linspace(52.0, 95.0, 12, dtype=torch.float32),
            ]
        )
        self.register_buffer("freqs", freqs)
        in_dim = 1 + 2 * len(freqs)  # 89

        # Smooth C^inf Tanh MLPs for well-behaved exact autograd derivatives
        self.y_net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, self.n_sensors),
        )
        self.u_net = nn.Sequential(
            nn.Linear(in_dim, 96),
            nn.Tanh(),
            nn.Linear(96, 96),
            nn.Tanh(),
            nn.Linear(96, 1),
        )

        init_excess = max(init_tau - self.tau_min, 2.0)
        self.log_tau = nn.Parameter(torch.full((self.n_sensors,), math.log(init_excess), dtype=torch.float32))
        self.log_K = nn.Parameter(torch.full((self.n_sensors,), math.log(1.3), dtype=torch.float32))

    @property
    def tau(self) -> torch.Tensor:
        return self.tau_min + torch.exp(torch.clamp(self.log_tau, -6.0, 6.0))

    @property
    def K(self) -> torch.Tensor:
        return torch.exp(torch.clamp(self.log_K, -4.0, 4.0))

    def embed(self, t_norm: torch.Tensor) -> torch.Tensor:
        ang = 2.0 * math.pi * t_norm * self.freqs[None, :]
        return torch.cat([t_norm, torch.sin(ang), torch.cos(ang)], dim=-1)

    def forward(self, t_norm: torch.Tensor) -> torch.Tensor:
        emb = self.embed(t_norm)
        y_hat = self.y_net(emb)
        u_pos = F.softplus(self.u_net(emb), beta=4.0)
        return torch.cat([y_hat, u_pos], dim=-1)  # (N, 17)


def _spearman_corr_pure_numpy(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation (Spearman rho) in pure NumPy."""
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def _preprocess_uci308_sample_5hz(y_raw_25hz: np.ndarray) -> Dict[str, Any]:
    """Bagian 4.1 preprocessing: custom median(5) -> custom FIR anti-aliasing decimate(25->5 Hz) -> normalize."""
    # y_raw_25hz: (7500, 16) at 25 Hz
    y_med = dc.median_filter_1d(y_raw_25hz, kernel_size=5, pad_mode="edge", axis=0)
    y_5hz, dec_info = dc.decimate_fir(
        y_med,
        q=5,
        fs=25.0,
        cutoff_hz=1.5,
        numtaps=101,
        window="kaiser",
        kaiser_beta=8.6,
        return_info=True,
    )
    scales = np.max(y_5hz, axis=0)
    if np.any(scales <= 1e-6):
        raise ValueError(f"Non-positive sensor scale encountered in UCI 308 sample: {scales}")
    y_norm = y_5hz / scales[None, :]
    n_pts = y_norm.shape[0]
    fs_out = 5.0
    t_5hz = np.arange(n_pts, dtype=np.float64) / fs_out
    return {
        "t_5hz": t_5hz,
        "fs_5hz": fs_out,
        "y_5hz_raw": y_5hz,
        "y_norm": y_norm,
        "sensor_scales": scales,
        "decimate_worst_stopband_db": dec_info["worst_stopband_db"],
    }


def _train_uci308_pinn_sample(
    y_norm: np.ndarray,
    t_5hz: np.ndarray,
    fs_5hz: float = 5.0,
    tau_min: float = 2.0,
    seed: int = eas_data.SEED,
    n_steps: int = 2800,
    n_col: int = 256,
    lam_warmup: float = 1e-4,
    lam_main: float = 5e-4,
    warmup_steps: int = 450,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train continuous-time FourierNet PINN with exact `torch.autograd.grad` on random collocation points."""
    t0 = time.perf_counter()
    set_all_seeds(seed)

    n_pts, n_sensors = y_norm.shape
    t_total = 300.0
    # Reference derivative scale (purely for O(1) dimensionless normalization of residual)
    dy_ref_std = float(np.std(dc.savgol_filter(y_norm, 11, 3, deriv=1, delta=1.0 / fs_5hz, axis=0)))

    t_data = torch.tensor(t_5hz / t_total, dtype=torch.float32)[:, None]  # (1500, 1)
    y_data = torch.tensor(y_norm, dtype=torch.float32)                    # (1500, 16)

    net = FourierNet(n_sensors=n_sensors, tau_min=tau_min, init_tau=max(25.0, tau_min + 10.0))
    opt = torch.optim.Adam(
        [
            {"params": net.y_net.parameters(), "lr": 4e-3},
            {"params": net.u_net.parameters(), "lr": 1e-2},
            {"params": [net.log_tau, net.log_K], "lr": 4e-2},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=2e-4)

    final_l_data = 0.0
    final_l_phys = 0.0
    for step in range(1, n_steps + 1):
        # 1. Data fidelity on 5 Hz grid
        out_d = net(t_data)
        y_hat_d = out_d[:, :n_sensors]
        u_d = out_d[:, n_sensors]
        l_data = torch.mean((y_hat_d - y_data) ** 2)

        # 2. Fresh random collocation points t_col ~ U(0, 1) every iteration (NO fixed grid!)
        t_col = torch.rand(n_col, 1, dtype=torch.float32, requires_grad=True)
        out_c = net(t_col)
        y_c = out_c[:, :n_sensors]
        u_c = out_c[:, n_sensors : n_sensors + 1]

        # 3. Exact continuous-time derivatives dy_hat_i / dt via torch.autograd.grad (chain rule / t_total)
        dy_list = [
            torch.autograd.grad(y_c[:, i].sum(), t_col, create_graph=True, retain_graph=True)[0]
            for i in range(n_sensors)
        ]
        dy_dt = torch.cat(dy_list, dim=1) / t_total  # (n_col, 16)

        # 4. Resolve scale ambiguity (K_i * u): enforce max_t u(t) == 1 differentiably
        u_ref_max = torch.max(u_d)
        u_norm = u_c / (u_ref_max + 1e-6)
        l_anchor = (u_ref_max - 1.0) ** 2

        # 5. Physics residual of Eq. (4) in derivative form (normalized by dy_ref_std to O(1))
        res = (dy_dt - (net.K[None, :] * u_norm - y_c) / net.tau[None, :]) / dy_ref_std
        l_phys = torch.mean(res * res)

        lam = lam_warmup if step <= warmup_steps else lam_main
        loss = l_data + lam * l_phys + 1e-4 * l_anchor

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=10.0)
        opt.step()
        sched.step()

        final_l_data = float(l_data.item())
        final_l_phys = float(l_phys.item())
        if verbose and (step % 700 == 0 or step == n_steps):
            print(
                f"      step {step:4d}/{n_steps} ({time.perf_counter()-t0:5.1f}s) | "
                f"l_data={final_l_data:.2e} | l_phys={final_l_phys:.4f} | "
                f"tau=[{net.tau.min().item():.2f}, {net.tau.max().item():.2f}] s",
                flush=True,
            )

    # Evaluate on 5 Hz grid
    with torch.no_grad():
        out_all = net(t_data)
        y_pred = out_all[:, :n_sensors].cpu().numpy().astype(np.float64)
        u_raw_all = out_all[:, n_sensors].cpu().numpy().astype(np.float64)
        u_max = float(np.max(u_raw_all))
        u_pred = u_raw_all / max(u_max, 1e-12)
        tau_est = net.tau.cpu().numpy().astype(np.float64)
        K_est = net.K.cpu().numpy().astype(np.float64)

    # Data fit metrics per sensor
    err = y_norm - y_pred
    rmse_s = np.sqrt(np.mean(err ** 2, axis=0))
    r2_s = 1.0 - np.mean(err ** 2, axis=0) / np.maximum(np.var(y_norm, axis=0), 1e-12)

    # Frequency-domain validation (Bagian 4.5) using custom 3rd-order Butterworth HP 0.07 Hz & Hann DFT
    b_hp, a_hp = dc.butterworth_design(3, 0.07, fs=fs_5hz, btype="high")
    y_meas_hp = dc.filtfilt_zero_phase(b_hp, a_hp, y_norm, method="pad")
    y_pred_hp = dc.filtfilt_zero_phase(b_hp, a_hp, y_pred, method="pad")
    u_hp = dc.filtfilt_zero_phase(b_hp, a_hp, u_pred, method="pad")

    k0, k1 = int(round(40.0 * fs_5hz)), int(round(170.0 * fs_5hz))
    hp_ripple_corr = [
        float(np.corrcoef(y_meas_hp[k0:k1, i], y_pred_hp[k0:k1, i])[0, 1]) for i in range(n_sensors)
    ]

    sp_y = dc.dft_spectrum(y_meas_hp[k0:k1].T, fs=fs_5hz, window="hann", detrend="linear", nfft=4096)
    sp_u = dc.dft_spectrum(u_hp[k0:k1], fs=fs_5hz, window="hann", detrend="linear", nfft=4096)
    freqs = sp_y["freqs"]
    band = (freqs >= 0.05) & (freqs <= 0.11)
    k_fb = int(np.flatnonzero(band)[np.argmax(np.mean(sp_y["mag"][:, band], axis=0))])
    fb_hz = float(freqs[k_fb])
    k_fb_u = int(np.flatnonzero(band)[np.argmax(sp_u["mag"][band])])
    fb_u_hz = float(freqs[k_fb_u])

    Y_fb = sp_y["mag"][:, k_fb]
    U_fb = float(sp_u["mag"][k_fb])
    ratio_measured = Y_fb / np.maximum(K_est * U_fb, 1e-12)
    omega = 2.0 * math.pi * fb_hz
    ratio_theory = 1.0 / np.sqrt(1.0 + (omega * tau_est) ** 2)

    ratio_r = float(np.corrcoef(ratio_measured, ratio_theory)[0, 1])
    ratio_rho = _spearman_corr_pure_numpy(ratio_measured, ratio_theory)
    ratio_rmse = float(np.sqrt(np.mean((ratio_measured - ratio_theory) ** 2)))
    ratio_mae = float(np.mean(np.abs(ratio_measured - ratio_theory)))

    # Quantitative phase sensitivity at 2*pi*fb*tau >> 1 (Bagian 4.5)
    omega_tau = omega * tau_est
    phase_deg = -np.degrees(np.arctan(omega_tau))
    dphi_dtau_deg_per_s = np.degrees(omega / (1.0 + omega_tau ** 2))
    delta_phase_2x_deg = np.degrees(np.arctan(2.0 * omega_tau) - np.arctan(omega_tau))

    elapsed_s = time.perf_counter() - t0
    return {
        "y_pred": y_pred,
        "u_pred": u_pred,
        "tau": tau_est,
        "K": K_est,
        "fb": fb_hz,
        "fb_u": fb_u_hz,
        "Y_fb": Y_fb,
        "U_fb": U_fb,
        "ratio_measured": ratio_measured,
        "ratio_theory": ratio_theory,
        "ratio_pearson_r": ratio_r,
        "ratio_spearman_r": ratio_rho,
        "ratio_rmse": ratio_rmse,
        "ratio_mae": ratio_mae,
        "fit_r2": r2_s,
        "fit_rmse": rmse_s,
        "hp_ripple_corr": hp_ripple_corr,
        "omega_tau": omega_tau,
        "phase_deg": phase_deg,
        "dphi_dtau_deg_per_s": dphi_dtau_deg_per_s,
        "delta_phase_2x_deg": delta_phase_2x_deg,
        "u_stats": {
            "max_u": float(np.max(u_pred)),
            "mean_t_lt_10s": float(np.mean(u_pred[t_5hz < 10.0])),
            "mean_40_170s": float(np.mean(u_pred[(t_5hz >= 40.0) & (t_5hz <= 170.0)])),
            "mean_250_300s": float(np.mean(u_pred[t_5hz >= 250.0])),
        },
        "final_l_data": final_l_data,
        "final_l_phys": final_l_phys,
        "dy_ref_std": dy_ref_std,
        "runtime_s": float(elapsed_s),
    }


def part4(
    seed: int = eas_data.SEED,
    tau_min_main: float = 2.0,
    n_steps: int = 2800,
) -> Dict[str, Any]:
    """Execute Part 4 (P3): Continuous-time autograd PINN on >=3 UCI 308 samples + frequency validation."""
    t0_all = time.perf_counter()
    torch.set_num_threads(4)

    print("=" * 78, flush=True)
    print("EAS SPS 2026/2027 — BAGIAN 4 (P3): PINN WAKTU-KONTINU UCI 308 (AUTOGRAD)", flush=True)
    print("=" * 78, flush=True)

    d308 = eas_data.load_uci308(load_raw=True)
    meta308 = d308["meta"]
    X308 = d308["X"]  # (58, 16, 7500)

    # Select 3 high-SNR samples from 3 distinct gas classes (ethanol, acetone, mixture)
    target_labels = ["eth-1", "ace-1", "ace-0.1-eth-1"]
    selected_rows: List[Tuple[str, int]] = []
    for lab in target_labels:
        matches = meta308.index[meta308["lab"] == lab].tolist()
        if not matches:
            raise ValueError(f"Class label {lab!r} not found in UCI 308 metadata")
        selected_rows.append((lab, int(matches[0])))

    results: Dict[str, Any] = {}
    sample_runs: Dict[str, Dict[str, Any]] = {}
    sample_preproc: Dict[str, Dict[str, Any]] = {}

    for lab, row_idx in selected_rows:
        rm = meta308.iloc[row_idx]
        print(
            f"\n[4.1-4.5] Sampel '{lab}' (row={row_idx}, sample={int(rm['sample'])}, "
            f"exp={int(rm['exp'])}, gas={rm['gas']}, tau_min={tau_min_main} s) ...",
            flush=True,
        )
        prep = _preprocess_uci308_sample_5hz(X308[row_idx].T)
        sample_preproc[lab] = prep
        run = _train_uci308_pinn_sample(
            y_norm=prep["y_norm"],
            t_5hz=prep["t_5hz"],
            fs_5hz=prep["fs_5hz"],
            tau_min=tau_min_main,
            seed=seed,
            n_steps=n_steps,
            verbose=True,
        )
        sample_runs[lab] = run

        # Lampiran A required keys per sample + full diagnostics
        results[lab] = {
            "tau": [float(v) for v in run["tau"]],
            "K": [float(v) for v in run["K"]],
            "fb": float(run["fb"]),
            "ratio_measured": [float(v) for v in run["ratio_measured"]],
            "ratio_theory": [float(v) for v in run["ratio_theory"]],
            "K_raw": [float(v) for v in (run["K"] * prep["sensor_scales"])],
            "sensor_scales": [float(v) for v in prep["sensor_scales"]],
            "fb_u_hz": float(run["fb_u"]),
            "U_fb_mag": float(run["U_fb"]),
            "Y_fb_mag": [float(v) for v in run["Y_fb"]],
            "ratio_pearson_r": run["ratio_pearson_r"],
            "ratio_spearman_r": run["ratio_spearman_r"],
            "ratio_rmse": run["ratio_rmse"],
            "ratio_mae": run["ratio_mae"],
            "fit_r2": [float(v) for v in run["fit_r2"]],
            "fit_r2_mean": float(np.mean(run["fit_r2"])),
            "fit_r2_min": float(np.min(run["fit_r2"])),
            "fit_rmse": [float(v) for v in run["fit_rmse"]],
            "fit_rmse_mean": float(np.mean(run["fit_rmse"])),
            "hp_ripple_corr": run["hp_ripple_corr"],
            "hp_ripple_corr_median": float(np.median(run["hp_ripple_corr"])),
            "u_stats": run["u_stats"],
            "phase_sensitivity": {
                "omega_tau": [float(v) for v in run["omega_tau"]],
                "phase_deg": [float(v) for v in run["phase_deg"]],
                "dphi_dtau_deg_per_s": [float(v) for v in run["dphi_dtau_deg_per_s"]],
                "delta_phase_if_tau_doubled_deg": [float(v) for v in run["delta_phase_2x_deg"]],
                "median_omega_tau": float(np.median(run["omega_tau"])),
                "median_phase_deg": float(np.median(run["phase_deg"])),
                "median_dphi_dtau_deg_per_s": float(np.median(run["dphi_dtau_deg_per_s"])),
                "median_delta_phase_if_tau_doubled_deg": float(np.median(run["delta_phase_2x_deg"])),
            },
            "sample_info": {
                "row_index": row_idx,
                "sample_id": int(rm["sample"]),
                "exp_id": int(rm["exp"]),
                "gas": str(rm["gas"]),
                "label": lab,
                "batch": str(rm["batch"]),
                "ace_conc_vol_pct": float(rm["ace_conc"]),
                "eth_conc_vol_pct": float(rm["eth_conc"]),
                "decimate_25_to_5hz_worst_stopband_db": float(prep["decimate_worst_stopband_db"]),
                "final_l_data": run["final_l_data"],
                "final_l_phys": run["final_l_phys"],
                "runtime_s": run["runtime_s"],
            },
        }
        print(
            f"      => '{lab}': R2_mean={results[lab]['fit_r2_mean']:.5f} (min={results[lab]['fit_r2_min']:.5f}) | "
            f"HP_corr_med={results[lab]['hp_ripple_corr_median']:.3f} | fb={run['fb']:.5f} Hz (u: {run['fb_u']:.5f}) | "
            f"Freq val: r={run['ratio_pearson_r']:.4f}, rho={run['ratio_spearman_r']:.4f}, RMSE={run['ratio_rmse']:.4f}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # 4.3 Sensitivity study of tau_min in {0.5, 2.0, 5.0} s on primary sample 'eth-1'
    # -----------------------------------------------------------------------
    print("\n[4.3] Uji sensitivitas tau_min in {0.5, 2.0, 5.0} s pada sampel utama 'eth-1' ...", flush=True)
    tau_min_sens: Dict[str, Any] = {"sample": "eth-1", "values_s": [0.5, 2.0, 5.0], "results": {}}
    prep_eth = sample_preproc["eth-1"]

    for tm in [0.5, 2.0, 5.0]:
        key_tm = f"tau_min_{tm}"
        if abs(tm - tau_min_main) < 1e-9:
            r_tm = sample_runs["eth-1"]
        else:
            print(f"  -> Melatih eth-1 dengan tau_min = {tm:.1f} s ...", flush=True)
            r_tm = _train_uci308_pinn_sample(
                y_norm=prep_eth["y_norm"],
                t_5hz=prep_eth["t_5hz"],
                fs_5hz=prep_eth["fs_5hz"],
                tau_min=tm,
                seed=seed,
                n_steps=n_steps,
                verbose=False,
            )
        tau_min_sens["results"][key_tm] = {
            "tau_min_s": float(tm),
            "tau": [float(v) for v in r_tm["tau"]],
            "tau_min_est_s": float(np.min(r_tm["tau"])),
            "tau_median_est_s": float(np.median(r_tm["tau"])),
            "tau_max_est_s": float(np.max(r_tm["tau"])),
            "K_mean": float(np.mean(r_tm["K"])),
            "U_fb_mag": float(r_tm["U_fb"]),
            "fit_r2_mean": float(np.mean(r_tm["fit_r2"])),
            "ratio_pearson_r": float(r_tm["ratio_pearson_r"]),
            "ratio_rmse": float(r_tm["ratio_rmse"]),
            "u_mean_40_170s": r_tm["u_stats"]["mean_40_170s"],
            "u_mean_250_300s": r_tm["u_stats"]["mean_250_300s"],
        }
        print(
            f"      tau_min={tm:3.1f} s -> tau=[{np.min(r_tm['tau']):5.2f}, med {np.median(r_tm['tau']):5.2f}, {np.max(r_tm['tau']):5.2f}] s | "
            f"U_fb={r_tm['U_fb']:.5f} | R2={np.mean(r_tm['fit_r2']):.5f} | "
            f"freq r={r_tm['ratio_pearson_r']:.4f}, RMSE={r_tm['ratio_rmse']:.4f}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # 4.6 Cross-sample stability of tau_i (Coefficient of Variation CV = std / mean)
    # -----------------------------------------------------------------------
    tau_mat = np.stack([sample_runs[lab]["tau"] for lab in target_labels], axis=0)  # (3, 16)
    tau_mean = np.mean(tau_mat, axis=0)
    tau_std = np.std(tau_mat, axis=0, ddof=0)
    tau_cv = tau_std / np.maximum(tau_mean, 1e-12)
    # Also compute rank stability (Spearman correlation of tau rankings across pairs of samples)
    rank_corrs = {
        f"{target_labels[0]}_vs_{target_labels[1]}": _spearman_corr_pure_numpy(tau_mat[0], tau_mat[1]),
        f"{target_labels[0]}_vs_{target_labels[2]}": _spearman_corr_pure_numpy(tau_mat[0], tau_mat[2]),
        f"{target_labels[1]}_vs_{target_labels[2]}": _spearman_corr_pure_numpy(tau_mat[1], tau_mat[2]),
    }

    results["cross_sample_stability"] = {
        "samples": target_labels,
        "sensors": list(range(1, 17)),
        "tau_mean_s": [float(v) for v in tau_mean],
        "tau_std_s": [float(v) for v in tau_std],
        "tau_cv": [float(v) for v in tau_cv],
        "mean_cv": float(np.mean(tau_cv)),
        "median_cv": float(np.median(tau_cv)),
        "min_cv": float(np.min(tau_cv)),
        "max_cv": float(np.max(tau_cv)),
        "tau_rank_spearman_between_samples": rank_corrs,
    }
    results["tau_min_sensitivity"] = tau_min_sens

    # -----------------------------------------------------------------------
    # Export GNUplot .dat files for Part 4 mandatory figures
    # -----------------------------------------------------------------------
    print("\n[4.6] Mengekspor berkas .dat GNUplot untuk u(t), kecocokan sensor, validasi frekuensi, dan CV ...", flush=True)

    # (a) Primary sample eth-1: t_s, u(t), and 4 representative sensors (fastest S7, S4, S1, slowest S9)
    r_eth = sample_runs["eth-1"]
    y_eth_m = prep_eth["y_norm"]
    y_eth_p = r_eth["y_pred"]
    t_eth = prep_eth["t_5hz"]
    # Pick fastest (argmin tau), 2 middle, and slowest (argmax tau) dynamically, plus S4 for consistency
    s_fast = int(np.argmin(r_eth["tau"]))
    s_slow = int(np.argmax(r_eth["tau"]))
    rep_s_idx = []
    for si in [s_fast, 3, 0, s_slow]:
        if si not in rep_s_idx:
            rep_s_idx.append(si)
    cols_u = ["t_s", "u_latent"]
    arrs_u = [t_eth, r_eth["u_pred"]]
    for si in rep_s_idx:
        cols_u.extend([f"S{si+1}_meas", f"S{si+1}_pred"])
        arrs_u.extend([y_eth_m[:, si], y_eth_p[:, si]])
    _save_dat(DAT_DIR / "part4_eth1_fit_and_u.dat", cols_u, arrs_u)

    # (b) Frequency validation scatter/bar .dat (all 16 sensors across all 3 samples)
    _save_dat(
        DAT_DIR / "part4_freq_validation.dat",
        [
            "sensor",
            "tau_eth1", "ratio_meas_eth1", "ratio_theo_eth1",
            "tau_ace1", "ratio_meas_ace1", "ratio_theo_ace1",
            "tau_mix", "ratio_meas_mix", "ratio_theo_mix",
        ],
        [
            np.arange(1, 17, dtype=float),
            sample_runs["eth-1"]["tau"], sample_runs["eth-1"]["ratio_measured"], sample_runs["eth-1"]["ratio_theory"],
            sample_runs["ace-1"]["tau"], sample_runs["ace-1"]["ratio_measured"], sample_runs["ace-1"]["ratio_theory"],
            sample_runs["ace-0.1-eth-1"]["tau"], sample_runs["ace-0.1-eth-1"]["ratio_measured"], sample_runs["ace-0.1-eth-1"]["ratio_theory"],
        ],
    )

    # (c) Smooth theoretical transfer curve vs tau at eth-1 fb (magnitude + phase + |dphi/dtau|)
    tau_curve = np.geomspace(0.5, 100.0, 200)
    om_eth = 2.0 * math.pi * r_eth["fb"]
    mag_curve = 1.0 / np.sqrt(1.0 + (om_eth * tau_curve) ** 2)
    phi_curve = -np.degrees(np.arctan(om_eth * tau_curve))
    dphi_curve = np.degrees(om_eth / (1.0 + (om_eth * tau_curve) ** 2))
    _save_dat(
        DAT_DIR / "part4_freq_theory_curve.dat",
        ["tau_s", "mag_ratio_theory", "phase_deg", "dphi_dtau_deg_per_s"],
        [tau_curve, mag_curve, phi_curve, dphi_curve],
    )

    # (d) Cross-sample tau stability & CV .dat
    _save_dat(
        DAT_DIR / "part4_tau_stability.dat",
        ["sensor", "tau_eth1", "tau_ace1", "tau_mix", "tau_mean", "tau_std", "tau_cv"],
        [
            np.arange(1, 17, dtype=float),
            tau_mat[0], tau_mat[1], tau_mat[2],
            tau_mean, tau_std, tau_cv,
        ],
    )

    # (e) tau_min sensitivity .dat
    _save_dat(
        DAT_DIR / "part4_taumin_sensitivity.dat",
        ["sensor", "tau_min_0p5", "tau_min_2p0", "tau_min_5p0"],
        [
            np.arange(1, 17, dtype=float),
            np.array(tau_min_sens["results"]["tau_min_0.5"]["tau"]),
            np.array(tau_min_sens["results"]["tau_min_2.0"]["tau"]),
            np.array(tau_min_sens["results"]["tau_min_5.0"]["tau"]),
        ],
    )

    elapsed_all = time.perf_counter() - t0_all
    results["metadata"] = {
        "seed": int(seed),
        "samples": target_labels,
        "fs_raw_hz": 25.0,
        "fs_decimated_hz": 5.0,
        "decimation_factor": 5,
        "median_kernel_size": 5,
        "tau_min_main_s": float(tau_min_main),
        "n_steps": int(n_steps),
        "n_collocation_random_per_step": 256,
        "autograd_exact_derivatives": True,
        "exported_eth1_sensors_1based": [si + 1 for si in rep_s_idx],
        "runtime_seconds": float(elapsed_all),
    }

    out_path = RESULTS_DIR / "part4_results.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"\n[SELESAI] Bagian 4 selesai dalam {elapsed_all:.1f} s.", flush=True)
    print(f"          Results JSON : {out_path}", flush=True)
    print(
        f"          Stabilitas tau lintas 3 kelas: mean CV={np.mean(tau_cv):.3f}, "
        f"median CV={np.median(tau_cv):.3f}, rank Spearman={rank_corrs}",
        flush=True,
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="EAS SPS 2026/2027 PINN Runner")
    parser.add_argument(
        "--part",
        type=int,
        required=True,
        choices=[2, 3, 4, 5],
        help="Bagian PINN yang dijalankan (2=P1, 3=P2, 4=P3, 5=Bonus UCI 270)",
    )
    parser.add_argument("--seed", type=int, default=eas_data.SEED, help="Random seed (default: 2026)")
    args = parser.parse_args()

    if args.part == 2:
        part2(seed=args.seed)
    elif args.part == 3:
        part3()
    elif args.part == 4:
        part4(seed=args.seed)
    elif args.part == 5:
        from src.part5_uci270 import part5

        part5(seed=args.seed)


if __name__ == "__main__":
    main()
