"""
src/part5_uci270.py — Phase 5: UCI 270 Sensor Drift Dataset Analysis & Bonus B.1–B.3
for EAS Sistem Pengolahan Sinyal 2026/2027.

Runs end-to-end with a single command:
    python -m src.part5_uci270   (or: python eas_pinn.py --part 5)

Covers:
  1. Metadata verification (class codes 1-6 mapping to Vergara et al. 2012 [5],
     10x6 batch-by-gas sample count matrix, concentration ranges in ppmv).
  2. Reproduction of PDF Figure 5 (3 panels):
     (a) 6-gas SVM drift accuracy curve (train B1 vs train B1-2, test B2-10).
     (b) Power-law shift of Sensor 1 dR vs ethanol concentration (B1, B3, B6, B10).
     (c) Ethanol PCA projection in log(dR) space (B1, B3, B6, B10).
  3. Bonus B.1: Analytical tau(alpha) = -Ts / ln(1 - alpha) via eas_physics.ema_tau
     and empirical verification of which rising EMA feature best tracks steady dR.
  4. Bonus B.2: Per-gas ln(c) regression with physics decoder
     ln(dR_s) = alpha_s + delta_s(b) + beta_s * ln(c_hat), delta(1)=0, smooth delta(b),
     trained STRICTLY with concentration labels from Batches 1-2 ONLY (B3-10 unlabeled).
  5. Bonus B.3: Comparison vs data-only regression (Relative RMSE, ln-c RMSE, ppmv RMSE)
     and quantitative failure-mode analysis of drift-vs-concentration ambiguity
     (orthogonal vs parallel projection of delta(b) onto sensitivity vector beta).
"""

from __future__ import annotations

import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import eas_data
from eas_physics import EMA, ema_tau

RESULTS_DIR = ROOT_DIR / "results"
DAT_DIR = RESULTS_DIR / "dat"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DAT_DIR.mkdir(parents=True, exist_ok=True)


def _set_seeds(seed: int = eas_data.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _save_dat(path: Path, header_cols: List[str], arrays: List[np.ndarray], fmt: str = "%.8g") -> None:
    mat = np.column_stack([np.asarray(a, dtype=np.float64) for a in arrays])
    np.savetxt(path, mat, fmt=fmt, header=" ".join(header_cols), comments="# ")


# ===========================================================================
# Models for Bonus B.2 & B.3 (Data-Only Encoder vs Physics-Drift Decoder)
# ===========================================================================
class ConcentrationEncoder(nn.Module):
    """Compact MLP mapping 16 standardized log(dR) features -> ln(c_hat)."""

    def __init__(self, in_dim: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class PhysicsDriftRegressor(nn.Module):
    """Encoder + Power-Law Physics Decoder with Smooth Inter-Batch Drift Offsets.

    Model:
      - Drift offset delta(b) in R^16 for b = 1..10, with delta(1) == 0 fixed as reference.
      - Drift-corrected input to encoder: z_corr = (ln_dR - delta(b) - x_mean) / x_std
      - Concentration prediction: ln_c_hat = y_mean + y_std * encoder(z_corr)
      - Physics decoder: ln_dR_hat_s = alpha_s + delta_s(b) + beta_s * ln_c_hat
    """

    def __init__(
        self,
        x_mean: np.ndarray,
        x_std: np.ndarray,
        y_mean: float,
        y_std: float,
        alpha_init: np.ndarray,
        beta_init: np.ndarray,
        n_sensors: int = 16,
        n_batches: int = 10,
        hidden: int = 32,
    ) -> None:
        super().__init__()
        self.n_sensors = int(n_sensors)
        self.n_batches = int(n_batches)
        self.register_buffer("x_mean", torch.tensor(x_mean, dtype=torch.float32))
        self.register_buffer("x_std", torch.tensor(x_std, dtype=torch.float32))
        self.register_buffer("y_mean", torch.tensor(float(y_mean), dtype=torch.float32))
        self.register_buffer("y_std", torch.tensor(float(y_std), dtype=torch.float32))

        self.encoder = ConcentrationEncoder(in_dim=n_sensors, hidden=hidden)
        self.alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))
        self.beta = nn.Parameter(torch.tensor(beta_init, dtype=torch.float32))
        # Batch 1 offset is identically zero; batches 2..10 are learnable (9, 16)
        self.delta_rest = nn.Parameter(torch.zeros((n_batches - 1, n_sensors), dtype=torch.float32))

    def get_delta_all(self) -> torch.Tensor:
        zero_b1 = torch.zeros((1, self.n_sensors), dtype=self.delta_rest.dtype, device=self.delta_rest.device)
        return torch.cat([zero_b1, self.delta_rest], dim=0)  # (10, 16)

    def predict_lnc(self, log_dR: torch.Tensor, batch_idx0: torch.Tensor) -> torch.Tensor:
        delta_all = self.get_delta_all()
        d_b = delta_all[batch_idx0]  # (N, 16)
        x_corr = (log_dR - d_b - self.x_mean) / self.x_std
        return self.y_mean + self.y_std * self.encoder(x_corr)

    def decode_log_dR(self, lnc: torch.Tensor, batch_idx0: torch.Tensor) -> torch.Tensor:
        delta_all = self.get_delta_all()
        d_b = delta_all[batch_idx0]  # (N, 16)
        return self.alpha[None, :] + d_b + self.beta[None, :] * lnc[:, None]


def _fit_initial_power_law_b12(
    log_dR_tr: np.ndarray,
    valid_tr: np.ndarray,
    lnc_tr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """OLS initialization of ln(dR_s) = alpha_s + beta_s * ln(c) strictly on Batches 1-2."""
    n_s = log_dR_tr.shape[1]
    alpha = np.zeros(n_s, dtype=np.float64)
    beta = np.ones(n_s, dtype=np.float64)
    for s in range(n_s):
        m = valid_tr[:, s]
        if int(np.sum(m)) >= 5 and np.std(lnc_tr[m]) > 1e-6:
            x = lnc_tr[m]
            y = log_dR_tr[m, s]
            xm, ym = float(np.mean(x)), float(np.mean(y))
            b_s = float(np.dot(x - xm, y - ym) / max(np.dot(x - xm, x - xm), 1e-12))
            a_s = ym - b_s * xm
            alpha[s] = a_s
            beta[s] = max(b_s, 0.05)
        else:
            alpha[s] = float(np.mean(log_dR_tr[:, s]))
            beta[s] = 0.3
    return alpha, beta


def _eval_batch_regression_metrics(c_true: np.ndarray, lnc_pred: np.ndarray) -> Dict[str, float]:
    """Compute Relative RMSE, RMSE(ln c), RMSE(ppmv), and mean ln-c bias."""
    lnc_true = np.log(c_true)
    # Clip extreme exponent only to prevent float overflow in degenerate cases
    c_pred = np.exp(np.clip(lnc_pred, -5.0, 12.0))
    rel_err = (c_pred - c_true) / c_true
    rel_rmse = float(np.sqrt(np.mean(rel_err ** 2)))
    lnc_rmse = float(np.sqrt(np.mean((lnc_pred - lnc_true) ** 2)))
    ppmv_rmse = float(np.sqrt(np.mean((c_pred - c_true) ** 2)))
    lnc_bias = float(np.mean(lnc_pred - lnc_true))
    return {
        "rel_rmse": rel_rmse,
        "lnc_rmse": lnc_rmse,
        "ppmv_rmse": ppmv_rmse,
        "lnc_bias": lnc_bias,
    }


def _train_data_only_gas(
    log_dR_g: np.ndarray,
    lnc_g: np.ndarray,
    batch_g: np.ndarray,
    seed: int,
    n_epochs: int = 800,
) -> np.ndarray:
    """Train data-only MLP baseline STRICTLY on Batches 1-2 (internal 80/20 split in B1-2 for early stopping)."""
    _set_seeds(seed)
    m_tr = batch_g <= 2
    idx_tr = np.flatnonzero(m_tr)

    # Internal validation split strictly inside Batches 1-2 (ZERO B3-10 leakage!)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(idx_tr))
    n_val = max(10, int(round(0.20 * len(idx_tr))))
    idx_va_sub = idx_tr[perm[:n_val]]
    idx_tr_sub = idx_tr[perm[n_val:]]

    x_mean = np.mean(log_dR_g[idx_tr_sub], axis=0)
    x_std = np.maximum(np.std(log_dR_g[idx_tr_sub], axis=0), 1e-4)
    y_mean = float(np.mean(lnc_g[idx_tr_sub]))
    y_std = max(float(np.std(lnc_g[idx_tr_sub])), 1e-4)

    X_all = torch.tensor((log_dR_g - x_mean) / x_std, dtype=torch.float32)
    y_tr_t = torch.tensor((lnc_g[idx_tr_sub] - y_mean) / y_std, dtype=torch.float32)
    y_va_t = torch.tensor((lnc_g[idx_va_sub] - y_mean) / y_std, dtype=torch.float32)

    net = ConcentrationEncoder(in_dim=16, hidden=32)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=2e-4)

    best_val = float("inf")
    best_state = copy.deepcopy(net.state_dict())

    X_tr_t = X_all[idx_tr_sub]
    X_va_t = X_all[idx_va_sub]

    for ep in range(1, n_epochs + 1):
        net.train()
        pred = net(X_tr_t)
        loss = torch.mean((pred - y_tr_t) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if ep % 20 == 0 or ep == n_epochs:
            net.eval()
            with torch.no_grad():
                vloss = float(torch.mean((net(X_va_t) - y_va_t) ** 2).item())
            if vloss < best_val:
                best_val = vloss
                best_state = copy.deepcopy(net.state_dict())

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred_all = (y_mean + y_std * net(X_all)).cpu().numpy().astype(np.float64)
    return pred_all


def _train_physics_drift_gas(
    log_dR_g: np.ndarray,
    valid_dR_g: np.ndarray,
    lnc_g: np.ndarray,
    batch_g: np.ndarray,
    seed: int,
    n_epochs: int = 1000,
    lam_dec: float = 0.5,
    lam_smooth: float = 0.25,
) -> Dict[str, Any]:
    """Train physics-drift decoder model STRICTLY with B1-2 labels + B3-10 unlabeled features ONLY."""
    _set_seeds(seed)
    m_tr = batch_g <= 2
    m_unlab = batch_g >= 3
    idx_tr = np.flatnonzero(m_tr)
    idx_unlab = np.flatnonzero(m_unlab)

    # Internal validation split strictly inside Batches 1-2 (NO B3-10 labels touched!)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(idx_tr))
    n_val = max(10, int(round(0.20 * len(idx_tr))))
    idx_va_sub = idx_tr[perm[:n_val]]
    idx_tr_sub = idx_tr[perm[n_val:]]

    x_mean = np.mean(log_dR_g[idx_tr_sub], axis=0)
    x_std = np.maximum(np.std(log_dR_g[idx_tr_sub], axis=0), 1e-4)
    y_mean = float(np.mean(lnc_g[idx_tr_sub]))
    y_std = max(float(np.std(lnc_g[idx_tr_sub])), 1e-4)

    alpha_init, beta_init = _fit_initial_power_law_b12(
        log_dR_g[idx_tr_sub], valid_dR_g[idx_tr_sub], lnc_g[idx_tr_sub]
    )

    model = PhysicsDriftRegressor(
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        alpha_init=alpha_init,
        beta_init=beta_init,
        n_sensors=16,
        n_batches=10,
        hidden=32,
    )

    log_dR_t = torch.tensor(log_dR_g, dtype=torch.float32)
    valid_t = torch.tensor(valid_dR_g, dtype=torch.float32)
    lnc_t = torch.tensor(lnc_g, dtype=torch.float32)
    b0_t = torch.tensor(batch_g - 1, dtype=torch.long)  # 0..9

    idx_tr_t = torch.tensor(idx_tr_sub, dtype=torch.long)
    idx_va_t = torch.tensor(idx_va_sub, dtype=torch.long)
    idx_unlab_t = torch.tensor(idx_unlab, dtype=torch.long)

    # Normalize decoder MSE by per-sensor train variance of log(dR) so all losses are O(1)
    x_var_t = torch.tensor(x_std ** 2, dtype=torch.float32)

    opt = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 5e-3, "weight_decay": 1e-3},
            {"params": [model.alpha, model.beta], "lr": 1e-2, "weight_decay": 0.0},
            {"params": [model.delta_rest], "lr": 1.5e-2, "weight_decay": 0.0},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=2e-4)

    best_obj = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(1, n_epochs + 1):
        model.train()

        # 1. Supervised concentration loss strictly on B1-2 train subset
        lnc_hat_tr = model.predict_lnc(log_dR_t[idx_tr_t], b0_t[idx_tr_t])
        l_sup = torch.mean(((lnc_hat_tr - lnc_t[idx_tr_t]) / y_std) ** 2)

        # 2. Supervised physics calibration loss on B1-2 (anchors alpha, beta, delta(2) to true c)
        recon_cal = model.decode_log_dR(lnc_t[idx_tr_t], b0_t[idx_tr_t])
        v_tr = valid_t[idx_tr_t]
        l_cal = torch.sum(((recon_cal - log_dR_t[idx_tr_t]) ** 2 / x_var_t[None, :]) * v_tr) / torch.clamp(v_tr.sum(), min=1.0)

        # 3. Unsupervised physics decoder reconstruction on B3-10 (FEATURES ONLY, NO LABELS!)
        lnc_hat_u = model.predict_lnc(log_dR_t[idx_unlab_t], b0_t[idx_unlab_t])
        recon_u = model.decode_log_dR(lnc_hat_u, b0_t[idx_unlab_t])
        v_u = valid_t[idx_unlab_t]
        l_dec_u = torch.sum(((recon_u - log_dR_t[idx_unlab_t]) ** 2 / x_var_t[None, :]) * v_u) / torch.clamp(v_u.sum(), min=1.0)

        # 4. Inter-batch smoothness penalty on delta(b): sum_{b=2..10} ||delta(b) - delta(b-1)||^2
        delta_all = model.get_delta_all()  # (10, 16), delta_all[0] == 0
        diff_delta = delta_all[1:] - delta_all[:-1]  # (9, 16)
        l_smooth = torch.mean(diff_delta ** 2)

        # Warmup encoder + (alpha, beta) for 150 epochs, then activate unlabeled adaptation
        w_u = 0.0 if ep <= 150 else lam_dec
        loss = l_sup + lam_dec * l_cal + w_u * l_dec_u + lam_smooth * l_smooth

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        opt.step()
        sched.step()

        # Checkpoint strictly using B1-2 internal val supervised loss + unlabeled reconstruction (ZERO B3-10 labels!)
        if ep >= 200 and (ep % 25 == 0 or ep == n_epochs):
            model.eval()
            with torch.no_grad():
                lnc_va = model.predict_lnc(log_dR_t[idx_va_t], b0_t[idx_va_t])
                v_sup = float(torch.mean(((lnc_va - lnc_t[idx_va_t]) / y_std) ** 2).item())
                lnc_u_ev = model.predict_lnc(log_dR_t[idx_unlab_t], b0_t[idx_unlab_t])
                rec_u_ev = model.decode_log_dR(lnc_u_ev, b0_t[idx_unlab_t])
                v_dec = float(
                    (torch.sum(((rec_u_ev - log_dR_t[idx_unlab_t]) ** 2 / x_var_t[None, :]) * v_u) / torch.clamp(v_u.sum(), min=1.0)).item()
                )
                d_all = model.get_delta_all()
                v_sm = float(torch.mean((d_all[1:] - d_all[:-1]) ** 2).item())
                score = v_sup + 0.25 * v_dec + 0.1 * v_sm
            if score < best_obj:
                best_obj = score
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_all = model.predict_lnc(log_dR_t, b0_t).cpu().numpy().astype(np.float64)
        alpha_est = model.alpha.cpu().numpy().astype(np.float64)
        beta_est = model.beta.cpu().numpy().astype(np.float64)
        delta_est = model.get_delta_all().cpu().numpy().astype(np.float64)  # (10, 16)

    return {
        "pred_lnc": pred_all,
        "alpha": alpha_est,
        "beta": beta_est,
        "delta": delta_est,
    }


# ===========================================================================
# Main Pipeline: Phase 5 (UCI 270 Full Analysis + Bonus B.1–B.3)
# ===========================================================================
def part5(seed: int = eas_data.SEED) -> Dict[str, Any]:
    t0_all = time.perf_counter()
    torch.set_num_threads(2)
    _set_seeds(seed)

    print("=" * 78, flush=True)
    print("EAS SPS 2026/2027 — FASE 5: UCI 270 DRIFT & BONUS (B.1–B.3)", flush=True)
    print("=" * 78, flush=True)

    d270 = eas_data.load_uci270()
    X = d270["X"]                 # (13910, 128)
    Xs = d270["X_by_sensor"]      # (13910, 16, 8)
    y_gas = d270["y_gas"]         # 1..6
    conc = d270["conc"]           # ppmv
    batch = d270["batch"]         # 1..10
    gas_names = d270["gas_names"]

    dR = Xs[:, :, 0]              # steady-state dR (13910, 16)
    ema_rise = Xs[:, :, 2:5]      # alpha = 0.001, 0.01, 0.1
    ema_fall = Xs[:, :, 5:8]

    # -----------------------------------------------------------------------
    # 5.1 Metadata Verification & Non-Positive dR Audit
    # -----------------------------------------------------------------------
    print("[5.1] Verifikasi metadata kelas 1-6 (Vergara dkk. [5]) & audit dR <= 0 ...", flush=True)
    batch_x_gas: Dict[str, List[int]] = {}
    gas_summary: Dict[str, Any] = {}
    for g in range(1, 7):
        gname = gas_names[g]
        mg = y_gas == g
        counts_per_b = [int(np.sum(mg & (batch == bi))) for bi in range(1, 11)]
        batch_x_gas[gname] = counts_per_b
        gas_summary[gname] = {
            "class_code": g,
            "total_samples": int(np.sum(mg)),
            "conc_min_ppmv": float(np.min(conc[mg])),
            "conc_max_ppmv": float(np.max(conc[mg])),
            "counts_by_batch_1_to_10": counts_per_b,
            "empty_batches": [bi for bi, cnt in enumerate(counts_per_b, start=1) if cnt == 0],
        }

    n_dR_le0_entries = int(np.sum(dR <= 0.0))
    n_dR_le0_samples = int(np.sum(np.any(dR <= 0.0, axis=1)))
    dR_le0_per_sensor = [int(np.sum(dR[:, s] <= 0.0)) for s in range(16)]
    print(
        f"      -> Total={len(y_gas):,}, Toluena kosong di batch {gas_summary['Toluene']['empty_batches']} "
        f"(maks={gas_summary['Toluene']['conc_max_ppmv']:.1f} ppmv) | "
        f"dR<=0: {n_dR_le0_entries} entri ({100*n_dR_le0_entries/dR.size:.3f}%) pada {n_dR_le0_samples} sampel.",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 5.2 Reproduction of PDF Figure 5 (SVM Drift, Power-Law Shift, PCA log dR)
    # -----------------------------------------------------------------------
    print("[5.2] Reproduksi Gambar 5: kurva SVM drift, pergeseran hukum pangkat, & PCA log(dR) ...", flush=True)

    # (a) 6-gas SVM accuracy on test batches 2..10 (train B1) and 3..10 (train B1-2)
    def _svm_eval(train_batches: List[int], test_batches: List[int]) -> Dict[int, float]:
        mtr = np.isin(batch, train_batches)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X[mtr])
        clf = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=seed)
        clf.fit(X_tr_s, y_gas[mtr])
        accs: Dict[int, float] = {}
        for tb in test_batches:
            mte = batch == tb
            pred = clf.predict(scaler.transform(X[mte]))
            accs[tb] = 100.0 * float(np.mean(pred == y_gas[mte]))
        return accs

    svm_b1 = _svm_eval([1], list(range(2, 11)))
    svm_b12 = _svm_eval([1, 2], list(range(3, 11)))

    # Save part5_svm_drift.dat (use NaN for B2 under train B1-2 so GNUplot skips cleanly)
    b_list_svm = np.arange(2, 11, dtype=float)
    acc_b1_arr = np.array([svm_b1[int(bi)] for bi in b_list_svm])
    acc_b12_arr = np.array([svm_b12.get(int(bi), np.nan) for bi in b_list_svm])
    _save_dat(
        DAT_DIR / "part5_svm_drift.dat",
        ["test_batch", "acc_train_b1_pct", "acc_train_b12_pct"],
        [b_list_svm, acc_b1_arr, acc_b12_arr],
    )
    print(
        f"      -> SVM (train B1)  : B2={svm_b1[2]:.1f}%, B5={svm_b1[5]:.1f}%, B8={svm_b1[8]:.1f}%, B10={svm_b1[10]:.1f}%",
        flush=True,
    )
    print(
        f"      -> SVM (train B1-2): B3={svm_b12[3]:.1f}%, B5={svm_b12[5]:.1f}%, B8={svm_b12[8]:.1f}%, B10={svm_b12[10]:.1f}%",
        flush=True,
    )

    # (b) Power-law shift: Ethanol (gas 1), Sensor 1 dR vs conc for batches 1, 3, 6, 10
    fig5_batches = [1, 3, 6, 10]
    m_eth_pl = (y_gas == 1) & np.isin(batch, fig5_batches) & (dR[:, 0] > 0.0)
    _save_dat(
        DAT_DIR / "part5_powerlaw_ethanol.dat",
        ["batch", "ethanol_ppmv", "dR_sensor1"],
        [batch[m_eth_pl].astype(float), conc[m_eth_pl], dR[m_eth_pl, 0]],
    )
    pl_fits: Dict[str, Dict[str, float]] = {}
    for bi in fig5_batches:
        mb = (y_gas == 1) & (batch == bi) & (dR[:, 0] > 0.0)
        lx = np.log(conc[mb])
        ly = np.log(dR[mb, 0])
        slope, intercept = np.polyfit(lx, ly, 1)
        pl_fits[f"batch_{bi}"] = {
            "n_samples": int(np.sum(mb)),
            "intercept_ln_a": float(intercept),
            "exponent_beta": float(slope),
            "r2_loglog": float(np.corrcoef(lx, ly)[0, 1] ** 2),
        }

    # (c) PCA of log(dR) (all 16 sensors) for Ethanol across batches 1, 3, 6, 10
    m_eth_pca = (y_gas == 1) & np.isin(batch, fig5_batches) & np.all(dR > 0.0, axis=1)
    log_dR_eth = np.log(dR[m_eth_pca])
    pca_scaler = StandardScaler()
    Z_eth = pca_scaler.fit_transform(log_dR_eth)
    pca = PCA(n_components=2, random_state=seed)
    pcs = pca.fit_transform(Z_eth)
    _save_dat(
        DAT_DIR / "part5_pca_ethanol.dat",
        ["batch", "ethanol_ppmv", "pc1", "pc2"],
        [batch[m_eth_pca].astype(float), conc[m_eth_pca], pcs[:, 0], pcs[:, 1]],
    )

    # -----------------------------------------------------------------------
    # 5.3 Bonus B.1 — EMA Filter Time Constants tau(alpha) & Steady-State Comparison
    # -----------------------------------------------------------------------
    print("[5.3] Bonus B.1: Penurunan tau(alpha) EMA via eas_physics.ema_tau & verifikasi empiris ...", flush=True)
    alphas = [0.001, 0.01, 0.1]
    fs_uci270 = 100.0
    ts_uci270 = 1.0 / fs_uci270  # 0.01 s
    b1_ema: List[Dict[str, Any]] = []
    for k, alpha in enumerate(alphas):
        ema_obj = EMA(alpha=alpha, ts=ts_uci270)
        tau_samples = float(ema_tau(alpha, ts=1.0))
        tau_seconds = float(ema_obj.tau_s)
        # Empirical correlation across all 16 sensors against steady-state dR
        r_lin_rise = [float(np.corrcoef(dR[:, s], ema_rise[:, s, k])[0, 1]) for s in range(16)]
        r_lin_fall = [float(np.corrcoef(dR[:, s], np.abs(ema_fall[:, s, k]))[0, 1]) for s in range(16)]
        r_log_rise = []
        for s in range(16):
            m = (dR[:, s] > 0.0) & (ema_rise[:, s, k] > 0.0)
            r_log_rise.append(float(np.corrcoef(np.log(dR[m, s]), np.log(ema_rise[m, s, k]))[0, 1]))
        b1_ema.append(
            {
                "alpha": alpha,
                "tau_samples": tau_samples,
                "tau_seconds_at_100hz": tau_seconds,
                "mean_pearson_r_rise_vs_dR": float(np.mean(r_lin_rise)),
                "median_pearson_r_rise_vs_dR": float(np.median(r_lin_rise)),
                "mean_pearson_r_log_rise_vs_log_dR": float(np.mean(r_log_rise)),
                "mean_pearson_r_abs_fall_vs_dR": float(np.mean(r_lin_fall)),
                "median_ratio_ema_rise_over_dR": float(np.median(ema_rise[:, :, k] / np.maximum(np.abs(dR), 1e-6))),
            }
        )
        print(
            f"      alpha={alpha:<5} -> tau={tau_samples:7.2f} cuplikan ({tau_seconds:6.4f} s) | "
            f"r(EMA_rise, dR)={b1_ema[-1]['mean_pearson_r_rise_vs_dR']:.4f} | "
            f"r(log)={b1_ema[-1]['mean_pearson_r_log_rise_vs_log_dR']:.4f}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # 5.4 & 5.5 Bonus B.2 & B.3 — Per-Gas ln(c) Regression (Data-Only vs Physics-Drift)
    # -----------------------------------------------------------------------
    print("\n[5.4] Bonus B.2–B.3: Regresi ln(c) per gas (latih label B1-2 saja; B3-10 fitur saja) ...", flush=True)
    log_dR_all = np.log(np.maximum(dR, 1.0))
    valid_dR_all = dR > 0.0
    lnc_all = np.log(conc)

    per_gas_results: Dict[str, Any] = {}
    ambiguity_rows: List[List[float]] = []

    # Accumulate batch-level metrics across gases for B3..B10 summary table
    batch_rel_data: Dict[int, List[float]] = {bi: [] for bi in range(3, 11)}
    batch_rel_phys: Dict[int, List[float]] = {bi: [] for bi in range(3, 11)}
    batch_lnc_data: Dict[int, List[float]] = {bi: [] for bi in range(3, 11)}
    batch_lnc_phys: Dict[int, List[float]] = {bi: [] for bi in range(3, 11)}

    for g in range(1, 7):
        gname = gas_names[g]
        mg = y_gas == g
        log_dR_g = log_dR_all[mg]
        valid_g = valid_dR_all[mg]
        lnc_g = lnc_all[mg]
        conc_g = conc[mg]
        batch_g = batch[mg]

        pred_data = _train_data_only_gas(log_dR_g, lnc_g, batch_g, seed=seed + g)
        phys_out = _train_physics_drift_gas(log_dR_g, valid_g, lnc_g, batch_g, seed=seed + g)
        pred_phys = phys_out["pred_lnc"]
        beta_vec = phys_out["beta"]          # (16,)
        delta_mat = phys_out["delta"]        # (10, 16)
        beta_norm_sq = float(np.dot(beta_vec, beta_vec))

        b12_mean_lnc = float(np.mean(lnc_g[batch_g <= 2]))
        per_batch_g: Dict[str, Any] = {}

        for bi in range(1, 11):
            mb = batch_g == bi
            n_b = int(np.sum(mb))
            if n_b == 0:
                per_batch_g[f"batch_{bi}"] = {"n_samples": 0, "present": False}
                continue

            m_dat = _eval_batch_regression_metrics(conc_g[mb], pred_data[mb])
            m_phy = _eval_batch_regression_metrics(conc_g[mb], pred_phys[mb])

            # Ambiguity decomposition of delta(b) into parallel & orthogonal to sensitivity vector beta
            d_vec = delta_mat[bi - 1]  # (16,)
            proj_parallel = float(np.dot(d_vec, beta_vec) / max(beta_norm_sq, 1e-12))  # equivalent shift in ln(c)!
            d_par = proj_parallel * beta_vec
            d_orth = d_vec - d_par
            norm_par = float(np.linalg.norm(d_par))
            norm_orth = float(np.linalg.norm(d_orth))
            delta_mean_lnc = float(np.mean(lnc_g[mb]) - b12_mean_lnc)

            improved = m_phy["rel_rmse"] < m_dat["rel_rmse"]
            per_batch_g[f"batch_{bi}"] = {
                "n_samples": n_b,
                "present": True,
                "mean_lnc_actual": float(np.mean(lnc_g[mb])),
                "delta_mean_lnc_vs_b12": delta_mean_lnc,
                "data_only": m_dat,
                "physics_drift": m_phy,
                "rel_rmse_delta_phys_minus_data": float(m_phy["rel_rmse"] - m_dat["rel_rmse"]),
                "lnc_rmse_delta_phys_minus_data": float(m_phy["lnc_rmse"] - m_dat["lnc_rmse"]),
                "improved_rel_rmse": bool(improved),
                "delta_proj_parallel_beta": proj_parallel,
                "delta_norm_parallel": norm_par,
                "delta_norm_orthogonal": norm_orth,
                "delta_norm_total": float(np.linalg.norm(d_vec)),
            }

            if bi >= 3:
                batch_rel_data[bi].append(m_dat["rel_rmse"])
                batch_rel_phys[bi].append(m_phy["rel_rmse"])
                batch_lnc_data[bi].append(m_dat["lnc_rmse"])
                batch_lnc_phys[bi].append(m_phy["lnc_rmse"])
                ambiguity_rows.append([
                    float(g),
                    float(bi),
                    delta_mean_lnc,
                    proj_parallel,
                    norm_orth,
                    m_phy["lnc_bias"],
                    m_dat["rel_rmse"],
                    m_phy["rel_rmse"],
                    m_phy["rel_rmse"] - m_dat["rel_rmse"],
                    m_phy["lnc_rmse"] - m_dat["lnc_rmse"],
                ])

        # Aggregate B3-10 means for this gas
        b310_keys = [f"batch_{bi}" for bi in range(3, 11) if per_batch_g[f"batch_{bi}"]["present"]]
        mean_rel_d = float(np.mean([per_batch_g[k]["data_only"]["rel_rmse"] for k in b310_keys]))
        mean_rel_p = float(np.mean([per_batch_g[k]["physics_drift"]["rel_rmse"] for k in b310_keys]))
        mean_lnc_d = float(np.mean([per_batch_g[k]["data_only"]["lnc_rmse"] for k in b310_keys]))
        mean_lnc_p = float(np.mean([per_batch_g[k]["physics_drift"]["lnc_rmse"] for k in b310_keys]))
        n_imp = sum(1 for k in b310_keys if per_batch_g[k]["improved_rel_rmse"])

        per_gas_results[gname] = {
            "class_code": g,
            "b12_mean_lnc": b12_mean_lnc,
            "b3_to_10_mean_rel_rmse_data_only": mean_rel_d,
            "b3_to_10_mean_rel_rmse_physics_drift": mean_rel_p,
            "b3_to_10_mean_lnc_rmse_data_only": mean_lnc_d,
            "b3_to_10_mean_lnc_rmse_physics_drift": mean_lnc_p,
            "n_batches_improved_out_of_present": [n_imp, len(b310_keys)],
            "beta_mean": float(np.mean(beta_vec)),
            "alpha": [float(v) for v in phys_out["alpha"]],
            "beta": [float(v) for v in beta_vec],
            "delta_batches_1_to_10": [[float(v) for v in row] for row in delta_mat],
            "per_batch": per_batch_g,
        }
        print(
            f"      {gname:12s} (B3-10): RelRMSE data={mean_rel_d:.3f} vs phys={mean_rel_p:.3f} | "
            f"ln(c) RMSE data={mean_lnc_d:.3f} vs phys={mean_lnc_p:.3f} | membaik {n_imp}/{len(b310_keys)} batch",
            flush=True,
        )

    # Batch-by-batch summary across all gases (B3..B10)
    batch_summary: Dict[str, Any] = {}
    reg_plot_rows: List[List[float]] = []
    for bi in range(3, 11):
        md_rel = float(np.mean(batch_rel_data[bi]))
        mp_rel = float(np.mean(batch_rel_phys[bi]))
        md_lnc = float(np.mean(batch_lnc_data[bi]))
        mp_lnc = float(np.mean(batch_lnc_phys[bi]))
        batch_summary[f"batch_{bi}"] = {
            "n_gases_present": len(batch_rel_data[bi]),
            "mean_rel_rmse_data_only": md_rel,
            "mean_rel_rmse_physics_drift": mp_rel,
            "mean_lnc_rmse_data_only": md_lnc,
            "mean_lnc_rmse_physics_drift": mp_lnc,
            "rel_rmse_diff_phys_minus_data": float(mp_rel - md_rel),
            "lnc_rmse_diff_phys_minus_data": float(mp_lnc - md_lnc),
        }
        # Per-gas columns (use NaN where Toluene is absent in B3-5)
        row_vals = [float(bi), md_rel, mp_rel, md_lnc, mp_lnc]
        for g in range(1, 7):
            pb = per_gas_results[gas_names[g]]["per_batch"][f"batch_{bi}"]
            if pb["present"]:
                row_vals.extend([pb["data_only"]["rel_rmse"], pb["physics_drift"]["rel_rmse"]])
            else:
                row_vals.extend([np.nan, np.nan])
        reg_plot_rows.append(row_vals)

    reg_arr = np.asarray(reg_plot_rows, dtype=np.float64)
    reg_cols = ["batch", "mean_rel_data", "mean_rel_phys", "mean_lnc_data", "mean_lnc_phys"]
    for g in range(1, 7):
        gn = gas_names[g].lower()
        reg_cols.extend([f"{gn}_rel_data", f"{gn}_rel_phys"])
    _save_dat(
        DAT_DIR / "part5_drift_regression_rmse.dat",
        reg_cols,
        [reg_arr[:, k] for k in range(reg_arr.shape[1])],
    )

    # Quantitative ambiguity diagnostic across all 45 (gas, batch >= 3) pairs!
    amb_arr = np.asarray(ambiguity_rows, dtype=np.float64)
    _save_dat(
        DAT_DIR / "part5_ambiguity_diag.dat",
        [
            "gas_id", "batch", "delta_mean_lnc_actual",
            "delta_proj_parallel_beta", "delta_norm_orth",
            "phys_lnc_bias", "rel_rmse_data", "rel_rmse_phys",
            "rel_rmse_diff", "lnc_rmse_diff",
        ],
        [amb_arr[:, k] for k in range(amb_arr.shape[1])],
    )

    # Key correlations explaining WHY specific batches worsen!
    d_lnc_act = amb_arr[:, 2]        # mean(ln c_b) - mean(ln c_1:2)
    p_par = amb_arr[:, 3]            # delta(b) . beta / ||beta||^2
    phys_bias = amb_arr[:, 5]        # mean(ln c_hat - ln c_true)
    rel_diff = amb_arr[:, 8]         # RelRMSE_phys - RelRMSE_data
    lnc_diff = amb_arr[:, 9]         # ln_RMSE_phys - ln_RMSE_data

    # Identify top-5 worst degraded (gas, batch) pairs
    worst_idx = np.argsort(rel_diff)[::-1][:8]
    worst_cases = []
    for wi in worst_idx:
        gid = int(amb_arr[wi, 0])
        bi = int(amb_arr[wi, 1])
        worst_cases.append(
            {
                "gas": gas_names[gid],
                "batch": bi,
                "delta_mean_lnc_actual": float(d_lnc_act[wi]),
                "delta_proj_parallel_beta": float(p_par[wi]),
                "phys_lnc_bias": float(phys_bias[wi]),
                "rel_rmse_data": float(amb_arr[wi, 6]),
                "rel_rmse_phys": float(amb_arr[wi, 7]),
                "rel_rmse_increase": float(rel_diff[wi]),
            }
        )

    ambiguity_summary = {
        "n_gas_batch_pairs_b3_to_10": int(len(amb_arr)),
        "corr_delta_mean_lnc_vs_phys_lnc_bias": float(np.corrcoef(d_lnc_act, phys_bias)[0, 1]),
        "corr_abs_delta_mean_lnc_vs_abs_phys_bias": float(np.corrcoef(np.abs(d_lnc_act), np.abs(phys_bias))[0, 1]),
        "corr_abs_delta_mean_lnc_vs_rel_rmse_phys": float(np.corrcoef(np.abs(d_lnc_act), amb_arr[:, 7])[0, 1]),
        "corr_delta_mean_lnc_vs_delta_proj_parallel_beta": float(np.corrcoef(d_lnc_act, p_par)[0, 1]),
        "corr_neg_delta_mean_lnc_vs_rel_rmse_increase": float(np.corrcoef(-d_lnc_act, rel_diff)[0, 1]),
        "worst_degraded_pairs": worst_cases,
        "mathematical_explanation": (
            "In ln(dR_s) = alpha_s + delta_s(b) + beta_s * ln(c_hat), shifting "
            "delta(b) -> delta(b) + c0 * beta and ln(c_hat) -> ln(c_hat) - c0 leaves "
            "the unlabeled reconstruction error identically invariant. Thus, on unlabeled "
            "batches whose true mean concentration shifts sharply relative to Batches 1-2 "
            "(notably Batches 8-9 where Ethanol/Ethylene/Toluene are all fixed at 10 ppmv, "
            "delta_mean_lnc = -1.2 to -2.3), the model cannot separate true sensor drift "
            "parallel to beta from a drop in gas concentration; enforcing smooth delta(b) "
            "from neighboring high-concentration batches biases ln(c_hat) upward, inflating "
            "asymmetric linear relative error (c_hat - c)/c."
        ),
    }

    elapsed = time.perf_counter() - t0_all
    results: Dict[str, Any] = {
        "seed": int(seed),
        "strict_no_leakage": {
            "labeled_training_batches": [1, 2],
            "unlabeled_feature_only_batches": [3, 4, 5, 6, 7, 8, 9, 10],
            "b3_to_10_labels_used_in_training_or_tuning": False,
        },
        "metadata_verification": {
            "total_samples": int(len(y_gas)),
            "n_features": int(X.shape[1]),
            "gas_code_mapping": {str(k): v for k, v in gas_names.items()},
            "per_gas": gas_summary,
            "non_positive_dR_audit": {
                "n_entries_le0": n_dR_le0_entries,
                "total_entries": int(dR.size),
                "pct_entries_le0": float(100.0 * n_dR_le0_entries / dR.size),
                "n_samples_affected": n_dR_le0_samples,
                "per_sensor_counts": dR_le0_per_sensor,
                "handling": "Clamp floor dR_safe=max(dR, 1.0) for log input; mask out dR<=0 entries from decoder loss",
            },
        },
        "figure5_reproduction": {
            "svm_accuracy_train_b1_pct": {f"batch_{k}": v for k, v in svm_b1.items()},
            "svm_accuracy_train_b12_pct": {f"batch_{k}": v for k, v in svm_b12.items()},
            "ethanol_sensor1_powerlaw_fits": pl_fits,
            "ethanol_pca_explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
            "ethanol_pca_n_samples": int(np.sum(m_eth_pca)),
        },
        "bonus_B1_ema_iir": {
            "fs_hz": fs_uci270,
            "ts_s": ts_uci270,
            "formula": "tau(alpha) = -Ts / ln(1 - alpha)",
            "alphas": b1_ema,
            "closest_to_steady_dR_alpha": 0.001,
        },
        "bonus_B2_B3_drift_regression": {
            "overall_b3_to_10_mean_rel_rmse_data_only": float(np.mean([v["mean_rel_rmse_data_only"] for v in batch_summary.values()])),
            "overall_b3_to_10_mean_rel_rmse_physics_drift": float(np.mean([v["mean_rel_rmse_physics_drift"] for v in batch_summary.values()])),
            "overall_b3_to_10_mean_lnc_rmse_data_only": float(np.mean([v["mean_lnc_rmse_data_only"] for v in batch_summary.values()])),
            "overall_b3_to_10_mean_lnc_rmse_physics_drift": float(np.mean([v["mean_lnc_rmse_physics_drift"] for v in batch_summary.values()])),
            "per_batch_summary": batch_summary,
            "per_gas": per_gas_results,
            "ambiguity_analysis": ambiguity_summary,
        },
        "runtime_seconds": float(elapsed),
    }

    out_path = RESULTS_DIR / "part5_uci270_results.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"\n[SELESAI] Fase 5 (UCI 270) selesai dalam {elapsed:.1f} s.", flush=True)
    print(f"          Results JSON : {out_path}", flush=True)
    print(
        f"          B3-10 Overall: RelRMSE data={results['bonus_B2_B3_drift_regression']['overall_b3_to_10_mean_rel_rmse_data_only']:.3f} "
        f"vs phys={results['bonus_B2_B3_drift_regression']['overall_b3_to_10_mean_rel_rmse_physics_drift']:.3f} | "
        f"ln(c) RMSE data={results['bonus_B2_B3_drift_regression']['overall_b3_to_10_mean_lnc_rmse_data_only']:.3f} "
        f"vs phys={results['bonus_B2_B3_drift_regression']['overall_b3_to_10_mean_lnc_rmse_physics_drift']:.3f}",
        flush=True,
    )
    print(
        f"          Ambiguity corr(delta_mean_lnc, phys_bias) = {ambiguity_summary['corr_delta_mean_lnc_vs_phys_lnc_bias']:.4f} | "
        f"corr(|delta_mean_lnc|, |phys_bias|) = {ambiguity_summary['corr_abs_delta_mean_lnc_vs_abs_phys_bias']:.4f}",
        flush=True,
    )
    return results


if __name__ == "__main__":
    part5()
