"""
src/part1_dsp.py — Phase 1 / Bagian 1 (1.1–1.6) Signal Processing & Analysis Pipeline
for EAS Sistem Pengolahan Sinyal 2026/2027.

Runs end-to-end with a single command:
    python -m src.part1_dsp   (or: python src/part1_dsp.py)

Outputs:
  - data/cache/uci322_ethylene_CO_1hz.npz   (1 Hz anti-aliased cache via eas_data.cache_322)
  - results/part1_metrics.json              (all metrics 1.1–1.6 + SciPy verification errors)
  - results/dat/part1_*.dat                 (clean numerical data files for GNUplot figures)

STRICT RULE:
  All DSP computations use our custom pure-NumPy implementation in `src/dsp_core.py`.
  `scipy.signal` is imported ONLY inside verification comparison blocks.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Ensure workspace root is importable when invoked as `python src/part1_dsp.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import eas_data
from src import dsp_core as dc

RESULTS_DIR = ROOT_DIR / "results"
DAT_DIR = RESULTS_DIR / "dat"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DAT_DIR.mkdir(parents=True, exist_ok=True)


def _save_dat(path: Path, header_cols: List[str], arrays: List[np.ndarray], fmt: str = "%.8g") -> None:
    """Save clean whitespace-delimited numerical `.dat` file with `#` header for GNUplot."""
    mat = np.column_stack([np.asarray(a, dtype=np.float64) for a in arrays])
    hdr = " ".join(header_cols)
    np.savetxt(path, mat, fmt=fmt, header=hdr, comments="# ")


# ===========================================================================
# Part 1.5 Helper: Globally Optimal 1st-Order + Delay Step Response Fitter
# ===========================================================================
def _fit_first_order_delay_step(
    y: np.ndarray,
    dt: float = 1.0,
    td_grid_coarse: np.ndarray = None,
    tau_grid_coarse: np.ndarray = None,
) -> Dict[str, float]:
    """Fit y(t) = y0 + A * 1_{t>=td} * (1 - exp(-(t - td)/tau)) via variable projection.

    Pure NumPy, zero local minima: coarse global grid + fine local refinement.
    """
    n = len(y)
    t = np.arange(n, dtype=np.float64) * dt
    y_mean = float(np.mean(y))
    sst = float(np.sum((y - y_mean) ** 2))
    if sst <= 1e-12:
        return {"y0": y_mean, "A": 0.0, "td": np.nan, "tau": np.nan, "r2": 0.0}

    if td_grid_coarse is None:
        td_grid_coarse = np.arange(0.0, min(36.0, 0.45 * n * dt), 1.0, dtype=np.float64)
    if tau_grid_coarse is None:
        tau_grid_coarse = np.geomspace(2.0, 260.0, 48, dtype=np.float64)

    def _eval_grid(td_vals: np.ndarray, tau_vals: np.ndarray) -> Tuple[float, float, float, float, float]:
        # Build all (td, tau) pairs: shape (M, n)
        td_mesh, tau_mesh = np.meshgrid(td_vals, tau_vals, indexing="ij")
        td_flat = td_mesh.ravel()[:, None]   # (M, 1)
        tau_flat = tau_mesh.ravel()[:, None] # (M, 1)
        dt_pos = np.maximum(0.0, t[None, :] - td_flat)
        phi = np.where(t[None, :] >= td_flat, 1.0 - np.exp(-dt_pos / tau_flat), 0.0)

        phi_mean = np.mean(phi, axis=1, keepdims=True)
        phi_c = phi - phi_mean
        denom = np.sum(phi_c * phi_c, axis=1)
        valid = denom > 1e-12
        y_c = y - y_mean
        num = phi_c @ y_c

        A = np.zeros_like(denom)
        A[valid] = num[valid] / denom[valid]
        y0 = y_mean - A * phi_mean[:, 0]

        # Residual sum of squares: ||y_c - A * phi_c||^2 = sst - A^2 * denom
        sse = np.full_like(denom, np.inf)
        sse[valid] = np.maximum(0.0, sst - (A[valid] ** 2) * denom[valid])

        best = int(np.argmin(sse))
        r2 = float(1.0 - sse[best] / sst)
        return float(td_flat[best, 0]), float(tau_flat[best, 0]), float(y0[best]), float(A[best]), r2

    td0, tau0, _, _, _ = _eval_grid(td_grid_coarse, tau_grid_coarse)

    # Fine local refinement around (td0, tau0)
    td_fine = np.linspace(max(0.0, td0 - 1.5), min(0.45 * n * dt, td0 + 1.5), 13)
    tau_fine = tau0 * np.exp(np.linspace(-0.20, 0.20, 17))
    tau_fine = np.clip(tau_fine, 1.5, 300.0)
    td_best, tau_best, y0_best, A_best, r2_best = _eval_grid(td_fine, tau_fine)

    return {
        "y0": y0_best,
        "A": A_best,
        "td": td_best,
        "tau": tau_best,
        "r2": r2_best,
    }


def _eval_first_order_delay_model(t: np.ndarray, fit: Dict[str, float]) -> np.ndarray:
    dt_pos = np.maximum(0.0, t - fit["td"])
    return fit["y0"] + fit["A"] * np.where(t >= fit["td"], 1.0 - np.exp(-dt_pos / fit["tau"]), 0.0)


# ===========================================================================
# Main Pipeline: Bagian 1.1 – 1.6
# ===========================================================================
def run_part1() -> Dict[str, Any]:
    t_start_all = time.perf_counter()
    metrics: Dict[str, Any] = {
        "seed": eas_data.SEED,
        "primary_uci322_mixture": "ethylene_CO",
    }

    # -----------------------------------------------------------------------
    # 0. Standalone DSP core verification against SciPy
    # -----------------------------------------------------------------------
    print("[1.0] Verifikasi seluruh algoritma mandiri src/dsp_core.py vs SciPy ...")
    scipy_verif = dc.verify_all_against_scipy(seed=eas_data.SEED)
    metrics["scipy_verification"] = scipy_verif
    print("      -> Selesai (semua galat terukur).")

    # -----------------------------------------------------------------------
    # 1.1 UCI 322 Uniform 100 Hz Grid Interpolation & Quality Audit
    # -----------------------------------------------------------------------
    print("[1.1] Memuat UCI 322 (ethylene_CO.txt) dan interpolasi ke grid seragam 100 Hz ...")
    raw322 = eas_data.load_uci322("ethylene_CO")
    aud322 = eas_data.audit_uci322(raw322)

    (t_100, sensors_100), interp_stats = eas_data.interpolate_uniform(
        raw322["t"], raw322["sensors"], fs=100.0, method="linear", return_stats=True
    )
    _, co_100, eth_100 = eas_data.interpolate_uniform(
        raw322["t"], raw322["gas_x"], raw322["ethylene"], fs=100.0, method="zoh"
    )
    dt_u_err = float(np.max(np.abs(np.diff(t_100) - 0.01)))

    faulty_idx = list(eas_data.UCI322_FAULTY_CHANNELS["ethylene_CO"])  # [1] (ch2 1-based)
    valid_idx = [i for i in range(16) if i not in faulty_idx]
    valid_ch_1based = [i + 1 for i in valid_idx]

    ch2_info = aud322["channels"][1]
    j_full = aud322["jitter"]
    j_2000 = j_full["first_2000s"]

    metrics["part1_1_uniform_grid"] = {
        "n_rows_raw": aud322["n_rows"],
        "duration_s": float(aud322["t_max"] - aud322["t_min"]),
        "duration_h": aud322["duration_h"],
        "n_unique_t": interp_stats["n_unique_t"],
        "n_uniform_100hz": interp_stats["n_uniform"],
        "max_abs_dt_err_s": dt_u_err,
        "jitter_full": {
            "total_intervals": j_full["total_intervals"],
            "dt_zero_duplicates": j_full["dt_0.00"],
            "dt_nominal_0p01s": j_full["dt_0.01"],
            "dt_skipped_0p02s": j_full["dt_0.02"],
            "dt_other": j_full["dt_other"],
            "dt_negative": j_full["dt_neg"],
        },
        "jitter_first_2000s": j_2000,
        "faulty_channel_1based": 2,
        "faulty_channel_0based": 1,
        "faulty_channel_pct_le0_all": ch2_info["pct_le0_all"],
        "faulty_channel_pct_le0_post1200": ch2_info["pct_le0_post1200"],
        "faulty_channel_max_spike": ch2_info["max_all"],
        "valid_channels_1based": valid_ch_1based,
    }

    # Export jitter histogram .dat (first 2000 s, cf. Figure 2 right)
    tot2000 = float(j_2000["total_intervals"])
    _save_dat(
        DAT_DIR / "part1_jitter_2000s.dat",
        ["dt_s", "count", "pct"],
        [
            np.array([0.00, 0.01, 0.02]),
            np.array([j_2000["dt_0.00"], j_2000["dt_0.01"], j_2000["dt_0.02"]], dtype=float),
            100.0 * np.array([j_2000["dt_0.00"], j_2000["dt_0.01"], j_2000["dt_0.02"]], dtype=float) / tot2000,
        ],
        fmt="%.6f",
    )

    # Export warmup 15 min (0..900 s at 1 s stride from 100 Hz) for optional Figure 3
    w_idx = np.arange(0, min(90001, len(t_100)), 100)
    _save_dat(
        DAT_DIR / "part1_warmup_15min.dat",
        ["t_s", "ch1", "ch5", "ch9", "ch13"],
        [t_100[w_idx], sensors_100[w_idx, 0], sensors_100[w_idx, 4], sensors_100[w_idx, 8], sensors_100[w_idx, 12]],
    )
    del raw322  # free raw non-uniform copy
    print(
        f"      -> duplikat(dt=0)={j_full['dt_0.00']:,}, terlewat(dt=0.02)={j_full['dt_0.02']:,}, "
        f"N_uniform={interp_stats['n_uniform']:,}"
    )

    # -----------------------------------------------------------------------
    # 1.2 Welch PSD at 100 Hz (on clean train range [1200, 24000) s, all 15 healthy ch)
    # -----------------------------------------------------------------------
    print("[1.2] Menghitung PSD Welch mandiri 100 Hz untuk seluruh 15 kanal sehat ...")
    # Use strictly train range [1200, 24000) s (22,800 s = 2,280,000 samples) -> zero test leakage!
    idx_tr0 = int(eas_data.UCI322_WARMUP_S * 100)
    idx_tr1 = int(eas_data.UCI322_TRAIN_END_S * 100)
    seg_100 = sensors_100[idx_tr0:idx_tr1, :][:, valid_idx]  # (2_280_000, 15)

    nperseg_w = 16384  # df = 100 / 16384 = 0.0061035 Hz
    freqs_w, psd_w = dc.welch_psd(
        seg_100, fs=100.0, nperseg=nperseg_w, noverlap=nperseg_w // 2, window="hann", detrend="constant", axis=0
    )

    # Verify Welch PSD against SciPy on 3 representative channels (ch4, ch5, ch9)
    from scipy import signal as sp_sig  # verification ONLY

    rep_ch_1based = [4, 5, 9]
    rep_pos = [valid_ch_1based.index(ch) for ch in rep_ch_1based]
    fw_sp, pw_sp = sp_sig.welch(
        seg_100[:, rep_pos], fs=100.0, nperseg=nperseg_w, noverlap=nperseg_w // 2,
        window="hann", detrend="constant", axis=0
    )
    welch_real_max_rel_err = float(
        np.max(np.abs(psd_w[:, rep_pos] - pw_sp) / np.maximum(pw_sp, 1e-30))
    )

    # Per-channel bandwidth (99% power cutoff, % power < 0.05 Hz) & ~40 Hz interference line
    df_w = float(freqs_w[1] - freqs_w[0])
    ch_psd_summary: Dict[str, Any] = {}
    interf_mask = (freqs_w >= 35.0) & (freqs_w <= 45.0)
    floor_mask = (freqs_w >= 25.0) & (freqs_w <= 35.0)
    lt_0p05_mask = (freqs_w > 0.0) & (freqs_w <= 0.05)

    for j, ch1 in enumerate(valid_ch_1based):
        p = psd_w[:, j]
        # Exclude DC bin k=0 (already near 0 due to constant detrend)
        p_ac = p[1:]
        f_ac = freqs_w[1:]
        cum_p = np.cumsum(p_ac)
        tot_p = float(cum_p[-1])
        frac_cum = cum_p / tot_p
        idx99 = int(np.searchsorted(frac_cum, 0.99))
        f99 = float(f_ac[min(idx99, len(f_ac) - 1)])
        pct_lt_0p05 = 100.0 * float(np.sum(p[lt_0p05_mask]) / tot_p)
        pct_lt_0p5 = 100.0 * float(np.sum(p[(freqs_w > 0.0) & (freqs_w <= 0.5)]) / tot_p)

        # Interference peak around 40 Hz
        p_int = p[interf_mask]
        f_int = freqs_w[interf_mask]
        k_pk = int(np.argmax(p_int))
        f_pk = float(f_int[k_pk])
        psd_pk = float(p_int[k_pk])
        med_floor = float(np.median(p[floor_mask]))
        snr_db = float(10.0 * np.log10(max(psd_pk, 1e-30) / max(med_floor, 1e-30)))

        ch_psd_summary[f"ch{ch1}"] = {
            "f_99pct_hz": f99,
            "power_below_0p05hz_pct": pct_lt_0p05,
            "power_below_0p5hz_pct": pct_lt_0p5,
            "interference_peak_hz": f_pk,
            "interference_peak_psd": psd_pk,
            "noise_floor_25_35hz_psd": med_floor,
            "interference_snr_db": snr_db,
        }

    metrics["part1_2_spectrum_100hz"] = {
        "segment_s": [eas_data.UCI322_WARMUP_S, eas_data.UCI322_TRAIN_END_S],
        "nperseg": nperseg_w,
        "noverlap": nperseg_w // 2,
        "window": "hann",
        "df_hz": df_w,
        "welch_vs_scipy_real_max_rel_err": welch_real_max_rel_err,
        "channels": ch_psd_summary,
        "summary_f99_min_hz": float(min(v["f_99pct_hz"] for v in ch_psd_summary.values())),
        "summary_f99_max_hz": float(max(v["f_99pct_hz"] for v in ch_psd_summary.values())),
        "summary_pct_below_0p05hz_range": [
            float(min(v["power_below_0p05hz_pct"] for v in ch_psd_summary.values())),
            float(max(v["power_below_0p05hz_pct"] for v in ch_psd_summary.values())),
        ],
    }

    # Export PSD 100 Hz .dat (exclude f=0 for log-log plot)
    # Include ch1, ch4, ch5, ch9, ch13
    export_chs = [1, 4, 5, 9, 13]
    export_pos = [valid_ch_1based.index(ch) for ch in export_chs]
    _save_dat(
        DAT_DIR / "part1_psd_100hz.dat",
        ["f_hz"] + [f"psd_ch{ch}" for ch in export_chs],
        [freqs_w[1:]] + [psd_w[1:, p] for p in export_pos],
    )
    print(
        f"      -> Daya <0.05 Hz: {metrics['part1_2_spectrum_100hz']['summary_pct_below_0p05hz_range'][0]:.2f}%-"
        f"{metrics['part1_2_spectrum_100hz']['summary_pct_below_0p05hz_range'][1]:.2f}% | "
        f"f_99%: [{metrics['part1_2_spectrum_100hz']['summary_f99_min_hz']:.4f}, "
        f"{metrics['part1_2_spectrum_100hz']['summary_f99_max_hz']:.4f}] Hz | "
        f"Welch vs SciPy max rel err = {welch_real_max_rel_err:.2e}"
    )

    # -----------------------------------------------------------------------
    # 1.3 Two-Stage Anti-Aliasing FIR Decimation (100 -> 10 -> 1 Hz) & Cache
    # -----------------------------------------------------------------------
    print("[1.3] Desain FIR anti-aliasing dua tahap 100->10->1 Hz & bangun cache 1 Hz ...")
    b1 = dc.design_fir_lowpass(161, 3.0, fs=100.0, window="kaiser", kaiser_beta=8.6)
    b2 = dc.design_fir_lowpass(161, 0.30, fs=10.0, window="kaiser", kaiser_beta=8.6)
    f_r1, H_r1 = dc.freq_response(b1, fs=100.0, worN=4096)
    f_r2, H_r2 = dc.freq_response(b2, fs=10.0, worN=4096)
    mag_db1 = 20.0 * np.log10(np.maximum(np.abs(H_r1), 1e-15))
    mag_db2 = 20.0 * np.log10(np.maximum(np.abs(H_r2), 1e-15))

    worst_sb1_db = float(np.max(mag_db1[f_r1 >= 5.0]))
    atten_40hz_db = float(mag_db1[np.argmin(np.abs(f_r1 - 40.0))])
    pb_ripple1_db = float(np.max(np.abs(mag_db1[f_r1 <= 1.0])))

    worst_sb2_db = float(np.max(mag_db2[f_r2 >= 0.5]))
    pb_ripple2_db = float(np.max(np.abs(mag_db2[f_r2 <= 0.05])))

    # Export filter magnitude responses for mandatory figure
    _save_dat(DAT_DIR / "part1_fir_stage1_resp.dat", ["f_hz", "mag_db"], [f_r1, mag_db1])
    _save_dat(DAT_DIR / "part1_fir_stage2_resp.dat", ["f_hz", "mag_db"], [f_r2, mag_db2])

    # Build 1 Hz cache officially through eas_data.cache_322 using our custom decimate_two_stage
    cache = eas_data.cache_322(
        mixture="ethylene_CO",
        decimate_fn=dc.decimate_two_stage,
        force=True,
    )
    t_1hz = cache["t"]
    co_1hz = cache["gas_x"]
    eth_1hz = cache["ethylene"]
    sens_1hz = cache["sensors"]  # (N_1hz, 16)

    # Compare against scipy.signal.decimate (two-stage FIR zero-phase) AND naive unfiltered [::100]
    # on a clean post-warmup slice [1200, 12000) s across healthy channels (verification ONLY)
    s_slice = slice(1200 * 100, 12000 * 100)
    x_ver_100 = sensors_100[s_slice, :][:, valid_idx]
    y_own_ver = dc.decimate_two_stage(x_ver_100)
    y_sp_s1 = sp_sig.decimate(x_ver_100, 10, ftype="fir", zero_phase=True, axis=0)
    y_sp_ver = sp_sig.decimate(y_sp_s1, 10, ftype="fir", zero_phase=True, axis=0)
    y_naive_ver = x_ver_100[::100, :]

    # Interior [30:-30] away from SciPy's zero-padded edge artifact
    sl_int = slice(30, -30)
    diff_own_sp = y_own_ver[sl_int] - y_sp_ver[sl_int]
    diff_own_naive = y_own_ver[sl_int] - y_naive_ver[sl_int]

    # Also compare exact same-kernel filtering on real UCI 322 ch4 vs scipy.signal.convolve
    M1 = (len(b1) - 1) // 2
    x_ch4_seg = x_ver_100[:200000, valid_ch_1based.index(4)]
    x_ch4_pad = np.concatenate([
        2.0 * x_ch4_seg[0] - x_ch4_seg[M1:0:-1],
        x_ch4_seg,
        2.0 * x_ch4_seg[-1] - x_ch4_seg[-2 : -M1 - 2 : -1],
    ])
    y_ch4_own = dc.apply_fir_zero_phase(x_ch4_seg, b1)
    y_ch4_sp_same = sp_sig.convolve(x_ch4_pad, b1, mode="same")[M1 : M1 + len(x_ch4_seg)]
    same_kernel_real_err = float(np.max(np.abs(y_ch4_own - y_ch4_sp_same)))

    # High-frequency aliasing noise comparison (0.15..0.5 Hz band power at 1 Hz: anti-aliased vs naive)
    f_aa, p_aa = dc.welch_psd(y_own_ver[sl_int], fs=1.0, nperseg=1024, noverlap=512, axis=0)
    _, p_nv = dc.welch_psd(y_naive_ver[sl_int], fs=1.0, nperseg=1024, noverlap=512, axis=0)
    hf_mask = f_aa >= 0.15
    hf_power_ratio = float(np.mean(np.sum(p_nv[hf_mask], axis=0) / np.maximum(np.sum(p_aa[hf_mask], axis=0), 1e-30)))

    metrics["part1_3_decimation_cache"] = {
        "cache_path": cache["cache_path"],
        "n_1hz": int(len(t_1hz)),
        "fs_1hz": float(cache["fs"]),
        "stage1": {
            "fs_in_hz": 100.0,
            "fs_out_hz": 10.0,
            "q": 10,
            "numtaps": 161,
            "cutoff_hz": 3.0,
            "window": "kaiser(beta=8.6)",
            "nyq_new_hz": 5.0,
            "worst_stopband_db_ge_5hz": worst_sb1_db,
            "attenuation_at_40hz_db": atten_40hz_db,
            "passband_ripple_le_1hz_db": pb_ripple1_db,
        },
        "stage2": {
            "fs_in_hz": 10.0,
            "fs_out_hz": 1.0,
            "q": 10,
            "numtaps": 161,
            "cutoff_hz": 0.30,
            "window": "kaiser(beta=8.6)",
            "nyq_new_hz": 0.5,
            "worst_stopband_db_ge_0p5hz": worst_sb2_db,
            "passband_ripple_le_0p05hz_db": pb_ripple2_db,
        },
        "verification_vs_scipy_real_uci322": {
            "same_kernel_engine_max_abs_err": same_kernel_real_err,
            "own_vs_scipy_decimate_fir_max_abs_err": float(np.max(np.abs(diff_own_sp))),
            "own_vs_scipy_decimate_fir_rmse": float(np.sqrt(np.mean(diff_own_sp ** 2))),
            "own_vs_scipy_decimate_fir_max_rel_err": float(
                np.max(np.abs(diff_own_sp) / np.maximum(np.abs(y_sp_ver[sl_int]), 1.0))
            ),
            "naive_unfiltered_vs_antialiased_max_abs_diff": float(np.max(np.abs(diff_own_naive))),
            "naive_unfiltered_vs_antialiased_rmse": float(np.sqrt(np.mean(diff_own_naive ** 2))),
            "aliasing_hf_band_0p15_0p5hz_power_inflation_ratio": hf_power_ratio,
            "aliasing_hf_band_inflation_db": float(10.0 * np.log10(max(hf_power_ratio, 1e-30))),
        },
    }

    # Export 1 Hz overview (strided every 10 s) & 1200 s zoom [14000, 15200] s (cf. Figure 1)
    ov_idx = np.arange(0, len(t_1hz), 10)
    _save_dat(
        DAT_DIR / "part1_uci322_1hz_overview.dat",
        ["t_h", "CO_ppm", "C2H4_ppm", "ch1", "ch2_faulty", "ch4", "ch5", "ch9"],
        [
            t_1hz[ov_idx] / 3600.0,
            co_1hz[ov_idx],
            eth_1hz[ov_idx],
            sens_1hz[ov_idx, 0],
            sens_1hz[ov_idx, 1],
            sens_1hz[ov_idx, 3],
            sens_1hz[ov_idx, 4],
            sens_1hz[ov_idx, 8],
        ],
    )
    zm = (t_1hz >= 14000.0) & (t_1hz <= 15200.0)
    _save_dat(
        DAT_DIR / "part1_uci322_zoom_1200s.dat",
        ["t_rel_s", "CO_ppm", "C2H4_ppm", "ch1", "ch4", "ch5", "ch9"],
        [
            t_1hz[zm] - 14000.0,
            co_1hz[zm],
            eth_1hz[zm],
            sens_1hz[zm, 0],
            sens_1hz[zm, 3],
            sens_1hz[zm, 4],
            sens_1hz[zm, 8],
        ],
    )

    # Free huge 100 Hz arrays now that Parts 1.1–1.3 are done
    del sensors_100, t_100, co_100, eth_100, seg_100, x_ver_100, y_own_ver, y_sp_s1, y_sp_ver, y_naive_ver
    print(
        f"      -> Redaman >=5 Hz: {worst_sb1_db:.2f} dB (@40 Hz: {atten_40hz_db:.2f} dB) | "
        f"Redaman >=0.5 Hz: {worst_sb2_db:.2f} dB | "
        f"Own vs scipy.decimate max err={metrics['part1_3_decimation_cache']['verification_vs_scipy_real_uci322']['own_vs_scipy_decimate_fir_max_abs_err']:.4f}"
    )

    # -----------------------------------------------------------------------
    # 1.4 Savitzky-Golay Differentiation vs Finite Differences (Two Window Sizes)
    # -----------------------------------------------------------------------
    print("[1.4] Membandingkan turunan Savitzky-Golay (W=11 s & W=31 s) vs beda hingga ...")
    post_mask = t_1hz >= eas_data.UCI322_WARMUP_S
    t_post = t_1hz[post_mask]
    co_post = co_1hz[post_mask]
    eth_post = eth_1hz[post_mask]
    Y_log = np.log(np.maximum(sens_1hz[post_mask][:, valid_idx], 1e-6))  # (N_post, 15)

    # Central finite difference (O(h^2)) and forward finite difference (O(h))
    dy_fwd = np.diff(Y_log, axis=0, prepend=Y_log[0:1])
    dy_cen = np.empty_like(Y_log)
    dy_cen[1:-1] = 0.5 * (Y_log[2:] - Y_log[:-2])
    dy_cen[0] = Y_log[1] - Y_log[0]
    dy_cen[-1] = Y_log[-1] - Y_log[-2]

    # Custom Savitzky-Golay derivative (polyorder=3) for two window sizes: W1=11 s, W2=31 s
    w1, w2, poly = 11, 31, 3
    dy_sg11 = dc.savgol_filter(Y_log, w1, poly, deriv=1, delta=1.0, axis=0, mode="interp")
    dy_sg31 = dc.savgol_filter(Y_log, w2, poly, deriv=1, delta=1.0, axis=0, mode="interp")

    # Verify against SciPy on the real log-conductance matrix
    dy_sg11_sp = sp_sig.savgol_filter(Y_log, w1, poly, deriv=1, delta=1.0, axis=0, mode="interp")
    dy_sg31_sp = sp_sig.savgol_filter(Y_log, w2, poly, deriv=1, delta=1.0, axis=0, mode="interp")
    sg11_err = float(np.max(np.abs(dy_sg11 - dy_sg11_sp)))
    sg31_err = float(np.max(np.abs(dy_sg31 - dy_sg31_sp)))

    # Identify quasi-steady segments (>= 80 s after any set-point step & >= 15 s before next)
    # where true dy/dt is very small, AND high-frequency derivative noise via 2nd diff / steady std
    step_idx_all = np.flatnonzero(
        (np.diff(co_post, prepend=co_post[0]) != 0.0) | (np.diff(eth_post, prepend=eth_post[0]) != 0.0)
    )
    steady_mask = np.zeros(len(t_post), dtype=bool)
    step_bounds = np.concatenate([[0], step_idx_all, [len(t_post)]])
    for a_i, b_i in zip(step_bounds[:-1], step_bounds[1:]):
        if b_i - a_i >= 95:
            steady_mask[a_i + 80 : b_i - 5] = True

    # High-frequency roughness / noise floor estimate: std of diff(dy) / sqrt(2) across whole post-warmup
    def _deriv_stats(dy_mat: np.ndarray) -> Dict[str, Any]:
        rms_steady = np.sqrt(np.mean(dy_mat[steady_mask] ** 2, axis=0))
        var_steady = np.var(dy_mat[steady_mask], axis=0)
        hf_noise = np.std(np.diff(dy_mat, axis=0), axis=0) / np.sqrt(2.0)
        p99_abs = np.percentile(np.abs(dy_mat), 99.5, axis=0)
        return {
            "mean_steady_rms": float(np.mean(rms_steady)),
            "mean_steady_var": float(np.mean(var_steady)),
            "mean_hf_noise_std": float(np.mean(hf_noise)),
            "mean_p995_peak_abs": float(np.mean(p99_abs)),
            "ch4_steady_rms": float(rms_steady[valid_ch_1based.index(4)]),
            "ch4_hf_noise_std": float(hf_noise[valid_ch_1based.index(4)]),
            "ch5_steady_rms": float(rms_steady[valid_ch_1based.index(5)]),
            "ch5_hf_noise_std": float(hf_noise[valid_ch_1based.index(5)]),
        }

    st_fwd = _deriv_stats(dy_fwd)
    st_cen = _deriv_stats(dy_cen)
    st_sg11 = _deriv_stats(dy_sg11)
    st_sg31 = _deriv_stats(dy_sg31)

    metrics["part1_4_savgol_derivative"] = {
        "polyorder": poly,
        "window_1_s": w1,
        "window_2_s": w2,
        "n_steady_points": int(np.sum(steady_mask)),
        "savgol_w11_vs_scipy_max_abs_err": sg11_err,
        "savgol_w31_vs_scipy_max_abs_err": sg31_err,
        "forward_diff": st_fwd,
        "central_diff": st_cen,
        "savgol_w11": st_sg11,
        "savgol_w31": st_sg31,
        "hf_noise_reduction_ratio_w11_vs_central": float(
            st_cen["mean_hf_noise_std"] / max(st_sg11["mean_hf_noise_std"], 1e-30)
        ),
        "hf_noise_reduction_ratio_w31_vs_central": float(
            st_cen["mean_hf_noise_std"] / max(st_sg31["mean_hf_noise_std"], 1e-30)
        ),
        "steady_rms_reduction_ratio_w11_vs_central": float(
            st_cen["mean_steady_rms"] / max(st_sg11["mean_steady_rms"], 1e-30)
        ),
        "steady_rms_reduction_ratio_w31_vs_central": float(
            st_cen["mean_steady_rms"] / max(st_sg31["mean_steady_rms"], 1e-30)
        ),
    }

    # Export 600 s derivative comparison snippet [14000, 14600] s on ch4 (index in valid_idx)
    c4 = valid_ch_1based.index(4)
    dm = (t_post >= 14000.0) & (t_post <= 14600.0)
    _save_dat(
        DAT_DIR / "part1_savgol_deriv.dat",
        ["t_rel_s", "y_log_ch4", "dy_central", "dy_sg11", "dy_sg31"],
        [t_post[dm] - 14000.0, Y_log[dm, c4], dy_cen[dm, c4], dy_sg11[dm, c4], dy_sg31[dm, c4]],
    )
    print(
        f"      -> SG vs SciPy max err: W=11 -> {sg11_err:.2e}, W=31 -> {sg31_err:.2e} | "
        f"Reduksi derau HF vs central diff: W=11={metrics['part1_4_savgol_derivative']['hf_noise_reduction_ratio_w11_vs_central']:.1f}x, "
        f"W=31={metrics['part1_4_savgol_derivative']['hf_noise_reduction_ratio_w31_vs_central']:.1f}x"
    )

    # -----------------------------------------------------------------------
    # 1.5 Step Response Fitting (>= 75 s isolated transitions) & Cross-Correlation Lag
    # -----------------------------------------------------------------------
    print("[1.5] Deteksi transisi set point terisolasi (>=75 s), fitting orde-1 + tunda & korelasi silang ...")
    n_total_steps = int(len(step_idx_all))
    # Build isolated transitions: [k_start, k_next) with duration >= 75 s
    isolated: List[Tuple[int, int]] = []
    for idx_pos, k0 in enumerate(step_idx_all):
        k1 = int(step_idx_all[idx_pos + 1]) if (idx_pos + 1 < len(step_idx_all)) else len(t_post)
        dur = k1 - int(k0)
        if dur >= 75:
            isolated.append((int(k0), int(k1)))

    # Fit each sensor on all isolated transitions (t >= 1200 s) AND also record train-only [1200, 24000) subset
    td_grid = np.arange(0.0, 36.0, 1.0, dtype=np.float64)
    tau_grid = np.geomspace(2.0, 260.0, 48, dtype=np.float64)

    sensor_table: List[Dict[str, Any]] = []
    best_rise_example = None
    best_fall_example = None

    # Precompute cross-correlation lags on train range [1200, 24000) s (zero test leakage!)
    tr_mask_post = t_post < eas_data.UCI322_TRAIN_END_S
    co_tr = co_post[tr_mask_post]
    eth_tr = eth_post[tr_mask_post]
    dco_tr = np.diff(co_tr, prepend=co_tr[0])
    deth_tr = np.diff(eth_tr, prepend=eth_tr[0])

    for j, ch1 in enumerate(valid_ch_1based):
        tau_up_list: List[float] = []
        tau_dn_list: List[float] = []
        td_list: List[float] = []
        r2_list: List[float] = []
        tau_up_train: List[float] = []
        tau_dn_train: List[float] = []

        for k0, k1 in isolated:
            # Cap fitting horizon at 120 s so all transitions have comparable leverage
            k_end = min(k1, k0 + 120)
            y_seg = Y_log[k0:k_end, j]
            if float(np.max(y_seg) - np.min(y_seg)) < 0.05:
                continue
            fit = _fit_first_order_delay_step(y_seg, dt=1.0, td_grid_coarse=td_grid, tau_grid_coarse=tau_grid)
            if fit["r2"] >= 0.85 and abs(fit["A"]) >= 0.05 and (2.2 <= fit["tau"] <= 250.0) and (0.5 <= fit["td"] <= 34.0):
                td_list.append(fit["td"])
                r2_list.append(fit["r2"])
                is_train = t_post[k0] < eas_data.UCI322_TRAIN_END_S
                if fit["A"] > 0.0:
                    tau_up_list.append(fit["tau"])
                    if is_train:
                        tau_up_train.append(fit["tau"])
                    # Capture one crisp rising example on ch4 or ch5 with long hold & high R^2
                    if ch1 == 4 and (k1 - k0) >= 95 and fit["A"] > 0.25:
                        if best_rise_example is None or fit["r2"] > best_rise_example["fit"]["r2"]:
                            best_rise_example = {
                                "ch": ch1,
                                "k0": k0,
                                "k_end": min(k1, k0 + 110),
                                "t_abs_start": float(t_post[k0]),
                                "fit": fit,
                                "y_seg": Y_log[k0 : min(k1, k0 + 110), j].copy(),
                                "co_seg": co_post[k0 : min(k1, k0 + 110)].copy(),
                                "eth_seg": eth_post[k0 : min(k1, k0 + 110)].copy(),
                            }
                else:
                    tau_dn_list.append(fit["tau"])
                    if is_train:
                        tau_dn_train.append(fit["tau"])
                    if ch1 == 4 and (k1 - k0) >= 95 and fit["A"] < -0.25:
                        if best_fall_example is None or fit["r2"] > best_fall_example["fit"]["r2"]:
                            best_fall_example = {
                                "ch": ch1,
                                "k0": k0,
                                "k_end": min(k1, k0 + 110),
                                "t_abs_start": float(t_post[k0]),
                                "fit": fit,
                                "y_seg": Y_log[k0 : min(k1, k0 + 110), j].copy(),
                                "co_seg": co_post[k0 : min(k1, k0 + 110)].copy(),
                                "eth_seg": eth_post[k0 : min(k1, k0 + 110)].copy(),
                            }

        # Cross-correlation lag between set point & log-conductance (and step diff vs dy_sg11)
        y_tr = Y_log[tr_mask_post, j]
        dy_tr = dy_sg11[tr_mask_post, j]
        xc_co = dc.estimate_lag_xcorr(co_tr, y_tr, fs=1.0, max_lag_s=120.0)
        xc_eth = dc.estimate_lag_xcorr(eth_tr, y_tr, fs=1.0, max_lag_s=120.0)
        # Pick dominant gas by higher positive peak correlation
        if xc_co["peak_corr"] >= xc_eth["peak_corr"]:
            dom_gas = "CO"
            lag_level_s = xc_co["lag_s"]
            peak_corr_level = xc_co["peak_corr"]
            xc_diff = dc.estimate_lag_xcorr(dco_tr, dy_tr, fs=1.0, max_lag_s=80.0)
        else:
            dom_gas = "C2H4"
            lag_level_s = xc_eth["lag_s"]
            peak_corr_level = xc_eth["peak_corr"]
            xc_diff = dc.estimate_lag_xcorr(deth_tr, dy_tr, fs=1.0, max_lag_s=80.0)

        sensor_table.append(
            {
                "channel": ch1,
                "n_up_fits": len(tau_up_list),
                "n_down_fits": len(tau_dn_list),
                "tau_up_median_s": float(np.median(tau_up_list)) if tau_up_list else None,
                "tau_up_iqr_s": float(np.percentile(tau_up_list, 75) - np.percentile(tau_up_list, 25)) if tau_up_list else None,
                "tau_down_median_s": float(np.median(tau_dn_list)) if tau_dn_list else None,
                "tau_down_iqr_s": float(np.percentile(tau_dn_list, 75) - np.percentile(tau_dn_list, 25)) if tau_dn_list else None,
                "tau_up_train_median_s": float(np.median(tau_up_train)) if tau_up_train else None,
                "tau_down_train_median_s": float(np.median(tau_dn_train)) if tau_dn_train else None,
                "td_step_median_s": float(np.median(td_list)) if td_list else None,
                "fit_r2_median": float(np.median(r2_list)) if r2_list else None,
                "dominant_gas": dom_gas,
                "xcorr_lag_level_s": float(lag_level_s),
                "xcorr_peak_corr_level": float(peak_corr_level),
                "xcorr_lag_deriv_s": float(xc_diff["lag_s"]),
                "xcorr_peak_corr_deriv": float(xc_diff["peak_corr"]),
                "xcorr_co_lag_s": float(xc_co["lag_s"]),
                "xcorr_co_corr": float(xc_co["peak_corr"]),
                "xcorr_eth_lag_s": float(xc_eth["lag_s"]),
                "xcorr_eth_corr": float(xc_eth["peak_corr"]),
            }
        )

    med_td_all = float(np.median([r["td_step_median_s"] for r in sensor_table if r["td_step_median_s"] is not None]))
    med_xcorr_level = float(np.median([r["xcorr_lag_level_s"] for r in sensor_table]))
    med_xcorr_deriv = float(np.median([r["xcorr_lag_deriv_s"] for r in sensor_table]))

    metrics["part1_5_step_response"] = {
        "n_total_setpoint_changes_post1200": n_total_steps,
        "n_isolated_ge_75s": len(isolated),
        "tau_c_theory_s": 12.0,
        "median_td_step_across_sensors_s": med_td_all,
        "median_xcorr_lag_level_across_sensors_s": med_xcorr_level,
        "median_xcorr_lag_deriv_across_sensors_s": med_xcorr_deriv,
        "per_sensor": sensor_table,
    }

    # Export step response examples (rising & falling) for mandatory figure
    if best_rise_example is not None:
        t_rel = np.arange(len(best_rise_example["y_seg"]), dtype=np.float64)
        y_hat = _eval_first_order_delay_model(t_rel, best_rise_example["fit"])
        _save_dat(
            DAT_DIR / "part1_step_rise_example.dat",
            ["t_rel_s", "y_meas", "y_model", "CO_ppm", "C2H4_ppm"],
            [t_rel, best_rise_example["y_seg"], y_hat, best_rise_example["co_seg"], best_rise_example["eth_seg"]],
        )
        metrics["part1_5_step_response"]["rise_example"] = {
            "channel": best_rise_example["ch"],
            "t_abs_start_s": best_rise_example["t_abs_start"],
            **best_rise_example["fit"],
        }
    if best_fall_example is not None:
        t_rel = np.arange(len(best_fall_example["y_seg"]), dtype=np.float64)
        y_hat = _eval_first_order_delay_model(t_rel, best_fall_example["fit"])
        _save_dat(
            DAT_DIR / "part1_step_fall_example.dat",
            ["t_rel_s", "y_meas", "y_model", "CO_ppm", "C2H4_ppm"],
            [t_rel, best_fall_example["y_seg"], y_hat, best_fall_example["co_seg"], best_fall_example["eth_seg"]],
        )
        metrics["part1_5_step_response"]["fall_example"] = {
            "channel": best_fall_example["ch"],
            "t_abs_start_s": best_fall_example["t_abs_start"],
            **best_fall_example["fit"],
        }

    print(
        f"      -> Total perubahan set point={n_total_steps}, terisolasi (>=75 s)={len(isolated)} | "
        f"Median t_d(step)={med_td_all:.2f} s, xcorr(level)={med_xcorr_level:.1f} s, "
        f"xcorr(deriv)={med_xcorr_deriv:.1f} s (tau_c=12.0 s)"
    )

    # -----------------------------------------------------------------------
    # 1.6 UCI 308: DFT Spectrum (fb & harmonics), Butterworth 3rd-order LP/HP,
    #     and 13-cycle Alf / Ahf Reconstruction vs features.csv
    # -----------------------------------------------------------------------
    print("[1.6] Analisis UCI 308 (eth-1): DFT spektrum, Butterworth orde 3 fasa nol & rekonstruksi Alf/Ahf ...")
    d308 = eas_data.load_uci308(load_raw=True)
    meta308 = d308["meta"]
    feat308 = d308["features"]
    fs308 = float(d308["fs"])
    t308 = d308["t"]

    # Pick first eth-1 sample (sample=3, exp=102, 1.0 %vol ethanol — cf. PDF Figure 4)
    i_eth = int(meta308.index[meta308["lab"] == "eth-1"][0])
    row_meta = meta308.iloc[i_eth]
    row_feat = feat308.iloc[i_eth]
    Y_raw = d308["X"][i_eth].T  # (7500, 16)

    # Median filter (k=5) to suppress measurement spikes per Section 3.2
    Y_med = dc.median_filter_1d(Y_raw, kernel_size=5, pad_mode="edge", axis=0)

    # (a) DFT on exposure window [40, 170] s (N=3250, linearly detrended, periodic Hann)
    k_w0, k_w1 = int(40.0 * fs308), int(170.0 * fs308)
    seg_exp = Y_med[k_w0:k_w1, :].T  # (16, 3250)
    sp_native = dc.dft_spectrum(seg_exp, fs=fs308, window="hann", detrend="linear", nfft=None, one_sided=True)
    sp_zp = dc.dft_spectrum(seg_exp, fs=fs308, window="hann", detrend="linear", nfft=16384, one_sided=True)

    f_nat = sp_native["freqs"]
    mag_nat_norm = sp_native["mag"] / np.maximum(np.max(sp_native["mag"], axis=-1, keepdims=True), 1e-30)
    mean_mag_nat = np.mean(mag_nat_norm, axis=0)

    f_zp = sp_zp["freqs"]
    mag_zp_norm = sp_zp["mag"] / np.maximum(np.max(sp_zp["mag"], axis=-1, keepdims=True), 1e-30)
    mean_mag_zp = np.mean(mag_zp_norm, axis=0)

    # Identify fundamental fb and harmonics 2*fb, 3*fb (both native DFT bin & zero-padded DTFT peak)
    def _find_peak_in_band(f_arr: np.ndarray, m_arr: np.ndarray, lo: float, hi: float) -> Tuple[float, float]:
        bm = (f_arr >= lo) & (f_arr <= hi)
        idx = int(np.argmax(m_arr[bm]))
        return float(f_arr[bm][idx]), float(m_arr[bm][idx])

    fb_nat, fb_nat_mag = _find_peak_in_band(f_nat, mean_mag_nat, 0.05, 0.11)
    h2_nat, h2_nat_mag = _find_peak_in_band(f_nat, mean_mag_nat, 0.12, 0.19)
    h3_nat, h3_nat_mag = _find_peak_in_band(f_nat, mean_mag_nat, 0.19, 0.27)

    fb_zp, fb_zp_mag = _find_peak_in_band(f_zp, mean_mag_zp, 0.05, 0.11)
    h2_zp, h2_zp_mag = _find_peak_in_band(f_zp, mean_mag_zp, 0.12, 0.19)
    h3_zp, h3_zp_mag = _find_peak_in_band(f_zp, mean_mag_zp, 0.19, 0.27)

    # Export UCI 308 spectrum .dat (0..0.60 Hz, native + zero-padded) for mandatory figure
    m_plot = f_nat <= 0.62
    _save_dat(
        DAT_DIR / "part1_uci308_spectrum.dat",
        ["f_hz", "mean_norm_mag", "s1_norm_mag", "s4_norm_mag", "s8_norm_mag"],
        [f_nat[m_plot], mean_mag_nat[m_plot], mag_nat_norm[0, m_plot], mag_nat_norm[3, m_plot], mag_nat_norm[7, m_plot]],
    )
    m_zp_plot = f_zp <= 0.62
    _save_dat(
        DAT_DIR / "part1_uci308_spectrum_zp.dat",
        ["f_hz", "mean_norm_mag_zp"],
        [f_zp[m_zp_plot], mean_mag_zp[m_zp_plot]],
    )

    # (b) Custom 3rd-order Butterworth LP (0.01 Hz) & HP (0.07 Hz) with zero-phase filtfilt
    b_lp, a_lp = dc.butterworth_design(3, 0.01, fs=fs308, btype="low")
    b_hp, a_hp = dc.butterworth_design(3, 0.07, fs=fs308, btype="high")

    Y_lp_pad = dc.filtfilt_zero_phase(b_lp, a_lp, Y_med, method="pad")
    Y_hp_pad = dc.filtfilt_zero_phase(b_hp, a_hp, Y_med, method="pad")
    Y_lp_gust = dc.filtfilt_zero_phase(b_lp, a_lp, Y_med, method="gust")
    Y_hp_gust = dc.filtfilt_zero_phase(b_hp, a_hp, Y_med, method="gust")

    # Verify against SciPy filtfilt on this exact real UCI 308 sample
    b_lp_sp, a_lp_sp = sp_sig.butter(3, 0.01, btype="low", fs=fs308)
    b_hp_sp, a_hp_sp = sp_sig.butter(3, 0.07, btype="high", fs=fs308)
    Y_lp_pad_sp = sp_sig.filtfilt(b_lp_sp, a_lp_sp, Y_med, axis=0, method="pad")
    Y_hp_pad_sp = sp_sig.filtfilt(b_hp_sp, a_hp_sp, Y_med, axis=0, method="pad")
    Y_lp_gust_sp = sp_sig.filtfilt(b_lp_sp, a_lp_sp, Y_med, axis=0, method="gust")
    Y_hp_gust_sp = sp_sig.filtfilt(b_hp_sp, a_hp_sp, Y_med, axis=0, method="gust")

    # (c) Reconstruct 13 respiration-cycle features Alf and Ahf & compare vs features.csv
    alf_csv = np.array([[float(row_feat[f"S{s}_r{r}_Alf"]) for r in range(1, 14)] for s in range(1, 17)])
    ahf_csv = np.array([[float(row_feat[f"S{s}_r{r}_Ahf"]) for r in range(1, 14)] for s in range(1, 17)])
    smax_csv = np.array([float(row_feat[f"S{s}_max"]) for s in range(1, 17)])

    Tb_est = 1.0 / fb_zp  # breathing period from estimated fundamental (~13.2 s)
    alf_rec = np.zeros((16, 13), dtype=np.float64)
    ahf_rec_max = np.zeros((16, 13), dtype=np.float64)
    ahf_rec_p2p = np.zeros((16, 13), dtype=np.float64)

    # Align cycles to exposure onset: Alf sampled at cycle start t_r = r * Tb_est,
    # Ahf extracted from HP oscillation amplitude over cycle window [r*Tb_est + 4s, (r+1)*Tb_est + 4s]
    # (accounting for transport/chamber onset of first puff ~4-10 s into cycle 1)
    for r in range(13):
        k_start = int(round(r * Tb_est * fs308))
        alf_rec[:, r] = Y_lp_pad[k_start, :]
        k_hp0 = int(round((4.0 + r * Tb_est) * fs308))
        k_hp1 = int(round((4.0 + (r + 1) * Tb_est) * fs308))
        seg_hp = Y_hp_pad[k_hp0:k_hp1, :]
        ahf_rec_max[:, r] = np.max(seg_hp, axis=0)
        ahf_rec_p2p[:, r] = np.max(seg_hp, axis=0) - np.min(seg_hp, axis=0)

    # Gain-compensated Ahf: double-pass 3rd-order Butterworth HP (fc=0.07 Hz) has
    # |H_HP(fb)|^2 = 1 / (1 + (0.07 / fb)^6) attenuation near fb ~ 0.075 Hz
    hp_gain_fb = 1.0 / (1.0 + (0.07 / fb_zp) ** 6)
    ahf_rec_comp = ahf_rec_max / hp_gain_fb

    def _corr_rmse(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
        r = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
        rmse = float(np.sqrt(np.mean((a - b) ** 2)))
        mae = float(np.mean(np.abs(a - b)))
        return {"pearson_r": r, "rmse": rmse, "mae": mae}

    per_sensor_r_alf = [float(np.corrcoef(alf_rec[s], alf_csv[s])[0, 1]) for s in range(16)]
    per_sensor_r_ahf = [float(np.corrcoef(ahf_rec_max[s], ahf_csv[s])[0, 1]) for s in range(16)]

    # Export UCI 308 timeseries (strided every 5 samples = 5 Hz for clean plot) + Alf/Ahf table
    t_sub = slice(0, 7500, 5)
    _save_dat(
        DAT_DIR / "part1_uci308_timeseries.dat",
        ["t_s", "s1_raw", "s4_raw", "s8_raw", "s4_lp", "s4_hp"],
        [t308[t_sub], Y_med[t_sub, 0], Y_med[t_sub, 3], Y_med[t_sub, 7], Y_lp_pad[t_sub, 3], Y_hp_pad[t_sub, 3]],
    )
    _save_dat(
        DAT_DIR / "part1_uci308_alf_ahf.dat",
        ["cycle", "s1_alf_csv", "s1_alf_rec", "s4_alf_csv", "s4_alf_rec", "s4_ahf_csv", "s4_ahf_rec_max", "s4_ahf_rec_comp"],
        [
            np.arange(1, 14, dtype=float),
            alf_csv[0],
            alf_rec[0],
            alf_csv[3],
            alf_rec[3],
            ahf_csv[3],
            ahf_rec_max[3],
            ahf_rec_comp[3],
        ],
    )

    metrics["part1_6_uci308"] = {
        "sample_info": {
            "row_index": i_eth,
            "sample_id": int(row_meta["sample"]),
            "exp_id": int(row_meta["exp"]),
            "label": str(row_meta["lab"]),
            "batch": str(row_meta["batch"]),
            "eth_conc_vol_pct": float(row_meta["eth_conc"]),
            "ace_conc_vol_pct": float(row_meta["ace_conc"]),
        },
        "dft_spectrum": {
            "window_s": [40.0, 170.0],
            "n_samples": int(k_w1 - k_w0),
            "fs_hz": fs308,
            "window": "hann",
            "detrend": "linear",
            "df_native_hz": sp_native["df_hz"],
            "enbw_hz": sp_native["enbw_bins"] * sp_native["df_hz"],
            "nfft_zero_padded": 16384,
            "df_zp_hz": sp_zp["df_hz"],
            "fb_native_hz": fb_nat,
            "harmonics_native_hz": [fb_nat, h2_nat, h3_nat],
            "harmonics_native_mag": [fb_nat_mag, h2_nat_mag, h3_nat_mag],
            "fb_zp_hz": fb_zp,
            "harmonics_zp_hz": [fb_zp, h2_zp, h3_zp],
            "harmonics_zp_mag": [fb_zp_mag, h2_zp_mag, h3_zp_mag],
            "estimated_period_Tb_s": Tb_est,
        },
        "butterworth_filtfilt_vs_scipy_real": {
            "lp_0p01hz_pad_max_abs_err": float(np.max(np.abs(Y_lp_pad - Y_lp_pad_sp))),
            "hp_0p07hz_pad_max_abs_err": float(np.max(np.abs(Y_hp_pad - Y_hp_pad_sp))),
            "lp_0p01hz_gust_max_abs_err": float(np.max(np.abs(Y_lp_gust - Y_lp_gust_sp))),
            "hp_0p07hz_gust_max_abs_err": float(np.max(np.abs(Y_hp_gust - Y_hp_gust_sp))),
        },
        "feature_reconstruction_vs_csv": {
            "smax_vs_lp_max_rmse": float(np.sqrt(np.mean((Y_lp_pad.max(axis=0) - smax_csv) ** 2))),
            "smax_vs_lp_max_pearson_r": float(np.corrcoef(Y_lp_pad.max(axis=0), smax_csv)[0, 1]),
            "alf_16x13": _corr_rmse(alf_rec, alf_csv),
            "ahf_16x13_raw_max": _corr_rmse(ahf_rec_max, ahf_csv),
            "ahf_16x13_p2p": _corr_rmse(ahf_rec_p2p, ahf_csv),
            "hp_filtfilt_gain_at_fb": float(hp_gain_fb),
            "ahf_16x13_gain_compensated": _corr_rmse(ahf_rec_comp, ahf_csv),
            "alf_median_sensor_r": float(np.median(per_sensor_r_alf)),
            "ahf_median_sensor_r": float(np.median(per_sensor_r_ahf)),
        },
    }

    elapsed = time.perf_counter() - t_start_all
    metrics["runtime_seconds"] = float(elapsed)

    out_json = RESULTS_DIR / "part1_metrics.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print(f"\n[SELESAI] Bagian 1 selesai dalam {elapsed:.1f} s.")
    print(f"          Metrics JSON : {out_json}")
    print(f"          Cache 1 Hz   : {cache['cache_path']}")
    print(f"          UCI 308 fb   : native={fb_nat:.5f} Hz, zp={fb_zp:.5f} Hz (harmonik: {h2_zp:.4f}, {h3_zp:.4f} Hz)")
    print(
        f"          UCI 308 Alf  : r={metrics['part1_6_uci308']['feature_reconstruction_vs_csv']['alf_16x13']['pearson_r']:.5f}, "
        f"RMSE={metrics['part1_6_uci308']['feature_reconstruction_vs_csv']['alf_16x13']['rmse']:.5f}"
    )
    print(
        f"          UCI 308 Ahf  : r(max)={metrics['part1_6_uci308']['feature_reconstruction_vs_csv']['ahf_16x13_raw_max']['pearson_r']:.5f}, "
        f"RMSE(raw)={metrics['part1_6_uci308']['feature_reconstruction_vs_csv']['ahf_16x13_raw_max']['rmse']:.5f}, "
        f"RMSE(comp)={metrics['part1_6_uci308']['feature_reconstruction_vs_csv']['ahf_16x13_gain_compensated']['rmse']:.5f}"
    )
    return metrics


if __name__ == "__main__":
    run_part1()
