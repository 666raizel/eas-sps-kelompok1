"""
eas_data.py — Data loading, uniform-grid interpolation, 1 Hz caching, and audit
for the three UCI gas sensor array datasets (UCI 322, UCI 308, UCI 270).

Starter-kit compatible interface:
  - get_data_dir()
  - load_uci322(mixture="ethylene_CO", data_dir=None)
  - interpolate_uniform(t, *arrays, fs=100.0, ...)
  - cache_322(mixture="ethylene_CO", data_dir=None, cache_dir=None, decimate_fn=None, force=False)
  - load_uci308(data_dir=None, load_raw=True)
  - load_uci270(data_dir=None)
  - Running `python eas_data.py` verifies all Table 1 numbers and data quality findings.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Global constants & project conventions
# ---------------------------------------------------------------------------
SEED: int = 2026
SEEDS_PART3: Tuple[int, int, int] = (2026, 2027, 2028)

UCI322_FS_RAW: float = 100.0
UCI322_FS_CACHE: float = 1.0
UCI322_WARMUP_S: float = 1200.0
UCI322_TRAIN_END_S: float = 24000.0
UCI322_VAL_FRAC: float = 0.20  # Last 20% of [1200, 24000) -> [19440, 24000) s

# 0-based channel index of explicitly faulty sensor in ethylene_CO (1-based: ch2)
UCI322_FAULTY_CHANNELS: Dict[str, List[int]] = {
    "ethylene_CO": [1],
    "ethylene_methane": [],
}

UCI308_FS_RAW: float = 25.0
UCI308_N_POINTS: int = 7500
UCI308_DURATION_S: float = 300.0

# Mapping per specification Section 3.3 (matches Vergara et al. 2012 [5]):
# 1=Ethanol, 2=Ethylene, 3=Ammonia, 4=Acetaldehyde, 5=Acetone, 6=Toluene
UCI270_GAS_NAMES: Dict[int, str] = {
    1: "Ethanol",
    2: "Ethylene",
    3: "Ammonia",
    4: "Acetaldehyde",
    5: "Acetone",
    6: "Toluene",
}

UCI270_FEATURE_NAMES_PER_SENSOR: Tuple[str, ...] = (
    "dR",
    "norm_dR",
    "EMA_rise_0.001",
    "EMA_rise_0.01",
    "EMA_rise_0.1",
    "EMA_fall_0.001",
    "EMA_fall_0.01",
    "EMA_fall_0.1",
)


# ---------------------------------------------------------------------------
# Path utilities
# ---------------------------------------------------------------------------
def get_data_dir(data_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolve root data directory (argument > EAS_DATA env var > ./data)."""
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("EAS_DATA")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parent / "data"


def get_cache_dir(
    cache_dir: Optional[Union[str, Path]] = None,
    data_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve cache directory (default: <data_dir>/cache)."""
    if cache_dir is not None:
        p = Path(cache_dir)
    else:
        p = get_data_dir(data_dir) / "cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def conductance_to_resistance_kohm(conductance: np.ndarray) -> np.ndarray:
    """Convert UCI 322 conductance reading S_i to resistance in kOhm (40000 / S_i)."""
    g = np.asarray(conductance, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(g > 0.0, 40000.0 / g, np.nan)
    return r


# ---------------------------------------------------------------------------
# UCI 322 — Gas Sensor Array Under Dynamic Gas Mixtures
# ---------------------------------------------------------------------------
def _normalize_mixture_name(mixture: str) -> str:
    key = mixture.strip().lower().replace("-", "_")
    if key in {"ethylene_co", "co", "etilena_co"}:
        return "ethylene_CO"
    if key in {"ethylene_methane", "ethylene_ch4", "methane", "ch4", "etilena_ch4"}:
        return "ethylene_methane"
    raise ValueError(
        f"Unknown UCI 322 mixture {mixture!r}. Expected 'ethylene_CO' or 'ethylene_methane'."
    )


def load_uci322(
    mixture: str = "ethylene_CO",
    data_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load raw UCI 322 text file (ethylene_CO.txt or ethylene_methane.txt).

    Returns a dictionary containing:
      - t: (N,) float64 timestamps in seconds
      - gas_x: (N,) float64 CO or Methane set-point concentration (ppm)
      - gas_x_name: 'CO' or 'Methane'
      - ethylene: (N,) float64 Ethylene set-point concentration (ppm)
      - sensors: (N, 16) float64 conductance readings (ch1..ch16)
      - mixture, filepath, header, fs_nominal, n_rows, duration_s, faulty_channels
    """
    mix = _normalize_mixture_name(mixture)
    base = get_data_dir(data_dir) / "uci322"
    fpath = base / f"{mix}.txt"
    if not fpath.is_file():
        raise FileNotFoundError(f"UCI 322 file not found: {fpath}")

    with fpath.open("r", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().strip()

    # Fast C-engine whitespace-separated parser (~640 MB text -> ~5-8 s)
    df = pd.read_csv(
        fpath,
        sep=r"\s+",
        skiprows=1,
        header=None,
        dtype=np.float64,
        engine="c",
    )
    arr = df.to_numpy(dtype=np.float64, copy=False)
    if arr.shape[1] != 19:
        raise ValueError(f"Expected 19 columns in {fpath.name}, got {arr.shape[1]}")

    t = np.ascontiguousarray(arr[:, 0])
    gas_x = np.ascontiguousarray(arr[:, 1])
    ethylene = np.ascontiguousarray(arr[:, 2])
    sensors = np.ascontiguousarray(arr[:, 3:19])

    return {
        "mixture": mix,
        "filepath": str(fpath),
        "header": header,
        "t": t,
        "gas_x": gas_x,
        "gas_x_name": "CO" if mix == "ethylene_CO" else "Methane",
        "ethylene": ethylene,
        "sensors": sensors,
        "fs_nominal": UCI322_FS_RAW,
        "n_rows": int(arr.shape[0]),
        "duration_s": float(t[-1] - t[0]),
        "faulty_channels": list(UCI322_FAULTY_CHANNELS[mix]),
    }


def interpolate_uniform(
    t: np.ndarray,
    *arrays: np.ndarray,
    fs: float = 100.0,
    t_start: Optional[float] = None,
    t_end: Optional[float] = None,
    method: str = "linear",
    return_stats: bool = False,
) -> Union[Tuple[np.ndarray, ...], Tuple[Tuple[np.ndarray, ...], Dict[str, Any]]]:
    """Interpolate non-uniform / jittered time series onto a uniform grid of rate `fs`.

    Duplicate timestamps (dt == 0) are collapsed cleanly before interpolation:
      - method='linear': average duplicate samples, then piecewise-linear interpolation.
      - method='zoh'   : keep last sample at duplicate timestamp, then zero-order hold
                         (recommended for piecewise-constant set-point signals).

    Parameters
    ----------
    t : (N,) array
        Original timestamps in seconds (assumed monotonically non-decreasing; sorted if not).
    *arrays : one or more (N,) or (N, C) arrays
        Data arrays sharing axis 0 with `t`.
    fs : float
        Target sampling frequency in Hz (default 100.0).
    t_start, t_end : float, optional
        Start/end time of uniform grid (defaults: t[0] and t[-1]).
    method : {'linear', 'zoh'}
        Interpolation mode.
    return_stats : bool
        If True, returns ((t_uni, *out_arrays), stats_dict).
    """
    t_arr = np.asarray(t, dtype=np.float64)
    if t_arr.ndim != 1:
        raise ValueError("t must be a 1D array")
    n = t_arr.shape[0]
    for idx, a in enumerate(arrays):
        if a.shape[0] != n:
            raise ValueError(f"Array #{idx} length {a.shape[0]} != len(t) {n}")

    # Check monotonicity and sort if strictly needed
    dt_raw = np.diff(t_arr)
    n_non_mono = int(np.sum(dt_raw < 0.0))
    if n_non_mono > 0:
        order = np.argsort(t_arr, kind="mergesort")
        t_arr = t_arr[order]
        arrays = tuple(np.asarray(a, dtype=np.float64)[order] for a in arrays)
        dt_raw = np.diff(t_arr)
    else:
        arrays = tuple(np.asarray(a, dtype=np.float64) for a in arrays)

    # Quantize dt to 1e-4 s to classify nominal 100 Hz jitter cleanly
    dt_q = np.round(dt_raw, 4)
    n_dup = int(np.sum(dt_q == 0.0))
    n_nom = int(np.sum(dt_q == round(1.0 / fs, 4)))
    n_skip = int(np.sum(dt_q == round(2.0 / fs, 4)))
    n_other = int(len(dt_q) - n_dup - n_nom - n_skip)

    # Collapse exact duplicate timestamps in O(N)
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = t_arr[1:] != t_arr[:-1]
    group_starts = np.flatnonzero(is_new)
    t_unique = t_arr[group_starts]
    has_dups = group_starts.shape[0] < n

    if has_dups:
        group_counts = np.diff(np.append(group_starts, n))
        group_ends = np.append(group_starts[1:] - 1, n - 1)

    t0 = float(t_unique[0]) if t_start is None else float(t_start)
    t1 = float(t_unique[-1]) if t_end is None else float(t_end)
    dt_target = 1.0 / float(fs)
    n_uni = int(np.floor((t1 - t0) * fs + 1e-9)) + 1
    t_uni = t0 + np.arange(n_uni, dtype=np.float64) * dt_target
    # Clip minor floating-point overshoot at final endpoint
    t_uni = np.minimum(t_uni, t_unique[-1])

    out_arrays: List[np.ndarray] = []
    if method == "zoh":
        zoh_idx = np.searchsorted(t_unique, t_uni, side="right") - 1
        zoh_idx = np.clip(zoh_idx, 0, t_unique.shape[0] - 1)
        for a in arrays:
            a_u = a[group_ends] if has_dups else a
            out_arrays.append(np.ascontiguousarray(a_u[zoh_idx]))
    elif method == "linear":
        for a in arrays:
            if a.ndim == 1:
                if has_dups:
                    a_u = np.add.reduceat(a, group_starts) / group_counts
                else:
                    a_u = a
                out_arrays.append(np.interp(t_uni, t_unique, a_u))
            elif a.ndim == 2:
                n_cols = a.shape[1]
                res = np.empty((n_uni, n_cols), dtype=np.float64)
                for c in range(n_cols):
                    col = a[:, c]
                    if has_dups:
                        col_u = np.add.reduceat(col, group_starts) / group_counts
                    else:
                        col_u = col
                    res[:, c] = np.interp(t_uni, t_unique, col_u)
                out_arrays.append(res)
            else:
                raise ValueError(f"Only 1D or 2D arrays supported, got ndim={a.ndim}")
    else:
        raise ValueError(f"Unsupported interpolation method {method!r}; use 'linear' or 'zoh'.")

    result = (t_uni, *out_arrays)
    if not return_stats:
        return result

    stats = {
        "n_raw": int(n),
        "n_unique_t": int(t_unique.shape[0]),
        "n_uniform": int(n_uni),
        "n_non_monotonic": n_non_mono,
        "dt_zero_duplicates": n_dup,
        "dt_nominal": n_nom,
        "dt_double_skipped": n_skip,
        "dt_other": n_other,
        "t_start": t0,
        "t_end": float(t_uni[-1]),
        "fs": float(fs),
    }
    return result, stats


def cache_322(
    mixture: str = "ethylene_CO",
    data_dir: Optional[Union[str, Path]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    decimate_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Build or load the anti-aliased 1 Hz cache for UCI 322.

    Sensor channels are interpolated to a uniform 100 Hz grid and decimated in
    two anti-aliased FIR stages (100 -> 10 -> 1 Hz) using our own implementation
    in `src.dsp_core` (or a caller-supplied `decimate_fn`). Set-point channels
    (gas_x, ethylene) are sampled cleanly via zero-order hold at exact 1 Hz
    timestamps so step transitions are not smeared before physical modeling.
    """
    mix = _normalize_mixture_name(mixture)
    cdir = get_cache_dir(cache_dir=cache_dir, data_dir=data_dir)
    cpath = cdir / f"uci322_{mix}_1hz.npz"

    if cpath.is_file() and not force:
        npz = np.load(cpath, allow_pickle=False)
        return {
            "mixture": mix,
            "cache_path": str(cpath),
            "t": npz["t"],
            "gas_x": npz["gas_x"],
            "gas_x_name": "CO" if mix == "ethylene_CO" else "Methane",
            "ethylene": npz["ethylene"],
            "sensors": npz["sensors"],
            "fs": float(npz["fs"]),
            "faulty_channels": npz["faulty_channels"].tolist(),
            "valid_channels": npz["valid_channels"].tolist(),
        }

    if decimate_fn is None:
        try:
            from src.dsp_core import decimate_two_stage

            decimate_fn = decimate_two_stage
        except ImportError as exc:
            raise RuntimeError(
                "Building the 1 Hz cache requires `src.dsp_core.decimate_two_stage` "
                "(custom two-stage FIR anti-aliasing decimation, implemented in Phase 1) "
                "or an explicit `decimate_fn` argument."
            ) from exc

    raw = load_uci322(mix, data_dir=data_dir)
    # 1. Interpolate sensors onto uniform 100 Hz grid
    t_100, sensors_100 = interpolate_uniform(
        raw["t"], raw["sensors"], fs=UCI322_FS_RAW, method="linear"
    )
    # 2. Interpolate set points via ZOH onto uniform 100 Hz grid
    _, gas_x_100, eth_100 = interpolate_uniform(
        raw["t"], raw["gas_x"], raw["ethylene"], fs=UCI322_FS_RAW, method="zoh"
    )
    # 3. Decimate sensor channels 100 -> 10 -> 1 Hz with custom anti-aliasing FIR
    sensors_1hz = decimate_fn(sensors_100)
    n_1hz = sensors_1hz.shape[0]
    idx_1hz = np.arange(n_1hz, dtype=np.int64) * 100
    t_1hz = t_100[idx_1hz]
    gas_x_1hz = gas_x_100[idx_1hz]
    eth_1hz = eth_100[idx_1hz]

    faulty = np.array(UCI322_FAULTY_CHANNELS[mix], dtype=np.int64)
    valid = np.array([i for i in range(16) if i not in set(faulty.tolist())], dtype=np.int64)

    np.savez_compressed(
        cpath,
        t=t_1hz,
        gas_x=gas_x_1hz,
        ethylene=eth_1hz,
        sensors=sensors_1hz,
        fs=np.array(UCI322_FS_CACHE, dtype=np.float64),
        faulty_channels=faulty,
        valid_channels=valid,
    )
    return {
        "mixture": mix,
        "cache_path": str(cpath),
        "t": t_1hz,
        "gas_x": gas_x_1hz,
        "gas_x_name": raw["gas_x_name"],
        "ethylene": eth_1hz,
        "sensors": sensors_1hz,
        "fs": UCI322_FS_CACHE,
        "faulty_channels": faulty.tolist(),
        "valid_channels": valid.tolist(),
    }


def get_uci322_splits(
    t: np.ndarray,
    warmup_s: float = UCI322_WARMUP_S,
    train_end_s: float = UCI322_TRAIN_END_S,
    val_frac: float = UCI322_VAL_FRAC,
) -> Dict[str, np.ndarray]:
    """Return strictly non-overlapping boolean masks for UCI 322 anti-leakage split.

    - Warmup (excluded from training): t < 1200 s
    - Train-all: [1200, 24000) s
      - Train-fit (first 80%): [1200, 19440) s
      - Val (last 20%):        [19440, 24000) s
    - Test (strictly held-out): [24000, end] s
    """
    t_arr = np.asarray(t, dtype=np.float64)
    val_start_s = train_end_s - val_frac * (train_end_s - warmup_s)
    return {
        "warmup": t_arr < warmup_s,
        "train_all": (t_arr >= warmup_s) & (t_arr < train_end_s),
        "train_fit": (t_arr >= warmup_s) & (t_arr < val_start_s),
        "val": (t_arr >= val_start_s) & (t_arr < train_end_s),
        "test": t_arr >= train_end_s,
        "val_start_s": np.array(val_start_s, dtype=np.float64),
    }


# ---------------------------------------------------------------------------
# UCI 308 — Gas Sensor Array Flow Modulation
# ---------------------------------------------------------------------------
def load_uci308(
    data_dir: Optional[Union[str, Path]] = None,
    load_raw: bool = True,
) -> Dict[str, Any]:
    """Load UCI 308 flow-modulation dataset (features.csv and rawdata.csv.gz).

    Returns a dictionary containing:
      - features: DataFrame (58, 439)
      - meta: DataFrame (58, 8) aligned by `sample` (1..58) and `exp`
      - X: (58, 16, 7500) float64 array of dR/R0 (if load_raw=True)
      - t: (7500,) float64 time vector at 25 Hz (0 .. 299.96 s)
      - fs: 25.0
      - n_samples, n_sensors, n_points, classes
    """
    base = get_data_dir(data_dir) / "uci308"
    feat_path = base / "features.csv"
    raw_path = base / "rawdata.csv.gz"
    if not feat_path.is_file():
        raise FileNotFoundError(f"UCI 308 features.csv not found: {feat_path}")

    features_df = pd.read_csv(feat_path)
    result: Dict[str, Any] = {
        "features": features_df,
        "features_path": str(feat_path),
        "raw_path": str(raw_path),
        "fs": UCI308_FS_RAW,
        "t": np.arange(UCI308_N_POINTS, dtype=np.float64) / UCI308_FS_RAW,
        "classes": sorted(features_df["lab"].unique().tolist()),
    }

    if not load_raw:
        result["n_samples"] = int(len(features_df))
        result["n_sensors"] = 16
        result["n_points"] = UCI308_N_POINTS
        return result

    if not raw_path.is_file():
        raise FileNotFoundError(f"UCI 308 rawdata.csv.gz not found: {raw_path}")

    raw_df = pd.read_csv(raw_path)
    dr_cols = [f"dR_t{i}" for i in range(1, UCI308_N_POINTS + 1)]
    missing_cols = [c for c in dr_cols if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Missing time-series columns in rawdata.csv.gz: {missing_cols[:5]}")

    # Sort deterministically by (sample, sensor) -> exact (58, 16, 7500) layout
    raw_sorted = raw_df.sort_values(["sample", "sensor"], kind="mergesort").reset_index(drop=True)
    n_samples = int(raw_sorted["sample"].nunique())
    n_sensors = int(raw_sorted["sensor"].nunique())
    if len(raw_sorted) != n_samples * n_sensors:
        raise ValueError(
            f"Expected {n_samples * n_sensors} rows in rawdata.csv.gz, got {len(raw_sorted)}"
        )

    X = raw_sorted[dr_cols].to_numpy(dtype=np.float64).reshape(n_samples, n_sensors, UCI308_N_POINTS)
    meta = (
        raw_sorted.loc[raw_sorted["sensor"] == 1, ["sample", "exp", "batch", "ace_conc", "eth_conc", "gas", "lab", "col"]]
        .reset_index(drop=True)
    )

    # Align features_df rows with meta order using `exp` (no DataFrame fragmentation)
    pos = pd.Index(features_df["exp"]).get_indexer(meta["exp"])
    if np.any(pos < 0):
        raise ValueError("Some `exp` IDs from rawdata.csv.gz were not found in features.csv")
    features_aligned = features_df.iloc[pos].reset_index(drop=True)

    result.update(
        {
            "X": X,
            "meta": meta,
            "features": features_aligned,
            "n_samples": n_samples,
            "n_sensors": n_sensors,
            "n_points": UCI308_N_POINTS,
            "exp_alignment_ok": bool((features_aligned["exp"].to_numpy() == meta["exp"].to_numpy()).all()),
        }
    )
    return result


# ---------------------------------------------------------------------------
# UCI 270 — Gas Sensor Array Drift Dataset at Different Concentrations
# ---------------------------------------------------------------------------
def load_uci270(data_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load all 10 libsvm batch files (batch1.dat..batch10.dat) of UCI 270.

    Returns a dictionary containing:
      - X: (13910, 128) float64 feature matrix (16 sensors x 8 features)
      - X_by_sensor: (13910, 16, 8) float64 view of X
      - y_gas: (13910,) int64 class codes 1..6
      - conc: (13910,) float64 gas concentration in ppmv
      - batch: (13910,) int64 batch number 1..10
      - gas_names: mapping {1: 'Ethanol', ..., 6: 'Toluene'}
      - batch_counts: dict {1: 445, ..., 10: 3600}
    """
    base = get_data_dir(data_dir) / "uci270"
    rows_X: List[np.ndarray] = []
    rows_gas: List[int] = []
    rows_conc: List[float] = []
    rows_batch: List[int] = []
    batch_counts: Dict[int, int] = {}

    for b in range(1, 11):
        fpath = base / f"batch{b}.dat"
        if not fpath.is_file():
            raise FileNotFoundError(f"UCI 270 batch file not found: {fpath}")
        count = 0
        with fpath.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                parts = s.split()
                lbl = parts[0]
                if ";" in lbl:
                    g_str, c_str = lbl.split(";", 1)
                    gas_id = int(g_str)
                    conc_val = float(c_str)
                else:
                    gas_id = int(lbl)
                    conc_val = np.nan

                vec = np.zeros(128, dtype=np.float64)
                for tok in parts[1:]:
                    idx_s, val_s = tok.split(":", 1)
                    vec[int(idx_s) - 1] = float(val_s)

                rows_X.append(vec)
                rows_gas.append(gas_id)
                rows_conc.append(conc_val)
                rows_batch.append(b)
                count += 1
        batch_counts[b] = count

    X = np.vstack(rows_X)
    return {
        "X": X,
        "X_by_sensor": X.reshape(-1, 16, 8),
        "y_gas": np.asarray(rows_gas, dtype=np.int64),
        "conc": np.asarray(rows_conc, dtype=np.float64),
        "batch": np.asarray(rows_batch, dtype=np.int64),
        "gas_names": dict(UCI270_GAS_NAMES),
        "batch_counts": batch_counts,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
    }


# ---------------------------------------------------------------------------
# Audit & verification report (Table 1 + Data Quality Findings)
# ---------------------------------------------------------------------------
def audit_uci322(data: Dict[str, Any]) -> Dict[str, Any]:
    """Compute complete data-quality audit for one UCI 322 file."""
    t = data["t"]
    s = data["sensors"]
    gx = data["gas_x"]
    eth = data["ethylene"]

    dt = np.diff(t)
    dt_q = np.round(dt, 4)
    n_dt0 = int(np.sum(dt_q == 0.0))
    n_dt01 = int(np.sum(dt_q == 0.01))
    n_dt02 = int(np.sum(dt_q == 0.02))
    n_dt_neg = int(np.sum(dt < 0.0))
    n_dt_other = int(len(dt_q) - n_dt0 - n_dt01 - n_dt02)

    # First 2000 s interval distribution (cf. PDF Figure 2 right)
    mask_2000 = t[:-1] < 2000.0
    dt_2000_q = dt_q[mask_2000]
    first2000 = {
        "total_intervals": int(len(dt_2000_q)),
        "dt_0.00": int(np.sum(dt_2000_q == 0.0)),
        "dt_0.01": int(np.sum(dt_2000_q == 0.01)),
        "dt_0.02": int(np.sum(dt_2000_q == 0.02)),
    }

    # Per-channel statistics (overall, warmup t < 1200, post-warmup t >= 1200)
    warmup_mask = t < UCI322_WARMUP_S
    post_mask = ~warmup_mask
    ch_stats: List[Dict[str, Any]] = []
    for ch in range(16):
        col = s[:, ch]
        pct_le0_all = 100.0 * float(np.mean(col <= 0.0))
        pct_le0_post = 100.0 * float(np.mean(col[post_mask] <= 0.0))
        n_neg_warmup = int(np.sum(col[warmup_mask] < 0.0))
        ch_stats.append(
            {
                "ch_1based": ch + 1,
                "ch_0based": ch,
                "pct_le0_all": pct_le0_all,
                "pct_le0_post1200": pct_le0_post,
                "n_neg_warmup": n_neg_warmup,
                "min_all": float(np.min(col)),
                "max_all": float(np.max(col)),
                "max_warmup": float(np.max(col[warmup_mask])),
                "max_post1200": float(np.max(col[post_mask])),
                "median_post1200": float(np.median(col[post_mask])),
                "n_nan": int(np.sum(~np.isfinite(col))),
            }
        )

    return {
        "mixture": data["mixture"],
        "n_rows": data["n_rows"],
        "t_min": float(t[0]),
        "t_max": float(t[-1]),
        "duration_h": float((t[-1] - t[0]) / 3600.0),
        "gas_x_name": data["gas_x_name"],
        "gas_x_range": (float(np.min(gx)), float(np.max(gx))),
        "ethylene_range": (float(np.min(eth)), float(np.max(eth))),
        "jitter": {
            "total_intervals": int(len(dt)),
            "dt_0.00": n_dt0,
            "dt_0.01": n_dt01,
            "dt_0.02": n_dt02,
            "dt_neg": n_dt_neg,
            "dt_other": n_dt_other,
            "first_2000s": first2000,
        },
        "channels": ch_stats,
    }


def main() -> None:
    data_root = get_data_dir()
    print("=" * 78)
    print("EAS SPS 2026/2027 — VERIFIKASI DATASET (TABEL 1 & KUALITAS DATA)")
    print(f"Data directory : {data_root.resolve()}")
    print("=" * 78)

    # ------------------------------------------------------------------
    # 1. UCI 322
    # ------------------------------------------------------------------
    print("\n[1] UCI 322 — Gas Sensor Array Under Dynamic Gas Mixtures")
    print("-" * 78)
    for mix in ("ethylene_CO", "ethylene_methane"):
        d322 = load_uci322(mix, data_dir=data_root)
        aud = audit_uci322(d322)
        print(
            f"  Berkas        : {mix}.txt | baris = {aud['n_rows']:,} | "
            f"t = [{aud['t_min']:.2f}, {aud['t_max']:.2f}] s ({aud['duration_h']:.2f} jam)"
        )
        print(
            f"  Set point     : {aud['gas_x_name']} = [{aud['gas_x_range'][0]:.2f}, {aud['gas_x_range'][1]:.2f}] ppm | "
            f"Ethylene = [{aud['ethylene_range'][0]:.2f}, {aud['ethylene_range'][1]:.2f}] ppm"
        )
        j = aud["jitter"]
        f2 = j["first_2000s"]
        print(
            f"  Jitter (full) : dt=0.00s: {j['dt_0.00']:,} | dt=0.01s: {j['dt_0.01']:,} | "
            f"dt=0.02s: {j['dt_0.02']:,} | other: {j['dt_other']:,} | neg: {j['dt_neg']:,}"
        )
        print(
            f"  Jitter (<2000s): dt=0.00s: {f2['dt_0.00']:,} | dt=0.01s: {f2['dt_0.01']:,} | "
            f"dt=0.02s: {f2['dt_0.02']:,} (total {f2['total_intervals']:,})"
        )

        # Print faulty / anomalous channel check
        print("  Audit 16 kanal (1-based ch1..ch16):")
        print("    Ch |  <=0% (all) | <=0% (>=1200s) | neg(<1200s) |      min |   max(all) | max(<1200) | med(>=1200)")
        for cs in aud["channels"]:
            flag = " <-- FAULTY!" if cs["pct_le0_all"] > 5.0 else ""
            print(
                f"    {cs['ch_1based']:2d} | {cs['pct_le0_all']:10.3f}% | {cs['pct_le0_post1200']:13.3f}% | "
                f"{cs['n_neg_warmup']:11d} | {cs['min_all']:8.2f} | {cs['max_all']:10.2f} | "
                f"{cs['max_warmup']:10.2f} | {cs['median_post1200']:11.2f}{flag}"
            )

        # Verify uniform 100 Hz interpolation on ethylene_CO
        if mix == "ethylene_CO":
            (t_u, s_u), istats = interpolate_uniform(
                d322["t"], d322["sensors"][:, [0, 3]], fs=100.0, method="linear", return_stats=True
            )
            dt_u = np.diff(t_u)
            splits = get_uci322_splits(t_u)
            print(
                f"  Uji interpolasi 100 Hz (ethylene_CO): N_raw={istats['n_raw']:,} -> "
                f"N_unique_t={istats['n_unique_t']:,} -> N_uniform={istats['n_uniform']:,} | "
                f"max|dt - 0.01|={np.max(np.abs(dt_u - 0.01)):.2e} s"
            )
            print(
                f"  Anti-leakage split (100 Hz): warmup (<1200s)={int(splits['warmup'].sum()):,} | "
                f"train_fit [1200, {float(splits['val_start_s']):.0f})={int(splits['train_fit'].sum()):,} | "
                f"val [{float(splits['val_start_s']):.0f}, 24000)={int(splits['val'].sum()):,} | "
                f"test [24000, end]={int(splits['test'].sum()):,}"
            )
            # Release memory explicitly before loading second large file
            del t_u, s_u
        del d322

    # ------------------------------------------------------------------
    # 2. UCI 308
    # ------------------------------------------------------------------
    print("\n[2] UCI 308 — Gas Sensor Array Flow Modulation")
    print("-" * 78)
    d308 = load_uci308(data_dir=data_root, load_raw=True)
    X308 = d308["X"]
    print(
        f"  rawdata.csv.gz : shape X = {X308.shape} (58 sampel x 16 sensor x 7500 titik) | "
        f"fs = {d308['fs']:.1f} Hz | durasi = {d308['n_points'] / d308['fs']:.1f} s"
    )
    print(
        f"  features.csv   : shape = {d308['features'].shape} | "
        f"exp aligned = {d308['exp_alignment_ok']} | "
        f"NaN di X = {int(np.sum(~np.isfinite(X308)))}"
    )
    print(
        f"  Rentang dR/R0  : min = {np.min(X308):.5f}, max = {np.max(X308):.5f}, "
        f"p99.9 = {np.percentile(X308, 99.9):.5f}"
    )
    cls_counts = d308["meta"]["lab"].value_counts().sort_index()
    print(f"  Jumlah kelas   : {len(cls_counts)} kelas campuran:")
    for lab, cnt in cls_counts.items():
        sub = d308["meta"][d308["meta"]["lab"] == lab]
        print(
            f"    - {lab:16s}: {cnt:2d} sampel "
            f"(ace={sub['ace_conc'].iloc[0]} %vol, eth={sub['eth_conc'].iloc[0]} %vol, gas={sub['gas'].iloc[0]})"
        )

    # ------------------------------------------------------------------
    # 3. UCI 270
    # ------------------------------------------------------------------
    print("\n[3] UCI 270 — Gas Sensor Array Drift at Different Concentrations")
    print("-" * 78)
    d270 = load_uci270(data_dir=data_root)
    print(
        f"  Total sampel   : {d270['n_samples']:,} x {d270['n_features']} fitur "
        f"(16 sensor x 8 fitur) | NaN = {int(np.sum(~np.isfinite(d270['X'])))}"
    )
    print("  Sampel per batch:")
    b_str = " | ".join(f"B{b}:{c}" for b, c in d270["batch_counts"].items())
    print(f"    {b_str}")

    print("  Ringkasan kode kelas 1-6 (pemetaan Vergara et al. 2012 [5]):")
    print("    Kode | Gas (Vergara) | Jumlah Sampel | Conc min-max (ppmv) | Batch hadir")
    for gid in range(1, 7):
        m = d270["y_gas"] == gid
        cnt = int(np.sum(m))
        c_min = float(np.min(d270["conc"][m]))
        c_max = float(np.max(d270["conc"][m]))
        batches_present = sorted(np.unique(d270["batch"][m]).tolist())
        b_list = ",".join(str(b) for b in batches_present)
        print(
            f"      {gid:d}  | {UCI270_GAS_NAMES[gid]:13s} | {cnt:13,d} | "
            f"[{c_min:5.1f}, {c_max:6.1f}]     | {b_list}"
        )

    # Cross-tab batch x class
    print("  Matriks jumlah sampel (Batch x Kode Kelas 1..6):")
    ct = pd.crosstab(d270["batch"], d270["y_gas"])
    ct.index.name = "Batch"
    ct.columns = [f"{g}:{UCI270_GAS_NAMES[g][:4]}" for g in ct.columns]
    ct["Total"] = ct.sum(axis=1)
    for line in ct.to_string().splitlines():
        print(f"    {line}")

    print("\n" + "=" * 78)
    print("VERIFIKASI FASE 0 SELESAI.")
    print("=" * 78)


if __name__ == "__main__":
    main()
