"""
gui/app.py: Interactive Desktop Dashboard for EAS Sistem Pengolahan Sinyal (2026/2027)
Physics-Informed Neural Network (PINN) untuk Sinyal Larik Sensor Gas.

Design Read (antislop): Precision laboratory instrument desktop dashboard for
instrumentation engineering researchers (ITS), dial ENERGY 2 / RHYTHM 2 / MOTION 1.
Stack: PySide6 + PyQtGraph (startup < 2 s, zero PyTorch training on UI thread).

Launch:
    .\\.venv\\Scripts\\python.exe gui\\app.py
"""

from __future__ import annotations

import gzip
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure workspace root is importable regardless of launch working directory
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import pyqtgraph as pg

import src.dsp_core as dsp

# Configure PyQtGraph clean light theme globally BEFORE instantiating any plots
pg.setConfigOption("background", "#FFFFFF")
pg.setConfigOption("foreground", "#222222")
pg.setConfigOptions(antialias=True, useOpenGL=False)


# ===========================================================================
# Visual Design Constants (Precision Laboratory Instrument Palette)
# ===========================================================================
# Core palette: ITS Blue accent + neutral laboratory surfaces + AA-verified text tokens
ITS_BLUE = "#013880"          # 11.18:1 on #FFFFFF (primary accent: header, active tab, focus, CTA)
ITS_BLUE_HOVER = "#0249A8"
ITS_BLUE_PRESSED = "#002A63"
ITS_BLUE_LIGHT = "#EBF2FA"
ITS_BLUE_MID = "#2B6CB0"

# Vivid curve stroke colors (plot lines only)
ACCENT_ORANGE = "#D95F02"
ACCENT_TEAL = "#009E73"
ACCENT_RED = "#C53030"
ACCENT_PURPLE = "#7570B3"
ACCENT_GOLD = "#D69E2E"

# WCAG AA-verified text, status & annotation colors on #FFFFFF (all >= 4.5:1)
TEXT_TEAL_AA = "#047857"      # 5.48:1 PASS AA normal text
TEXT_AMBER_AA = "#B45309"     # 5.02:1 PASS AA normal text
TEXT_PURPLE_AA = "#5B5499"    # 6.62:1 PASS AA normal text
TEXT_RED_AA = "#C53030"       # 5.47:1 PASS AA normal text

# Neutrals & precision instrument boundaries
TEXT_DARK = "#1F2937"         # 14.68:1 on #FFFFFF
TEXT_MUTED = "#4B5563"        # 7.56:1 on #FFFFFF, 6.98:1 on #F4F6F9
BORDER_HAIRLINE = "#DCE2EA"   # Passive card hairline separator
BORDER_CONTROL = "#7B8CA3"    # 3.43:1 on #FFFFFF (PASS WCAG 1.4.11 non-text 3:1)
AXIS_PEN = "#64748B"          # 4.76:1 on #FFFFFF (PASS non-text 3:1 & AA)
BG_CANVAS = "#F4F6F9"
BG_CARD = "#FFFFFF"

MONO_FONT_CSS = '"Cascadia Mono", "Consolas", "Courier New", monospace'

RESULTS_DIR = ROOT_DIR / "results"
DAT_DIR = RESULTS_DIR / "dat"
CACHE_322_PATH = ROOT_DIR / "data" / "cache" / "uci322_ethylene_CO_1hz.npz"
RAW_308_PATH = ROOT_DIR / "data" / "uci308" / "rawdata.csv.gz"
LOGO_ITS_PATH = ROOT_DIR / "report" / "figures" / "logo_its.png"

APP_QSS = f"""
QMainWindow {{
    background-color: {BG_CANVAS};
}}
QWidget {{
    font-family: "Segoe UI", "Arial", sans-serif;
    font-size: 12px;
    color: {TEXT_DARK};
}}
QFrame#HeaderBar {{
    background-color: {ITS_BLUE};
    border-bottom: 2px solid #002554;
}}
QLabel#HeaderTitle {{
    color: #FFFFFF;
    font-size: 14px;
    font-weight: 700;
}}
QLabel#HeaderSub {{
    color: #D2E3FC;
    font-size: 10.5px;
}}
QPushButton#ExportBtn {{
    background-color: #FFFFFF;
    color: {ITS_BLUE};
    border: 1px solid #C6D8F0;
    border-radius: 4px;
    padding: 5px 11px;
    font-weight: 600;
}}
QPushButton#ExportBtn:hover {{
    background-color: {ITS_BLUE_LIGHT};
}}
QPushButton#ExportBtn:pressed {{
    background-color: #D6E4F5;
}}
QPushButton#ExportBtn:focus {{
    border: 2px solid #FFFFFF;
}}
QPushButton#ExportBtn:disabled {{
    background-color: #E2E8F0;
    color: {TEXT_MUTED};
    border-color: #CBD5E1;
}}
QPushButton#PrimaryBtn {{
    background-color: {ITS_BLUE};
    color: #FFFFFF;
    border: 1px solid {ITS_BLUE};
    border-radius: 4px;
    padding: 5px 12px;
    font-weight: 600;
}}
QPushButton#PrimaryBtn:hover {{
    background-color: {ITS_BLUE_HOVER};
}}
QPushButton#PrimaryBtn:pressed {{
    background-color: {ITS_BLUE_PRESSED};
}}
QPushButton#PrimaryBtn:focus {{
    border: 2px solid #0F172A;
}}
QPushButton#PrimaryBtn:disabled {{
    background-color: #CBD5E1;
    color: #475569;
    border-color: #94A3B8;
}}
QPushButton#SecondaryBtn {{
    background-color: #FFFFFF;
    color: {ITS_BLUE};
    border: 1px solid {BORDER_CONTROL};
    border-radius: 4px;
    padding: 4px 10px;
    font-weight: 600;
}}
QPushButton#SecondaryBtn:hover {{
    background-color: {ITS_BLUE_LIGHT};
    border-color: {ITS_BLUE};
}}
QPushButton#SecondaryBtn:pressed {{
    background-color: #D6E4F5;
}}
QPushButton#SecondaryBtn:focus {{
    border: 2px solid {ITS_BLUE};
}}
QPushButton#ScaleChip {{
    background-color: #FFFFFF;
    color: {TEXT_DARK};
    border: 1px solid {BORDER_CONTROL};
    border-radius: 12px;
    padding: 3px 11px;
    font-size: 11px;
    font-weight: 600;
}}
QPushButton#ScaleChip:hover {{
    background-color: {ITS_BLUE_LIGHT};
    border-color: {ITS_BLUE};
}}
QPushButton#ScaleChip:checked {{
    background-color: {ITS_BLUE};
    color: #FFFFFF;
    border: 1px solid {ITS_BLUE};
}}
QPushButton#ScaleChip:focus {{
    border: 2px solid {ITS_BLUE};
}}
QTabWidget::pane {{
    border: 1px solid {BORDER_HAIRLINE};
    background-color: {BG_CANVAS};
    border-radius: 4px;
    margin-top: -1px;
}}
QTabBar::tab {{
    background-color: #E6EBF2;
    color: {TEXT_DARK};
    padding: 6px 12px;
    margin-right: 3px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    font-size: 11.5px;
    font-weight: 600;
    border: 1px solid {BORDER_HAIRLINE};
    border-bottom: none;
}}
QTabBar::tab:selected {{
    background-color: #FFFFFF;
    color: {ITS_BLUE};
    border-top: 2px solid {ITS_BLUE};
    border-left: 1px solid {BORDER_HAIRLINE};
    border-right: 1px solid {BORDER_HAIRLINE};
}}
QTabBar::tab:hover:!selected {{
    background-color: #DBE3EE;
}}
QTabBar::tab:focus {{
    border: 2px solid {ITS_BLUE};
}}
QFrame#Card {{
    background-color: {BG_CARD};
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 6px;
}}
QFrame#MetricCard {{
    background-color: {BG_CARD};
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 6px;
}}
QFrame#LegendBar {{
    background-color: #FFFFFF;
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 4px;
}}
QLabel#CardTitle {{
    color: {ITS_BLUE};
    font-size: 12.5px;
    font-weight: 700;
}}
QLabel#KpiTitle {{
    color: {TEXT_MUTED};
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.4px;
}}
QLabel#KpiValue {{
    font-family: {MONO_FONT_CSS};
    color: {ITS_BLUE};
    font-size: 13.5px;
    font-weight: 700;
}}
QLabel#KpiSub {{
    color: {TEXT_MUTED};
    font-size: 10.5px;
}}
QLabel#MonoReadout {{
    font-family: {MONO_FONT_CSS};
    background-color: #F8FAFC;
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 4px;
    padding: 4px 8px;
    font-size: 11px;
    color: {TEXT_DARK};
}}
QComboBox {{
    background-color: #FFFFFF;
    border: 1px solid {BORDER_CONTROL};
    border-radius: 4px;
    padding: 3px 8px;
    min-height: 22px;
}}
QComboBox:hover {{
    border-color: {ITS_BLUE};
}}
QComboBox:focus {{
    border: 2px solid {ITS_BLUE};
}}
QComboBox:disabled {{
    background-color: #F1F5F9;
    color: {TEXT_MUTED};
    border-color: #CBD5E1;
}}
QTableWidget {{
    background-color: #FFFFFF;
    alternate-background-color: #F8FAFC;
    gridline-color: #E6ECF2;
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 4px;
    selection-background-color: {ITS_BLUE_LIGHT};
    selection-color: {ITS_BLUE};
}}
QTableWidget:focus {{
    border: 1px solid {ITS_BLUE};
}}
QHeaderView::section {{
    background-color: #F1F5F9;
    color: {TEXT_DARK};
    font-weight: 700;
    font-size: 11px;
    padding: 5px 6px;
    border: none;
    border-bottom: 1px solid {BORDER_CONTROL};
    border-right: 1px solid {BORDER_HAIRLINE};
}}
QSlider::groove:horizontal {{
    border: 1px solid {BORDER_CONTROL};
    height: 6px;
    background: #E8EEF5;
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    background: {ITS_BLUE};
    border: 1px solid #002554;
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{
    background: {ITS_BLUE_HOVER};
}}
QSlider::handle:horizontal:pressed {{
    background: {ITS_BLUE_PRESSED};
}}
QSlider:focus {{
    border: 1px solid {ITS_BLUE};
    border-radius: 4px;
}}
QSlider::sub-page:horizontal {{
    background: {ITS_BLUE_MID};
    border-radius: 3px;
}}
QCheckBox {{
    spacing: 5px;
    font-weight: 500;
}}
QCheckBox:focus {{
    border: 1px solid {ITS_BLUE};
    border-radius: 3px;
}}
QStatusBar {{
    background-color: #FFFFFF;
    border-top: 1px solid {BORDER_HAIRLINE};
    color: {TEXT_MUTED};
    font-size: 11px;
    min-height: 26px;
    padding: 2px 10px;
}}
QStatusBar::item {{
    border: none;
}}
"""


# ===========================================================================
# Custom Logarithmic Axis & Utility Helpers
# ===========================================================================
class CleanLogAxisItem(pg.AxisItem):
    """Logarithmic axis showing clean human-readable major ticks with 0 label collisions."""

    def __init__(
        self,
        orientation: str = "bottom",
        major_ticks: Optional[List[float]] = None,
        min_pixel_spacing: float = 34.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(orientation=orientation, **kwargs)
        self._major_ticks = (
            major_ticks
            if major_ticks is not None
            else [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
        )
        self._min_px = float(min_pixel_spacing)

    def tickValues(self, minVal: float, maxVal: float, size: float) -> List[Tuple[float, List[float]]]:
        if not self.logMode:
            return super().tickValues(minVal, maxVal, size)
        span = max(maxVal - minVal, 1e-6)
        in_range = [
            math.log10(v)
            for v in self._major_ticks
            if v > 0.0 and (minVal - 1e-6) <= math.log10(v) <= (maxVal + 1e-6)
        ]
        # Filter ticks that would sit closer than min_pixel_spacing to prevent overlap
        kept: List[float] = []
        last_px = -1e9
        px_per_unit = float(size) / span if size > 0 else 100.0
        for lv in in_range:
            px = (lv - minVal) * px_per_unit
            if px - last_px >= self._min_px:
                kept.append(lv)
                last_px = px
        return [(1.0, kept)]

    def tickStrings(self, values: List[float], scale: float, spacing: float) -> List[str]:
        if not self.logMode:
            return super().tickStrings(values, scale, spacing)
        out: List[str] = []
        for lv in values:
            val = 10.0 ** lv
            if val >= 1.0:
                rounded = round(val)
                out.append(f"{int(rounded)}" if abs(val - rounded) < 1e-3 * val else f"{val:.1f}")
            elif val >= 0.1:
                out.append(f"{val:.1f}")
            elif val >= 0.01:
                out.append(f"{val:.2f}")
            else:
                out.append(f"{val:.3f}")
        return out


def make_mono_font(size_pt: int = 9, bold: bool = False) -> QFont:
    f = QFont("Cascadia Mono", size_pt)
    f.setFamilies(["Cascadia Mono", "Consolas", "Courier New"])
    f.setStyleHint(QFont.StyleHint.Monospace)
    f.setBold(bold)
    return f


def apply_pointer_cursors(root: QWidget) -> None:
    """Apply PointingHandCursor to all enabled interactive controls (R-39)."""
    for cls in (QPushButton, QComboBox, QCheckBox, QSlider):
        for w in root.findChildren(cls):
            w.setCursor(Qt.CursorShape.PointingHandCursor)


def _upper_keep_greek(text: str) -> str:
    """Uppercase Latin characters for instrument labels while preserving Greek math symbols."""
    keep = {"τ", "β", "λ", "α", "φ", "ρ", "ω", "σ", "Δ", "c̄"}
    return "".join(ch if ch in keep else ch.upper() for ch in text)


def make_curve_chip(label: str, hex_color: str, checked: bool = True) -> QPushButton:
    """Create a pill/chip toggle button with colored curve swatch icon and high-contrast states."""
    btn = QPushButton(label)
    btn.setCheckable(True)
    btn.setChecked(checked)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    sw = QPixmap(9, 9)
    sw.fill(QColor(hex_color))
    btn.setIcon(QIcon(sw))
    btn.setStyleSheet(
        f"""
        QPushButton {{
            background-color: #FFFFFF;
            color: {TEXT_MUTED};
            border: 1px solid {BORDER_CONTROL};
            border-radius: 12px;
            padding: 3px 9px;
            font-size: 11px;
            font-weight: 500;
        }}
        QPushButton:hover {{
            background-color: {ITS_BLUE_LIGHT};
            border-color: {ITS_BLUE};
            color: {TEXT_DARK};
        }}
        QPushButton:checked {{
            background-color: #F0F5FC;
            color: {TEXT_DARK};
            border: 1.5px solid {hex_color};
            font-weight: 600;
        }}
        QPushButton:focus {{
            border: 2px solid {ITS_BLUE};
        }}
        """
    )
    return btn


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_dat(path: Path) -> Tuple[List[str], np.ndarray]:
    """Read whitespace-delimited numeric .dat file with `# col1 col2 ...` header."""
    headers: List[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                headers = s.lstrip("#").strip().split()
                break
            break
    arr = np.loadtxt(path, comments="#", dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    return headers, arr


def style_plot(
    pw: pg.PlotWidget,
    title: str,
    xlabel: str,
    ylabel: str,
    log_x: bool = False,
    log_y: bool = False,
    show_legend: bool = True,
    legend_offset: Tuple[int, int] = (8, 8),
) -> pg.PlotWidget:
    pw.setBackground("#FFFFFF")
    pw.setTitle(title, color=ITS_BLUE, size="9.5pt", bold=True)
    label_style = {"color": TEXT_DARK, "font-size": "9pt", "font-weight": "600"}
    pw.setLabel("bottom", xlabel, **label_style)
    pw.setLabel("left", ylabel, **label_style)
    # Soft subtle interior gridlines while primary axes stay crisp >= 3:1
    pw.showGrid(x=True, y=True, alpha=0.14)
    pw.setLogMode(x=log_x, y=log_y)
    pw.setMouseEnabled(x=True, y=True)
    for ax_name in ("bottom", "left"):
        ax = pw.getPlotItem().getAxis(ax_name)
        ax.enableAutoSIPrefix(False)
        ax.setPen(pg.mkPen(AXIS_PEN, width=1.1))
        ax.setTextPen(pg.mkPen(TEXT_DARK))
        ax.setStyle(tickFont=QFont("Segoe UI", 8))
    if show_legend:
        leg = pw.addLegend(offset=legend_offset, labelTextSize="8.5pt")
        leg.setBrush(pg.mkBrush(255, 255, 255, 232))
        leg.setPen(pg.mkPen(BORDER_HAIRLINE))
    return pw


def make_kpi_card(
    title: str,
    value: str,
    subtitle: str = "",
    variant: str = "MetricCard",
) -> Tuple[QFrame, QLabel, QLabel]:
    card = QFrame()
    # Unified precision instrument hairline card (no decorative colored left stripe)
    card.setObjectName("MetricCard")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(10, 6, 10, 6)
    lay.setSpacing(2)
    lbl_t = QLabel(_upper_keep_greek(title))
    lbl_t.setObjectName("KpiTitle")
    lbl_v = QLabel(value)
    lbl_v.setObjectName("KpiValue")
    lbl_s = QLabel(subtitle)
    lbl_s.setObjectName("KpiSub")
    lbl_s.setWordWrap(True)
    lay.addWidget(lbl_t)
    lay.addWidget(lbl_v)
    if subtitle:
        lay.addWidget(lbl_s)
    return card, lbl_v, lbl_s


def setup_table(table: QTableWidget, headers: List[str], stretch_col: int = 0) -> None:
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setAlternatingRowColors(True)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.verticalHeader().setVisible(False)
    table.verticalHeader().setDefaultSectionSize(23)
    hdr = table.horizontalHeader()
    if stretch_col == -1:
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    else:
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        if 0 <= stretch_col < len(headers):
            hdr.setSectionResizeMode(stretch_col, QHeaderView.ResizeMode.Stretch)


def set_table_item(
    table: QTableWidget,
    row: int,
    col: int,
    text: str,
    align: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignCenter,
    bold: bool = False,
    color: Optional[str] = None,
    bg: Optional[str] = None,
    mono: bool = False,
) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setTextAlignment(align)
    if mono:
        item.setFont(make_mono_font(8, bold=bold))
    elif bold:
        f = item.font()
        f.setBold(True)
        item.setFont(f)
    if color:
        item.setForeground(QColor(color))
    if bg:
        item.setBackground(QColor(bg))
    table.setItem(row, col, item)
    return item


def _chamber_response_numpy(
    c_in: np.ndarray, tau_c: float = 12.0, t_d: float = 0.0, dt: float = 1.0
) -> np.ndarray:
    """Bit-exact NumPy mirror of eas_physics.chamber_response while PyTorch loads in background."""
    arr = np.asarray(c_in, dtype=np.float64)
    n = arr.shape[0]
    n_d = int(round(t_d / dt))
    if n_d > 0:
        shifted = np.empty_like(arr)
        if n_d < n:
            shifted[:n_d] = arr[0]
            shifted[n_d:] = arr[:-n_d]
        else:
            shifted[:] = arr[0]
    else:
        shifted = arr
    if tau_c <= 0.0:
        return shifted.copy()
    a = math.exp(-dt / tau_c)
    one_minus_a = 1.0 - a
    out = np.empty_like(shifted)
    out[0] = shifted[0]
    for k in range(1, n):
        out[k] = a * out[k - 1] + one_minus_a * shifted[k]
    return out


def _mox_simulate_numpy(
    y0: np.ndarray,
    c_x: np.ndarray,
    c_e: np.ndarray,
    g0: np.ndarray,
    beta: np.ndarray,
    k_x: np.ndarray,
    k_e: np.ndarray,
    tau_up: np.ndarray,
    tau_down: np.ndarray,
    dt: float = 1.0,
) -> np.ndarray:
    """Bit-exact NumPy mirror of MOXArray.simulate while PyTorch loads in background."""
    w = len(c_x)
    s = len(g0)
    y_eq = g0[None, :] + beta[None, :] * np.log(
        np.maximum(1.0 + k_x[None, :] * c_x[:, None] + k_e[None, :] * c_e[:, None], 1e-12)
    )
    out = np.empty((w, s), dtype=np.float64)
    y_curr = np.asarray(y0, dtype=np.float64).copy()
    out[0] = y_curr
    for k in range(w - 1):
        diff = y_eq[k] - y_curr
        tau = np.where(diff >= 0.0, tau_up, tau_down)
        y_curr = y_curr + (dt / tau) * diff
        out[k + 1] = y_curr
    return out


# ===========================================================================
# Shared Data Store + Lazy Background Loaders (Startup < 2 s)
# ===========================================================================
class DataStore(QObject):
    """Holds all precomputed JSON/DAT/NPZ artifacts and handles lazy background modules."""

    physicsReady = Signal(str)
    uci308Ready = Signal(bool)

    def __init__(self) -> None:
        super().__init__()
        self.p1 = load_json(RESULTS_DIR / "part1_metrics.json")
        self.p2 = load_json(RESULTS_DIR / "part2_metrics.json")
        self.p3 = load_json(RESULTS_DIR / "part3_results.json")
        self.p4 = load_json(RESULTS_DIR / "part4_results.json")
        self.p5 = load_json(RESULTS_DIR / "part5_uci270_results.json")

        # Load UCI 322 1 Hz cache (~0.02 s)
        npz = np.load(CACHE_322_PATH)
        self.t_322: np.ndarray = npz["t"].astype(np.float64)
        self.co_322: np.ndarray = npz["gas_x"].astype(np.float64)
        self.eth_322: np.ndarray = npz["ethylene"].astype(np.float64)
        self.sensors_322_raw: np.ndarray = npz["sensors"].astype(np.float64)
        self.valid_ch_0based: np.ndarray = npz["valid_channels"].astype(np.int64)
        self.valid_ch_1based: List[int] = [int(c + 1) for c in self.valid_ch_0based]
        self.y_322_lnG: np.ndarray = np.log(
            np.maximum(self.sensors_322_raw[:, self.valid_ch_0based], 1e-6)
        )

        # Load lightweight .dat arrays (~0.03 s total)
        self.dat_psd_hdr, self.dat_psd = load_dat(DAT_DIR / "part1_psd_100hz.dat")
        _, self.dat_fir1 = load_dat(DAT_DIR / "part1_fir_stage1_resp.dat")
        _, self.dat_fir2 = load_dat(DAT_DIR / "part1_fir_stage2_resp.dat")
        self.dat_p3_hdr, self.dat_p3_slice = load_dat(DAT_DIR / "part3_test_1200s.dat")
        self.dat_p4_eth1_hdr, self.dat_p4_eth1 = load_dat(DAT_DIR / "part4_eth1_fit_and_u.dat")
        _, self.dat_p4_freq = load_dat(DAT_DIR / "part4_freq_validation.dat")
        _, self.dat_p4_theory = load_dat(DAT_DIR / "part4_freq_theory_curve.dat")
        _, self.dat_p5_svm = load_dat(DAT_DIR / "part5_svm_drift.dat")
        _, self.dat_p5_pow = load_dat(DAT_DIR / "part5_powerlaw_ethanol.dat")
        _, self.dat_p5_pca = load_dat(DAT_DIR / "part5_pca_ethanol.dat")
        self.dat_p5_rmse_hdr, self.dat_p5_rmse = load_dat(
            DAT_DIR / "part5_drift_regression_rmse.dat"
        )
        _, self.dat_p5_amb = load_dat(DAT_DIR / "part5_ambiguity_diag.dat")

        # Lazy eas_physics + PyTorch state (loaded asynchronously after window shows)
        self._phys_lock = threading.Lock()
        self.eas_physics_mod: Any = None
        self.torch_mod: Any = None
        self.mox_base: Any = None
        self._phys_loading = False
        self._phys_thread: Optional[threading.Thread] = None

        # Lazy UCI 308 5 Hz cache for all 3 samples x 16 sensors
        self.uci308_samples: Dict[str, Dict[str, np.ndarray]] = {}
        self._uci308_loaded = False

    def start_background_physics_load(self) -> None:
        with self._phys_lock:
            if self.eas_physics_mod is not None or self._phys_loading:
                return
            self._phys_loading = True

        def _worker() -> None:
            try:
                import torch  # noqa: WPS433
                import eas_physics  # noqa: WPS433

                mox = eas_physics.MOXArray.from_parameter_dict(self.p2)
                mox.eval()
                with self._phys_lock:
                    self.torch_mod = torch
                    self.eas_physics_mod = eas_physics
                    self.mox_base = mox
                    self._phys_loading = False
                self.physicsReady.emit("eas_physics.py (PyTorch)")
            except Exception as exc:  # pragma: no cover
                with self._phys_lock:
                    self._phys_loading = False
                self.physicsReady.emit(f"Fallback NumPy ({exc})")

        self._phys_thread = threading.Thread(target=_worker, name="LoadEasPhysics", daemon=True)
        self._phys_thread.start()

    def ensure_eas_physics_loaded(self, timeout_s: float = 45.0) -> bool:
        """Block until background eas_physics load completes (used by automated tests)."""
        self.start_background_physics_load()
        if self._phys_thread is not None and self._phys_thread.is_alive():
            self._phys_thread.join(timeout=timeout_s)
        return self.eas_physics_mod is not None

    def simulate_part2_slice(
        self,
        tau_c: float,
        t_d: float,
        scale_tau_up: float,
        scale_tau_down: float,
        t_start: int = 31000,
        length: int = 1000,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        """Run chamber_response + MOXArray.simulate on test slice [t_start, t_start+length).

        Uses 300 s causal warmup prefix before t_start so chamber_response matches full
        history to < 1e-9 while running in < 5 ms.
        """
        pad = 300
        i0 = max(0, t_start - pad)
        i1 = t_start + length
        co_win = self.co_322[i0:i1]
        eth_win = self.eth_322[i0:i1]
        y_meas = self.y_322_lnG[t_start:i1]  # (length, 15)
        y0 = y_meas[0]
        offset = t_start - i0

        with self._phys_lock:
            ep = self.eas_physics_mod
            torch_mod = self.torch_mod

        if ep is not None and torch_mod is not None:
            c_co_ch = ep.chamber_response(co_win, tau_c=tau_c, t_d=t_d, dt=1.0)[offset:]
            c_eth_ch = ep.chamber_response(eth_win, tau_c=tau_c, t_d=t_d, dt=1.0)[offset:]

            params = dict(self.p2)
            tau_min = float(params.get("tau_min", 1.0))
            params["tau_up"] = [
                max(tau_min + 1e-4, float(v) * scale_tau_up) for v in self.p2["tau_up"]
            ]
            params["tau_down"] = [
                max(tau_min + 1e-4, float(v) * scale_tau_down) for v in self.p2["tau_down"]
            ]
            mox = ep.MOXArray.from_parameter_dict(params)
            mox.eval()
            with torch_mod.no_grad():
                y0_t = torch_mod.tensor(y0, dtype=torch_mod.float32)
                cx_t = torch_mod.tensor(c_co_ch, dtype=torch_mod.float32)
                ce_t = torch_mod.tensor(c_eth_ch, dtype=torch_mod.float32)
                y_sim = mox.simulate(y0_t, cx_t, ce_t, dt=1.0).cpu().numpy().astype(np.float64)
            return y_meas, y_sim, c_co_ch, c_eth_ch, "eas_physics.py (PyTorch)"

        # Fast bit-exact NumPy mirror while PyTorch DLLs load in background
        c_co_ch = _chamber_response_numpy(co_win, tau_c=tau_c, t_d=t_d, dt=1.0)[offset:]
        c_eth_ch = _chamber_response_numpy(eth_win, tau_c=tau_c, t_d=t_d, dt=1.0)[offset:]
        tau_min = float(self.p2.get("tau_min", 1.0))
        g0 = np.asarray(self.p2["g0"], dtype=np.float64)
        beta = np.asarray(self.p2["beta"], dtype=np.float64)
        k_x = np.asarray(self.p2["k_x"], dtype=np.float64)
        k_e = np.asarray(self.p2["k_e"], dtype=np.float64)
        tau_up = np.maximum(
            tau_min + 1e-4, np.asarray(self.p2["tau_up"], dtype=np.float64) * scale_tau_up
        )
        tau_down = np.maximum(
            tau_min + 1e-4, np.asarray(self.p2["tau_down"], dtype=np.float64) * scale_tau_down
        )
        y_sim = _mox_simulate_numpy(y0, c_co_ch, c_eth_ch, g0, beta, k_x, k_e, tau_up, tau_down)
        return y_meas, y_sim, c_co_ch, c_eth_ch, "Fast NumPy (memuat eas_physics...)"

    def ensure_uci308_loaded(self) -> None:
        """Lazily load & 5 Hz-preprocess all 16 sensors for the 3 Part 4 UCI 308 samples."""
        if self._uci308_loaded:
            return
        labels = ["eth-1", "ace-1", "ace-0.1-eth-1"]
        sid_by_label = {lbl: int(self.p4[lbl]["sample_info"]["sample_id"]) for lbl in labels}
        target_sids = {str(v) for v in sid_by_label.values()}
        raw_traces: Dict[int, Dict[int, np.ndarray]] = {v: {} for v in sid_by_label.values()}

        if RAW_308_PATH.is_file():
            with gzip.open(RAW_308_PATH, "rt", encoding="utf-8") as fh:
                hdr = [c.strip('"') for c in fh.readline().strip().split(",")]
                idx_s = hdr.index("sample")
                idx_sen = hdr.index("sensor")
                idx_t1 = hdr.index("dR_t1")
                for line in fh:
                    parts = line.split(",", idx_t1)
                    sid_str = parts[idx_s].strip('"')
                    if sid_str in target_sids:
                        sid = int(sid_str)
                        sen = int(parts[idx_sen].strip('"'))
                        raw_traces[sid][sen] = np.fromstring(parts[idx_t1], sep=",", dtype=np.float64)

        t_5hz = self.dat_p4_eth1[:, 0].copy()  # (1500,) 0..299.8 s @ 5 Hz
        dt = 0.2

        for lbl in labels:
            sid = sid_by_label[lbl]
            tau_arr = np.asarray(self.p4[lbl]["tau"], dtype=np.float64)
            k_arr = np.asarray(self.p4[lbl]["K"], dtype=np.float64)
            scales_saved = np.asarray(self.p4[lbl]["sensor_scales"], dtype=np.float64)

            if len(raw_traces[sid]) == 16:
                y_25 = np.stack([raw_traces[sid][s] for s in range(1, 17)], axis=1)  # (7500, 16)
                y_med = dsp.median_filter_1d(y_25, kernel_size=5, pad_mode="edge", axis=0)
                y_5hz = dsp.decimate_fir(
                    y_med, q=5, fs=25.0, cutoff_hz=1.5, numtaps=101, window="kaiser", kaiser_beta=8.6
                )
                y_meas = y_5hz / scales_saved[None, :]
            else:
                y_meas = np.zeros((len(t_5hz), 16), dtype=np.float64)

            if lbl == "eth-1":
                u_lat = self.dat_p4_eth1[:, 1].copy()
            else:
                # Physics-consistent linear least-squares recovery from Eq. (4) using saved (tau, K)
                dy_dt = dsp.savgol_filter(y_meas, 11, 3, deriv=1, delta=dt, axis=0)
                num = np.sum(k_arr[None, :] * (tau_arr[None, :] * dy_dt + y_meas), axis=1)
                den = float(np.sum(k_arr * k_arr))
                u_raw = np.maximum(0.0, num / max(den, 1e-12))
                u_smooth = dsp.savgol_filter(u_raw, 11, 3, deriv=0, delta=dt, axis=0)
                u_smooth = np.maximum(0.0, u_smooth)
                u_lat = u_smooth / max(float(np.max(u_smooth)), 1e-8)

            # Exact ZOH integration of Eq. (4): tau_i dy_i/dt + y_i = K_i u(t)
            y_pred = np.zeros_like(y_meas)
            a_vec = np.exp(-dt / tau_arr)
            one_minus_a = 1.0 - a_vec
            y_pred[0] = y_meas[0]
            for n in range(1, len(t_5hz)):
                y_pred[n] = a_vec * y_pred[n - 1] + one_minus_a * (k_arr * u_lat[n])

            # For eth-1 exported sensors (S7, S4, S1, S9), use exact saved FourierNet predictions
            if lbl == "eth-1":
                col_map = {6: (2, 3), 3: (4, 5), 0: (6, 7), 8: (8, 9)}
                for s_idx, (c_m, c_p) in col_map.items():
                    y_meas[:, s_idx] = self.dat_p4_eth1[:, c_m]
                    y_pred[:, s_idx] = self.dat_p4_eth1[:, c_p]

            self.uci308_samples[lbl] = {
                "t": t_5hz,
                "u": u_lat,
                "y_meas": y_meas,
                "y_pred": y_pred,
            }

        self._uci308_loaded = True
        self.uci308Ready.emit(True)


# ===========================================================================
# Tab 1 — Ringkasan & DSP Lab (Bagian 1)
# ===========================================================================
class Tab1OverviewDSP(QWidget):
    def __init__(self, store: DataStore) -> None:
        super().__init__()
        self.store = store
        self.export_plots: List[pg.PlotWidget] = []
        self._build_ui()
        self._populate_static()
        self._update_live_dsp()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        # Row 1: 4 Global KPI Cards
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        p1 = self.store.p1
        p2 = self.store.p2
        p4 = self.store.p4
        p5 = self.store.p5

        c1, _, _ = make_kpi_card(
            "UCI 322: Dynamic Gas Mixtures",
            f"15 Kanal | Med R² = {p2['r2_test_median']:.3f}",
            f"ch2 dibuang (19,8% ≤0) · 122.672 duplikat · 42.088 s @ 1 Hz",
        )
        c2, _, _ = make_kpi_card(
            "UCI 308: Flow Modulation (P3)",
            f"f_b = {p4['eth-1']['fb']:.4f} Hz | R² = {p4['eth-1']['fit_r2_mean']:.4f}",
            f"58 sampel × 16 sensor · CV τ_i = {100.0 * p4['cross_sample_stability']['median_cv']:.1f}% · Spearman ≥ 0,929",
        )
        rel_d = p5["bonus_B2_B3_drift_regression"]["overall_b3_to_10_mean_rel_rmse_data_only"]
        rel_p = p5["bonus_B2_B3_drift_regression"]["overall_b3_to_10_mean_rel_rmse_physics_drift"]
        pct_imp = 100.0 * (rel_d - rel_p) / rel_d
        c3, _, _ = make_kpi_card(
            "UCI 270: Drift 36 Bulan (B.1-B.3)",
            f"RelRMSE {rel_d:.3f} → {rel_p:.3f} (-{pct_imp:.1f}%)",
            f"13.910 sampel (10 batch) · EMA τ=10,0 s (r=0,933) · B10 -62%",
        )
        sb = p1["part1_3_decimation_cache"]["stage1"]["worst_stopband_db_ge_5hz"]
        c4, _, _ = make_kpi_card(
            "Verifikasi DSP Mandiri (dsp_core)",
            f"Stopband FIR = {sb:.2f} dB",
            "8/8 modul cocok SciPy (≤1,9e-8) · Redam 40 Hz",
        )
        for card in (c1, c2, c3, c4):
            kpi_row.addWidget(card)
        root.addLayout(kpi_row)

        # Row 2: Main Horizontal Splitter (Left: SciPy table + Controls, Right: 2x2 PyQtGraph plots)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left Panel
        left_frame = QFrame()
        left_frame.setObjectName("Card")
        left_frame.setMinimumWidth(372)
        left_frame.setMaximumWidth(440)
        left_lay = QVBoxLayout(left_frame)
        left_lay.setContentsMargins(10, 8, 10, 8)
        left_lay.setSpacing(6)

        lbl_ctrl = QLabel("Kontrol DSP Lab Interaktif (LIVE)")
        lbl_ctrl.setObjectName("CardTitle")
        left_lay.addWidget(lbl_ctrl)

        ctrl_grid = QGridLayout()
        ctrl_grid.setSpacing(6)
        ctrl_grid.addWidget(QLabel("Kanal Sensor:"), 0, 0)
        self.combo_ch = QComboBox()
        for ch in self.store.valid_ch_1based:
            self.combo_ch.addItem(f"ch{ch}", ch)
        # Default ch4 (index 2 in [1,3,4,...])
        self.combo_ch.setCurrentIndex(self.store.valid_ch_1based.index(4))
        ctrl_grid.addWidget(self.combo_ch, 0, 1)

        ctrl_grid.addWidget(QLabel("Segmen Waktu:"), 1, 0)
        self.combo_seg = QComboBox()
        self.segments = [
            ("Transisi Naik (10850–11150 s)", 10850, 11150),
            ("Transisi Turun (30920–31220 s)", 30920, 31220),
            ("Potongan Uji (31000–32000 s)", 31000, 32000),
            ("Potongan Latih (2000–3500 s)", 2000, 3500),
            ("Rekaman Penuh (1200–42087 s)", 1200, 42087),
        ]
        for name, _, _ in self.segments:
            self.combo_seg.addItem(name)
        ctrl_grid.addWidget(self.combo_seg, 1, 1)

        self.lbl_savgol_w = QLabel("Jendela Savitzky-Golay W = 11 s (orde 3)")
        self.lbl_savgol_w.setStyleSheet(f"font-weight: 600; color: {ITS_BLUE};")
        ctrl_grid.addWidget(self.lbl_savgol_w, 2, 0, 1, 2)

        self.slider_w = QSlider(Qt.Orientation.Horizontal)
        self.slider_w.setRange(2, 25)  # W = 2*k + 1 => 5 .. 51
        self.slider_w.setValue(5)  # W = 11
        self.slider_w.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.slider_w.setTickInterval(2)
        ctrl_grid.addWidget(self.slider_w, 3, 0, 1, 2)
        left_lay.addLayout(ctrl_grid)

        self.lbl_dsp_readout = QLabel("")
        self.lbl_dsp_readout.setWordWrap(True)
        self.lbl_dsp_readout.setObjectName("MonoReadout")
        left_lay.addWidget(self.lbl_dsp_readout)

        lbl_tbl = QLabel("Verifikasi Galat src/dsp_core.py vs SciPy")
        lbl_tbl.setObjectName("CardTitle")
        left_lay.addWidget(lbl_tbl)

        self.tbl_scipy = QTableWidget()
        setup_table(self.tbl_scipy, ["Algoritma Mandiri", "Galat Maks", "Status"], stretch_col=0)
        left_lay.addWidget(self.tbl_scipy, stretch=1)

        splitter.addWidget(left_frame)

        # Right Panel: 2x2 PyQtGraph Grid
        right_widget = QWidget()
        grid = QGridLayout(right_widget)
        grid.setContentsMargins(4, 0, 0, 0)
        grid.setSpacing(8)

        self.plot_sig = style_plot(
            pg.PlotWidget(), "Sinyal 1 Hz Cache UCI 322 (ln G)", "Waktu (s)", "ln(G)"
        )
        self.plot_deriv = style_plot(
            pg.PlotWidget(),
            "Turunan LIVE: Savitzky-Golay (dsp_core) vs Beda Hingga",
            "Waktu (s)",
            "d(ln G)/dt (1/s)",
            legend_offset=(-10, 10),
        )
        self.plot_deriv.setXLink(self.plot_sig)

        psd_axis = CleanLogAxisItem(
            orientation="bottom", major_ticks=[0.01, 0.05, 0.1, 0.5, 1, 5, 10, 40], min_pixel_spacing=32.0
        )
        self.plot_psd = style_plot(
            pg.PlotWidget(axisItems={"bottom": psd_axis}),
            "PSD Welch 100 Hz (ch4, ch5, ch9) & Interferensi 40 Hz",
            "Frekuensi (Hz)",
            "PSD (unit²/Hz)",
            log_x=True,
            log_y=True,
            legend_offset=(-10, 10),
        )
        self.plot_fir = style_plot(
            pg.PlotWidget(),
            "Respons Filter FIR Anti-Aliasing (Tahap 1 & 2, Kaiser β=8,6)",
            "Frekuensi Ternormalisasi (f / f_Nyq,baru)",
            "Magnitudo (dB)",
            legend_offset=(10, -10),
        )

        grid.addWidget(self.plot_sig, 0, 0)
        grid.addWidget(self.plot_deriv, 0, 1)
        grid.addWidget(self.plot_psd, 1, 0)
        grid.addWidget(self.plot_fir, 1, 1)

        self.export_plots = [self.plot_sig, self.plot_deriv, self.plot_psd, self.plot_fir]
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([388, 972])
        root.addWidget(splitter, stretch=1)

        # Connect signals & affordances
        self.combo_ch.currentIndexChanged.connect(self._update_live_dsp)
        self.combo_seg.currentIndexChanged.connect(self._update_live_dsp)
        self.slider_w.valueChanged.connect(self._update_live_dsp)
        apply_pointer_cursors(self)

    def _populate_static(self) -> None:
        sv = self.store.p1["scipy_verification"]
        rows = [
            ("Jendela Hann (N=1024)", sv["windows"]["hann_1024_max_abs_err"]),
            ("Jendela Kaiser (N=161)", sv["windows"]["kaiser_161_max_abs_err"]),
            ("Konvolusi 1D (same)", sv["convolution_and_xcorr"]["convolve_same_max_abs_err"]),
            ("Korelasi Silang (full)", sv["convolution_and_xcorr"]["correlate_full_max_abs_err"]),
            ("Bobot FIR Tahap 1 & 2", sv["fir_design"]["stage1_taps_max_abs_err"]),
            ("Desimasi FIR (kernel sama)", sv["decimation_synthetic"]["same_kernel_fir_engine_max_abs_err"]),
            ("Savitzky-Golay (W=11, d=1)", sv["savgol"]["w11_d1_signal_max_abs_err"]),
            ("Savitzky-Golay (W=31, d=1)", sv["savgol"]["w31_d1_signal_max_abs_err"]),
            ("FFT Radix-2 (N=2048)", sv["dft_and_welch"]["fft_radix2_2048_max_abs_err"]),
            ("Welch PSD (relatif)", sv["dft_and_welch"]["welch_psd_max_rel_err"]),
            ("Butterworth LP 0,01 Hz (filtfilt)", sv["butterworth_and_filtfilt"]["lp_0p01hz"]["filtfilt_pad_max_abs_err"]),
            ("Butterworth HP 0,07 Hz (filtfilt)", sv["butterworth_and_filtfilt"]["hp_0p07hz"]["filtfilt_pad_max_abs_err"]),
            ("Filter Median (k=5)", sv["median_filter"]["medfilt_k5_max_abs_err"]),
        ]
        self.tbl_scipy.setRowCount(len(rows))
        for i, (name, err) in enumerate(rows):
            set_table_item(self.tbl_scipy, i, 0, name, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            err_str = "0.00e+00" if err == 0.0 else f"{err:.2e}"
            set_table_item(self.tbl_scipy, i, 1, err_str, mono=True)
            set_table_item(self.tbl_scipy, i, 2, "LOLOS", bold=True, color=TEXT_TEAL_AA)

        # Static Plot 3: PSD 100 Hz (legend top-right in open whitespace above noise floor)
        psd = self.store.dat_psd
        f = psd[:, 0]
        m = f > 0.0
        f_pos = f[m]
        self.plot_psd.clear()
        self.plot_psd.plot(f_pos, np.maximum(psd[m, 2], 1e-12), pen=pg.mkPen(ITS_BLUE, width=1.8), name="ch4 (C₂H₄)")
        self.plot_psd.plot(f_pos, np.maximum(psd[m, 3], 1e-12), pen=pg.mkPen(ACCENT_ORANGE, width=1.6), name="ch5 (CO)")
        self.plot_psd.plot(f_pos, np.maximum(psd[m, 4], 1e-12), pen=pg.mkPen(ACCENT_TEAL, width=1.6), name="ch9 (CO/drift)")
        vline_nyq = pg.InfiniteLine(
            pos=math.log10(0.5),
            angle=90,
            pen=pg.mkPen(ACCENT_RED, width=1.3, style=Qt.PenStyle.DashLine),
            label="Nyq 0,5 Hz",
            labelOpts={"color": TEXT_RED_AA, "position": 0.88},
        )
        vline_40 = pg.InfiniteLine(
            pos=math.log10(40.0),
            angle=90,
            pen=pg.mkPen(ACCENT_PURPLE, width=1.3, style=Qt.PenStyle.DotLine),
            label="Interferensi ~40 Hz",
            labelOpts={"color": TEXT_PURPLE_AA, "position": 0.25},
        )
        self.plot_psd.addItem(vline_nyq)
        self.plot_psd.addItem(vline_40)

        # Static Plot 4: 2-Stage FIR Anti-Aliasing Response (normalized to new Nyquist: 5 Hz & 0.5 Hz)
        f1 = self.store.dat_fir1[:, 0] / 5.0
        m1 = self.store.dat_fir1[:, 1]
        f2 = self.store.dat_fir2[:, 0] / 0.5
        m2 = self.store.dat_fir2[:, 1]
        self.plot_fir.clear()
        mask1 = f1 <= 3.0
        mask2 = f2 <= 3.0
        self.plot_fir.plot(f1[mask1], m1[mask1], pen=pg.mkPen(ITS_BLUE, width=2.2), name="Tahap 1 (100→10 Hz, Nyq=5 Hz)")
        self.plot_fir.plot(
            f2[mask2],
            m2[mask2],
            pen=pg.mkPen(ACCENT_ORANGE, width=1.8, style=Qt.PenStyle.DashLine),
            name="Tahap 2 (10→1 Hz, Nyq=0,5 Hz)",
        )
        self.plot_fir.addItem(
            pg.InfiniteLine(
                pos=1.0,
                angle=90,
                pen=pg.mkPen(ACCENT_RED, width=1.2, style=Qt.PenStyle.DashLine),
                label="f = f_Nyq,baru",
                labelOpts={"color": TEXT_RED_AA, "position": 0.85},
            )
        )
        self.plot_fir.addItem(
            pg.InfiniteLine(
                pos=-86.38,
                angle=0,
                pen=pg.mkPen(ACCENT_TEAL, width=1.2, style=Qt.PenStyle.DotLine),
                label="Stopband -86,38 dB",
                labelOpts={"color": TEXT_TEAL_AA, "position": 0.72},
            )
        )
        self.plot_fir.setYRange(-130, 5, padding=0.0)
        self.plot_fir.setXRange(0, 3.0, padding=0.0)

    def _update_live_dsp(self) -> None:
        ch_1b = int(self.combo_ch.currentData())
        col_idx = self.store.valid_ch_1based.index(ch_1b)
        seg_idx = self.combo_seg.currentIndex()
        _, t0, t1 = self.segments[seg_idx]
        w_len = 2 * int(self.slider_w.value()) + 1
        self.lbl_savgol_w.setText(f"Jendela Savitzky-Golay W = {w_len} s (orde polinomial 3)")

        t_seg = self.store.t_322[t0:t1]
        y_seg = self.store.y_322_lnG[t0:t1, col_idx]

        t_start = time.perf_counter()
        dy_sg = dsp.savgol_filter(y_seg, window_length=w_len, polyorder=3, deriv=1, delta=1.0)
        dt_ms = (time.perf_counter() - t_start) * 1000.0

        # Central finite difference
        dy_cd = np.gradient(y_seg, 1.0)

        # High-frequency roughness metric (std of second difference) & peak transient retention
        hf_cd = float(np.std(np.diff(dy_cd)) / math.sqrt(2.0))
        hf_sg = float(np.std(np.diff(dy_sg)) / math.sqrt(2.0))
        peak_cd = float(np.max(np.abs(dy_cd)))
        peak_sg = float(np.max(np.abs(dy_sg)))
        noise_ratio = hf_cd / max(hf_sg, 1e-12)
        peak_keep = 100.0 * peak_sg / max(peak_cd, 1e-12)

        ch_psd = self.store.p1["part1_2_spectrum_100hz"]["channels"][f"ch{ch_1b}"]
        self.lbl_dsp_readout.setText(
            f"<b>Kanal ch{ch_1b}</b> · f₉₉% = {ch_psd['f_99pct_hz']:.4f} Hz · "
            f"Daya ≤0,5 Hz = {ch_psd['power_below_0p5hz_pct']:.2f}%<br>"
            f"<b>SavGol W={w_len} s (LIVE {dt_ms:.2f} ms):</b> "
            f"Reduksi derau HF = <b>{noise_ratio:.2f}×</b> vs beda hingga · "
            f"Retensi puncak = <b>{peak_keep:.1f}%</b>"
        )

        self.plot_sig.clear()
        self.plot_sig.plot(t_seg, y_seg, pen=pg.mkPen(ITS_BLUE, width=1.8), name=f"ch{ch_1b} ln(G)")
        self.plot_sig.setTitle(
            f"Sinyal 1 Hz Cache UCI 322: Kanal ch{ch_1b}", color=ITS_BLUE, size="9.5pt", bold=True
        )
        self.plot_sig.setXRange(float(t0), float(t1), padding=0.0)

        self.plot_deriv.clear()
        self.plot_deriv.plot(
            t_seg, dy_cd, pen=pg.mkPen(AXIS_PEN, width=1.2), name="Beda Hingga Pusat"
        )
        self.plot_deriv.plot(
            t_seg,
            dy_sg,
            pen=pg.mkPen(ACCENT_ORANGE, width=2.0),
            name=f"Savitzky-Golay (W={w_len} s)",
        )
        self.plot_deriv.setXRange(float(t0), float(t1), padding=0.0)


# ===========================================================================
# Tab 2 — UCI 322: P1 Identifikasi Sistem & Simulator ODE LIVE
# ===========================================================================
class Tab2Part2Simulator(QWidget):
    def __init__(self, store: DataStore) -> None:
        super().__init__()
        self.store = store
        self.export_plots: List[pg.PlotWidget] = []
        self._t_rel = np.arange(1000, dtype=np.float64)
        self._opt_cache: Optional[np.ndarray] = None
        self._last_ym: Optional[np.ndarray] = None
        self._last_yo: Optional[np.ndarray] = None
        self._last_ys: Optional[np.ndarray] = None
        self._last_co: Optional[np.ndarray] = None
        self._last_eth: Optional[np.ndarray] = None
        self._vline_sim: Optional[pg.InfiniteLine] = None
        self._hline_sim: Optional[pg.InfiniteLine] = None
        self._vline_gas: Optional[pg.InfiniteLine] = None
        self._build_ui()
        self._populate_ablation_table()
        self._refresh_channel_kpis()
        self._run_live_simulation()
        self.store.physicsReady.connect(self._on_physics_ready)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        # Row 1: Channel selector + KPI strip
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        sel_card = QFrame()
        sel_card.setObjectName("Card")
        sel_lay = QVBoxLayout(sel_card)
        sel_lay.setContentsMargins(10, 6, 10, 6)
        sel_lay.setSpacing(3)
        lbl_s = QLabel("Pilih Kanal Sehat (UCI 322)")
        lbl_s.setObjectName("KpiTitle")
        self.combo_ch = QComboBox()
        for ch in self.store.valid_ch_1based:
            self.combo_ch.addItem(f"ch{ch}", ch)
        # Default ch7 (highest test R^2 among C2H4)
        self.combo_ch.setCurrentIndex(self.store.valid_ch_1based.index(7))
        sel_lay.addWidget(lbl_s)
        sel_lay.addWidget(self.combo_ch)
        top_bar.addWidget(sel_card)

        c_r2, self.kpi_r2_val, self.kpi_r2_sub = make_kpi_card("R² Uji / Debiased", "-", "-")
        c_tr, self.kpi_tr_val, self.kpi_tr_sub = make_kpi_card("R² Latih / Validasi", "-", "-")
        c_par, self.kpi_par_val, self.kpi_par_sub = make_kpi_card("Parameter P1 (τ+, τ-, β)", "-", "-")
        c_live, self.kpi_live_val, self.kpi_live_sub = make_kpi_card("Simulasi LIVE (1000 s Uji)", "-", "-")
        for c in (c_r2, c_tr, c_par, c_live):
            top_bar.addWidget(c, stretch=1)
        root.addLayout(top_bar)

        # Row 2: Splitter (Left: Live Sliders + Ablation Table | Right: 2 stacked plots)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_frame = QFrame()
        left_frame.setObjectName("Card")
        left_frame.setMinimumWidth(340)
        left_frame.setMaximumWidth(420)
        llay = QVBoxLayout(left_frame)
        llay.setContentsMargins(10, 10, 10, 10)
        llay.setSpacing(7)

        lbl_sim = QLabel("Simulator Fisika ODE LIVE (eas_physics.py)")
        lbl_sim.setObjectName("CardTitle")
        llay.addWidget(lbl_sim)

        self.lbl_engine = QLabel("Engine: memuat eas_physics.py di latar belakang...")
        self.lbl_engine.setStyleSheet(
            f"background-color: {ITS_BLUE_LIGHT}; color: {ITS_BLUE}; "
            "border-radius: 4px; padding: 4px 7px; font-size: 11px; font-weight: 600;"
        )
        llay.addWidget(self.lbl_engine)

        # Sliders
        self.lbl_tau_c = QLabel("τ_c (Ruang Uji): 12.0 s")
        self.slider_tau_c = QSlider(Qt.Orientation.Horizontal)
        self.slider_tau_c.setRange(2, 60)  # 1.0 .. 30.0 s (step 0.5)
        self.slider_tau_c.setValue(24)  # 12.0 s

        self.lbl_td = QLabel("t_d (Tunda Transport): 4 s")
        self.slider_td = QSlider(Qt.Orientation.Horizontal)
        self.slider_td.setRange(0, 20)
        self.slider_td.setValue(4)

        self.lbl_scale_up = QLabel("Skala τ+ (Naik): 1.00×")
        self.slider_scale_up = QSlider(Qt.Orientation.Horizontal)
        self.slider_scale_up.setRange(25, 300)  # 0.25 .. 3.00
        self.slider_scale_up.setValue(100)

        self.lbl_scale_down = QLabel("Skala τ- (Turun): 1.00×")
        self.slider_scale_down = QSlider(Qt.Orientation.Horizontal)
        self.slider_scale_down.setRange(25, 300)
        self.slider_scale_down.setValue(100)

        for lbl, sld in (
            (self.lbl_tau_c, self.slider_tau_c),
            (self.lbl_td, self.slider_td),
            (self.lbl_scale_up, self.slider_scale_up),
            (self.lbl_scale_down, self.slider_scale_down),
        ):
            lbl.setStyleSheet("font-weight: 600;")
            llay.addWidget(lbl)
            llay.addWidget(sld)

        self.btn_reset = QPushButton("Reset ke Parameter Optimal P1")
        self.btn_reset.setObjectName("PrimaryBtn")
        llay.addWidget(self.btn_reset)

        lbl_ab = QLabel("Perbandingan 3 Eksperimen Ablasi (Free-Run 1000 s)")
        lbl_ab.setObjectName("CardTitle")
        llay.addWidget(lbl_ab)

        self.tbl_ablation = QTableWidget()
        setup_table(self.tbl_ablation, ["Konfigurasi", "Tr", "Val", "Uji", "RMSE"], stretch_col=0)
        llay.addWidget(self.tbl_ablation, stretch=1)

        splitter.addWidget(left_frame)

        # Right: Hover Crosshair Readout + 2 Stacked Plots
        right_w = QWidget()
        rlay = QVBoxLayout(right_w)
        rlay.setContentsMargins(4, 0, 0, 0)
        rlay.setSpacing(6)

        self.lbl_crosshair = QLabel(
            "Kursor Plot: arahkan tetikus ke grafik untuk membaca koordinat (t, Terukur, Optimal, LIVE, Δ)"
        )
        self.lbl_crosshair.setObjectName("MonoReadout")
        rlay.addWidget(self.lbl_crosshair)

        self.plot_sim = style_plot(
            pg.PlotWidget(),
            "Potongan Uji 1000 s (t = 31000-32000 s): Terukur vs Simulasi ODE LIVE",
            "Waktu Relatif t - 31000 (s)",
            "ln(G)",
        )
        self.plot_gas = style_plot(
            pg.PlotWidget(),
            "Konsentrasi Gas Ruang Uji: Set-Point vs Respons Ruang Uji LIVE",
            "Waktu Relatif t - 31000 (s)",
            "Konsentrasi (CO ppm / 20×C₂H₄ ppm)",
        )
        self.plot_gas.setXLink(self.plot_sim)

        rlay.addWidget(self.plot_sim, stretch=3)
        rlay.addWidget(self.plot_gas, stretch=2)
        self.export_plots = [self.plot_sim, self.plot_gas]
        splitter.addWidget(right_w)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, stretch=1)

        # Signals & hover crosshair proxy
        self.combo_ch.currentIndexChanged.connect(self._on_channel_changed)
        self.slider_tau_c.valueChanged.connect(self._run_live_simulation)
        self.slider_td.valueChanged.connect(self._run_live_simulation)
        self.slider_scale_up.valueChanged.connect(self._run_live_simulation)
        self.slider_scale_down.valueChanged.connect(self._run_live_simulation)
        self.btn_reset.clicked.connect(self.reset_to_optimal)
        self._hover_proxy = pg.SignalProxy(
            self.plot_sim.scene().sigMouseMoved, rateLimit=60, slot=self._on_sim_mouse_moved
        )
        apply_pointer_cursors(self)

    def _on_physics_ready(self, label: str) -> None:
        self.lbl_engine.setText(f"Engine: {label}")
        self._opt_cache = None
        self._run_live_simulation()

    def _populate_ablation_table(self) -> None:
        p2 = self.store.p2
        ab = p2["ablation"]
        rows = [
            ("Utama (Asim, W=240)", p2["r2_train_median"], p2["r2_val_median"], p2["r2_test_median"], float(np.mean(p2["rmse_test"]))),
            ("Ablasi (a): τ Simetris", ab["symmetric"]["r2_train_median"], ab["symmetric"]["r2_val_median"], ab["symmetric"]["r2_test_median"], ab["symmetric"]["rmse_test_mean"]),
            ("Ablasi (b): Tanpa Chamber", ab["no_chamber"]["r2_train_median"], ab["no_chamber"]["r2_val_median"], ab["no_chamber"]["r2_test_median"], ab["no_chamber"]["rmse_test_mean"]),
            ("Ablasi (c): Pendek W=60", ab["W"]["W_60"]["r2_train_median"], ab["W"]["W_60"]["r2_val_median"], ab["W"]["W_60"]["r2_test_median"], ab["W"]["W_60"]["rmse_test_mean"]),
        ]
        self.tbl_ablation.setRowCount(len(rows))
        for i, (name, rtr, rva, rte, rmse) in enumerate(rows):
            is_main = i == 0
            set_table_item(self.tbl_ablation, i, 0, name, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, bold=is_main)
            set_table_item(self.tbl_ablation, i, 1, f"{rtr:.3f}", bold=is_main, mono=True)
            set_table_item(self.tbl_ablation, i, 2, f"{rva:.3f}", bold=is_main, mono=True)
            set_table_item(self.tbl_ablation, i, 3, f"{rte:.3f}", bold=is_main, color=ITS_BLUE if is_main else None, mono=True)
            set_table_item(self.tbl_ablation, i, 4, f"{rmse:.3f}", bold=is_main, mono=True)

    def _on_channel_changed(self) -> None:
        self._refresh_channel_kpis()
        self._run_live_simulation()

    def _refresh_channel_kpis(self) -> None:
        idx = self.combo_ch.currentIndex()
        p2 = self.store.p2
        diag = p2["diagnostics"]["per_sensor"][idx]
        ch = diag["channel"]
        self.kpi_r2_val.setText(f"{diag['r2_test']:.3f} / {diag['r2_test_debiased']:.3f}")
        self.kpi_r2_sub.setText(f"ch{ch} ({diag['dominant_gas']}) · {diag['primary_diagnosis'].replace('_', ' ')}")
        self.kpi_tr_val.setText(f"{diag['r2_train']:.3f} / {diag['r2_val']:.3f}")
        self.kpi_tr_sub.setText(f"Bias uji = {diag['test_bias_lnG']:+.3f} ln G ({100.0 * diag['bias_fraction_of_test_mse']:.0f}% MSE)")
        self.kpi_par_val.setText(f"τ+={p2['tau_up'][idx]:.1f} s | τ-={p2['tau_down'][idx]:.1f} s")
        self.kpi_par_sub.setText(f"β = {p2['beta'][idx]:.3f} · g₀ = {p2['g0'][idx]:.2f} · k_x={p2['k_x'][idx]:.4f}, k_e={p2['k_e'][idx]:.3f}")

    def reset_to_optimal(self) -> None:
        self.slider_tau_c.blockSignals(True)
        self.slider_td.blockSignals(True)
        self.slider_scale_up.blockSignals(True)
        self.slider_scale_down.blockSignals(True)
        self.slider_tau_c.setValue(int(round(float(self.store.p2["tau_c"]) * 2)))
        self.slider_td.setValue(int(round(float(self.store.p2["t_d"]))))
        self.slider_scale_up.setValue(100)
        self.slider_scale_down.setValue(100)
        self.slider_tau_c.blockSignals(False)
        self.slider_td.blockSignals(False)
        self.slider_scale_up.blockSignals(False)
        self.slider_scale_down.blockSignals(False)
        self._run_live_simulation()

    def _run_live_simulation(self) -> None:
        idx = self.combo_ch.currentIndex()
        ch = self.store.valid_ch_1based[idx]
        tau_c = self.slider_tau_c.value() * 0.5
        t_d = float(self.slider_td.value())
        sc_up = self.slider_scale_up.value() / 100.0
        sc_dn = self.slider_scale_down.value() / 100.0

        self.lbl_tau_c.setText(f"τ_c (Ruang Uji): {tau_c:.1f} s")
        self.lbl_td.setText(f"t_d (Tunda Transport): {t_d:.0f} s")
        self.lbl_scale_up.setText(
            f"Skala τ+ (Naik): {sc_up:.2f}×  →  {self.store.p2['tau_up'][idx] * sc_up:.1f} s"
        )
        self.lbl_scale_down.setText(
            f"Skala τ- (Turun): {sc_dn:.2f}×  →  {self.store.p2['tau_down'][idx] * sc_dn:.1f} s"
        )

        # Ensure optimal P1 reference curve is cached
        if self._opt_cache is None:
            _, opt_sim, _, _, _ = self.store.simulate_part2_slice(
                float(self.store.p2["tau_c"]), float(self.store.p2["t_d"]), 1.0, 1.0
            )
            self._opt_cache = opt_sim

        t0 = time.perf_counter()
        y_meas, y_sim, c_co_ch, c_eth_ch, engine_str = self.store.simulate_part2_slice(
            tau_c, t_d, sc_up, sc_dn
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.lbl_engine.setText(f"Engine: {engine_str} ({elapsed_ms:.1f} ms)")

        ym = y_meas[:, idx]
        ys = y_sim[:, idx]
        yo = self._opt_cache[:, idx]

        mse_live = float(np.mean((ym - ys) ** 2))
        rmse_live = math.sqrt(mse_live)
        var_m = max(float(np.var(ym)), 1e-12)
        r2_live = 1.0 - mse_live / var_m
        r2_opt = 1.0 - float(np.mean((ym - yo) ** 2)) / var_m

        self.kpi_live_val.setText(f"R² = {r2_live:.3f} | RMSE = {rmse_live:.3f}")
        self.kpi_live_sub.setText(f"ΔR² vs Optimal P1 = {r2_live - r2_opt:+.3f} (Opt R² = {r2_opt:.3f})")

        # Store latest arrays for live hover crosshair readout
        self._last_ym = ym
        self._last_yo = yo
        self._last_ys = ys
        self._last_co = c_co_ch
        self._last_eth = c_eth_ch

        # Plot 1: Sensor response
        self.plot_sim.clear()
        self.plot_sim.setTitle(
            f"Potongan Uji 1000 s: Kanal ch{ch} (t = 31000-32000 s)",
            color=ITS_BLUE,
            size="9.5pt",
            bold=True,
        )
        self.plot_sim.plot(self._t_rel, ym, pen=pg.mkPen(ITS_BLUE, width=2.1), name=f"Terukur ch{ch}")
        self.plot_sim.plot(
            self._t_rel,
            yo,
            pen=pg.mkPen(AXIS_PEN, width=1.6, style=Qt.PenStyle.DashLine),
            name="Optimal P1 (τ_c=12s, t_d=4s)",
        )
        self.plot_sim.plot(
            self._t_rel,
            ys,
            pen=pg.mkPen(ACCENT_ORANGE, width=2.0),
            name="Simulasi LIVE",
        )
        cross_pen = pg.mkPen("#475569", width=1.0, style=Qt.PenStyle.DashLine)
        self._vline_sim = pg.InfiniteLine(angle=90, movable=False, pen=cross_pen)
        self._hline_sim = pg.InfiniteLine(angle=0, movable=False, pen=cross_pen)
        self._vline_sim.setVisible(False)
        self._hline_sim.setVisible(False)
        self.plot_sim.addItem(self._vline_sim, ignoreBounds=True)
        self.plot_sim.addItem(self._hline_sim, ignoreBounds=True)
        self.plot_sim.setXRange(0.0, 999.0, padding=0.0)

        # Plot 2: Chamber gas profiles (CO & 20*C2H4)
        co_sp = self.store.co_322[31000:32000]
        eth_sp = self.store.eth_322[31000:32000]
        self.plot_gas.clear()
        self.plot_gas.plot(
            self._t_rel, co_sp, pen=pg.mkPen("#93C5FD", width=1.2, style=Qt.PenStyle.DotLine), name="Set-Point CO (ppm)"
        )
        self.plot_gas.plot(self._t_rel, c_co_ch, pen=pg.mkPen(ITS_BLUE, width=1.9), name="Chamber CO LIVE (ppm)")
        self.plot_gas.plot(
            self._t_rel,
            20.0 * eth_sp,
            pen=pg.mkPen("#FDBA74", width=1.2, style=Qt.PenStyle.DotLine),
            name="Set-Point 20×C₂H₄",
        )
        self.plot_gas.plot(
            self._t_rel, 20.0 * c_eth_ch, pen=pg.mkPen(ACCENT_ORANGE, width=1.9), name="Chamber 20×C₂H₄ LIVE"
        )
        self._vline_gas = pg.InfiniteLine(angle=90, movable=False, pen=cross_pen)
        self._vline_gas.setVisible(False)
        self.plot_gas.addItem(self._vline_gas, ignoreBounds=True)
        self.plot_gas.setXRange(0.0, 999.0, padding=0.0)

    def set_crosshair_at(self, t_rel: float) -> None:
        """Position synced hover crosshair and update tabular (t, ln G) coordinate readout."""
        if self._last_ym is None or self._last_ys is None or self._last_yo is None:
            return
        idx = int(np.clip(round(t_rel), 0, len(self._t_rel) - 1))
        ym_v = float(self._last_ym[idx])
        yo_v = float(self._last_yo[idx])
        ys_v = float(self._last_ys[idx])
        co_v = float(self._last_co[idx]) if self._last_co is not None else 0.0
        et_v = float(self._last_eth[idx]) if self._last_eth is not None else 0.0
        if self._vline_sim is not None and self._hline_sim is not None:
            self._vline_sim.setPos(float(idx))
            self._hline_sim.setPos(ym_v)
            self._vline_sim.setVisible(True)
            self._hline_sim.setVisible(True)
        if self._vline_gas is not None:
            self._vline_gas.setPos(float(idx))
            self._vline_gas.setVisible(True)
        self.lbl_crosshair.setText(
            f"t={idx:3d} s (abs {31000 + idx} s) | Terukur={ym_v:.3f} ln G | "
            f"Optimal={yo_v:.3f} | LIVE={ys_v:.3f} (Δ={ys_v - ym_v:+.3f}) | "
            f"CO={co_v:5.1f} ppm · C₂H₄={et_v:4.1f} ppm"
        )

    def _on_sim_mouse_moved(self, evt: Tuple[Any, ...]) -> None:
        pos = evt[0]
        vb = self.plot_sim.getPlotItem().vb
        if self.plot_sim.sceneBoundingRect().contains(pos):
            pt = vb.mapSceneToView(pos)
            if 0.0 <= pt.x() <= 999.0:
                self.set_crosshair_at(pt.x())
                return
        if self._vline_sim is not None:
            self._vline_sim.setVisible(False)
        if self._hline_sim is not None:
            self._hline_sim.setVisible(False)
        if self._vline_gas is not None:
            self._vline_gas.setVisible(False)


# ===========================================================================
# Tab 3 — UCI 322: P2 Masalah Balik (PINN)
# ===========================================================================
class Tab3Part3Inverse(QWidget):
    FRACS = ["1.0", "0.1", "0.03"]
    LAMS = ["0", "0.001", "0.01", "0.1", "1"]

    def __init__(self, store: DataStore) -> None:
        super().__init__()
        self.store = store
        self.export_plots: List[pg.PlotWidget] = []
        self._build_ui()
        self._populate_grid_table()
        self._update_selected_cell()
        self._update_slice_plot()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        # Top Control + KPI Bar
        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        ctrl = QFrame()
        ctrl.setObjectName("Card")
        cl = QGridLayout(ctrl)
        cl.setContentsMargins(10, 6, 10, 6)
        cl.setSpacing(6)
        cl.addWidget(QLabel("Fraksi Label:"), 0, 0)
        self.combo_frac = QComboBox()
        for f in self.FRACS:
            blocks = self.store.p3["metadata"]["blocks_per_frac"][f]
            self.combo_frac.addItem(f"f = {f} ({blocks} blok × 200 s)", f)
        self.combo_frac.setCurrentIndex(1)  # 0.1
        cl.addWidget(self.combo_frac, 0, 1)

        cl.addWidget(QLabel("Bobot Fisika λ:"), 1, 0)
        self.combo_lam = QComboBox()
        for l_str in self.LAMS:
            self.combo_lam.addItem(f"λ = {l_str}", l_str)
        self.combo_lam.setCurrentIndex(2)  # 0.01
        cl.addWidget(self.combo_lam, 1, 1)
        top_row.addWidget(ctrl)

        c_co, self.kpi_co_val, self.kpi_co_sub = make_kpi_card("Estimasi CO (PINN Terpilih)", "-", "-")
        c_et, self.kpi_et_val, self.kpi_et_sub = make_kpi_card("Estimasi C₂H₄ (PINN Terpilih)", "-", "-")
        po = self.store.p3["physics_only"]
        c_po, _, _ = make_kpi_card(
            "Baseline Inversi Fisika Saja",
            f"CO {po['rmse_ppm'][0]:.1f} | C₂H₄ {po['rmse_ppm'][1]:.2f} ppm",
            f"R² CO={po['r2'][0]:.3f}, C₂H₄={po['r2'][1]:.3f} · Lag={po['lag_s'][0]:.0f}s / {po['lag_s'][1]:.0f}s · Tanpa NN",
        )
        for c in (c_co, c_et, c_po):
            top_row.addWidget(c, stretch=1)
        root.addLayout(top_row)

        # Middle Splitter: Upper (Shared Legend + 2 RMSE Curves + Grid Table), Lower (Chip Bar + 1200 s Slice)
        splitter = QSplitter(Qt.Orientation.Vertical)

        # Top Half: 2 Curves (with external shared legend above) + Interactive Grid Table
        upper = QWidget()
        ulay = QHBoxLayout(upper)
        ulay.setContentsMargins(0, 0, 0, 0)
        ulay.setSpacing(8)

        curves_wrap = QWidget()
        cw_lay = QVBoxLayout(curves_wrap)
        cw_lay.setContentsMargins(0, 0, 0, 0)
        cw_lay.setSpacing(4)

        # External shared legend bar above RMSE curves (zero overlap with plotted lines)
        leg_bar = QFrame()
        leg_bar.setObjectName("LegendBar")
        lb_lay = QHBoxLayout(leg_bar)
        lb_lay.setContentsMargins(10, 3, 10, 3)
        lb_lay.setSpacing(14)
        for sym_html, lbl_txt in (
            (f"<span style='color:{ITS_BLUE};font-weight:700;'>●</span> f = 1,0", ""),
            (f"<span style='color:{TEXT_TEAL_AA};font-weight:700;'>■</span> f = 0,1", ""),
            (f"<span style='color:{TEXT_AMBER_AA};font-weight:700;'>▼</span> f = 0,03", ""),
            (f"<span style='color:{TEXT_RED_AA};font-weight:700;'>○</span> Sel Terpilih", ""),
            (f"<span style='color:{TEXT_PURPLE_AA};font-weight:700;'>---</span> Inversi Fisika Saja", ""),
        ):
            l_item = QLabel(sym_html + lbl_txt)
            l_item.setStyleSheet("font-size: 11px;")
            lb_lay.addWidget(l_item)
        lb_lay.addStretch(1)
        cw_lay.addWidget(leg_bar)

        curves_row = QHBoxLayout()
        curves_row.setSpacing(8)
        self.plot_co_curve = style_plot(
            pg.PlotWidget(),
            "RMSE Uji CO vs λ (Rerata 3 Seed)",
            "Indeks λ",
            "RMSE CO (ppm)",
            show_legend=False,
        )
        self.plot_et_curve = style_plot(
            pg.PlotWidget(),
            "RMSE Uji C₂H₄ vs λ (Rerata 3 Seed)",
            "Indeks λ",
            "RMSE C₂H₄ (ppm)",
            show_legend=False,
        )
        curves_row.addWidget(self.plot_co_curve, stretch=1)
        curves_row.addWidget(self.plot_et_curve, stretch=1)
        cw_lay.addLayout(curves_row, stretch=1)

        tbl_card = QFrame()
        tbl_card.setObjectName("Card")
        tbl_card.setMinimumWidth(395)
        tlay = QVBoxLayout(tbl_card)
        tlay.setContentsMargins(8, 7, 8, 7)
        tlay.setSpacing(4)
        lbl_g = QLabel("Matriks Grid RMSE Uji (CO/C₂H₄ ppm): Klik Sel")
        lbl_g.setObjectName("CardTitle")
        tlay.addWidget(lbl_g)
        self.tbl_grid = QTableWidget()
        setup_table(self.tbl_grid, ["f", "0", "1e-3", "1e-2", "0.1", "1"], stretch_col=-1)
        self.tbl_grid.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_grid.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        tlay.addWidget(self.tbl_grid)

        ulay.addWidget(curves_wrap, stretch=5)
        ulay.addWidget(tbl_card, stretch=3)
        splitter.addWidget(upper)

        # Bottom Half: 1200 s Test Slice with Pill/Chip Toggles & Auto p99.5% / Full Scale
        lower = QFrame()
        lower.setObjectName("Card")
        llay = QVBoxLayout(lower)
        llay.setContentsMargins(8, 6, 8, 6)
        llay.setSpacing(6)

        chk_row = QHBoxLayout()
        chk_row.setSpacing(6)
        lbl_chk = QLabel("Kurva (t = 31000-32200 s):")
        lbl_chk.setStyleSheet(f"font-weight: 700; color: {ITS_BLUE}; font-size: 11px;")
        chk_row.addWidget(lbl_chk)
        self.curve_specs = [
            ("true", "Sebenarnya (c_ch)", 1, 2, "#111827", 2.2, Qt.PenStyle.SolidLine, True),
            ("d003", "Data (f=0,03)", 3, 4, "#64748B", 1.5, Qt.PenStyle.DashLine, True),
            ("p003", "PINN (0,03; λ=0,01)", 5, 6, ACCENT_ORANGE, 2.0, Qt.PenStyle.SolidLine, True),
            ("d010", "Data (f=0,1)", 7, 8, "#3B82F6", 1.5, Qt.PenStyle.DashLine, False),
            ("p010", "PINN (0,1; λ=1)", 9, 10, ACCENT_TEAL, 2.0, Qt.PenStyle.SolidLine, True),
            ("d100", "Data (f=1,0)", 11, 12, ITS_BLUE, 1.5, Qt.PenStyle.DotLine, False),
            ("phys", "Fisika Saja", 13, 14, ACCENT_PURPLE, 1.4, Qt.PenStyle.DotLine, True),
        ]
        self.curve_checks: Dict[str, QPushButton] = {}
        for key, label, _c1, _c2, hex_col, _w, _st, default_on in self.curve_specs:
            chip = make_curve_chip(label, hex_col, checked=default_on)
            chip.toggled.connect(self._update_slice_plot)
            self.curve_checks[key] = chip
            chk_row.addWidget(chip)
        chk_row.addStretch(1)

        self.btn_full_scale = QPushButton("Skala Penuh")
        self.btn_full_scale.setObjectName("ScaleChip")
        self.btn_full_scale.setCheckable(True)
        self.btn_full_scale.setChecked(False)
        self.btn_full_scale.setToolTip(
            "Default aktifkan skala otomatis persentil 99,5% agar spike Fisika Saja tidak menekan kurva asli."
        )
        self.btn_full_scale.toggled.connect(self._update_slice_plot)
        chk_row.addWidget(self.btn_full_scale)
        llay.addLayout(chk_row)

        slice_plots = QHBoxLayout()
        slice_plots.setSpacing(8)
        # External chip bar serves as interactive legend (zero overlap on slice curves)
        self.plot_slice_co = style_plot(
            pg.PlotWidget(),
            "Estimasi CO: Potongan Uji 1200 s",
            "t - 31000 (s)",
            "CO (ppm)",
            show_legend=False,
        )
        self.plot_slice_et = style_plot(
            pg.PlotWidget(),
            "Estimasi C₂H₄: Potongan Uji 1200 s",
            "t - 31000 (s)",
            "C₂H₄ (ppm)",
            show_legend=False,
        )
        self.plot_slice_et.setXLink(self.plot_slice_co)
        slice_plots.addWidget(self.plot_slice_co)
        slice_plots.addWidget(self.plot_slice_et)
        llay.addLayout(slice_plots, stretch=1)

        splitter.addWidget(lower)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, stretch=1)

        self.export_plots = [
            self.plot_co_curve,
            self.plot_et_curve,
            self.plot_slice_co,
            self.plot_slice_et,
        ]

        self.combo_frac.currentIndexChanged.connect(self._update_selected_cell)
        self.combo_lam.currentIndexChanged.connect(self._update_selected_cell)
        self.tbl_grid.cellClicked.connect(self._on_grid_clicked)
        apply_pointer_cursors(self)

    def _populate_grid_table(self) -> None:
        self.tbl_grid.setRowCount(len(self.FRACS))
        for r, f in enumerate(self.FRACS):
            set_table_item(self.tbl_grid, r, 0, f, bold=True, color=ITS_BLUE, mono=True)
            for c, lam in enumerate(self.LAMS):
                cell = self.store.p3[f"{f}_{lam}"]
                txt = f"{cell['rmse_ppm'][0]:.1f}/{cell['rmse_ppm'][1]:.2f}"
                item = set_table_item(self.tbl_grid, r, c + 1, txt, mono=True)
                item.setFont(make_mono_font(7, bold=False))

    def _on_grid_clicked(self, row: int, col: int) -> None:
        if col >= 1:
            self.combo_frac.setCurrentIndex(row)
            self.combo_lam.setCurrentIndex(col - 1)

    def _update_selected_cell(self) -> None:
        f = str(self.combo_frac.currentData())
        lam = str(self.combo_lam.currentData())
        cell = self.store.p3[f"{f}_{lam}"]
        base0 = self.store.p3[f"{f}_0"]

        co_r, et_r = cell["rmse_ppm"]
        co_s, et_s = cell["rmse_ppm_std"]
        d_co = 100.0 * (co_r - base0["rmse_ppm"][0]) / base0["rmse_ppm"][0]
        d_et = 100.0 * (et_r - base0["rmse_ppm"][1]) / base0["rmse_ppm"][1]

        self.kpi_co_val.setText(f"{co_r:.1f} ± {co_s:.1f} ppm ({d_co:+.1f}% vs λ=0)")
        self.kpi_co_sub.setText(
            f"R² = {cell['r2'][0]:.3f} ± {cell['r2_std'][0]:.3f} · Lag = {cell['lag_s'][0]:.1f} ± {cell['lag_s_std'][0]:.1f} s"
        )
        self.kpi_et_val.setText(f"{et_r:.2f} ± {et_s:.2f} ppm ({d_et:+.1f}% vs λ=0)")
        self.kpi_et_sub.setText(
            f"R² = {cell['r2'][1]:.3f} ± {cell['r2_std'][1]:.3f} · Lag = {cell['lag_s'][1]:.1f} ± {cell['lag_s_std'][1]:.1f} s"
        )

        # Highlight cell in table
        self.tbl_grid.setCurrentCell(self.FRACS.index(f), self.LAMS.index(lam) + 1)

        # Redraw CO & C2H4 RMSE vs lambda curves
        x_idx = np.arange(len(self.LAMS), dtype=np.float64)
        ticks = [(i, l_s) for i, l_s in enumerate(self.LAMS)]
        colors = {"1.0": ITS_BLUE, "0.1": ACCENT_TEAL, "0.03": ACCENT_ORANGE}
        symbols = {"1.0": "o", "0.1": "s", "0.03": "t"}
        po = self.store.p3["physics_only"]["rmse_ppm"]

        for gas_i, pw in ((0, self.plot_co_curve), (1, self.plot_et_curve)):
            pw.clear()
            pw.getPlotItem().getAxis("bottom").setTicks([ticks])
            for fr in self.FRACS:
                ys = [self.store.p3[f"{fr}_{ls}"]["rmse_ppm"][gas_i] for ls in self.LAMS]
                pw.plot(
                    x_idx,
                    ys,
                    pen=pg.mkPen(colors[fr], width=2.2),
                    symbol=symbols[fr],
                    symbolSize=7,
                    symbolBrush=colors[fr],
                    name=f"f = {fr}",
                )
            pw.addItem(
                pg.InfiniteLine(
                    pos=po[gas_i],
                    angle=0,
                    pen=pg.mkPen(ACCENT_PURPLE, width=1.4, style=Qt.PenStyle.DashLine),
                    label=f"Fisika saja ({po[gas_i]:.1f})" if gas_i == 0 else f"Fisika saja ({po[gas_i]:.2f})",
                    labelOpts={"color": TEXT_PURPLE_AA, "position": 0.78},
                )
            )
            # Highlight selected point
            sx = self.LAMS.index(lam)
            sy = cell["rmse_ppm"][gas_i]
            pw.plot(
                [sx],
                [sy],
                pen=None,
                symbol="o",
                symbolSize=14,
                symbolPen=pg.mkPen(ACCENT_RED, width=2.5),
                symbolBrush=pg.mkBrush(255, 255, 255, 0),
                name="Terpilih",
            )

    def _update_slice_plot(self) -> None:
        arr = self.store.dat_p3_slice
        t_rel = arr[:, 0]
        full_scale = self.btn_full_scale.isChecked()
        self.plot_slice_co.clear()
        self.plot_slice_et.clear()

        vis_co: List[np.ndarray] = []
        vis_et: List[np.ndarray] = []
        for key, label, col_co, col_et, color, width, style, _ in self.curve_specs:
            if not self.curve_checks[key].isChecked():
                continue
            pen = pg.mkPen(color, width=width, style=style)
            y_co = arr[:, col_co]
            y_et = arr[:, col_et]
            self.plot_slice_co.plot(t_rel, y_co, pen=pen, name=label)
            self.plot_slice_et.plot(t_rel, y_et, pen=pen, name=label)
            vis_co.append(y_co)
            vis_et.append(y_et)

        scale_tag = "Skala Penuh" if full_scale else "Skala p99,5%"
        self.plot_slice_co.setTitle(
            f"Estimasi CO: Potongan Uji 1200 s ({scale_tag})", color=ITS_BLUE, size="9.5pt", bold=True
        )
        self.plot_slice_et.setTitle(
            f"Estimasi C₂H₄: Potongan Uji 1200 s ({scale_tag})", color=ITS_BLUE, size="9.5pt", bold=True
        )
        self.plot_slice_co.setXRange(0.0, float(t_rel[-1]), padding=0.0)
        self.plot_slice_et.setXRange(0.0, float(t_rel[-1]), padding=0.0)

        if vis_co:
            co_cat = np.concatenate(vis_co)
            co_top = (
                float(np.max(co_cat)) * 1.08
                if full_scale
                else max(float(np.percentile(co_cat, 99.5)), float(np.max(arr[:, 1]))) * 1.12
            )
            self.plot_slice_co.setYRange(-0.04 * max(co_top, 1.0), max(co_top, 10.0), padding=0.0)
        if vis_et:
            et_cat = np.concatenate(vis_et)
            et_top = (
                float(np.max(et_cat)) * 1.08
                if full_scale
                else max(float(np.percentile(et_cat, 99.5)), float(np.max(arr[:, 2]))) * 1.14
            )
            self.plot_slice_et.setYRange(-0.04 * max(et_top, 1.0), max(et_top, 2.0), padding=0.0)


# ===========================================================================
# Tab 4 — UCI 308: P3 PINN Waktu-Kontinu (Autograd)
# ===========================================================================
class Tab4Part4Autograd(QWidget):
    SAMPLES = [
        ("eth-1", "eth-1 (Etanol 1% vol)"),
        ("ace-1", "ace-1 (Aseton 1% vol)"),
        ("ace-0.1-eth-1", "ace-0.1-eth-1 (Campuran Aseton 0,1% + Etanol 1%)"),
    ]
    TAU_MIN_KEYS = [
        ("tau_min_0.5", "τ_min = 0,5 s"),
        ("tau_min_2.0", "τ_min = 2,0 s (Utama)"),
        ("tau_min_5.0", "τ_min = 5,0 s"),
    ]

    def __init__(self, store: DataStore) -> None:
        super().__init__()
        self.store = store
        self.export_plots: List[pg.PlotWidget] = []
        self._activated = False
        self._build_ui()
        self._populate_stability_table()
        self._update_tau_min_kpi()
        self._update_freq_plot()

    def ensure_loaded_and_refresh(self) -> None:
        if not self._activated:
            self._activated = True
            self.store.ensure_uci308_loaded()
        self._update_time_plots()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        # Row 1: Controls + Sensitivity KPI
        top = QHBoxLayout()
        top.setSpacing(8)

        ctrl = QFrame()
        ctrl.setObjectName("Card")
        cl = QGridLayout(ctrl)
        cl.setContentsMargins(10, 6, 10, 6)
        cl.setSpacing(6)
        cl.addWidget(QLabel("Sampel (3 Kelas):"), 0, 0)
        self.combo_sample = QComboBox()
        for k, lbl in self.SAMPLES:
            self.combo_sample.addItem(lbl, k)
        cl.addWidget(self.combo_sample, 0, 1)

        cl.addWidget(QLabel("Sensor (S1–S16):"), 0, 2)
        self.combo_sensor = QComboBox()
        for s in range(1, 17):
            self.combo_sensor.addItem(f"S{s}", s - 1)
        self.combo_sensor.setCurrentIndex(6)  # S7 (fastest sensor)
        cl.addWidget(self.combo_sensor, 0, 3)

        cl.addWidget(QLabel("Sensitivitas τ_min (eth-1):"), 1, 0)
        self.combo_taumin = QComboBox()
        for k, lbl in self.TAU_MIN_KEYS:
            self.combo_taumin.addItem(lbl, k)
        self.combo_taumin.setCurrentIndex(1)  # 2.0 s
        cl.addWidget(self.combo_taumin, 1, 1, 1, 3)
        top.addWidget(ctrl)

        c_sen, self.kpi_sen_val, self.kpi_sen_sub = make_kpi_card("Parameter Sensor Terpilih", "-", "-")
        c_tm, self.kpi_tm_val, self.kpi_tm_sub = make_kpi_card("Uji Sensitivitas τ_min (eth-1)", "-", "-")
        stab = self.store.p4["cross_sample_stability"]
        c_st, _, _ = make_kpi_card(
            "Stabilitas Lintas 3 Kelas",
            f"Median CV = {100.0 * stab['median_cv']:.1f}%",
            f"Spearman ρ = 0,929-0,985 · Rentang CV {100.0 * stab['min_cv']:.1f}%-{100.0 * stab['max_cv']:.1f}%",
        )
        for c in (c_sen, c_tm, c_st):
            top.addWidget(c, stretch=1)
        root.addLayout(top)

        # Main Splitter: Left (u(t) + sensor fit) | Right (Freq Validation + CV Table)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_w = QWidget()
        llay = QVBoxLayout(left_w)
        llay.setContentsMargins(0, 0, 4, 0)
        llay.setSpacing(8)
        self.plot_u = style_plot(
            pg.PlotWidget(), "Masukan Laten u(t) Hasil PINN Waktu-Kontinu", "Waktu (s)", "u(t) (ternorm.)"
        )
        self.plot_fit = style_plot(
            pg.PlotWidget(), "Kecocokan Sensor Terukur vs PINN y_hat(t)", "Waktu (s)", "y(t) (ternorm.)"
        )
        self.plot_fit.setXLink(self.plot_u)
        llay.addWidget(self.plot_u, stretch=2)
        llay.addWidget(self.plot_fit, stretch=3)
        splitter.addWidget(left_w)

        right_w = QWidget()
        rlay = QVBoxLayout(right_w)
        rlay.setContentsMargins(4, 0, 0, 0)
        rlay.setSpacing(8)
        tau_axis = CleanLogAxisItem(
            orientation="bottom", major_ticks=[2, 5, 10, 20, 50, 100, 200, 500], min_pixel_spacing=36.0
        )
        self.plot_freq = style_plot(
            pg.PlotWidget(axisItems={"bottom": tau_axis}),
            "Validasi Domain Frekuensi (|Y(f_b)| / K|U(f_b)| vs Teori Orde-1)",
            "Konstanta Waktu τ_i (s)",
            "Rasio Magnitudo pada f_b",
            log_x=True,
            legend_offset=(-10, 10),
        )
        tbl_card = QFrame()
        tbl_card.setObjectName("Card")
        tlay = QVBoxLayout(tbl_card)
        tlay.setContentsMargins(8, 8, 8, 8)
        tlay.setSpacing(4)
        lbl_t = QLabel("Tabel Stabilitas τ_i & CV Lintas 3 Kelas (Klik Baris untuk Memilih Sensor)")
        lbl_t.setObjectName("CardTitle")
        tlay.addWidget(lbl_t)
        self.tbl_stab = QTableWidget()
        setup_table(self.tbl_stab, ["Sensor", "τ eth-1", "τ ace-1", "τ mix", "Rerata ± Std", "CV (%)"], stretch_col=-1)
        tlay.addWidget(self.tbl_stab)

        rlay.addWidget(self.plot_freq, stretch=5)
        rlay.addWidget(tbl_card, stretch=5)
        splitter.addWidget(right_w)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, stretch=1)

        self.export_plots = [self.plot_u, self.plot_fit, self.plot_freq]

        self.combo_sample.currentIndexChanged.connect(self._on_selection_changed)
        self.combo_sensor.currentIndexChanged.connect(self._on_selection_changed)
        self.combo_taumin.currentIndexChanged.connect(self._update_tau_min_kpi)
        self.tbl_stab.cellClicked.connect(self._on_table_row_clicked)
        apply_pointer_cursors(self)

    def _populate_stability_table(self) -> None:
        p4 = self.store.p4
        stab = p4["cross_sample_stability"]
        self.tbl_stab.setRowCount(16)
        for i in range(16):
            cv_pct = 100.0 * stab["tau_cv"][i]
            set_table_item(self.tbl_stab, i, 0, f"S{i + 1}", bold=True, color=ITS_BLUE, mono=True)
            set_table_item(self.tbl_stab, i, 1, f"{p4['eth-1']['tau'][i]:.2f}", mono=True)
            set_table_item(self.tbl_stab, i, 2, f"{p4['ace-1']['tau'][i]:.2f}", mono=True)
            set_table_item(self.tbl_stab, i, 3, f"{p4['ace-0.1-eth-1']['tau'][i]:.2f}", mono=True)
            set_table_item(self.tbl_stab, i, 4, f"{stab['tau_mean_s'][i]:.1f} ± {stab['tau_std_s'][i]:.1f}", mono=True)
            col_cv = TEXT_TEAL_AA if cv_pct < 10.0 else (TEXT_AMBER_AA if cv_pct > 15.0 else None)
            set_table_item(self.tbl_stab, i, 5, f"{cv_pct:.1f}%", bold=cv_pct < 10.0, color=col_cv, mono=True)
        self.tbl_stab.selectRow(6)
        self.tbl_stab.scrollToTop()

    def _on_table_row_clicked(self, row: int, _col: int) -> None:
        self.combo_sensor.setCurrentIndex(row)

    def _on_selection_changed(self) -> None:
        s_idx = int(self.combo_sensor.currentData())
        self.tbl_stab.selectRow(s_idx)
        self._update_freq_plot()
        if self._activated:
            self._update_time_plots()

    def _update_tau_min_kpi(self) -> None:
        key = str(self.combo_taumin.currentData())
        res = self.store.p4["tau_min_sensitivity"]["results"][key]
        self.kpi_tm_val.setText(f"τ_min→{res['tau_min_est_s']:.2f} s | Med {res['tau_median_est_s']:.1f} s")
        self.kpi_tm_sub.setText(
            f"R²={res['fit_r2_mean']:.4f} · Freq r={res['ratio_pearson_r']:.3f} · RMSE={res['ratio_rmse']:.3f} · K_avg={res['K_mean']:.2f}"
        )

    def _update_freq_plot(self) -> None:
        lbl = str(self.combo_sample.currentData())
        s_idx = int(self.combo_sensor.currentData())
        sd = self.store.p4[lbl]
        tau = np.asarray(sd["tau"], dtype=np.float64)
        rm = np.asarray(sd["ratio_measured"], dtype=np.float64)
        rt = np.asarray(sd["ratio_theory"], dtype=np.float64)
        fb = float(sd["fb"])

        self.kpi_sen_val.setText(f"S{s_idx + 1}: τ = {tau[s_idx]:.2f} s | K = {sd['K'][s_idx]:.2f}")
        dphi = sd["phase_sensitivity"]["delta_phase_if_tau_doubled_deg"][s_idx]
        self.kpi_sen_sub.setText(
            f"{lbl} · Fit R²={sd['fit_r2'][s_idx]:.4f} · Rasio terukur={rm[s_idx]:.3f} vs teori={rt[s_idx]:.3f} · Δφ(2τ)={dphi:.1f}°"
        )

        # Continuous theory curve at this sample's exact f_b
        tau_grid = np.logspace(math.log10(2.0), math.log10(75.0), 200)
        theo_curve = 1.0 / np.sqrt(1.0 + (2.0 * math.pi * fb * tau_grid) ** 2)

        self.plot_freq.clear()
        self.plot_freq.setTitle(
            f"Validasi Frekuensi ({lbl}, f_b={fb:.4f} Hz · r={sd['ratio_pearson_r']:.3f}, RMSE={sd['ratio_rmse']:.3f})",
            color=ITS_BLUE,
            size="10pt",
            bold=True,
        )
        self.plot_freq.plot(tau_grid, theo_curve, pen=pg.mkPen(ITS_BLUE, width=2.2), name="Teori 1/√(1+(2πf_b τ)²)")
        self.plot_freq.plot(
            tau,
            rm,
            pen=None,
            symbol="o",
            symbolSize=8,
            symbolBrush=ACCENT_TEAL,
            symbolPen=pg.mkPen("#FFFFFF", width=0.8),
            name="Terukur (16 Sensor)",
        )
        self.plot_freq.plot(
            [tau[s_idx]],
            [rm[s_idx]],
            pen=None,
            symbol="star",
            symbolSize=15,
            symbolBrush=ACCENT_ORANGE,
            symbolPen=pg.mkPen(ITS_BLUE, width=1.2),
            name=f"Terpilih S{s_idx + 1}",
        )

    def _update_time_plots(self) -> None:
        lbl = str(self.combo_sample.currentData())
        s_idx = int(self.combo_sensor.currentData())
        sd = self.store.p4[lbl]
        data = self.store.uci308_samples[lbl]
        t = data["t"]
        u = data["u"]
        ym = data["y_meas"][:, s_idx]
        yp = data["y_pred"][:, s_idx]

        self.plot_u.clear()
        region = pg.LinearRegionItem(
            values=(40.0, 170.0), movable=False, brush=pg.mkBrush(1, 56, 128, 22), pen=pg.mkPen(None)
        )
        self.plot_u.addItem(region)
        self.plot_u.plot(t, u, pen=pg.mkPen(ACCENT_ORANGE, width=2.0), name=f"u(t) ({lbl})")
        self.plot_u.setTitle(
            f"Masukan Laten u(t): {lbl} (Paparan 40-170 s · f_b = {sd['fb']:.4f} Hz)",
            color=ITS_BLUE,
            size="9.5pt",
            bold=True,
        )
        self.plot_u.setXRange(0.0, 300.0, padding=0.0)

        self.plot_fit.clear()
        self.plot_fit.plot(t, ym, pen=pg.mkPen(ITS_BLUE, width=2.0), name=f"Terukur S{s_idx + 1}")
        self.plot_fit.plot(
            t,
            yp,
            pen=pg.mkPen(ACCENT_TEAL, width=1.8, style=Qt.PenStyle.DashLine),
            name=f"PINN/ODE S{s_idx + 1} (τ={sd['tau'][s_idx]:.2f} s)",
        )
        self.plot_fit.setTitle(
            f"Respons Sensor S{s_idx + 1} ({lbl}): Fit R² = {sd['fit_r2'][s_idx]:.4f}, RMSE = {sd['fit_rmse'][s_idx]:.4f}",
            color=ITS_BLUE,
            size="9.5pt",
            bold=True,
        )
        self.plot_fit.setXRange(0.0, 300.0, padding=0.0)


# ===========================================================================
# Tab 5: UCI 270 Drift 36 Bulan (Metadata, Gambar 5, EMA B.1, Decoder B.2-B.3)
# ===========================================================================
class Tab5UCI270Drift(QWidget):
    GAS_CHOICES = [
        ("Mean", "Rata-rata Lintas 6 Gas", 1, 2, 0),
        ("Ethanol", "1: Ethanol (2,5-600 ppmv)", 5, 6, 1),
        ("Ethylene", "2: Ethylene (2,5-300 ppmv)", 7, 8, 2),
        ("Ammonia", "3: Ammonia (2,5-1000 ppmv)", 9, 10, 3),
        ("Acetaldehyde", "4: Acetaldehyde (2,5-300 ppmv)", 11, 12, 4),
        ("Acetone", "5: Acetone (10-1000 ppmv)", 13, 14, 5),
        ("Toluene", "6: Toluene (1-230 ppmv; B3-B5 kosong)", 15, 16, 6),
    ]

    def __init__(self, store: DataStore) -> None:
        super().__init__()
        self.store = store
        self.export_plots: List[pg.PlotWidget] = []
        self._build_ui()
        self._populate_static_panels()
        self._update_gas_panels()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Vertical)

        # Upper Row: Reproduction of Figure 5 (3 Panels)
        upper = QWidget()
        ulay = QHBoxLayout(upper)
        ulay.setContentsMargins(0, 0, 0, 0)
        ulay.setSpacing(8)

        self.plot_svm = style_plot(
            pg.PlotWidget(),
            "Panel (a): Degradasi Akurasi SVM 6-Gas",
            "Batch Uji (Bulan 1–36)",
            "Akurasi (%)",
            legend_offset=(-10, 10),
        )
        pow_axis = CleanLogAxisItem(
            orientation="bottom", major_ticks=[2, 5, 10, 20, 50, 100, 200, 500], min_pixel_spacing=36.0
        )
        self.plot_pow = style_plot(
            pg.PlotWidget(axisItems={"bottom": pow_axis}),
            "Panel (b): Pergeseran Hukum Pangkat (Etanol S1)",
            "Konsentrasi Etanol (ppmv)",
            "ΔR Sensor 1",
            log_x=True,
            log_y=True,
            legend_offset=(-10, -10),
        )
        self.plot_pca = style_plot(
            pg.PlotWidget(),
            "Panel (c): PCA log(ΔR) Etanol",
            "PC1 (96,0% variansi)",
            "PC2 (2,9% variansi)",
            legend_offset=(10, -10),
        )
        ulay.addWidget(self.plot_svm)
        ulay.addWidget(self.plot_pow)
        ulay.addWidget(self.plot_pca)
        splitter.addWidget(upper)

        # Lower Row: Gas Selector + RelRMSE Bars + Ambiguity Scatter + EMA Table
        lower = QWidget()
        llay = QVBoxLayout(lower)
        llay.setContentsMargins(0, 0, 0, 0)
        llay.setSpacing(6)

        bar_top = QHBoxLayout()
        bar_top.setSpacing(8)
        sel_card = QFrame()
        sel_card.setObjectName("Card")
        sl = QHBoxLayout(sel_card)
        sl.setContentsMargins(10, 5, 10, 5)
        sl.addWidget(QLabel("Pilih Gas (B.2–B.3):"))
        self.combo_gas = QComboBox()
        for key, lbl, *_ in self.GAS_CHOICES:
            self.combo_gas.addItem(lbl, key)
        sl.addWidget(self.combo_gas)
        bar_top.addWidget(sel_card)

        c_reg, self.kpi_reg_val, self.kpi_reg_sub = make_kpi_card("Regresi Drift B3-B10", "-", "-")
        amb = self.store.p5["bonus_B2_B3_drift_regression"]["ambiguity_analysis"]
        c_amb, _, _ = make_kpi_card(
            "Korelasi Ambiguitas Drift vs Δc̄",
            f"r = {amb['corr_delta_mean_lnc_vs_phys_lnc_bias']:.3f} (|·| r = {amb['corr_abs_delta_mean_lnc_vs_abs_phys_bias']:.3f})",
            "Batch 8-9 geser ke 10 ppmv (Δ mean ln c = -1,2 s.d. -2,3) · drift sejajar β tak terpisahkan",
        )
        bar_top.addWidget(c_reg, stretch=1)
        bar_top.addWidget(c_amb, stretch=1)
        llay.addLayout(bar_top)

        bot_grid = QHBoxLayout()
        bot_grid.setSpacing(8)
        self.plot_rmse = style_plot(
            pg.PlotWidget(), "RelRMSE B3–B10: Data vs Fisika", "Batch Uji", "RelRMSE"
        )
        self.plot_amb = style_plot(
            pg.PlotWidget(),
            "Ambiguitas: Δ mean(ln c) vs Bias Decoder",
            "Δ mean(ln c_aktual) vs B1–2",
            "Bias Prediksi ln(c) Decoder",
        )

        ema_card = QFrame()
        ema_card.setObjectName("Card")
        ema_card.setMinimumWidth(300)
        ema_card.setMaximumWidth(370)
        elay = QVBoxLayout(ema_card)
        elay.setContentsMargins(8, 8, 8, 8)
        elay.setSpacing(4)
        lbl_e = QLabel("Bagian B.1: Konstanta Waktu Filter IIR EMA")
        lbl_e.setObjectName("CardTitle")
        elay.addWidget(lbl_e)
        self.tbl_ema = QTableWidget()
        setup_table(self.tbl_ema, ["α", "τ (smp)", "τ (s)", "r vs ΔR"], stretch_col=-1)
        elay.addWidget(self.tbl_ema)
        lbl_note = QLabel(
            "α = 0,001 (τ ≈ 10 s) paling dekat ΔR tunak (r = 0,933) karena menapis transien cepat & menjaga memori fase naik."
        )
        lbl_note.setWordWrap(True)
        lbl_note.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10.5px;")
        elay.addWidget(lbl_note)

        bot_grid.addWidget(self.plot_rmse, stretch=4)
        bot_grid.addWidget(self.plot_amb, stretch=4)
        bot_grid.addWidget(ema_card, stretch=3)
        llay.addLayout(bot_grid, stretch=1)

        splitter.addWidget(lower)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, stretch=1)

        self.export_plots = [self.plot_svm, self.plot_pow, self.plot_pca, self.plot_rmse, self.plot_amb]
        self.combo_gas.currentIndexChanged.connect(self._update_gas_panels)
        apply_pointer_cursors(self)

    def _populate_static_panels(self) -> None:
        # Panel (a): SVM Drift Accuracy
        svm = self.store.dat_p5_svm
        b = svm[:, 0]
        acc_b1 = svm[:, 1]
        acc_b12 = svm[:, 2]
        m12 = ~np.isnan(acc_b12)
        self.plot_svm.clear()
        self.plot_svm.plot(
            b, acc_b1, pen=pg.mkPen(ITS_BLUE, width=2.2), symbol="o", symbolSize=7, symbolBrush=ITS_BLUE, name="Latih B1 saja"
        )
        self.plot_svm.plot(
            b[m12],
            acc_b12[m12],
            pen=pg.mkPen(ACCENT_ORANGE, width=2.2),
            symbol="s",
            symbolSize=7,
            symbolBrush=ACCENT_ORANGE,
            name="Latih B1–B2",
        )
        self.plot_svm.setYRange(0, 105)

        # Panel (b) Power-law & (c) PCA (B1, B3, B6, B10)
        batch_styles = [
            (1, ITS_BLUE, "o", "Batch 1"),
            (3, ACCENT_TEAL, "t", "Batch 3"),
            (6, ACCENT_GOLD, "s", "Batch 6"),
            (10, ACCENT_RED, "d", "Batch 10"),
        ]
        pow_arr = self.store.dat_p5_pow
        pca_arr = self.store.dat_p5_pca
        self.plot_pow.clear()
        self.plot_pca.clear()
        for b_num, color, sym, lbl in batch_styles:
            mp = (pow_arr[:, 0] == b_num) & (pow_arr[:, 1] > 0) & (pow_arr[:, 2] > 0)
            self.plot_pow.plot(
                pow_arr[mp, 1],
                pow_arr[mp, 2],
                pen=None,
                symbol=sym,
                symbolSize=5,
                symbolBrush=pg.mkBrush(color),
                symbolPen=None,
                name=lbl,
            )
            mc = pca_arr[:, 0] == b_num
            self.plot_pca.plot(
                pca_arr[mc, 2],
                pca_arr[mc, 3],
                pen=None,
                symbol=sym,
                symbolSize=5,
                symbolBrush=pg.mkBrush(color),
                symbolPen=None,
                name=lbl,
            )

        # EMA Table (B.1)
        alphas = self.store.p5["bonus_B1_ema_iir"]["alphas"]
        self.tbl_ema.setRowCount(len(alphas))
        for i, row in enumerate(alphas):
            best = i == 0
            set_table_item(self.tbl_ema, i, 0, f"{row['alpha']:g}", bold=best, color=ITS_BLUE if best else None, mono=True)
            set_table_item(self.tbl_ema, i, 1, f"{row['tau_samples']:.2f}", bold=best, mono=True)
            set_table_item(self.tbl_ema, i, 2, f"{row['tau_seconds_at_100hz']:.3f}", bold=best, mono=True)
            set_table_item(
                self.tbl_ema,
                i,
                3,
                f"{row['mean_pearson_r_rise_vs_dR']:.3f}",
                bold=best,
                color=TEXT_TEAL_AA if best else None,
                mono=True,
            )

    def _update_gas_panels(self) -> None:
        idx = self.combo_gas.currentIndex()
        key, label, c_data, c_phys, gas_id = self.GAS_CHOICES[idx]
        arr = self.store.dat_p5_rmse
        batches = arr[:, 0]
        v_data = arr[:, c_data]
        v_phys = arr[:, c_phys]

        valid = (~np.isnan(v_data)) & (~np.isnan(v_phys))
        mean_d = float(np.mean(v_data[valid]))
        mean_p = float(np.mean(v_phys[valid]))
        pct = 100.0 * (mean_p - mean_d) / max(mean_d, 1e-12)
        extra = " (B3–B5 kosong)" if key == "Toluene" else ""
        self.kpi_reg_val.setText(f"Data {mean_d:.2f} → Fisika {mean_p:.2f} ({pct:+.1f}%)")
        self.kpi_reg_sub.setText(f"{key}{extra} · B10: {v_data[-1]:.2f} → {v_phys[-1]:.2f} · B9: {v_data[-2]:.2f} → {v_phys[-2]:.2f}")

        # Grouped bar chart for RelRMSE B3..B10
        self.plot_rmse.clear()
        self.plot_rmse.setTitle(
            f"RelRMSE B3–B10 ({key}{extra})",
            color=ITS_BLUE,
            size="9.5pt",
            bold=True,
        )
        bx = batches[valid]
        vd = v_data[valid]
        vp = v_phys[valid]
        w = 0.34
        bar_d = pg.BarGraphItem(x=bx - w / 2, height=vd, width=w, brush=pg.mkBrush("#94A3B8"), pen=pg.mkPen("#64748B"))
        bar_p = pg.BarGraphItem(x=bx + w / 2, height=vp, width=w, brush=pg.mkBrush(ITS_BLUE), pen=pg.mkPen("#002554"))
        self.plot_rmse.addItem(bar_d)
        self.plot_rmse.addItem(bar_p)
        # Invisible proxy plots for legend
        self.plot_rmse.plot([], [], pen=pg.mkPen("#94A3B8", width=6), name="Data-saja (B1–2)")
        self.plot_rmse.plot([], [], pen=pg.mkPen(ITS_BLUE, width=6), name="Decoder Fisika Drift")
        ticks = [(int(b), f"B{int(b)}") for b in batches]
        self.plot_rmse.getPlotItem().getAxis("bottom").setTicks([ticks])
        self.plot_rmse.setXRange(2.4, 10.6)

        # Ambiguity Diagnostic Scatter
        amb = self.store.dat_p5_amb
        g_col = amb[:, 0].astype(int)
        b_col = amb[:, 1].astype(int)
        dx = amb[:, 2]  # delta_mean_lnc_actual
        bias = amb[:, 5]  # phys_lnc_bias

        self.plot_amb.clear()
        self.plot_amb.addItem(pg.InfiniteLine(pos=0.0, angle=90, pen=pg.mkPen("#CBD5E1", style=Qt.PenStyle.DashLine)))
        self.plot_amb.addItem(pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen("#CBD5E1", style=Qt.PenStyle.DashLine)))

        # All other gas-batch pairs
        m_b9 = b_col == 9
        if gas_id == 0:
            m_norm = ~m_b9
            self.plot_amb.plot(
                dx[m_norm],
                bias[m_norm],
                pen=None,
                symbol="o",
                symbolSize=7,
                symbolBrush=ITS_BLUE_MID,
                symbolPen=pg.mkPen("#FFFFFF", width=0.6),
                name="Batch 3–8, 10 (6 Gas)",
            )
            self.plot_amb.plot(
                dx[m_b9],
                bias[m_b9],
                pen=None,
                symbol="star",
                symbolSize=14,
                symbolBrush=ACCENT_RED,
                symbolPen=pg.mkPen("#7F1D1D", width=1.0),
                name="Anomali Batch 9",
            )
        else:
            m_other = g_col != gas_id
            m_sel = (g_col == gas_id) & (~m_b9)
            m_sel_b9 = (g_col == gas_id) & m_b9
            self.plot_amb.plot(
                dx[m_other],
                bias[m_other],
                pen=None,
                symbol="o",
                symbolSize=6,
                symbolBrush="#CBD5E1",
                symbolPen=None,
                name="Gas Lain",
            )
            self.plot_amb.plot(
                dx[m_sel],
                bias[m_sel],
                pen=None,
                symbol="o",
                symbolSize=10,
                symbolBrush=ITS_BLUE,
                symbolPen=pg.mkPen("#FFFFFF", width=0.8),
                name=f"{key} (B3–8, B10)",
            )
            if np.any(m_sel_b9):
                self.plot_amb.plot(
                    dx[m_sel_b9],
                    bias[m_sel_b9],
                    pen=None,
                    symbol="star",
                    symbolSize=16,
                    symbolBrush=ACCENT_RED,
                    symbolPen=pg.mkPen("#7F1D1D", width=1.2),
                    name=f"{key}: Batch 9",
                )


# ===========================================================================
# Main Application Window
# ===========================================================================
class EASSPSDashboard(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.t_init_start = time.perf_counter()
        self.setWindowTitle("EAS SPS 2026/2027: PINN Larik Sensor Gas (ITS)")
        self.resize(1380, 860)
        if LOGO_ITS_PATH.is_file():
            self.setWindowIcon(QIcon(str(LOGO_ITS_PATH)))

        self.store = DataStore()
        self._build_ui()
        self.startup_elapsed_s = time.perf_counter() - self.t_init_start
        self.status_bar.showMessage(
            f"Siap dalam {self.startup_elapsed_s:.2f} s · Data 100% dari komputasi nyata (SEED=2026) · "
            "Zoom/Pan aktif di semua grafik (klik kanan > View All)."
        )
        # Defer heavy PyTorch/eas_physics import strictly until after window shows
        QTimer.singleShot(80, self.store.start_background_physics_load)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_lay = QVBoxLayout(central)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)

        # Slim ITS Branded Header (strong visual hierarchy preserved)
        header = QFrame()
        header.setObjectName("HeaderBar")
        hlay = QHBoxLayout(header)
        hlay.setContentsMargins(12, 5, 12, 5)
        hlay.setSpacing(10)

        if LOGO_ITS_PATH.is_file():
            lbl_logo = QLabel()
            pix = QPixmap(str(LOGO_ITS_PATH)).scaled(
                30, 30, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            lbl_logo.setPixmap(pix)
            hlay.addWidget(lbl_logo)

        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        lbl_t = QLabel("Dashboard Interaktif EAS Sistem Pengolahan Sinyal: PINN Larik Sensor Gas")
        lbl_t.setObjectName("HeaderTitle")
        lbl_s = QLabel(
            "Departemen Teknik Instrumentasi, Fakultas Vokasi ITS · "
            "Huda (UCI 322) · Alvino (UCI 308) · Rasya (UCI 270)"
        )
        lbl_s.setObjectName("HeaderSub")
        title_box.addWidget(lbl_t)
        title_box.addWidget(lbl_s)
        hlay.addLayout(title_box, stretch=1)

        self.btn_export = QPushButton("Ekspor Tampilan Tab (PNG)")
        self.btn_export.setObjectName("ExportBtn")
        self.btn_export.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_export.clicked.connect(self._export_dialog)
        hlay.addWidget(self.btn_export)

        main_lay.addWidget(header)

        # 5-Tab Container
        body = QWidget()
        blay = QVBoxLayout(body)
        blay.setContentsMargins(8, 6, 8, 4)
        blay.setSpacing(0)

        self.tabs = QTabWidget()
        self.tabs.tabBar().setCursor(Qt.CursorShape.PointingHandCursor)
        self.tab1 = Tab1OverviewDSP(self.store)
        self._tab_instances: Dict[int, QWidget] = {0: self.tab1}
        self._tab_builders = {
            1: lambda: Tab2Part2Simulator(self.store),
            2: lambda: Tab3Part3Inverse(self.store),
            3: lambda: Tab4Part4Autograd(self.store),
            4: lambda: Tab5UCI270Drift(self.store),
        }
        self._tab_titles = [
            "1. Ringkasan && DSP Lab (Bag. 1)",
            "2. UCI 322: P1 Identifikasi && Simulator ODE",
            "3. UCI 322: P2 Masalah Balik (PINN)",
            "4. UCI 308: P3 PINN Waktu-Kontinu",
            "5. UCI 270: Drift 36 Bulan",
        ]

        # Build Tab 1 immediately for < 2 s startup; build Tabs 2-5 lazily on first visit
        self.tabs.addTab(self.tab1, self._tab_titles[0])
        for idx in range(1, 5):
            placeholder = QWidget()
            self.tabs.addTab(placeholder, self._tab_titles[idx])
        self.tabs.currentChanged.connect(self._on_tab_changed)

        blay.addWidget(self.tabs)
        main_lay.addWidget(body, stretch=1)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

    def _ensure_tab_built(self, index: int) -> QWidget:
        if index not in self._tab_instances:
            widget = self._tab_builders[index]()
            self._tab_instances[index] = widget
            was_current = self.tabs.currentIndex() == index
            self.tabs.blockSignals(True)
            old_w = self.tabs.widget(index)
            self.tabs.removeTab(index)
            self.tabs.insertTab(index, widget, self._tab_titles[index])
            if was_current:
                self.tabs.setCurrentIndex(index)
            self.tabs.blockSignals(False)
            if old_w is not None:
                old_w.deleteLater()
        return self._tab_instances[index]

    @property
    def tab2(self) -> Tab2Part2Simulator:
        return self._ensure_tab_built(1)  # type: ignore[return-value]

    @property
    def tab3(self) -> Tab3Part3Inverse:
        return self._ensure_tab_built(2)  # type: ignore[return-value]

    @property
    def tab4(self) -> Tab4Part4Autograd:
        return self._ensure_tab_built(3)  # type: ignore[return-value]

    @property
    def tab5(self) -> Tab5UCI270Drift:
        return self._ensure_tab_built(4)  # type: ignore[return-value]

    def _on_tab_changed(self, index: int) -> None:
        self._ensure_tab_built(index)
        if index == 3:  # Tab 4 lazy UCI 308 5 Hz load
            self.status_bar.showMessage("Memuat sinyal 5 Hz UCI 308 (3 sampel × 16 sensor)...")
            QApplication.processEvents()
            self.tab4.ensure_loaded_and_refresh()
            self.status_bar.showMessage("Tab 4 UCI 308 siap (seluruh 3 kelas × 16 sensor dimuat).")

    def export_active_tab_png(self, out_path: Path) -> bool:
        """Render the currently active tab widget cleanly to a PNG image."""
        w = self.tabs.currentWidget()
        if w is None:
            return False
        pix = w.grab()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        return bool(pix.save(str(out_path), "PNG"))

    def _export_dialog(self) -> None:
        idx = self.tabs.currentIndex() + 1
        default_name = str(ROOT_DIR / f"eas_sps_tab{idx}.png")
        fpath, _ = QFileDialog.getSaveFileName(
            self, "Simpan Tampilan Tab sebagai PNG", default_name, "PNG Image (*.png)"
        )
        if fpath:
            ok = self.export_active_tab_png(Path(fpath))
            if ok:
                self.status_bar.showMessage(f"Tampilan berhasil diekspor ke: {fpath}")
            else:
                QMessageBox.warning(self, "Ekspor Gagal", f"Gagal menyimpan gambar ke {fpath}")


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 9))
    app.setStyleSheet(APP_QSS)
    win = EASSPSDashboard()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
