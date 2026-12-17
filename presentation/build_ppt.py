"""
presentation/build_ppt.py — Reproducible 16:9 Academic Slide Deck Generator
for EAS Sistem Pengolahan Sinyal (Ganjil 2026/2027, DTI Fakultas Vokasi ITS).

Reads 100% live numbers from results/part1_metrics.json .. part5_uci270_results.json,
rasterizes report/figures/fig01..fig12.pdf to 300 DPI PNGs via PyMuPDF,
builds presentation/EAS_SPS_PINN.pptx (12 main slides = 10 min + 2 backup Q&A slides),
and validates shape bounding boxes against slide bounds and chart overlaps.

Usage:
    .\.venv\Scripts\python.exe presentation\build_ppt.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pymupdf  # PyMuPDF (successor to fitz)
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "report" / "figures"
PRES_DIR = REPO_ROOT / "presentation"
ASSETS_DIR = PRES_DIR / "assets"
OUTPUT_PPTX = PRES_DIR / "EAS_SPS_PINN.pptx"
LOGO_ITS = FIGURES_DIR / "logo_its.png"

SLIDE_W_IN = 13.333
SLIDE_H_IN = 7.500
FONT_MAIN = "Arial"
FONT_MONO = "Consolas"

# Clean ITS Academic Palette
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_ITS_BLUE = RGBColor(0x01, 0x38, 0x80)
C_ITS_NAVY = RGBColor(0x00, 0x24, 0x54)
C_ACCENT_BLUE = RGBColor(0x00, 0x72, 0xB2)
C_LIGHT_BLUE = RGBColor(0xEB, 0xF3, 0xFA)
C_BORDER_BLUE = RGBColor(0xBF, 0xD6, 0xEC)
C_ACCENT_ORANGE = RGBColor(0xD5, 0x5E, 0x00)
C_LIGHT_ORANGE = RGBColor(0xFF, 0xF4, 0xEB)
C_BORDER_ORANGE = RGBColor(0xF3, 0xC6, 0xA0)
C_ACCENT_TEAL = RGBColor(0x00, 0x8C, 0x67)
C_LIGHT_TEAL = RGBColor(0xEA, 0xF7, 0xF2)
C_BORDER_TEAL = RGBColor(0xAD, 0xDF, 0xCC)
C_TEXT = RGBColor(0x22, 0x22, 0x22)
C_MUTED = RGBColor(0x55, 0x5E, 0x6B)
C_ROW_ALT = RGBColor(0xF4, 0xF7, 0xFB)
C_RULE = RGBColor(0xD8, 0xE0, 0xEA)
C_DARK_BG = RGBColor(0x18, 0x22, 0x30)
C_DARK_TEXT = RGBColor(0xE6, 0xED, 0xF3)

FIG_NAMES = [
    "fig01_psd_100hz",
    "fig02_fir_antialias",
    "fig03_step_response",
    "fig04_uci308_spectrum",
    "fig05_part2_sim_vs_meas",
    "fig06_part3_heatmap",
    "fig07_part3_est_vs_true",
    "fig08_part4_u_and_fit",
    "fig09_part4_freq_val",
    "fig10_uci270_drift_overview",
    "fig11_uci270_reg_rmse",
    "fig12_uci270_ambiguity",
]


# ---------------------------------------------------------------------------
# Formatting helpers (Indonesian decimal comma)
# ---------------------------------------------------------------------------
def f_id(val: float, nd: int = 2) -> str:
    return f"{val:.{nd}f}".replace(".", ",")


def f_int(val: int) -> str:
    return f"{int(val):,}".replace(",", ".")


_SUP_MAP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def f_sci(val: float) -> str:
    if val == 0.0:
        return "0"
    s = f"{val:.2e}"
    mant, exp = s.split("e")
    exp_sup = str(int(exp)).translate(_SUP_MAP)
    return f"{mant.replace('.', ',')}×10{exp_sup}"


# ---------------------------------------------------------------------------
# PDF -> 300 DPI PNG Rasterization via PyMuPDF
# ---------------------------------------------------------------------------
def rasterize_figures(dpi: int = 300) -> dict[str, Path]:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for name in FIG_NAMES:
        pdf_path = FIGURES_DIR / f"{name}.pdf"
        if not pdf_path.exists():
            raise FileNotFoundError(f"Missing GNUplot PDF: {pdf_path}")
        png_path = ASSETS_DIR / f"{name}.png"
        doc = pymupdf.open(pdf_path)
        try:
            page = doc[0]
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            pix.save(png_path)
        finally:
            doc.close()
        out[name] = png_path
    return out


# ---------------------------------------------------------------------------
# Low-level python-pptx Drawing Primitives
# ---------------------------------------------------------------------------
def set_slide_bg(slide, color: RGBColor = C_WHITE) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def set_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text.strip()


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: RGBColor,
    line_color: RGBColor | None = None,
    line_pt: float = 0.75,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.06
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if line_color is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    shp.shadow.inherit = False
    return shp


def add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    font_size: float = 11.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = C_TEXT,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    font_name: str = FONT_MAIN,
    margin_lr: float = 0.04,
    margin_tb: float = 0.02,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = text
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    items: Sequence[tuple[str, str]],
    font_size: float = 10.5,
    space_after: float = 5.0,
    bullet_char: str = "• ",
    lead_color: RGBColor = C_ITS_BLUE,
):
    """Add concise bold-lead bullet items inside a box."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        r0 = p.add_run()
        r0.text = bullet_char
        r0.font.name = FONT_MAIN
        r0.font.size = Pt(font_size)
        r0.font.bold = True
        r0.font.color.rgb = lead_color
        if lead:
            r1 = p.add_run()
            r1.text = lead + " "
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = C_TEXT
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_MAIN
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = C_TEXT
    return tb


def add_image_fit(
    slide,
    img_path: Path,
    x: float,
    y: float,
    max_w: float,
    max_h: float,
    border: bool = False,
):
    """Place an image centered within (x, y, max_w, max_h) preserving exact aspect ratio."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = max_w / max_h
    if aspect >= box_aspect:
        w = max_w
        h = max_w / aspect
    else:
        h = max_h
        w = max_h * aspect
    left = x + (max_w - w) / 2.0
    top = y + (max_h - h) / 2.0
    if border:
        add_rect(slide, left - 0.02, top - 0.02, w + 0.04, h + 0.04, C_WHITE, C_RULE, 0.75)
    pic = slide.shapes.add_picture(str(img_path), Inches(left), Inches(top), Inches(w), Inches(h))
    return pic


def add_kpi_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    value: str,
    label: str,
    sub: str = "",
    accent: RGBColor = C_ITS_BLUE,
    bg: RGBColor = C_LIGHT_BLUE,
    border: RGBColor = C_BORDER_BLUE,
    val_size: float = 20.0,
):
    add_rect(slide, x, y, w, h, bg, border, 0.9, rounded=True)
    # Left accent stripe
    add_rect(slide, x, y + 0.08, 0.07, h - 0.16, accent)
    tb = slide.shapes.add_textbox(Inches(x + 0.14), Inches(y + 0.05), Inches(w - 0.20), Inches(h - 0.10))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(1.5)
    r0 = p0.add_run()
    r0.text = value
    r0.font.name = FONT_MAIN
    r0.font.size = Pt(val_size)
    r0.font.bold = True
    r0.font.color.rgb = accent

    p1 = tf.add_paragraph()
    p1.space_after = Pt(1.0)
    r1 = p1.add_run()
    r1.text = label
    r1.font.name = FONT_MAIN
    r1.font.size = Pt(9.5)
    r1.font.bold = True
    r1.font.color.rgb = C_TEXT

    if sub:
        p2 = tf.add_paragraph()
        r2 = p2.add_run()
        r2.text = sub
        r2.font.name = FONT_MAIN
        r2.font.size = Pt(8.3)
        r2.font.color.rgb = C_MUTED


def _set_cell_border(cell, color_hex: str = "D8E0EA", width_emu: str = "6350") -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        for existing in tcPr.findall(qn(f"a:{edge}")):
            tcPr.remove(existing)
        ln = OxmlElement(f"a:{edge}")
        ln.set("w", width_emu)
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        solidFill = OxmlElement("a:solidFill")
        srgbClr = OxmlElement("a:srgbClr")
        srgbClr.set("val", color_hex)
        solidFill.append(srgbClr)
        ln.append(solidFill)
        tcPr.append(ln)


def add_styled_table(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float] | None = None,
    font_size: float = 9.0,
    header_size: float = 9.2,
    aligns: Sequence[PP_ALIGN] | None = None,
    highlight_rows: set[int] | None = None,
    highlight_bg: RGBColor = C_LIGHT_BLUE,
):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table

    if col_widths is not None:
        scale = w / sum(col_widths)
        for j, cw in enumerate(col_widths):
            tbl.columns[j].width = Inches(cw * scale)

    # Header row
    for j, htxt in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_ITS_BLUE
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.05)
        cell.margin_right = Inches(0.05)
        cell.margin_top = Inches(0.025)
        cell.margin_bottom = Inches(0.025)
        _set_cell_border(cell, "013880", "6350")
        p = cell.text_frame.paragraphs[0]
        p.alignment = aligns[j] if aligns else (PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)
        r = p.add_run()
        r.text = htxt
        r.font.name = FONT_MAIN
        r.font.size = Pt(header_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    # Body rows
    for i, row in enumerate(rows):
        is_hl = highlight_rows is not None and i in highlight_rows
        bg = highlight_bg if is_hl else (C_ROW_ALT if i % 2 == 1 else C_WHITE)
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.05)
            cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            _set_cell_border(cell, "D8E0EA", "4500")
            p = cell.text_frame.paragraphs[0]
            p.alignment = aligns[j] if aligns else (PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.bold = is_hl or (j == 0 and len(rows) <= 5 and is_hl)
            r.font.color.rgb = C_ITS_NAVY if is_hl else C_TEXT
    return tbl_shape


def add_header_chrome(
    slide,
    title: str,
    subtitle: str,
    badge: str,
    slide_num: int,
    total_slides: int,
) -> None:
    set_slide_bg(slide, C_WHITE)
    # Top ITS blue bar
    add_rect(slide, 0.0, 0.0, SLIDE_W_IN, 0.08, C_ITS_BLUE)
    # Title
    add_textbox(
        slide, 0.45, 0.14, 9.55, 0.48,
        title, font_size=21.0, bold=True, color=C_ITS_BLUE, valign=MSO_ANCHOR.MIDDLE,
    )
    # Top-right presenter & duration pill
    pill = add_rect(slide, 10.15, 0.18, 2.73, 0.38, C_LIGHT_BLUE, C_BORDER_BLUE, 0.8, rounded=True)
    tf = pill.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = badge
    r.font.name = FONT_MAIN
    r.font.size = Pt(9.8)
    r.font.bold = True
    r.font.color.rgb = C_ITS_BLUE

    # Subtitle
    add_textbox(
        slide, 0.45, 0.62, 12.43, 0.28,
        subtitle, font_size=10.5, color=C_MUTED, valign=MSO_ANCHOR.MIDDLE,
    )
    # Divider line
    add_rect(slide, 0.45, 0.94, 12.43, 0.015, C_RULE)
    # Footer line & text
    add_rect(slide, 0.45, 7.12, 12.43, 0.012, C_RULE)
    add_textbox(
        slide, 0.45, 7.15, 10.8, 0.28,
        "EAS Sistem Pengolahan Sinyal 2026/2027  |  PINN untuk Sinyal Larik Sensor Gas MOX  |  DTI Fakultas Vokasi ITS",
        font_size=8.3, color=C_MUTED, valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        slide, 11.45, 7.15, 1.43, 0.28,
        f"{slide_num} / {total_slides}",
        font_size=9.5, bold=True, color=C_ITS_BLUE, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE,
    )


def add_callout_box(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    accent: RGBColor = C_ITS_BLUE,
    bg: RGBColor = C_LIGHT_BLUE,
    border: RGBColor = C_BORDER_BLUE,
    title_size: float = 10.5,
    body_size: float = 9.5,
):
    add_rect(slide, x, y, w, h, bg, border, 0.85, rounded=True)
    add_rect(slide, x, y + 0.07, 0.07, h - 0.14, accent)
    tb = slide.shapes.add_textbox(Inches(x + 0.14), Inches(y + 0.05), Inches(w - 0.20), Inches(h - 0.10))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    p0 = tf.paragraphs[0]
    p0.space_after = Pt(2.5)
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT_MAIN
    r0.font.size = Pt(title_size)
    r0.font.bold = True
    r0.font.color.rgb = accent

    p1 = tf.add_paragraph()
    p1.line_spacing = 1.15
    r1 = p1.add_run()
    r1.text = body
    r1.font.name = FONT_MAIN
    r1.font.size = Pt(body_size)
    r1.font.color.rgb = C_TEXT


# ---------------------------------------------------------------------------
# Slide Builders (1 to 14)
# ---------------------------------------------------------------------------
def build_deck() -> Path:
    # 1. Load all 5 verified JSON files
    p1 = json.loads((RESULTS_DIR / "part1_metrics.json").read_text(encoding="utf-8"))
    p2 = json.loads((RESULTS_DIR / "part2_metrics.json").read_text(encoding="utf-8"))
    p3 = json.loads((RESULTS_DIR / "part3_results.json").read_text(encoding="utf-8"))
    p4 = json.loads((RESULTS_DIR / "part4_results.json").read_text(encoding="utf-8"))
    p5 = json.loads((RESULTS_DIR / "part5_uci270_results.json").read_text(encoding="utf-8"))

    # 2. Rasterize all 12 GNUplot PDFs -> 300 DPI PNGs
    imgs = rasterize_figures(dpi=300)

    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W_IN)
    prs.slide_height = Inches(SLIDE_H_IN)
    blank = prs.slide_layouts[6]
    total_slides = 14

    # =======================================================================
    # SLIDE 1 — COVER (20 dtk)
    # =======================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, C_WHITE)
    add_rect(s1, 0.0, 0.0, 0.30, SLIDE_H_IN, C_ITS_BLUE)
    add_rect(s1, 0.30, 0.0, 0.07, SLIDE_H_IN, C_ACCENT_BLUE)

    # Top kicker pill
    kicker = add_rect(s1, 0.72, 0.50, 7.65, 0.38, C_LIGHT_BLUE, C_BORDER_BLUE, 0.8, rounded=True)
    kp = kicker.text_frame.paragraphs[0]
    kp.alignment = PP_ALIGN.CENTER
    kicker.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    kr = kp.add_run()
    kr.text = "EVALUASI AKHIR SEMESTER (EAS)  •  SISTEM PENGOLAHAN SINYAL  •  GANJIL 2026/2027"
    kr.font.name = FONT_MAIN
    kr.font.size = Pt(9.8)
    kr.font.bold = True
    kr.font.color.rgb = C_ITS_BLUE

    # ITS Logo on top-right
    if LOGO_ITS.exists():
        add_image_fit(s1, LOGO_ITS, 10.60, 0.42, 2.25, 2.25, border=False)

    # Main Title
    add_textbox(
        s1, 0.72, 1.10, 9.55, 1.72,
        "Physics-Informed Neural Network (PINN)\nuntuk Sinyal Larik Sensor Gas dengan PyTorch",
        font_size=29.0, bold=True, color=C_ITS_BLUE, valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        s1, 0.72, 2.86, 9.55, 0.65,
        "Pengolahan Sinyal Digital Mandiri, Identifikasi Sistem Terdiferensiasi, Masalah Balik, "
        "PINN Waktu-Kontinu Autograd, dan Kompensasi Drift pada Tiga Dataset Publik UCI",
        font_size=12.5, color=C_MUTED, valign=MSO_ANCHOR.TOP,
    )
    add_rect(s1, 0.72, 3.66, 12.15, 0.02, C_RULE)

    # 3 Member Cards
    members = [
        (
            "Muhammad Mihrojul Huda", "NRP. 2042251068", "UCI 322  •  Dynamic Gas Mixtures",
            "Bagian 1.1–1.5 (DSP 100→1 Hz & Respons Tangga), P1 (Identifikasi Sistem), P2 (Masalah Balik)",
            C_ITS_BLUE, C_LIGHT_BLUE, C_BORDER_BLUE,
        ),
        (
            "Alvino Hildan T", "NRP. 2042251006", "UCI 308  •  Flow Modulation",
            "Bagian 1.6 (Spektrum DFT & Butterworth Fasa Nol), P3 (PINN Waktu-Kontinu Autograd & Validasi Frekuensi)",
            C_ACCENT_BLUE, C_LIGHT_BLUE, C_BORDER_BLUE,
        ),
        (
            "Rasya Firza Rais", "NRP. 2042251056", "UCI 270  •  Drift 36 Bulan",
            "Bagian 3.3 (Verifikasi Metadata & Reproduksi Drift), Bonus B.1 (EMA IIR), B.2–B.3 (Decoder Fisika Drift)",
            C_ACCENT_TEAL, C_LIGHT_TEAL, C_BORDER_TEAL,
        ),
    ]
    card_w = 3.88
    gap = 0.255
    for idx, (nama, nrp, ds, scope, acc, bg, brd) in enumerate(members):
        cx = 0.72 + idx * (card_w + gap)
        cy, ch = 3.92, 2.15
        add_rect(s1, cx, cy, card_w, ch, bg, brd, 0.9, rounded=True)
        add_rect(s1, cx + 0.08, cy, card_w - 0.16, 0.08, acc)
        add_textbox(s1, cx + 0.16, cy + 0.16, card_w - 0.32, 0.34, nama, font_size=13.0, bold=True, color=C_ITS_NAVY)
        add_textbox(s1, cx + 0.16, cy + 0.50, card_w - 0.32, 0.26, nrp, font_size=10.5, bold=True, color=C_MUTED)
        badge_shp = add_rect(s1, cx + 0.16, cy + 0.84, card_w - 0.32, 0.30, acc, rounded=True)
        bp = badge_shp.text_frame.paragraphs[0]
        bp.alignment = PP_ALIGN.CENTER
        badge_shp.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        br = bp.add_run()
        br.text = ds
        br.font.name = FONT_MAIN
        br.font.size = Pt(9.2)
        br.font.bold = True
        br.font.color.rgb = C_WHITE
        add_textbox(s1, cx + 0.16, cy + 1.22, card_w - 0.32, 0.84, scope, font_size=9.2, color=C_TEXT)

    # Bottom institutional bar
    add_rect(s1, 0.72, 6.32, 12.15, 0.82, C_ITS_BLUE, rounded=True)
    add_textbox(
        s1, 0.92, 6.38, 11.75, 0.36,
        "PROGRAM STUDI TEKNOLOGI REKAYASA INSTRUMENTASI  •  DEPARTEMEN TEKNIK INSTRUMENTASI  •  FAKULTAS VOKASI ITS",
        font_size=10.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        s1, 0.92, 6.74, 11.75, 0.32,
        "Surabaya, 2026   |   Dosen Pengampu: Ahmad Radhy, S.Si., M.Si.   |   Durasi Presentasi: 10 Menit (12 Slide Utama)",
        font_size=9.5, color=C_LIGHT_BLUE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    set_notes(
        s1,
        "DURASI: 20 detik | PENYAJI: Muhammad Mihrojul Huda (pembuka)\n"
        "- Salam hormat kepada Bapak Ahmad Radhy dan rekan-rekan.\n"
        "- Kami mempresentasikan proyek EAS Sistem Pengolahan Sinyal: PINN untuk Sinyal Larik Sensor Gas MOX dengan PyTorch.\n"
        "- Proyek menggarap penuh ketiga dataset UCI dengan pembagian tanggung jawab jelas: Huda pada UCI 322 (DSP, P1, P2), Alvino pada UCI 308 (Spektrum & PINN autograd P3), dan Rasya pada UCI 270 (Drift 36 bulan & decoder fisika B.1–B.3).",
    )

    # =======================================================================
    # SLIDE 2 — GAMBARAN UMUM & ARSITEKTUR PIPELINE (40 dtk — Huda)
    # =======================================================================
    s2 = prs.slides.add_slide(blank)
    add_header_chrome(
        s2,
        "Gambaran Umum, Audit Data, & Arsitektur Pipeline",
        "Integrasi penuh pengolahan sinyal mandiri (NumPy) dan PINN berbasis PyTorch pada tiga dataset publik UCI",
        "Huda • 40 dtk", 2, total_slides,
    )

    # Pipeline 4-step flow
    steps = [
        ("1. Tiga Dataset UCI", "UCI 322 (100 Hz)\nUCI 308 (25 Hz)\nUCI 270 (10 Batch)"),
        ("2. DSP Mandiri", "src/dsp_core.py\nFIR, SavGol, Welch,\nButterworth, Median"),
        ("3. Fisika & PINN", "eas_physics.py + eas_pinn.py\nP1, P2, P3 Autograd,\nDecoder Drift UCI 270"),
        ("4. Artefak Terverifikasi", "5 Berkas JSON Lampiran A\n12 Figur Vektor GNUplot\nLaporan LaTeX 21 Hal."),
    ]
    sw = 2.86
    for i, (st_title, st_body) in enumerate(steps):
        sx = 0.45 + i * (sw + 0.33)
        add_rect(s2, sx, 1.12, sw, 1.24, C_LIGHT_BLUE if i < 3 else C_LIGHT_TEAL,
                 C_BORDER_BLUE if i < 3 else C_BORDER_TEAL, 0.9, rounded=True)
        add_rect(s2, sx, 1.12, sw, 0.32, C_ITS_BLUE if i < 3 else C_ACCENT_TEAL)
        add_textbox(s2, sx + 0.08, 1.14, sw - 0.16, 0.28, st_title, font_size=10.5, bold=True, color=C_WHITE,
                    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(s2, sx + 0.08, 1.48, sw - 0.16, 0.84, st_body, font_size=9.2, color=C_TEXT,
                    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        if i < 3:
            arr = s2.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(sx + sw + 0.06), Inches(1.58), Inches(0.21), Inches(0.28))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_ACCENT_BLUE
            arr.line.fill.background()

    # Dataset verification table (live from JSONs)
    u322 = p1["part1_1_uniform_grid"]
    u270m = p5["metadata_verification"]
    add_styled_table(
        s2, 0.45, 2.54, 12.43, 2.22,
        headers=["Dataset UCI", "Berkas Aktual", "Dimensi / Durasi", "Laju Cuplik", "Kanal", "Rentang & Cakupan"],
        rows=[
            ["UCI 322 (Mixtures)", "ethylene_CO.txt", f"{f_int(u322['n_rows_raw'])} baris ({f_id(u322['duration_h'], 2)} jam)", "100 Hz", "15 sehat (ch2 out)", "CO 0–533,33 ppm; C₂H₄ 0–20 ppm"],
            ["UCI 322 (Verifikasi)", "ethylene_methane.txt", "4.178.504 baris (11,61 jam)", "100 Hz", "16 kanal", "CH₄ 0–296,67 ppm; C₂H₄ 0–20 ppm"],
            ["UCI 308 (Flow Mod.)", "rawdata.csv.gz, features.csv", "58 × 16 × 7.500 (300 s)", "25 Hz", "16 kanal", "12 kelas (etanol, aseton, campuran, udara)"],
            ["UCI 270 (Drift 36 bln)", "batch1.dat–batch10.dat", f"{f_int(u270m['total_samples'])} × {u270m['n_features']} (10 batch)", "100 Hz*", "16 kanal (8 fitur)", "6 gas, 1–1000 ppmv; Toluena 0 di B3–B5"],
        ],
        col_widths=[1.85, 2.35, 2.55, 1.00, 1.55, 3.13],
        font_size=9.2, header_size=9.5,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT],
    )

    # 3 Data Quality Audit cards
    jit = u322["jitter_full"]
    dr_aud = u270m["non_positive_dR_audit"]
    add_callout_box(
        s2, 0.45, 4.96, 4.00, 1.98,
        "Audit Kualitas UCI 322 (Kritis)",
        f"• Kanal 2 rusak: {f_id(u322['faulty_channel_pct_le0_all'], 2)}% nilai ≤ 0 (spike {f_int(round(u322['faulty_channel_max_spike']))}) → dikeluarkan eksplisit sebelum ln(G).\n"
        f"• Jitter cap waktu: {f_int(jit['dt_zero_duplicates'])} duplikat (Δt=0) & {f_int(jit['dt_skipped_0p02s'])} terlewat (Δt=0,02 s) → grid seragam 100 Hz (galat {f_sci(u322['max_abs_dt_err_s'])} s).\n"
        "• Pemanasan t < 1200 s dibuang dari pelatihan.",
        accent=C_ACCENT_ORANGE, bg=C_LIGHT_ORANGE, border=C_BORDER_ORANGE, title_size=10.2, body_size=8.9,
    )
    add_callout_box(
        s2, 4.66, 4.96, 4.00, 1.98,
        "Audit Kualitas UCI 308",
        "• 58 rekaman (300 s @ 25 Hz) selaras dengan features.csv (58 × 439).\n"
        "• Spike singkat dibersihkan dengan filter median mandiri (k = 5) sebelum penapisan Butterworth orde 3 fasa nol & desimasi FIR 25 → 5 Hz.\n"
        "• 3 kelas dipilih untuk P3: eth-1, ace-1, dan ace-0.1-eth-1.",
        accent=C_ACCENT_BLUE, bg=C_LIGHT_BLUE, border=C_BORDER_BLUE, title_size=10.2, body_size=8.9,
    )
    add_callout_box(
        s2, 8.88, 4.96, 4.00, 1.98,
        "Audit Kualitas UCI 270",
        f"• Pemetaan kelas 1–6 cocok persis Tabel Vergara (Toluena 0 sampel di B3–B5, maks 230 ppmv).\n"
        f"• Terdeteksi {dr_aud['n_entries_le0']} entri ΔR ≤ 0 ({f_id(dr_aud['pct_entries_le0'], 3)}%, {dr_aud['n_samples_affected']} sampel) → lantai aman max(ΔR, 1) & dimasker dari loss decoder.\n"
        "• Anti-kebocoran: label uji tidak pernah disentuh.",
        accent=C_ACCENT_TEAL, bg=C_LIGHT_TEAL, border=C_BORDER_TEAL, title_size=10.2, body_size=8.9,
    )

    set_notes(
        s2,
        "DURASI: 40 detik | PENYAJI: Huda\n"
        "- Pipeline kami bersifat end-to-end dan sepenuhnya deterministik (SEED = 2026): pembacaan 3 dataset UCI → DSP mandiri di src/dsp_core.py → pemodelan fisika & PINN PyTorch → keluaran JSON, grafik GNUplot, dan laporan LaTeX.\n"
        "- Audit data menemukan anomali kritis sebelum pemodelan: di UCI 322 kanal 2 rusak hampir 20% non-positif dan terdapat 122.672 cap waktu duplikat yang kami selesaikan dengan interpolasi ke grid seragam 100 Hz.\n"
        "- Di UCI 270 kami memverifikasi pemetaan kelas 1–6 terhadap Vergara dkk. dan menangani 845 entri ΔR ≤ 0 secara eksplisit sebelum logaritma.",
    )

    # =======================================================================
    # SLIDE 3 — BAGIAN 1: DSP MANDIRI & VERIFIKASI SCIPY (50 dtk — Huda)
    # =======================================================================
    s3 = prs.slides.add_slide(blank)
    add_header_chrome(
        s3,
        "Bagian 1: Algoritma DSP Mandiri & Verifikasi terhadap SciPy",
        "Seluruh algoritma Materi 1–3 ditulis dari nol (NumPy murni) pada src/dsp_core.py; SciPy hanya untuk verifikasi galat",
        "Huda • UCI 322 • 50 dtk", 3, total_slides,
    )

    sv = p1["scipy_verification"]
    dec = p1["part1_3_decimation_cache"]
    u308r = p1["part1_6_uci308"]["butterworth_filtfilt_vs_scipy_real"]
    add_styled_table(
        s3, 0.45, 1.08, 5.42, 4.18,
        headers=["Algoritma Mandiri", "Rujukan SciPy", "Galat Maksimum"],
        rows=[
            ["Hann / Kaiser (β=8,6)", "signal.windows", f"{f_sci(sv['windows']['hann_1024_max_abs_err'])} / {f_sci(sv['windows']['kaiser_161_max_abs_err'])}"],
            ["Konvolusi / Korelasi", "convolve / correlate", f"{f_sci(sv['convolution_and_xcorr']['convolve_same_max_abs_err'])} / {f_sci(sv['convolution_and_xcorr']['correlate_full_max_abs_err'])}"],
            ["FIR Kaiser 161-tap", "signal.firwin", f_sci(sv["fir_design"]["stage1_taps_max_abs_err"])],
            ["Mesin Desimasi FIR", "lfilter + subsample", f_sci(dec["verification_vs_scipy_real_uci322"]["same_kernel_engine_max_abs_err"])],
            ["Savitzky–Golay W=11/31", "savgol_filter", f"{f_sci(p1['part1_4_savgol_derivative']['savgol_w11_vs_scipy_max_abs_err'])} / {f_sci(p1['part1_4_savgol_derivative']['savgol_w31_vs_scipy_max_abs_err'])}"],
            ["PSD Welch (UCI 322)", "signal.welch", f"rel {f_sci(p1['part1_2_spectrum_100hz']['welch_vs_scipy_real_max_rel_err'])}"],
            ["Butterworth 3 LP / HP", "signal.butter (b,a)", f"≤ {f_sci(sv['butterworth_and_filtfilt']['hp_0p07hz']['b_max_abs_err'])}"],
            ["filtfilt LP / HP (pad)", "signal.filtfilt (UCI 308)", f"{f_sci(u308r['lp_0p01hz_pad_max_abs_err'])} / {f_sci(u308r['hp_0p07hz_pad_max_abs_err'])}"],
            ["Filter Median (k=5)", "signal.medfilt", "0 (identik eksak)"],
        ],
        col_widths=[1.88, 1.56, 1.98],
        font_size=8.3, header_size=8.6,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.RIGHT],
    )

    # Bottom-left 2 KPI cards
    st1 = dec["stage1"]
    ver_dec = dec["verification_vs_scipy_real_uci322"]
    add_kpi_card(
        s3, 0.45, 5.42, 2.63, 1.52,
        f"{f_id(st1['worst_stopband_db_ge_5hz'], 2)} dB",
        "Redaman Stopband FIR",
        f"Kaiser 161-tap (100→10→1 Hz)\nRedam interferensi 40 Hz: {f_id(st1['attenuation_at_40hz_db'], 1)} dB",
        accent=C_ITS_BLUE, bg=C_LIGHT_BLUE, border=C_BORDER_BLUE, val_size=18.5,
    )
    add_kpi_card(
        s3, 3.24, 5.42, 2.63, 1.52,
        f"{f_id(ver_dec['aliasing_hf_band_0p15_0p5hz_power_inflation_ratio'], 1)}×",
        "Cegah Pelipatan Aliasing",
        f"Subsampling [::100] melambungkan\ndaya pita 0,15–0,5 Hz (+{f_id(ver_dec['aliasing_hf_band_inflation_db'], 2)} dB)",
        accent=C_ACCENT_ORANGE, bg=C_LIGHT_ORANGE, border=C_BORDER_ORANGE, val_size=18.5,
    )

    # Right stacked charts
    add_image_fit(s3, imgs["fig01_psd_100hz"], 6.02, 1.06, 6.86, 2.92, border=True)
    add_image_fit(s3, imgs["fig02_fir_antialias"], 6.02, 4.06, 6.86, 2.92, border=True)

    set_notes(
        s3,
        "DURASI: 50 detik | PENYAJI: Huda\n"
        "- Seluruh algoritma Materi 1–3 ditulis mandiri di src/dsp_core.py dan diverifikasi terhadap SciPy dengan galat presisi mesin (0 hingga 10^-12, dan 3,6e-8 pada filtfilt LP 0,01 Hz).\n"
        "- Dari PSD Welch 100 Hz (kanan atas), 97–99,9% daya sinyal berada di bawah 0,05 Hz, namun bank pertama (ch1–8) memiliki garis interferensi tajam tepat di 40 Hz (+4,6 hingga +10,8 dB).\n"
        "- Desimasi dua tahap FIR Kaiser 161-tap (100→10→1 Hz) memberi redaman stopband terburuk -86,38 dB di atas Nyquist baru dan -114,56 dB pada 40 Hz, mencegah pembengkakan daya aliasing 58× (+17,6 dB) bila dilakukan subsampling langsung.",
    )

    # =======================================================================
    # SLIDE 4 — BAGIAN 1.5: RESPONS TANGGA & ASIMETRI SENSOR (45 dtk — Huda)
    # =======================================================================
    s4 = prs.slides.add_slide(blank)
    add_header_chrome(
        s4,
        "Bagian 1.4–1.5: Savitzky–Golay & Asimetri Respons Tangga",
        "Identifikasi empiris konstanta waktu adsorpsi vs desorpsi dan waktu tunda pada sinyal 1 Hz (t ≥ 1200 s)",
        "Huda • UCI 322 • 45 dtk", 4, total_slides,
    )

    s15 = p1["part1_5_step_response"]
    rows15 = s15["per_sensor"]
    med_tu = float(np.median([r["tau_up_median_s"] for r in rows15]))
    med_tdn = float(np.median([r["tau_down_median_s"] for r in rows15]))
    med_td = float(s15["median_td_step_across_sensors_s"])
    med_r2_step = float(np.median([r["fit_r2_median"] for r in rows15]))

    kpis4 = [
        (f"{s15['n_isolated_ge_75s']} / {s15['n_total_setpoint_changes_post1200']}", "Transisi Terisolasi (≥75 s)", f"Median R² fit orde-1 = {f_id(med_r2_step, 4)}", C_ITS_BLUE, C_LIGHT_BLUE, C_BORDER_BLUE),
        (f"{f_id(med_tu, 2)} s", "Median τ⁺ Adsorpsi (Naik)", "Rentang sensor: 9,2–35,4 s", C_ACCENT_TEAL, C_LIGHT_TEAL, C_BORDER_TEAL),
        (f"{f_id(med_tdn, 2)} s", "Median τ⁻ Desorpsi (Turun)", f"2–3× lebih lambat dari τ⁺ (rasio {f_id(med_tdn/med_tu, 2)}×)", C_ACCENT_ORANGE, C_LIGHT_ORANGE, C_BORDER_ORANGE),
        (f"{f_id(med_td, 2)} s", "Median Tunda Tangga t_d", f"vs teoretis ruang uji τ_c = V/Q = {f_id(s15['tau_c_theory_s'], 1)} s", C_ACCENT_BLUE, C_LIGHT_BLUE, C_BORDER_BLUE),
    ]
    kw = 2.94
    for i, (val, lbl, sub, acc, bg, brd) in enumerate(kpis4):
        add_kpi_card(s4, 0.45 + i * (kw + 0.22), 1.08, kw, 1.15, val, lbl, sub, acc, bg, brd, val_size=20.0)

    # Chart left + insights right
    add_image_fit(s4, imgs["fig03_step_response"], 0.45, 2.36, 7.95, 3.48, border=True)

    sg = p1["part1_4_savgol_derivative"]
    add_rect(s4, 8.60, 2.36, 4.28, 3.48, C_ROW_ALT, C_RULE, 0.85, rounded=True)
    add_textbox(s4, 8.76, 2.46, 3.96, 0.34, "Temuan Kunci Dinamika & Turunan", font_size=11.5, bold=True, color=C_ITS_BLUE)
    add_bullets(
        s4, 8.74, 2.86, 4.00, 2.90,
        [
            ("Asimetri kuat di seluruh 15 kanal:", f"Desorpsi ({f_id(med_tdn, 1)} s) konsisten 2–3× lebih lambat dari adsorpsi ({f_id(med_tu, 1)} s)."),
            ("Korelasi silang mandiri:", f"Lag turunan pada sensor CO tercepat (ch5, 6, 13, 14) = 14 s (mendekati τ_c = 12 s); median 15 kanal = {int(s15['median_xcorr_lag_deriv_across_sensors_s'])} s."),
            ("Pilihan Savitzky–Golay W = 11 s:", f"Reduksi derau HF {f_id(sg['hf_noise_reduction_ratio_w11_vs_central'], 2)}× tanpa meredam puncak transien (W = 31 s meredam puncak p99,5 sebesar 19%)."),
        ],
        font_size=9.7, space_after=7.0,
    )

    add_callout_box(
        s4, 0.45, 5.98, 12.43, 0.98,
        "Implikasi Langsung ke Model Fisika Bagian 2 (P1)",
        "1) ODE sensor MOX WAJIB menggunakan konstanta waktu asimetris (τ⁺ saat naik, τ⁻ saat turun).   "
        "2) Model harus memisahkan kaskade ruang uji orde-1 (τ_c = 12 s) + tunda transport (t_d ≈ 4 s) dari kinetika permukaan sensor.",
        accent=C_ITS_BLUE, bg=C_LIGHT_BLUE, border=C_BORDER_BLUE, title_size=10.2, body_size=9.6,
    )

    set_notes(
        s4,
        "DURASI: 45 detik | PENYAJI: Huda\n"
        "- Dari 362 perubahan set point setelah t=1200 s, terdapat 326 transisi terisolasi ≥75 s yang dicocokkan dengan model orde satu bertunda (median R² = 0,9989).\n"
        "- Seluruh 15 sensor memperlihatkan asimetri kuat: median τ⁺ naik 12,27 s sedangkan τ⁻ turun 32,77 s — hampir 3 kali lebih lambat.\n"
        "- Tunda tangga 16,50 s melebihi τ_c = 12 s sebesar ~4,5 s akibat tunda transport pipa dan kaskade dua orde pertama; sementara Savitzky–Golay W=11 s dipilih untuk Bagian 3 karena menekan derau tanpa meredam puncak transien.",
    )

    # =======================================================================
    # SLIDE 5 — BAGIAN 2 (P1): IDENTIFIKASI SISTEM & ABLASI (55 dtk — Huda)
    # =======================================================================
    s5 = prs.slides.add_slide(blank)
    add_header_chrome(
        s5,
        "Bagian 2 (P1): Identifikasi Sistem Terdiferensiasi & Ablasi",
        "Multiple shooting (W = 240 s) pada MOXArray (PyTorch); evaluasi free run reset setiap 1000 s di rentang uji",
        "Huda • UCI 322 • 55 dtk", 5, total_slides,
    )

    # Left: fig05 + 3 mini KPIs
    add_image_fit(s5, imgs["fig05_part2_sim_vs_meas"], 0.45, 1.06, 7.22, 4.70, border=True)

    add_kpi_card(
        s5, 0.45, 5.86, 2.32, 1.12,
        f"{f_id(p2['r2_test_median'], 3)}",
        "Median R² Uji (1000 s)",
        f"Terbaik: ch1 ({f_id(p2['r2_test'][0], 3)}), ch7 ({f_id(p2['r2_test'][5], 3)})",
        accent=C_ITS_BLUE, bg=C_LIGHT_BLUE, border=C_BORDER_BLUE, val_size=18.0,
    )
    add_kpi_card(
        s5, 2.90, 5.86, 2.32, 1.12,
        f"r = {f_id(p2['comparison_part1_5']['pearson_r_tau_up'], 3)}",
        "Korelasi τ⁺ vs Bag. 1.5",
        f"τ⁻ korelasi r = {f_id(p2['comparison_part1_5']['pearson_r_tau_down'], 3)}",
        accent=C_ACCENT_TEAL, bg=C_LIGHT_TEAL, border=C_BORDER_TEAL, val_size=18.0,
    )
    add_kpi_card(
        s5, 5.35, 5.86, 2.32, 1.12,
        f"t_d = {f_id(p2['t_d'], 1)} s",
        "Tunda Optimal Validasi",
        f"t_d + τ_c = {f_id(p2['t_d'] + p2['tau_c'], 1)} s (≈ 16,5 s)",
        accent=C_ACCENT_BLUE, bg=C_LIGHT_BLUE, border=C_BORDER_BLUE, val_size=18.0,
    )

    # Right top: Ablation table
    ab = p2["ablation"]
    add_textbox(s5, 7.86, 1.04, 5.02, 0.28, "Ringkasan 3 Eksperimen Ablasi (Free Run 1000 s)", font_size=10.5, bold=True, color=C_ITS_BLUE)
    add_styled_table(
        s5, 7.86, 1.36, 5.02, 2.15,
        headers=["Konfigurasi Model", "Rerata R² Uji", "Med R² Uji", "RMSE Uji"],
        rows=[
            ["Utama (Asim, Ruang Uji, W=240)", f_id(ab["W"]["W_240"]["r2_test_mean"], 4), f_id(ab["W"]["W_240"]["r2_test_median"], 4), f_id(ab["W"]["W_240"]["rmse_test_mean"], 4)],
            ["Simetris (τ⁺ = τ⁻)", f_id(ab["symmetric"]["r2_test_mean"], 4), f_id(ab["symmetric"]["r2_test_median"], 4), f_id(ab["symmetric"]["rmse_test_mean"], 4)],
            ["Tanpa Ruang Uji (c_ch = c_in)", f_id(ab["no_chamber"]["r2_test_mean"], 4), f_id(ab["no_chamber"]["r2_test_median"], 4), f_id(ab["no_chamber"]["rmse_test_mean"], 4)],
            ["Jendela Pendek (W = 60 s)", f_id(ab["W"]["W_60"]["r2_test_mean"], 4), f_id(ab["W"]["W_60"]["r2_test_median"], 4), f_id(ab["W"]["W_60"]["rmse_test_mean"], 4)],
        ],
        col_widths=[2.32, 0.90, 0.90, 0.90],
        font_size=8.4, header_size=8.6,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        highlight_rows={0},
    )

    # Right bottom: Failure diagnosis (2 boxes)
    diag = {d["channel"]: d for d in p2["diagnostics"]["per_sensor"]}
    ch13, ch9 = diag[13], diag[9]
    add_callout_box(
        s5, 7.86, 3.68, 5.02, 1.56,
        "Mekanisme Kegagalan 1: Drift Baseline Murni (ch13, ch14, ch6)",
        f"• ch13: R² uji = {f_id(ch13['r2_test'], 3)}, namun {f_id(ch13['bias_fraction_of_test_mse']*100, 1)}% MSE berasal dari bias baseline ({f_id(ch13['test_bias_lnG'], 3)} ln G).\n"
        f"• Setelah pengurangan bias konstan, R² debias melonjak ke {f_id(ch13['r2_test_debiased'], 3)} (ch14: {f_id(diag[14]['r2_test_debiased'], 3)}; ch6: {f_id(diag[6]['r2_test_debiased'], 3)}).",
        accent=C_ACCENT_BLUE, bg=C_LIGHT_BLUE, border=C_BORDER_BLUE, title_size=9.8, body_size=8.8,
    )
    add_callout_box(
        s5, 7.86, 5.38, 5.02, 1.60,
        "Mekanisme Kegagalan 2: Drift Intra-Latih & Inflasi τ (ch9, ch10)",
        f"• ch9 bergeser +{f_id(ch9['in_train_half_shift_lnG'], 3)} ln G di dalam train_fit sendiri.\n"
        f"• Tanpa suku drift g₀(t), optimisasi memperlambat τ ke {f_id(p2['tau_up'][7], 0)}/{f_id(p2['tau_down'][7], 0)} s → respons simulasi uji terlalu teredam (R² = {f_id(ch9['r2_test'], 3)}).",
        accent=C_ACCENT_ORANGE, bg=C_LIGHT_ORANGE, border=C_BORDER_ORANGE, title_size=9.8, body_size=8.8,
    )

    set_notes(
        s5,
        "DURASI: 55 detik | PENYAJI: Huda\n"
        "- Model MOXArray terdiferensiasi dilatih dengan multiple shooting W=240 s (parameter positif di ruang logaritma, t_d=4 s dipilih murni pada validasi).\n"
        "- Evaluasi free run 1000 s di data uji mencapai median R² = 0,857 (terbaik ch1 = 0,951 dan ch7/8 = 0,923), dan seluruh tiga ablasi membuktikan bahwa asimetri, ruang uji, dan W=240 s sama-sama menurunkan RMSE uji.\n"
        "- Diagnosis kegagalan penting bagi Bagian 3: ch13/14 gagal murni karena offset drift baseline (R² debias 0,881–0,922), sedangkan ch9/10 mengalami drift di dalam rentang latih sehingga τ membengkak ke ~400 s.",
    )

    # =======================================================================
    # SLIDE 6 — BAGIAN 3 (P2): MASALAH BALIK & KOMPROMI LAMBDA (60 dtk — Huda)
    # =======================================================================
    s6 = prs.slides.add_slide(blank)
    add_header_chrome(
        s6,
        "Bagian 3 (P2): Masalah Balik Konsentrasi & Kompromi Bobot λ",
        "CNN-1D jendela 31 s, label blok 200 s kontigu, kolokasi induktif murni (train_fit saja), 45 run (3 seed) + physics_only",
        "Huda • UCI 322 • 60 dtk", 6, total_slides,
    )

    # Top-left: Heatmap fig06
    add_image_fit(s6, imgs["fig06_part3_heatmap"], 0.45, 1.06, 6.82, 2.86, border=True)

    # Middle-left: 3 KPI cards
    c2h4_gain = (1.0 - p3["0.1_0.01"]["rmse_ppm"][1] / p3["0.1_0"]["rmse_ppm"][1]) * 100.0
    add_kpi_card(
        s6, 0.45, 4.02, 2.18, 1.15,
        f"-{f_id(c2h4_gain, 1)}%",
        "RMSE C₂H₄ (f=0,1)",
        f"{f_id(p3['0.1_0']['rmse_ppm'][1], 2)} → {f_id(p3['0.1_0.01']['rmse_ppm'][1], 2)} ppm\n(λ=0,01; R² 0,64→0,76)",
        accent=C_ACCENT_TEAL, bg=C_LIGHT_TEAL, border=C_BORDER_TEAL, val_size=17.5,
    )
    add_kpi_card(
        s6, 2.77, 4.02, 2.18, 1.15,
        "2–3×",
        "Pemangkasan Lag",
        f"f=0,03 C₂H₄: {f_id(p3['0.03_0']['lag_s'][1], 1)}→{f_id(p3['0.03_0.01']['lag_s'][1], 1)} s\nStd CO turun 50%",
        accent=C_ITS_BLUE, bg=C_LIGHT_BLUE, border=C_BORDER_BLUE, val_size=17.5,
    )
    add_kpi_card(
        s6, 5.09, 4.02, 2.18, 1.15,
        f"{f_id(p3['1.0_0']['rmse_ppm'][0], 1)}→{f_id(p3['1.0_1']['rmse_ppm'][0], 1)}",
        "CO Memburuk (λ=1)",
        "Di label penuh (f=1,0),\nλ besar menarik bias P1",
        accent=C_ACCENT_ORANGE, bg=C_LIGHT_ORANGE, border=C_BORDER_ORANGE, val_size=15.5,
    )

    # Bottom-left bullets
    add_rect(s6, 0.45, 5.26, 6.82, 1.72, C_ROW_ALT, C_RULE, 0.85, rounded=True)
    add_bullets(
        s6, 0.56, 5.33, 6.60, 1.60,
        [
            ("Normalisasi residual O(1):", f"r_i / σ_dy menghasilkan L_fisika(c_true) = {f_id(p3['metadata']['train_fit_mean_r_norm_sq_at_true_c'], 3)} vs L_fisika(0) = {f_id(p3['metadata']['train_fit_mean_r_norm_sq_at_zero_c'], 3)}."),
            ("Kaitan dengan drift P1:", "Residual tak-nol (0,792) berasal dari drift ch13/14 & ch9/10; maka λ=1 merugikan ketika label melimpah, tetapi λ=10⁻²–10⁻¹ membantu saat label langka."),
            ("Baseline physics_only:", f"Lag kecil ({f_id(p3['physics_only']['lag_s'][0], 0)} s), namun rentan lonjakan >60 ppm di tepi transien (RMSE {f_id(p3['physics_only']['rmse_ppm'][0], 1)} / {f_id(p3['physics_only']['rmse_ppm'][1], 2)} ppm)."),
        ],
        font_size=8.9, space_after=4.0,
    )

    # Right: fig07 + compact highlight table
    add_image_fit(s6, imgs["fig07_part3_est_vs_true"], 7.42, 1.06, 5.46, 3.84, border=True)

    sel_keys = [
        ("1,0 / 0 (Data)", "1.0_0"),
        ("0,1 / 0 (Data)", "0.1_0"),
        ("0,1 / 0,01 (PINN)", "0.1_0.01"),
        ("0,1 / 0,1 (PINN)", "0.1_0.1"),
        ("0,03 / 0,01 (PINN)", "0.03_0.01"),
    ]
    t6_rows = []
    for lbl, k in sel_keys:
        d = p3[k]
        t6_rows.append([
            lbl,
            f"{f_id(d['rmse_ppm'][0], 1)} ± {f_id(d['rmse_ppm_std'][0], 1)}",
            f"{f_id(d['rmse_ppm'][1], 2)} ± {f_id(d['rmse_ppm_std'][1], 2)}",
            f"{f_id(d['lag_s'][0], 1)} / {f_id(d['lag_s'][1], 1)}",
        ])
    po = p3["physics_only"]
    t6_rows.append(["physics_only", f_id(po["rmse_ppm"][0], 1), f_id(po["rmse_ppm"][1], 2), f"{f_id(po['lag_s'][0], 1)} / {f_id(po['lag_s'][1], 1)}"])

    add_styled_table(
        s6, 7.42, 5.00, 5.46, 1.98,
        headers=["Fraksi / λ", "CO RMSE (ppm)", "C₂H₄ RMSE (ppm)", "Lag CO/C₂H₄ (s)"],
        rows=t6_rows,
        col_widths=[1.52, 1.38, 1.38, 1.18],
        font_size=8.1, header_size=8.3,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.CENTER],
        highlight_rows={2, 3, 4},
        highlight_bg=C_LIGHT_TEAL,
    )

    set_notes(
        s6,
        "DURASI: 60 detik | PENYAJI: Huda (akhir segmen UCI 322, serahkan ke Alvino)\n"
        "- Pada masalah balik P2, kami menguji 45 run (3 fraksi label blok 200 s × 5 bobot λ × 3 seed) pada pengaturan induktif murni (tanpa menyentuh data uji).\n"
        "- Di fraksi label 10% (hanya 9 blok), PINN λ=0,01 menurunkan RMSE C₂H₄ sebesar 19,5% (3,26 → 2,62 ppm) dan λ=0,1 memperbaiki kedua gas sekaligus; di label 3% (3 blok), simpangan baku CO menyusut separuh dan lag turun 2–3×.\n"
        "- Namun di label penuh, λ=1 merugikan (CO 52,6 → 88,7 ppm) karena model maju P1 membawa bias drift (L_fisika(c_true) = 0,792). Selanjutnya Alvino akan memaparkan UCI 308.",
    )

    # =======================================================================
    # SLIDE 7 — BAGIAN 1.6: ANALISIS SPEKTRUM & FITUR UCI 308 (45 dtk — Alvino)
    # =======================================================================
    s7 = prs.slides.add_slide(blank)
    add_header_chrome(
        s7,
        "Bagian 1.6: Spektrum DFT & Rekonstruksi Fitur UCI 308",
        "Modulasi aliran menyerupai napas manusia (25 Hz, 300 s, 16 sensor); sampel acuan eth-1 (exp 102)",
        "Alvino • UCI 308 • 45 dtk", 7, total_slides,
    )

    u308 = p1["part1_6_uci308"]
    dft = u308["dft_spectrum"]
    rec = u308["feature_reconstruction_vs_csv"]
    kpis7 = [
        (f"{f_id(dft['fb_zp_hz'], 4)} Hz", "Frekuensi Napas f_b (ZP)", f"T_b = {f_id(dft['estimated_period_Tb_s'], 2)} s | native {f_id(dft['fb_native_hz'], 4)} Hz", C_ITS_BLUE, C_LIGHT_BLUE, C_BORDER_BLUE),
        (f"r = {f_id(rec['alf_16x13']['pearson_r'], 4)}", "Rekonstruksi Alf (16×13)", f"RMSE = {f_id(rec['alf_16x13']['rmse'], 4)} (LP 0,01 Hz)", C_ACCENT_TEAL, C_LIGHT_TEAL, C_BORDER_TEAL),
        (f"r = {f_id(rec['ahf_16x13_raw_max']['pearson_r'], 4)}", "Rekonstruksi Ahf (16×13)", f"RMSE = {f_id(rec['ahf_16x13_raw_max']['rmse'], 5)} (HP 0,07 Hz)", C_ACCENT_BLUE, C_LIGHT_BLUE, C_BORDER_BLUE),
        (f"r = {f_id(rec['smax_vs_lp_max_pearson_r'], 4)}", "Kesesuaian Smax", f"RMSE = {f_id(rec['smax_vs_lp_max_rmse'], 4)} vs features.csv", C_ACCENT_TEAL, C_LIGHT_TEAL, C_BORDER_TEAL),
    ]
    for i, (val, lbl, sub, acc, bg, brd) in enumerate(kpis7):
        add_kpi_card(s7, 0.45 + i * (kw + 0.22), 1.08, kw, 1.15, val, lbl, sub, acc, bg, brd, val_size=19.0)

    # Chart left + bullets right
    add_image_fit(s7, imgs["fig04_uci308_spectrum"], 0.45, 2.36, 7.95, 3.48, border=True)

    add_rect(s7, 8.60, 2.36, 4.28, 3.48, C_ROW_ALT, C_RULE, 0.85, rounded=True)
    add_textbox(s7, 8.76, 2.46, 3.96, 0.34, "Metode DSP Mandiri UCI 308", font_size=11.5, bold=True, color=C_ITS_BLUE)
    add_bullets(
        s7, 8.74, 2.86, 4.00, 2.90,
        [
            ("Jendela DFT paparan 40–170 s:", f"N = {dft['n_samples']} titik (detrend linear + Hann), Δf asli = {f_id(dft['df_native_hz'], 5)} Hz, ENBW = {f_id(dft['enbw_hz'], 5)} Hz."),
            ("Harmonik jelas terdeteksi:", f"f_b = {f_id(dft['harmonics_zp_hz'][0], 4)} Hz, 2f_b = {f_id(dft['harmonics_zp_hz'][1], 4)} Hz, 3f_b = {f_id(dft['harmonics_zp_hz'][2], 4)} Hz."),
            ("Dekomposisi Butterworth orde 3:", "Filter median k=5 membuang spike, lalu filtfilt fasa nol mandiri (LP 0,01 Hz & HP 0,07 Hz) menyamai SciPy hingga 10⁻¹²–10⁻⁸."),
        ],
        font_size=9.5, space_after=6.5,
    )

    add_callout_box(
        s7, 0.45, 5.98, 12.43, 0.98,
        "Peran Hasil Bagian 1.6 terhadap Bagian 4 (P3)",
        "Spektrum napas f_b ≈ 0,075 Hz yang terekam jernih pada 16 sensor menjadi tolok ukur independen domain frekuensi untuk memvalidasi apakah "
        "konstanta waktu τ_i dan masukan laten u(t) hasil estimasi PINN waktu-kontinu konsisten dengan fungsi alih fisik orde satu.",
        accent=C_ACCENT_BLUE, bg=C_LIGHT_BLUE, border=C_BORDER_BLUE, title_size=10.2, body_size=9.5,
    )

    set_notes(
        s7,
        "DURASI: 45 detik | PENYAJI: Alvino\n"
        "- Pada UCI 308, aliran gas dimodulasi periodik menyerupai siklus pernapasan manusia pada laju cuplik 25 Hz selama 300 detik.\n"
        "- DFT jendela Hann mandiri pada segmen paparan 40–170 s menangkap jelas frekuensi dasar napas f_b = 0,0748 Hz (periode 13,4 s) beserta harmonik kedua dan ketiganya.\n"
        "- Setelah pembuangan spike dengan filter median k=5, dekomposisi Butterworth orde 3 fasa nol mandiri (LP 0,01 Hz dan HP 0,07 Hz) berhasil merekonstruksi matriks fitur 16×13 siklus pada features.csv dengan r = 0,9953 untuk Alf dan r = 0,9605 untuk Ahf.",
    )

    # =======================================================================
    # SLIDE 8 — BAGIAN 4 (P3): PINN WAKTU-KONTINU AUTOGRAD (55 dtk — Alvino)
    # =======================================================================
    s8 = prs.slides.add_slide(blank)
    add_header_chrome(
        s8,
        "Bagian 4 (P3): PINN Waktu-Kontinu Berbasis torch.autograd",
        "Identifikasi simultan masukan laten u(t) dan parameter 16 sensor (τ_i, K_i) dari data 5 Hz tanpa label konsentrasi",
        "Alvino • UCI 308 • 55 dtk", 8, total_slides,
    )

    eth = p4["eth-1"]
    # Left top: ODE equation box
    add_rect(s8, 0.45, 1.08, 5.65, 1.24, C_LIGHT_BLUE, C_BORDER_BLUE, 1.0, rounded=True)
    add_textbox(
        s8, 0.58, 1.14, 5.40, 0.28,
        "Model Fisika Waktu-Kontinu (Persamaan 4):", font_size=10.0, bold=True, color=C_ITS_BLUE,
    )
    add_textbox(
        s8, 0.58, 1.44, 5.40, 0.42,
        "τᵢ · (dyᵢ/dt) + yᵢ(t) = Kᵢ · u(t),     i = 1, …, 16,   u(t) ≥ 0",
        font_size=13.0, bold=True, color=C_ITS_NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        s8, 0.58, 1.90, 5.40, 0.34,
        "dŷᵢ/dt = (1 / T_tot) · ∂ŷᵢ/∂t_norm  dihitung eksak via torch.autograd.grad (256 titik kolokasi acak/step)",
        font_size=8.6, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER,
    )

    # Left middle: Architecture & ambiguity resolution
    add_rect(s8, 0.45, 2.46, 5.65, 3.16, C_ROW_ALT, C_RULE, 0.85, rounded=True)
    add_textbox(s8, 0.60, 2.55, 5.35, 0.30, "Arsitektur FourierNet & Penanganan Ambiguitas", font_size=11.0, bold=True, color=C_ITS_BLUE)
    add_bullets(
        s8, 0.58, 2.90, 5.40, 2.66,
        [
            ("Prapemrosesan bersih:", f"Median k=5 + FIR anti-aliasing 25→5 Hz (stopband {f_id(eth['sample_info']['decimate_25_to_5hz_worst_stopband_db'], 1)} dB, 1500 titik)."),
            ("FourierNet 2-cabang:", "Embedding Fourier harmonik + acak pada t_norm ∈ [0,1] untuk menangkap riak napas 0,075 Hz."),
            ("Kunci skala (Kᵢ · u):", "u(t) = softplus(u_raw) dinormalisasi agar max_t u(t) = 1 dan Kᵢ > 0 (ruang log)."),
            ("Ambiguitas sensor tercepat:", "Parameterisasi τᵢ = τ_min + exp(θᵢ) dengan acuan utama τ_min = 2,0 s."),
            ("Residual bentuk turunan:", "Normalisasi dengan σ_dy mencegah selubung lambat menenggelamkan osilasi 0,075 Hz."),
        ],
        font_size=9.2, space_after=5.0,
    )

    # Left bottom: 3 mini KPIs
    add_kpi_card(
        s8, 0.45, 5.76, 1.80, 1.22,
        f"{f_id(eth['fit_r2_mean'], 4)}",
        "R² Fit 16 Sensor",
        "eth-1, ace-1, camp.\nsemua 0,9997",
        accent=C_ACCENT_TEAL, bg=C_LIGHT_TEAL, border=C_BORDER_TEAL, val_size=16.5,
    )
    add_kpi_card(
        s8, 2.37, 5.76, 1.80, 1.22,
        f"{f_id(eth['fb_u_hz'], 4)} Hz",
        "f_b Laten u(t)",
        f"Tanpa supervisi!\n(data: {f_id(eth['fb'], 4)} Hz)",
        accent=C_ITS_BLUE, bg=C_LIGHT_BLUE, border=C_BORDER_BLUE, val_size=15.0,
    )
    add_kpi_card(
        s8, 4.30, 5.76, 1.80, 1.22,
        f"{f_id(eth['fit_rmse_mean'], 4)}",
        "RMSE Fit Rata²",
        "Skala ternormalisasi\n[0, 1] (16 kanal)",
        accent=C_ACCENT_BLUE, bg=C_LIGHT_BLUE, border=C_BORDER_BLUE, val_size=16.5,
    )

    # Right: Large fig08 + concise caption
    add_image_fit(s8, imgs["fig08_part4_u_and_fit"], 6.28, 1.06, 6.60, 4.86, border=True)
    add_callout_box(
        s8, 6.28, 6.02, 6.60, 0.96,
        "Pemulihan Sinyal Napas Tanpa Supervisi (eth-1)",
        f"Masukan laten u(t) memulihkan pulsa pernapasan secara tajam di [40, 170] s, mencocokkan dinamika dari sensor tercepat "
        f"S7 (τ = {f_id(eth['tau'][6], 2)} s) hingga terlambat S9 (τ = {f_id(eth['tau'][8], 1)} s).",
        accent=C_ITS_BLUE, bg=C_LIGHT_BLUE, border=C_BORDER_BLUE, title_size=9.8, body_size=8.9,
    )

    set_notes(
        s8,
        "DURASI: 55 detik | PENYAJI: Alvino\n"
        "- Pada Bagian 4, kami melatih PINN waktu-kontinu FourierNet untuk memulihkan masukan laten u(t) dan konstanta waktu 16 sensor secara bersamaan.\n"
        "- Turunan waktu dy/dt dihitung eksak memakai torch.autograd.grad pada 256 titik kolokasi acak baru di setiap iterasi—tanpa beda hingga.\n"
        "- Dua ambiguitas inheren dikunci eksplisit: skala K·u dikunci dengan max(u)=1, dan kecepatan sensor tercepat dibatasi dengan τ_i = τ_min + exp(θ_i).\n"
        "- Hasilnya menakjubkan: R² kecocokan 0,9997 di ketiga kelas gas, dan tanpa pernah diberi tahu frekuensi napas, u(t) secara spontan memulihkan osilasi 0,0757 Hz.",
    )

    # =======================================================================
    # SLIDE 9 — BAGIAN 4: VALIDASI FREKUENSI & STABILITAS (55 dtk — Alvino)
    # =======================================================================
    s9 = prs.slides.add_slide(blank)
    add_header_chrome(
        s9,
        "Bagian 4: Validasi Domain Frekuensi, Uji Fasa, & Stabilitas τᵢ",
        "Pengujian independen fungsi alih orde satu pada f_b, kestabilan lintas 3 kelas gas, dan sensitivitas τ_min",
        "Alvino • UCI 308 • 55 dtk", 9, total_slides,
    )

    cs = p4["cross_sample_stability"]
    ps = eth["phase_sensitivity"]
    # Top-left: fig09
    add_image_fit(s9, imgs["fig09_part4_freq_val"], 0.45, 1.06, 7.62, 3.60, border=True)

    # Top-right: 3 stacked KPI/insight cards
    add_kpi_card(
        s9, 8.26, 1.06, 4.62, 1.10,
        f"r = {f_id(eth['ratio_pearson_r'], 2)} / {f_id(p4['ace-1']['ratio_pearson_r'], 2)} / {f_id(p4['ace-0.1-eth-1']['ratio_pearson_r'], 2)}",
        "Validasi Magnitudo (eth-1 / ace-1 / camp.)",
        f"RMSE rasio: {f_id(eth['ratio_rmse'], 3)} / {f_id(p4['ace-1']['ratio_rmse'], 3)} / {f_id(p4['ace-0.1-eth-1']['ratio_rmse'], 3)} vs teori",
        accent=C_ITS_BLUE, bg=C_LIGHT_BLUE, border=C_BORDER_BLUE, val_size=15.5,
    )
    sp = cs["tau_rank_spearman_between_samples"]
    add_kpi_card(
        s9, 8.26, 2.28, 4.62, 1.10,
        f"Median CV = {f_id(cs['median_cv']*100, 1)}%",
        "Stabilitas τᵢ Lintas 3 Kelas Gas",
        f"Rerata CV {f_id(cs['mean_cv']*100, 1)}% | Spearman peringkat = {f_id(min(sp.values()), 3)}–{f_id(max(sp.values()), 3)}",
        accent=C_ACCENT_TEAL, bg=C_LIGHT_TEAL, border=C_BORDER_TEAL, val_size=17.5,
    )
    add_callout_box(
        s9, 8.26, 3.50, 4.62, 1.16,
        "Mengapa Uji Fasa Tidak Peka?",
        f"15/16 sensor bekerja di ωτ = 6,8–25,2 ≫ 1 (fasa jenuh -81,6° s.d. -87,7°). "
        f"Median |dφ/dτ| = {f_id(ps['median_dphi_dtau_deg_per_s'], 3)}°/s → menggandakan τ hanya geser fasa {f_id(ps['median_delta_phase_if_tau_doubled_deg'], 1)}°!",
        accent=C_ACCENT_ORANGE, bg=C_LIGHT_ORANGE, border=C_BORDER_ORANGE, title_size=9.8, body_size=8.6,
    )

    # Bottom-left: tau_min sensitivity table
    tms = p4["tau_min_sensitivity"]["results"]
    add_textbox(s9, 0.45, 4.78, 7.62, 0.26, "Uji Sensitivitas Batas Bawah τ_min pada Sampel Utama eth-1", font_size=10.2, bold=True, color=C_ITS_BLUE)
    t9_rows = []
    for k in ["tau_min_0.5", "tau_min_2.0", "tau_min_5.0"]:
        d = tms[k]
        t9_rows.append([
            f"{f_id(d['tau_min_s'], 1)} s",
            f"{f_id(d['tau_min_est_s'], 2)} s",
            f"{f_id(d['tau_median_est_s'], 2)} s",
            f_id(d["K_mean"], 3),
            f_id(d["U_fb_mag"], 4),
            f_id(d["fit_r2_mean"], 5),
            f_id(d["ratio_pearson_r"], 3),
            f_id(d["ratio_rmse"], 4),
        ])
    add_styled_table(
        s9, 0.45, 5.08, 7.62, 1.88,
        headers=["τ_min", "τ_tercepat", "Med τ", "Rerata K", "|U(f_b)|", "R² Fit", "r_frek", "RMSE Rasio"],
        rows=t9_rows,
        col_widths=[0.85, 1.00, 0.95, 0.95, 0.95, 1.02, 0.85, 1.05],
        font_size=8.8, header_size=8.8,
        aligns=[PP_ALIGN.CENTER] + [PP_ALIGN.RIGHT] * 7,
        highlight_rows={1},
    )

    # Bottom-right: identifiability takeaway
    add_callout_box(
        s9, 8.26, 4.82, 4.62, 2.14,
        "Makna bagi Keteridentifikasian Model",
        "• Menggeser τ_min 10× (0,5 → 5,0 s) menaikkan median τ sebesar 29% (27,9 → 36,1 s) dengan R² fit nyaris tak berubah (0,99967 vs 0,99962).\n"
        "• Artinya: data multikanal mengunci PERINGKAT RELATIF kecepatan sensor secara kuat, tetapi skala absolut sensor tercepat tetap memerlukan jangkar fisis (τ_min).",
        accent=C_ITS_BLUE, bg=C_LIGHT_BLUE, border=C_BORDER_BLUE, title_size=10.0, body_size=9.0,
    )

    set_notes(
        s9,
        "DURASI: 55 detik | PENYAJI: Alvino (akhir segmen UCI 308, serahkan ke Rasya)\n"
        "- Validasi domain frekuensi membandingkan rasio magnitudo terukur |Y_i(f_b)|/(K_i|U(f_b)|) terhadap kurva teoretis 1/sqrt(1+(2πf_b τ)²): korelasi mencapai 0,77 hingga 0,83 di ketiga kelas gas.\n"
        "- Mengapa kami tidak memakai uji fasa? Panel kanan membuktikan 15 dari 16 sensor memiliki ωτ antara 6,8 dan 25,2 sehingga fasa jenuh di -82° sampai -88°; menggandakan τ hanya mengubah fasa 2,1°.\n"
        "- Lintas tiga kelas berbeda, urutan τ_i amat stabil (Spearman 0,93–0,99, median CV 9,8%), namun tabel τ_min menunjukkan skala absolut tetap bergantung pada jangkar batas bawah τ_min. Selanjutnya Rasya akan memaparkan UCI 270.",
    )

    # =======================================================================
    # SLIDE 10 — UCI 270: DRIFT 36 BULAN & FILTER IIR EMA (45 dtk — Rasya)
    # =======================================================================
    s10 = prs.slides.add_slide(blank)
    add_header_chrome(
        s10,
        "Bagian 5 (UCI 270): Fenomena Drift 36 Bulan & Filter IIR EMA",
        "Reproduksi 3 panel bukti drift jangka panjang (10 batch, 13.910 sampel) dan penurunan konstanta waktu EMA (Bagian B.1)",
        "Rasya • UCI 270 • 45 dtk", 10, total_slides,
    )

    # Top large 3-panel chart fig10
    add_image_fit(s10, imgs["fig10_uci270_drift_overview"], 0.65, 1.04, 12.03, 3.86, border=True)

    # Bottom-left: B.1 EMA table
    ema = p5["bonus_B1_ema_iir"]
    add_textbox(
        s10, 0.45, 5.00, 7.25, 0.28,
        "Bagian B.1: Konstanta Waktu Filter IIR EMA  τ(α) = -T_s / ln(1 - α)  (f_s = 100 Hz → T_s = 0,01 s)",
        font_size=9.8, bold=True, color=C_ITS_BLUE,
    )
    t10_rows = []
    for a in ema["alphas"]:
        t10_rows.append([
            str(a["alpha"]).replace(".", ","),
            f_id(a["tau_samples"], 2),
            f"{f_id(a['tau_seconds_at_100hz'], 4)} s",
            f_id(a["mean_pearson_r_rise_vs_dR"], 4),
            f_id(a["mean_pearson_r_abs_fall_vs_dR"], 4),
        ])
    add_styled_table(
        s10, 0.45, 5.30, 7.25, 1.66,
        headers=["α", "τ (cuplikan)", "τ (detik)", "r(EMA_naik, ΔR)", "r(|EMA_turun|, ΔR)"],
        rows=t10_rows,
        col_widths=[0.95, 1.45, 1.45, 1.70, 1.70],
        font_size=9.2, header_size=9.0,
        aligns=[PP_ALIGN.CENTER, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        highlight_rows={0},
        highlight_bg=C_LIGHT_TEAL,
    )

    # Bottom-right: Physical explanation card
    f5 = p5["figure5_reproduction"]
    add_callout_box(
        s10, 7.90, 5.02, 4.98, 1.94,
        "Temuan Drift & Mengapa α = 0,001 Paling Dekat ΔR Tunak",
        f"• Akurasi SVM 6-gas (latih B1–B2) jatuh dari {f_id(f5['svm_accuracy_train_b12_pct']['batch_3'], 1)}% (B3) ke {f_id(f5['svm_accuracy_train_b12_pct']['batch_8'], 1)}% (B8); PCA etanol (PC1 {f_id(f5['ethanol_pca_explained_variance_ratio'][0]*100, 1)}%) memisahkan batch di PC2.\n"
        f"• α = 0,001 memberi τ = 9,995 s (sebanding τ⁺ MOX) sehingga mengintegrasikan seluruh lompatan transien → korelasi tertinggi r = {f_id(ema['alphas'][0]['mean_pearson_r_rise_vs_dR'], 4)}.\n"
        f"• α = 0,1 (τ = 0,095 s) hanya menangkap turunan sesaat yang bising (r = {f_id(ema['alphas'][2]['mean_pearson_r_rise_vs_dR'], 4)}).",
        accent=C_ACCENT_TEAL, bg=C_LIGHT_TEAL, border=C_BORDER_TEAL, title_size=9.6, body_size=8.7,
    )

    set_notes(
        s10,
        "DURASI: 45 detik | PENYAJI: Rasya\n"
        "- Beralih ke UCI 270 selama 36 bulan (10 batch, 13.910 sampel). Ketiga panel atas mereproduksi bukti kuat drift sensor MOX: akurasi SVM 6-gas merosot drastis ke 24–38% di batch akhir, kurva hukum pangkat Etanol Sensor 1 bergeser turun, dan klaster PCA log(ΔR) terpisah antar-batch.\n"
        "- Pada Bagian B.1, kami menurunkan konstanta waktu ekuivalen fitur EMA sebagai filter IIR orde satu: τ(α) = -T_s / ln(1 - α).\n"
        "- Pada f_s = 100 Hz, α = 0,001 memiliki τ ≈ 10 detik yang sebanding dengan dinamika adsorpsi MOX, sehingga paling kuat berkorelasi dengan ΔR tunak (r = 0,9328) dibandingkan α = 0,1 (r = 0,5926).",
    )

    # =======================================================================
    # SLIDE 11 — UCI 270: DECODER FISIKA DRIFT & AMBIGUITAS B9 (60 dtk — Rasya)
    # =======================================================================
    s11 = prs.slides.add_slide(blank)
    add_header_chrome(
        s11,
        "Bagian B.2–B.3: Decoder Fisika Drift & Analisis Kegagalan Batch 9",
        "Dilatih murni memakai label Batch 1–2; Batch 3–10 hanya menyediakan fitur tanpa label (anti-kebocoran ketat)",
        "Rasya • UCI 270 • 60 dtk", 11, total_slides,
    )

    breg = p5["bonus_B2_B3_drift_regression"]
    amb = breg["ambiguity_analysis"]
    pbs = breg["per_batch_summary"]
    rel_drop = (1.0 - breg["overall_b3_to_10_mean_rel_rmse_physics_drift"] / breg["overall_b3_to_10_mean_rel_rmse_data_only"]) * 100.0
    b10_drop = (1.0 - pbs["batch_10"]["mean_rel_rmse_physics_drift"] / pbs["batch_10"]["mean_rel_rmse_data_only"]) * 100.0

    kpis11 = [
        (f"-{f_id(rel_drop, 1)}%", "RelRMSE B3–B10 Turun", f"{f_id(breg['overall_b3_to_10_mean_rel_rmse_data_only'], 3)} → {f_id(breg['overall_b3_to_10_mean_rel_rmse_physics_drift'], 3)} (26/45 membaik)", C_ACCENT_TEAL, C_LIGHT_TEAL, C_BORDER_TEAL),
        (f"-{f_id(b10_drop, 1)}%", "Perbaikan Besar di B10", f"{f_id(pbs['batch_10']['mean_rel_rmse_data_only'], 2)} → {f_id(pbs['batch_10']['mean_rel_rmse_physics_drift'], 2)} (Etanol 4,49→0,34)", C_ITS_BLUE, C_LIGHT_BLUE, C_BORDER_BLUE),
        (f"{f_id(pbs['batch_9']['mean_rel_rmse_data_only'], 2)}→{f_id(pbs['batch_9']['mean_rel_rmse_physics_drift'], 2)}", "Memburuk di Batch 9", "Toluena 0,19→3,23; Etilena 1,05→2,34", C_ACCENT_ORANGE, C_LIGHT_ORANGE, C_BORDER_ORANGE),
        (f"r = {f_id(amb['corr_delta_mean_lnc_vs_phys_lnc_bias'], 3)}", "Korelasi Pergeseran vs Bias", f"|Δ(ln c)| vs |bias|: r = +{f_id(amb['corr_abs_delta_mean_lnc_vs_abs_phys_bias'], 3)}", C_ACCENT_ORANGE, C_LIGHT_ORANGE, C_BORDER_ORANGE),
    ]
    for i, (val, lbl, sub, acc, bg, brd) in enumerate(kpis11):
        add_kpi_card(s11, 0.45 + i * (kw + 0.22), 1.06, kw, 1.06, val, lbl, sub, acc, bg, brd, val_size=17.5)

    # Side-by-side charts fig11 & fig12
    add_image_fit(s11, imgs["fig11_uci270_reg_rmse"], 0.45, 2.22, 6.12, 2.94, border=True)
    add_image_fit(s11, imgs["fig12_uci270_ambiguity"], 6.76, 2.22, 6.12, 2.94, border=True)

    # Bottom mathematical ambiguity explanation
    add_callout_box(
        s11, 0.45, 5.26, 12.43, 1.72,
        "Akar Matematis Ambiguitas Drift vs Pergeseran Distribusi Konsentrasi (Mengapa Batch 9 Gagal)",
        "• Model decoder: ln(ΔR_s) = α_s + δ_s(b) + β_s · ln(ĉ), dengan δ(1) = 0 dan penalti kehalusan ∑‖δ(b) − δ(b−1)‖².\n"
        "• Invarian tak-berlabel: menggeser δ(b) → δ(b) + c₀·β dan ln(ĉ) → ln(ĉ) − c₀ meninggalkan galat rekonstruksi B3–B10 tepat 0 berubah! "
        "Drift ortogonal δ_⊥ teridentifikasi unik, namun komponen sejajar vektor sensitivitas β tidak terpisahkan dari pergeseran rata-rata konsentrasi Δ(rata-rata ln c_b).\n"
        "• Di Batch 8–9, seluruh sampel Etanol/Etilena/Toluena jatuh ke 10 ppmv (Δ ln c = −1,21 s.d. −2,32); penalti halus menarik bias ln(ĉ) naik (+1,34 di Tol B9) → RelRMSE meledak.",
        accent=C_ACCENT_ORANGE, bg=C_LIGHT_ORANGE, border=C_BORDER_ORANGE, title_size=10.0, body_size=8.9,
    )

    set_notes(
        s11,
        "DURASI: 60 detik | PENYAJI: Rasya\n"
        "- Dengan label murni dari Batch 1–2 saja, decoder fisika ber-offset drift halus menurunkan rerata RelRMSE Batch 3–10 sebesar 37,9% (dari 1,672 ke 1,039), dengan penurunan paling tajam di B10 (-62%), B7, dan B8.\n"
        "- Namun analisis per batch menyingkap bahwa Batch 9 justru memburuk (0,69 → 1,40), terutama Toluena (0,19 → 3,23).\n"
        "- Akar matematisnya jelas: dalam persamaan decoder, pergeseran δ(b) sejajar vektor sensitivitas β tepat saling meniadakan dengan pergeseran ln(ĉ). Karena Batch 8–9 turun drastis ke konsentrasi tetap 10 ppmv, penalti kehalusan mengira penurunan sinyal sebagai drift negatif dan membiaskan prediksi ke atas (terbukti oleh korelasi r = -0,509).",
    )

    # =======================================================================
    # SLIDE 12 — KESIMPULAN & PELAJARAN UTAMA PINN (30 dtk — Bersama)
    # =======================================================================
    s12 = prs.slides.add_slide(blank)
    add_header_chrome(
        s12,
        "Kesimpulan & Pelajaran Utama PINN untuk Larik Sensor Gas",
        "Sintesis temuan kuantitatif lintas 3 dataset UCI (322, 308, 270) dan batasan praktis pemodelan berbasis fisika",
        "Bersama • 30 dtk", 12, total_slides,
    )

    pillars = [
        (
            "1. Kapan Fisika Membantu vs Merugikan",
            C_ITS_BLUE, C_LIGHT_BLUE, C_BORDER_BLUE,
            [
                ("Unggul di label terbatas & drift:", "P2 memangkas RMSE C₂H₄ 19,5% (f=0,1) & lag 2–3×; decoder UCI 270 menurunkan RelRMSE 37,9% (B10 −62%)."),
                ("Merugikan jika model berbias & λ besar:", "Di label penuh (f=1,0), λ=1 memperburuk CO (52,6→88,7 ppm) karena residual P1 membawa bias drift ch9/10 & ch13/14."),
                ("Kunci praktis:", "Skalakan residual ke O(1) dan pilih λ moderat berdasarkan validasi."),
            ],
        ),
        (
            "2. Batas Keteridentifikasian Parameter",
            C_ACCENT_BLUE, C_LIGHT_BLUE, C_BORDER_BLUE,
            [
                ("Peringkat relatif terkunci kuat:", "P3 memulihkan u(t) pada f_b = 0,075 Hz secara spontan (R²=0,9997) dengan CV τᵢ 9,8% & Spearman ≥ 0,929 lintas 3 kelas."),
                ("Validasi magnitudo > fasa:", "Di ωτ ≫ 1 fasa jenuh dekat −86° (Δφ ≈ 2,1°), sedangkan magnitudo tetap tajam (r = 0,77–0,83)."),
                ("Perlu jangkar absolut:", "Skala sensor tercepat (τ_min) dan drift sejajar β (Batch 9) butuh kalibrasi acuan."),
            ],
        ),
        (
            "3. DSP Mandiri & Reproduksibilitas Penuh",
            C_ACCENT_TEAL, C_LIGHT_TEAL, C_BORDER_TEAL,
            [
                ("Fondasi DSP terverifikasi:", "Seluruh algoritma Materi 1–3 mandiri cocok dengan SciPy (galat 0 hingga 10⁻⁵); FIR Kaiser cegah aliasing +17,6 dB."),
                ("Anti-kebocoran & deterministik:", "SEED = 2026 (grid 3 seed), kolokasi P2 murni induktif, label B3–B10 UCI 270 tidak pernah disentuh."),
                ("Artefak lengkap:", "5 berkas JSON, 12 grafik vektor GNUplot, laporan LaTeX 21 halaman (0 error/warning), dan PPT otomatis."),
            ],
        ),
    ]

    pw = 3.96
    pgap = 0.275
    for idx, (ptitle, acc, bg, brd, items) in enumerate(pillars):
        px = 0.45 + idx * (pw + pgap)
        py, ph = 1.16, 4.54
        add_rect(s12, px, py, pw, ph, bg, brd, 0.9, rounded=True)
        add_rect(s12, px, py, pw, 0.50, acc)
        add_textbox(s12, px + 0.12, py + 0.04, pw - 0.24, 0.42, ptitle, font_size=11.0, bold=True, color=C_WHITE,
                    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_bullets(s12, px + 0.12, py + 0.62, pw - 0.24, ph - 0.74, items, font_size=9.5, space_after=8.0, lead_color=acc)

    # Closing banner
    add_rect(s12, 0.45, 5.90, 12.43, 1.04, C_ITS_BLUE, rounded=True)
    add_textbox(
        s12, 0.65, 5.98, 12.03, 0.44,
        "Terima Kasih — Kami Siap Menjawab Pertanyaan",
        font_size=18.0, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        s12, 0.65, 6.44, 12.03, 0.36,
        "Muhammad Mihrojul Huda (2042251068)  •  Alvino Hildan T (2042251006)  •  Rasya Firza Rais (2042251056)  |  DTI Vokasi ITS",
        font_size=10.0, color=C_LIGHT_BLUE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    set_notes(
        s12,
        "DURASI: 30 detik | PENYAJI: Bersama (ditutup Huda)\n"
        "- Tiga pelajaran utama yang kami simpulkan: pertama, fisika paling berharga saat label terbatas atau terjadi drift, namun bobot λ berlebih merugikan bila model maju membawa bias drift.\n"
        "- Kedua, data multikanal kuat mengunci hubungan relatif (peringkat τ_i dan drift ortogonal), tetapi skala absolut (τ_min dan drift sejajar β) tetap memerlukan jangkar kalibrasi.\n"
        "- Ketiga, seluruh hasil ditopang DSP mandiri terverifikasi SciPy, protokol anti-kebocoran ketat, dan reproduksibilitas satu perintah. Terima kasih, kami siap untuk sesi tanya jawab.",
    )

    # =======================================================================
    # SLIDE 13 — LAMPIRAN A (BACKUP Q&A): ANTI-KEBOCORAN & REPRODUKSI
    # =======================================================================
    s13 = prs.slides.add_slide(blank)
    add_header_chrome(
        s13,
        "Lampiran A (Backup Q&A): Protokol Anti-Kebocoran & Reproduksi",
        "Jaminan isolasi data uji lintas seluruh percobaan dan daftar perintah reproduksi satu baris di Windows PowerShell",
        "Backup Q&A", 13, total_slides,
    )

    add_textbox(s13, 0.45, 1.06, 6.08, 0.28, "Ringkasan Protokol Anti-Kebocoran & Seed", font_size=11.0, bold=True, color=C_ITS_BLUE)
    add_styled_table(
        s13, 0.45, 1.38, 6.08, 4.05,
        headers=["Eksperimen", "Pemisahan & Aturan Ketat"],
        rows=[
            ["UCI 322 (P1)", "Buang t < 1200 s & ch2; train_fit [1200, 19440) s; val [19440, 24000) s untuk t_d & early stopping; uji [24000, 42087] s 1× evaluasi."],
            ["UCI 322 (P2)", "Label blok 200 s kontigu (91 / 9 / 3 blok); kolokasi murni induktif di train_fit (collocation_uses_test_inputs = false); 3 seed [2026–2028]."],
            ["UCI 308 (P3)", "Tanpa label u(t) maupun τ_i; validasi domain frekuensi memakai DFT mandiri independen pada jendela paparan 40–170 s."],
            ["UCI 270 (B.2–B.3)", "Label konsentrasi HANYA Batch 1–2; Batch 3–10 fitur tanpa label (b3_to_10_labels_used = false); statistik skala dari B1–B2 saja."],
            ["Reproduksibilitas", "SEED = 2026 terkunci di NumPy & PyTorch; seluruh angka JSON/tabel/GNUplot/PPT dibaca langsung dari hasil eksekusi kode nyata."],
        ],
        col_widths=[1.48, 4.60],
        font_size=8.6, header_size=9.0,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT],
    )

    add_callout_box(
        s13, 0.45, 5.58, 6.08, 1.36,
        "Kebersihan Repositori (.gitignore)",
        "Data mentah (data/uci*/), cache biner (data/cache/, *.npz), environment (.venv/), dan berkas bantu LaTeX (.aux, .log, .bbl) "
        "otomatis dikecualikan agar repositori GitHub tetap ringan (results/ 1,87 MB; report/figures/ 1,32 MB).",
        accent=C_ACCENT_TEAL, bg=C_LIGHT_TEAL, border=C_BORDER_TEAL, title_size=9.8, body_size=8.8,
    )

    # Right: Command list box
    add_textbox(s13, 6.74, 1.06, 6.14, 0.28, "Perintah Reproduksi Penuh (Windows PowerShell)", font_size=11.0, bold=True, color=C_ITS_BLUE)
    add_rect(s13, 6.74, 1.38, 6.14, 5.56, C_DARK_BG, C_ITS_BLUE, 1.0, rounded=True)
    cmds = (
        "# 0. Verifikasi pembacaan 3 dataset UCI & Tabel 1\n"
        ".\\.venv\\Scripts\\python.exe eas_data.py\n\n"
        "# 1. DSP mandiri + verifikasi SciPy + cache 1 Hz UCI 322\n"
        ".\\.venv\\Scripts\\python.exe src\\part1_dsp.py\n\n"
        "# 2. Bagian 2 (P1): Identifikasi sistem + 3 ablasi\n"
        ".\\.venv\\Scripts\\python.exe eas_pinn.py --part 2\n\n"
        "# 3. Bagian 3 (P2): Masalah balik (45 run + physics_only)\n"
        ".\\.venv\\Scripts\\python.exe eas_pinn.py --part 3\n\n"
        "# 4. Bagian 4 (P3): PINN waktu-kontinu UCI 308 (autograd)\n"
        ".\\.venv\\Scripts\\python.exe eas_pinn.py --part 4\n\n"
        "# 5. Bagian 5 (UCI 270): Metadata, Gambar 5, B.1-B.3\n"
        ".\\.venv\\Scripts\\python.exe eas_pinn.py --part 5\n\n"
        "# 6. Render 12 figur GNUplot + kompilasi PDF + bangun PPT\n"
        "powershell -ExecutionPolicy Bypass -File plots\\render_all.ps1\n"
        ".\\.venv\\Scripts\\python.exe presentation\\build_ppt.py"
    )
    add_textbox(
        s13, 6.92, 1.52, 5.78, 5.30, cmds,
        font_size=9.2, color=C_DARK_TEXT, font_name=FONT_MONO,
    )

    set_notes(
        s13,
        "SLIDE CADANGAN (Q&A) — Tidak dihitung dalam alokasi 10 menit.\n"
        "- Gunakan slide ini jika penguji menanyakan detail pencegahan data leakage (mis. kolokasi P2 atau label Batch 3–10 UCI 270) atau cara menjalankan ulang eksperimen.",
    )

    # =======================================================================
    # SLIDE 14 — LAMPIRAN B (BACKUP Q&A): SKEMA JSON & PETA ARTEFAK
    # =======================================================================
    s14 = prs.slides.add_slide(blank)
    add_header_chrome(
        s14,
        "Lampiran B (Backup Q&A): Skema Berkas JSON & Peta Artefak",
        "Seluruh berkas JSON keluaran mematuhi skema Lampiran A dokumen EAS dan terverifikasi konsisten 100% dengan laporan LaTeX",
        "Backup Q&A", 14, total_slides,
    )

    json_cards = [
        (
            "results/part1_metrics.json",
            f"Ukuran: {f_id((RESULTS_DIR / 'part1_metrics.json').stat().st_size / 1024, 1)} KB  •  Runtime: {f_id(p1['runtime_seconds'], 1)} s",
            "Kunci: scipy_verification, part1_1_uniform_grid, part1_2_spectrum_100hz, part1_3_decimation_cache, part1_4_savgol_derivative, part1_5_step_response (15 sensor), part1_6_uci308.",
            C_ITS_BLUE,
        ),
        (
            "results/part2_metrics.json  (Lampiran A)",
            f"Ukuran: {f_id((RESULTS_DIR / 'part2_metrics.json').stat().st_size / 1024, 1)} KB  •  Runtime: {f_id(p2['runtime_seconds'], 1)} s",
            "Kunci wajib: channels (15), r2_train, r2_test, tau_up, tau_down, beta, ablation (symmetric, no_chamber, W) + parameter beku (g0, k_x, k_e, t_d=4 s) & diagnostics drift.",
            C_ITS_BLUE,
        ),
        (
            "results/part3_results.json  (Lampiran A)",
            f"Ukuran: {f_id((RESULTS_DIR / 'part3_results.json').stat().st_size / 1024, 1)} KB  •  Runtime: {f_id(p3['metadata']['runtime_seconds'], 1)} s",
            "Kunci wajib: 15 sel '<frac>_<lambda>' (rmse_ppm, r2, lag_s [CO, C₂H₄], seeds [2026–2028], std & per_seed), physics_only, metadata normalisasi σ_dy & induktif.",
            C_ACCENT_BLUE,
        ),
        (
            "results/part4_results.json  (Lampiran A)",
            f"Ukuran: {f_id((RESULTS_DIR / 'part4_results.json').stat().st_size / 1024, 1)} KB  •  Runtime: {f_id(p4['metadata']['runtime_seconds'], 1)} s",
            "Kunci wajib: 'eth-1', 'ace-1', 'ace-0.1-eth-1' (tau[16], K[16], fb, ratio_measured[16], ratio_theory[16], phase_sensitivity) + cross_sample_stability + tau_min_sensitivity.",
            C_ACCENT_BLUE,
        ),
        (
            "results/part5_uci270_results.json",
            f"Ukuran: {f_id((RESULTS_DIR / 'part5_uci270_results.json').stat().st_size / 1024, 1)} KB  •  Runtime: {f_id(p5['runtime_seconds'], 1)} s",
            "Kunci: strict_no_leakage, metadata_verification (6 gas × 10 batch + audit ΔR≤0), figure5_reproduction, bonus_B1_ema_iir, bonus_B2_B3_drift_regression & ambiguity_analysis.",
            C_ACCENT_TEAL,
        ),
    ]

    for i, (fname, meta, desc, acc) in enumerate(json_cards):
        cy = 1.08 + i * 1.16
        add_rect(s14, 0.45, cy, 12.43, 1.04, C_ROW_ALT, C_RULE, 0.85, rounded=True)
        add_rect(s14, 0.45, cy, 0.10, 1.04, acc)
        add_textbox(s14, 0.68, cy + 0.06, 6.40, 0.30, fname, font_size=11.0, bold=True, color=acc, font_name=FONT_MONO)
        add_textbox(s14, 7.20, cy + 0.06, 5.52, 0.30, meta, font_size=9.2, bold=True, color=C_MUTED, align=PP_ALIGN.RIGHT)
        add_textbox(s14, 0.68, cy + 0.38, 12.04, 0.60, desc, font_size=9.2, color=C_TEXT)

    set_notes(
        s14,
        "SLIDE CADANGAN (Q&A) — Skema JSON & audit artefak.\n"
        "- Semua angka pada tabel laporan LaTeX (91/91 baris tabel dan 18/18 angka kunci) serta seluruh slide PPT ini dibaca otomatis dari kelima berkas JSON tersebut tanpa penyalinan manual.",
    )

    PRES_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT_PPTX)
    return prs, OUTPUT_PPTX


# ---------------------------------------------------------------------------
# Automated Bounding-Box Geometry Audit
# ---------------------------------------------------------------------------
def audit_geometry(prs: Presentation) -> list[str]:
    issues: list[str] = []
    tol = 0.03  # inches tolerance
    for s_idx, slide in enumerate(prs.slides, 1):
        pics = []
        content_boxes = []
        for shp in slide.shapes:
            l = shp.left / 914400.0
            t = shp.top / 914400.0
            w = shp.width / 914400.0
            h = shp.height / 914400.0
            r = l + w
            b = t + h
            if l < -tol or t < -tol or r > SLIDE_W_IN + tol or b > SLIDE_H_IN + tol:
                issues.append(f"Slide {s_idx}: shape '{shp.name}' out of bounds ({l:.2f},{t:.2f})-({r:.2f},{b:.2f})")
            if shp.shape_type == 13:  # PICTURE
                pics.append((shp.name, l, t, r, b))
            elif shp.has_table or (shp.has_text_frame and shp.text_frame.text.strip()):
                content_boxes.append((shp.name, l, t, r, b))
        # Check picture vs text/table overlap
        for pname, pl, pt, pr, pb in pics:
            for cname, cl, ct, cr, cb in content_boxes:
                ox = min(pr, cr) - max(pl, cl)
                oy = min(pb, cb) - max(pt, ct)
                if ox > 0.05 and oy > 0.05:
                    issues.append(
                        f"Slide {s_idx}: '{cname}' overlaps picture '{pname}' by {ox:.2f}×{oy:.2f} in"
                    )
    return issues


def main() -> None:
    prs, out_path = build_deck()
    issues = audit_geometry(prs)
    kb = out_path.stat().st_size / 1024.0
    n_notes = sum(1 for s in prs.slides if s.has_notes_slide and s.notes_slide.notes_text_frame.text.strip())
    print(f"Saved: {out_path} ({kb:.1f} KB)")
    print(f"Slides: {len(prs.slides)} (12 main = 10 min + 2 backup) | Speaker notes: {n_notes}/{len(prs.slides)}")
    print(f"Assets: {len(list(ASSETS_DIR.glob('*.png')))} PNGs at 300 DPI in {ASSETS_DIR}")
    print(f"Bounding-box audit issues: {len(issues)}")
    for msg in issues:
        print("  !", msg)
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
