#!/usr/bin/env python3
"""Render Nature Portfolio figures (Fig1..Fig4, SuppFig1) from the derived Zenodo archive
or a local revision directory.

Supports two font modes:
- Default (`--font-mode arial`): looks up installed TrueType Arial or Liberation Sans by
  family name (with an optional `--ttf-dir` for extra TrueType files) with NO font conversion
  of any kind, falling back to Matplotlib's default sans-serif if neither is installed.
- Optional (`--font-mode helvetica --helvetica-otf-dir DIR`): renders with Helvetica LT Pro
  by converting the local `.otf` faces in memory via fontTools for Matplotlib Type 42 PDF output.

All data paths are passed via `--zenodo-dir` (pointing to the Zenodo derived-data archive)
or `--revision-root` (pointing to a local `revision_v2` run directory); no cluster or
personal paths are hardcoded.
"""
from __future__ import annotations

import argparse
import json
import math
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, NullFormatter
from matplotlib.transforms import offset_copy

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

WIDTH_MM = 180.0
WIDTH_IN = WIDTH_MM / 25.4

NAVY = "#00008F"
ORANGE = "#E56C1A"
ORANGE_LIGHT = "#FFB96F"
BLUE = "#0878CF"
BLUE_LIGHT = "#92CDFF"
ULTRA = "#000000"
GREY_MARK = "#808080"
GREY_LIGHT = "#D9D9D9"
GREY_DARK = "#404040"
TEXT = GREY_DARK
GOLD = "#E6A700"
GOLD_HIGHLIGHT = "#FFEDC5"
ORANGE_25, ORANGE_50 = "#FFEEDB", "#FFDCB7"
BLUE_25, BLUE_50 = "#E4F3FF", "#C9E6FF"
AXIS_GREY = "#BFBFBF"
EDGE_GREY = "#8C8C8C"

TYPE_PT = {
    "panel_letter": 7.0,
    "panel_title": 7.0,
    "axis_label": 7.0,
    "legend": 6.5,
    "tick": 6.5,
    "value": 6.0,
    "subscript": 5.5,
    "minimum": 5.0,
    "maximum": 7.0,
}

AXIS_LW = 1.0
GRID_LW = 1.0
MARKER_EDGE_LW = 1.0
DATA_LW = 1.4
CHANCE_LINE = {
    "color": GREY_MARK,
    "linestyle": (0, (1.2, 1.8)),
    "linewidth": 1.0,
    "dash_capstyle": "butt",
}
CHANCE_MRR = float(np.mean(1.0 / np.arange(1, 21)))
REGIME_DISPLAY = {"rand": "RAND", "mixed": "HARD"}
SEEDS = (42, 43)
REGIMES = ("rand", "mixed")
CONDS = ("PH_NOCTX", "PH_1HOPCTX", "NAME_NOCTX", "NAME_1HOPCTX")


@dataclass(frozen=True)
class SeriesStyle:
    code: str
    line: str
    edge: str
    face: str
    linestyle: object
    marker: str


STYLE = {
    "PH_NOCTX": SeriesStyle("PH_NOCTX", ORANGE_LIGHT, ORANGE, ORANGE_LIGHT, "--", "o"),
    "PH_1HOPCTX": SeriesStyle("PH_CTX", ORANGE, ORANGE, ORANGE, "-", "o"),
    "NAME_NOCTX": SeriesStyle("NAME_NOCTX", BLUE_LIGHT, BLUE, BLUE_LIGHT, "--", "o"),
    "NAME_1HOPCTX": SeriesStyle("NAME_CTX", BLUE, BLUE, BLUE, "-", "o"),
    "PHALL_1HOPCTX": SeriesStyle("PHALL_CTX", ORANGE, ORANGE, "white", "-", "o"),
    "ULTRA": SeriesStyle("ULTRA-3g", ULTRA, ULTRA, ULTRA, "-", "D"),
}

_ACTIVE_FONT_FAMILY: str = "Arial"
_TTF_CACHE_DIR: Path | None = None


def _convert_otf_to_ttf(otf_path: Path, out_ttf: Path) -> Path:
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont
    from fontTools.ttLib.tables._g_l_y_f import table__g_l_y_f
    from fontTools.ttLib.tables._l_o_c_a import table__l_o_c_a
    from fontTools.ttLib.tables._m_a_x_p import table__m_a_x_p

    font = TTFont(str(otf_path))
    if font.sfntVersion != "OTTO":
        return otf_path
    glyph_order = font.getGlyphOrder()
    glyph_set = font.getGlyphSet()
    glyf = table__g_l_y_f()
    glyf.glyphs = {}
    glyf.glyphOrder = glyph_order
    for gname in glyph_order:
        pen = TTGlyphPen(glyph_set)
        qpen = Cu2QuPen(pen, max_err=1.0, reverse_direction=True)
        glyph_set[gname].draw(qpen)
        glyf.glyphs[gname] = pen.glyph()
    glyf.compile(font)
    del font["CFF "]
    font.sfntVersion = "\x00\x01\x00\x00"
    font["loca"] = table__l_o_c_a()
    font["glyf"] = glyf
    maxp = table__m_a_x_p()
    maxp.tableVersion = 0x00010000
    maxp.numGlyphs = len(glyph_order)
    maxp.maxZones = 1
    maxp.maxTwilightPoints = 0
    maxp.maxStorage = 0
    maxp.maxFunctionDefs = 0
    maxp.maxInstructionDefs = 0
    maxp.maxStackElements = 0
    maxp.maxSizeOfInstructions = 0
    maxp.maxComponentElements = 0
    maxp.maxComponentDepth = 0
    font["maxp"] = maxp
    font["head"].glyphDataFormat = 0
    if "VORG" in font:
        del font["VORG"]
    font["maxp"].recalc(font)
    font.save(str(out_ttf))
    return out_ttf


def configure_nature_style(
    *,
    font_mode: str = "arial",
    font_dir: Path | None = None,
    helvetica_otf_dir: Path | None = None,
) -> str:
    """Configure Matplotlib rcParams for Nature Portfolio artwork and return resolved family."""
    global _ACTIVE_FONT_FAMILY, _TTF_CACHE_DIR

    if font_mode == "helvetica":
        if helvetica_otf_dir is None:
            raise ValueError("--helvetica-otf-dir is required when --font-mode=helvetica")
        if _TTF_CACHE_DIR is None:
            _TTF_CACHE_DIR = Path(tempfile.mkdtemp(prefix="helvetica_lt_pro_ttf_"))
            for fn in (
                "HelveticaLTPro-Roman.otf",
                "HelveticaLTPro-Bold.otf",
                "HelveticaLTPro-Oblique.otf",
                "HelveticaLTPro-BoldOblique.otf",
            ):
                otf_p = helvetica_otf_dir / fn
                if not otf_p.exists():
                    raise FileNotFoundError(f"Missing Helvetica OTF: {otf_p}")
                ttf_p = _convert_otf_to_ttf(otf_p, _TTF_CACHE_DIR / fn.replace(".otf", ".ttf"))
                font_manager.fontManager.addfont(str(ttf_p))
        _ACTIVE_FONT_FAMILY = "Helvetica LT Pro"
        sans_list = ["Helvetica LT Pro", "Helvetica"]
    else:
        # Register TrueType (.ttf) files in font_dir if given — NO conversion of any kind.
        if font_dir is not None and font_dir.is_dir():
            for fn in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
                p = font_dir / fn
                if p.is_file():
                    font_manager.fontManager.addfont(str(p))
        available = {f.name for f in font_manager.fontManager.ttflist}
        if "Arial" in available:
            _ACTIVE_FONT_FAMILY = "Arial"
            sans_list = ["Arial", "Liberation Sans", "DejaVu Sans"]
        elif "Liberation Sans" in available:
            _ACTIVE_FONT_FAMILY = "Liberation Sans"
            sans_list = ["Liberation Sans", "DejaVu Sans"]
        else:
            _ACTIVE_FONT_FAMILY = "DejaVu Sans"
            sans_list = ["DejaVu Sans"]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": sans_list,
            "font.size": TYPE_PT["axis_label"],
            "text.color": TEXT,
            "axes.labelsize": TYPE_PT["axis_label"],
            "axes.labelcolor": TEXT,
            "axes.titlesize": TYPE_PT["panel_title"],
            "axes.titlecolor": NAVY,
            "axes.titleweight": "regular",
            "axes.titlelocation": "left",
            "axes.edgecolor": AXIS_GREY,
            "axes.linewidth": AXIS_LW,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.color": "#EAEAEA",
            "grid.linewidth": GRID_LW,
            "axes.axisbelow": True,
            "xtick.labelsize": TYPE_PT["tick"],
            "ytick.labelsize": TYPE_PT["tick"],
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "xtick.major.width": AXIS_LW,
            "ytick.major.width": AXIS_LW,
            "xtick.minor.width": AXIS_LW,
            "ytick.minor.width": AXIS_LW,
            "legend.fontsize": TYPE_PT["legend"],
            "legend.frameon": False,
            "legend.labelcolor": TEXT,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "custom",
            "mathtext.rm": _ACTIVE_FONT_FAMILY,
            "mathtext.it": f"{_ACTIVE_FONT_FAMILY}:italic",
            "mathtext.bf": f"{_ACTIVE_FONT_FAMILY}:bold",
            "mathtext.sf": _ACTIVE_FONT_FAMILY,
            "mathtext.tt": _ACTIVE_FONT_FAMILY,
            "mathtext.fallback": None,
        }
    )
    return _ACTIVE_FONT_FAMILY


def fmt_int_house(n: int) -> str:
    return f"{n:,}" if abs(n) >= 10000 else str(n)


def signed(value: float, decimals: int = 3) -> str:
    return f"{value:+.{decimals}f}".replace("-", "\u2212")


def level_str(value: float, decimals: int = 3) -> str:
    return f"{value:.{decimals}f}"


def vertical_ylabel(ax: Axes, text: str) -> None:
    ax.set_ylabel(text, rotation=90, labelpad=4, fontsize=TYPE_PT["axis_label"])


def inches_rect(figure: Figure, left: float, bottom: float, width: float, height: float) -> tuple[float, float, float, float]:
    fw, fh = figure.get_size_inches()
    return (left / fw, bottom / fh, width / fw, height / fh)


def panel_header(ax: Axes, letter: str, title: str) -> None:
    assert letter == letter.lower(), f"Panel letter must be lower-case: {letter}"
    fig = ax.figure
    base = ax.transAxes
    ax.text(
        0,
        1.0,
        letter,
        transform=offset_copy(base, fig=fig, x=0, y=5, units="points"),
        ha="left",
        va="bottom",
        fontsize=TYPE_PT["panel_letter"],
        fontweight="bold",
        color=TEXT,
    )
    ax.text(
        0,
        1.0,
        title,
        transform=offset_copy(base, fig=fig, x=10, y=5, units="points"),
        ha="left",
        va="bottom",
        fontsize=TYPE_PT["panel_title"],
        color=NAVY,
    )


def line_kwargs(key: str, *, markersize: float = 3.4, linewidth: float = DATA_LW) -> dict[str, object]:
    st = STYLE[key]
    return {
        "color": st.line,
        "linestyle": st.linestyle,
        "marker": st.marker,
        "markersize": markersize,
        "markerfacecolor": st.face,
        "markeredgecolor": st.edge,
        "markeredgewidth": MARKER_EDGE_LW,
        "linewidth": linewidth,
        "label": st.code,
        "dash_capstyle": "butt",
        "solid_capstyle": "butt",
    }


@dataclass(frozen=True)
class ForestRow:
    y: float
    est: float
    lo: float
    hi: float
    edge: str
    face: str | None = None
    whisker: str | None = None
    marker: str = "o"


FOREST_MARKER_PT = 3.4
FOREST_OPEN_MARKER_PT = 4.2
FOREST_CAP_PT = 4.0
FOREST_WHISKER_PT = 1.3


def draw_forest(ax: Axes, rows: Sequence[ForestRow], *, xlim: tuple[float, float]) -> None:
    ax.axvline(0, color=TEXT, linewidth=1.0, zorder=1)
    for row in rows:
        whisker = row.whisker or row.edge
        ax.plot([row.lo, row.hi], [row.y, row.y], color=whisker, linewidth=FOREST_WHISKER_PT, solid_capstyle="butt", zorder=2)
        ax.plot([row.lo, row.hi], [row.y, row.y], marker="|", markersize=FOREST_CAP_PT, markeredgewidth=1.0, color=whisker, linestyle="none", zorder=2)
        open_m = row.face == "white"
        edge_w = 1.0
        across = (FOREST_OPEN_MARKER_PT if open_m else FOREST_MARKER_PT) - edge_w
        ms = across / np.sqrt(2) if row.marker == "D" else across
        ax.plot(
            [row.est],
            [row.y],
            marker=row.marker,
            markersize=ms,
            markerfacecolor=row.edge if row.face is None else row.face,
            markeredgecolor=row.edge,
            markeredgewidth=edge_w,
            linestyle="none",
            zorder=3,
        )
        ax.annotate(
            signed(row.est),
            xy=(row.est, row.y),
            xytext=(0, FOREST_CAP_PT / 2 + 2.0),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=TYPE_PT["value"],
            color=TEXT,
            annotation_clip=False,
            zorder=5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
        )
    ax.set_xlim(*xlim)


def draw_inline_pieces(
    figure: Figure,
    x_frac: float,
    y_frac: float,
    pieces: Sequence[tuple[str, float, str, float]],
    *,
    color: str = TEXT,
) -> None:
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    fw_px = figure.get_size_inches()[0] * figure.dpi
    widths = []
    for txt, sz, st, _dy in pieces:
        pr = figure.text(0, 0, txt, fontsize=sz, fontstyle=st)
        widths.append(pr.get_window_extent(renderer).width / fw_px)
        pr.remove()
    cur = x_frac - sum(widths) / 2.0
    for (txt, sz, st, dy_pt), w in zip(pieces, widths, strict=True):
        dy_frac = (dy_pt / 72.0) / figure.get_size_inches()[1]
        figure.text(cur, y_frac + dy_frac, txt, ha="left", va="baseline", fontsize=sz, fontstyle=st, color=color)
        cur += w


def audit_nature_figure(fig: Figure, name: str) -> list[str]:
    issues: list[str] = []
    w_mm = fig.get_size_inches()[0] * 25.4
    h_mm = fig.get_size_inches()[1] * 25.4
    if abs(w_mm - 180.0) > 0.2:
        issues.append(f"{name}: width {w_mm:.2f} mm != 180 mm")
    if h_mm > 210.0:
        issues.append(f"{name}: height {h_mm:.2f} mm > 210 mm")

    fig.canvas.draw()
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        ax = t.axes
        if ax is not None and not ax.axison:
            is_tick = any(t in (tk.label1, tk.label2) for axis in (ax.xaxis, ax.yaxis) for tk in axis.get_major_ticks() + axis.get_minor_ticks())
            if is_tick:
                continue
        sz = float(t.get_fontsize())
        if sz < 5.0 - 1e-6 or sz > 7.0 + 1e-6:
            issues.append(f"{name}: text {t.get_text()!r} size {sz:.2f} pt outside [5, 7] pt")
        if "definitions" in t.get_text().lower():
            issues.append(f"{name}: forbidden word 'definitions' in {t.get_text()!r}")

    for ln in fig.findobj(mpl.lines.Line2D):
        if not ln.get_visible():
            continue
        if ln.get_linestyle() not in ("None", "none", "", None):
            lw = float(ln.get_linewidth())
            if 0 < lw < 1.0 - 1e-6:
                issues.append(f"{name}: Line2D linewidth {lw:.2f} pt < 1.0 pt ({ln.get_label()!r})")
        if ln.get_marker() not in ("None", "none", "", None, "|"):
            mew = float(ln.get_markeredgewidth())
            if 0 < mew < 1.0 - 1e-6:
                issues.append(f"{name}: markeredgewidth {mew:.2f} pt < 1.0 pt ({ln.get_label()!r})")

    for patch in fig.findobj(mpl.patches.Patch):
        if not patch.get_visible():
            continue
        lw = float(patch.get_linewidth())
        ec = patch.get_edgecolor()
        if lw > 0 and ec is not None and (not isinstance(ec, tuple) or ec[3] > 0):
            if patch in (fig.patch,) or any(patch is ax.patch for ax in fig.axes):
                continue
            if lw < 1.0 - 1e-6:
                issues.append(f"{name}: Patch linewidth {lw:.2f} pt < 1.0 pt ({type(patch).__name__})")

    return issues


def save_nature_pdf(fig: Figure, out_dir: Path, filename: str, *, save_png: bool = False) -> Path:
    issues = audit_nature_figure(fig, filename)
    if issues:
        raise ValueError("Nature artwork audit failed:\n  " + "\n  ".join(issues))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / filename
    fig.savefig(out, format="pdf")
    if save_png:
        fig.savefig(out.with_suffix(".png"), format="png", dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# DATA LOADERS (direct from Zenodo archive OR revision_v2 directory)
# ==============================================================================
def _boot_mean(vec: np.ndarray, *, seed: int = 2301, replicates: int = 10000) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vec), size=(replicates, len(vec)))
    reps = vec[idx].mean(axis=1)
    return float(vec.mean()), float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))


def _load_flash_template(template: str, conds: tuple[str, ...], seeds: tuple[int, ...] = SEEDS) -> dict[tuple[str, str, str], float]:
    by_seed: dict[tuple[str, str, str, int], list[float]] = defaultdict(list)
    for s in seeds:
        for reg in REGIMES:
            p = Path(template.format(seed=s, regime=reg))
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if "error" in r or r.get("condition") not in conds:
                        continue
                    by_seed[(reg, str(r["condition"]), str(r["qid"]), s)].append(float(r["rr"]))
    q_map: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for (reg, c, q, _s), vals in by_seed.items():
        if len(vals) == 3:
            q_map[(reg, c, q)].append(float(np.mean(vals)))
    return {k: float(np.mean(v)) for k, v in q_map.items() if len(v) == len(seeds)}


def _load_ultra_template(template: str, seeds: tuple[int, ...] = SEEDS) -> dict[tuple[str, str], float]:
    q_map: dict[tuple[str, str], list[float]] = defaultdict(list)
    for s in seeds:
        for reg in REGIMES:
            p = Path(template.format(seed=s, regime=reg))
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r.get("skipped") or "rr" not in r:
                        continue
                    q_map[(reg, str(r["qid"]))].append(float(r["rr"]))
    return {k: float(np.mean(v)) for k, v in q_map.items() if len(v) == len(seeds)}


def _expected_tie_rr(scores: list[float], gold_idx: int) -> float:
    gold = scores[gold_idx]
    ahead = sum(1 for sc in scores if sc > gold)
    tied = sum(1 for sc in scores if sc == gold)
    return float(np.mean([1.0 / rk for rk in range(ahead + 1, ahead + tied + 1)]))


class DataBundle:
    """Unified read-only view over either `--zenodo-dir` or `--revision-root`."""

    def __init__(self, *, zenodo_dir: Path | None, revision_root: Path | None) -> None:
        if zenodo_dir is not None:
            self.mode = "zenodo"
            self.root = zenodo_dir
            self.cand_tpl = str(zenodo_dir / "candidates_and_evidence/primary_kc5/candidates_seed{seed}_{regime}.jsonl")
            self.primary_tpl = str(zenodo_dir / "flash_parsed_responses/primary_kc5/seed{seed}_{regime}.jsonl")
            self.phall_tpl = str(zenodo_dir / "flash_parsed_responses/controls/phall_kc5_seed{seed}_{regime}.jsonl")
            self.neutral_tpl = str(zenodo_dir / "flash_parsed_responses/controls/neutral_prompt_kc5_seed{seed}_{regime}.jsonl")
            self.bs_tpl = str(zenodo_dir / "flash_parsed_responses/controls/blockshuffle_ph_kc5_seed{seed}_{regime}.jsonl")
            self.flash_kc_tpl = {
                5: self.primary_tpl,
                20: str(zenodo_dir / "flash_parsed_responses/sweep/kc20_seed{seed}_{regime}.jsonl"),
                100: str(zenodo_dir / "flash_parsed_responses/sweep/kc100_seed{seed}_{regime}.jsonl"),
            }
            self.ultra_kc_tpl = str(zenodo_dir / "graph_and_kge_outputs/ultra3g_kc_sweep/kc{kc}_seed{seed}_{regime}.jsonl")
            self.ultra_full_tpl = str(zenodo_dir / "graph_and_kge_outputs/ultra3g_full_graph/seed{seed}_{regime}.jsonl")
        elif revision_root is not None:
            self.mode = "revision"
            self.root = revision_root
            self.cand_tpl = str(revision_root / "fresh_bundle_temporal2000_randomprefix_kc5_20260916_01/candidates_seed{seed}_{regime}.jsonl")
            self.primary_tpl = str(revision_root / "fresh_flash_randomprefix_kc5_seed{seed}_{regime}_slurm_20260916_01_merged/llm_trackb_results.jsonl")
            self.phall_tpl = str(revision_root / "fresh_flash_randomprefix_kc5_seed{seed}_{regime}_phall_slurm_20260927_01/llm_trackb_results.jsonl")
            self.neutral_tpl = str(revision_root / "fresh_flash_randomprefix_kc5_seed{seed}_{regime}_prompt_neutral_slurm_20260927_01/llm_trackb_results.jsonl")
            self.bs_tpl = str(revision_root / "fresh_flash_randomprefix_kc5_seed{seed}_{regime}_blockshuffle_PH_1HOPCTX_slurm_20260927_01/llm_trackb_results.jsonl")
            self.flash_kc_tpl = {
                kc: str(revision_root / f"fresh_flash_randomprefix_kc{kc}_seed{{seed}}_{{regime}}_slurm_20260916_01_merged/llm_trackb_results.jsonl")
                for kc in (5, 20, 100)
            }
            self.ultra_kc_tpl = str(revision_root / "fresh_ultra3g_randomprefix_kc{kc}_seed{seed}_{regime}_slurm_20260916_01/results.jsonl")
            self.ultra_full_tpl = str(revision_root / "fresh_ultra3g_regular_seed{seed}_{regime}_slurm_20260927_01/results.jsonl")
        else:
            self.mode = "none"


# ==============================================================================
# FIGURE 1: Design schematic (Fig1.pdf)
# ==============================================================================
R_Q, R_N = 1.9, 1.0
HALF_GAP = 10.0
FAN_R = {"head": 6.2, "cand": 5.6}
FAN_ANG = {"head": [122, 152, 208, 238], "cand": [-34, 34]}


def _kg_queried(ax: Axes, x: float, y: float, named: bool) -> None:
    ax.add_patch(Circle((x, y), R_Q, facecolor=NAVY if named else GREY_MARK, edgecolor="white", lw=1.0, zorder=4))
    if not named:
        ax.text(x, y - 0.05, "#", ha="center", va="center", fontsize=6.0, color="white", fontweight="bold", zorder=5)


def _kg_neighbour(ax: Axes, x: float, y: float, named: bool) -> None:
    if named:
        ax.add_patch(Circle((x, y), R_N, facecolor=BLUE_LIGHT, edgecolor=BLUE, lw=1.0, zorder=3))
    else:
        ax.add_patch(Circle((x, y), R_N, facecolor="white", edgecolor=GREY_MARK, lw=1.0, zorder=3))


def _kg_query_pair(ax: Axes, cx: float, cy: float, queried_named: bool, neighbours: str | None) -> None:
    hx, kx = cx - HALF_GAP, cx + HALF_GAP
    if neighbours:
        for which, ox in (("head", hx), ("cand", kx)):
            for ang in FAN_ANG[which]:
                nx = ox + FAN_R[which] * math.cos(math.radians(ang))
                ny = cy + FAN_R[which] * math.sin(math.radians(ang))
                ax.plot([ox, nx], [cy, ny], color=EDGE_GREY, lw=1.0, solid_capstyle="round", zorder=2)
                _kg_neighbour(ax, nx, ny, neighbours == "named")
    ax.plot([hx + R_Q, kx - R_Q], [cy, cy], color=NAVY, lw=1.0, ls=(0, (2.2, 1.6)), zorder=2)
    ax.add_patch(Circle((cx, cy), 1.65, facecolor="white", edgecolor=NAVY, lw=1.0, zorder=4))
    ax.text(cx, cy - 0.05, "?", ha="center", va="center", fontsize=6.0, color=NAVY, fontweight="bold", zorder=5)
    _kg_queried(ax, hx, cy, queried_named)
    _kg_queried(ax, kx, cy, queried_named)


def _mm_rich_text(
    ax: Axes,
    x: float,
    y: float,
    pieces: Sequence[tuple[str, float, str, float, float]],
    *,
    ha: str = "left",
    color: str = TEXT,
) -> None:
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    inv = ax.transData.inverted()
    widths = []
    for txt, sz, st, _dy, _gap in pieces:
        pr = ax.text(0, 0, txt, fontsize=sz, fontstyle=st)
        b = pr.get_window_extent(renderer)
        (x0, _), (x1, _) = inv.transform([(b.x0, b.y0), (b.x1, b.y1)])
        widths.append(x1 - x0)
        pr.remove()
    total = sum(widths) + sum(g for *_, g in pieces)
    cur = x - {"left": 0.0, "center": total / 2.0, "right": total}[ha]
    for (txt, sz, st, dy, gap), w in zip(pieces, widths, strict=True):
        cur += gap
        ax.text(cur, y + dy, txt, fontsize=sz, fontstyle=st, color=color, ha="left", va="center")
        cur += w


def make_fig1(out_dir: Path, *, save_png: bool = False) -> Path:
    h_a, gap_mm, h_b = 47.0, 2.5, 108.5
    total_h = h_a + gap_mm + h_b
    fig = plt.figure(figsize=(WIDTH_IN, total_h / 25.4))

    ax_b = fig.add_axes([0, 0, 1, h_b / total_h])
    ax_b.set_xlim(0, WIDTH_MM)
    ax_b.set_ylim(0, h_b)
    ax_b.set_aspect("equal")
    ax_b.axis("off")

    ax_a = fig.add_axes([0, (h_b + gap_mm) / total_h, 1, h_a / total_h])
    ax_a.set_xlim(0, WIDTH_MM)
    ax_a.set_ylim(0, h_a)
    ax_a.set_aspect("equal")
    ax_a.axis("off")

    # ---- Panel a ----
    top_a = lambda t: h_a - t  # noqa: E731
    ax_a.text(1.0, top_a(3.2), "a", fontsize=7.0, fontweight="bold", color=TEXT, va="center")
    ax_a.text(5.2, top_a(3.2), "Task: rank 20 candidate tails for one head and relation", fontsize=7.0, color=NAVY, va="center")

    cx, cy = 29.5, top_a(21.0)
    _kg_query_pair(ax_a, cx, cy, True, "named")
    hx = cx - HALF_GAP
    ax_a.text(cx, cy + 3.6, "Target_Disease", fontsize=6.5, fontweight="bold", color=NAVY, ha="center", va="center")
    ang = FAN_ANG["head"][1]
    nx = hx + FAN_R["head"] * math.cos(math.radians(ang))
    ny = cy + FAN_R["head"] * math.sin(math.radians(ang))
    ax_a.text(nx - R_N - 0.9, ny, "ADIPOQ", fontsize=6.0, fontstyle="italic", color=TEXT, ha="right", va="center")
    ax_a.text(cx, top_a(9.5), "Illustrative query", fontsize=6.5, color=TEXT, ha="center", va="center")

    base_y = cy - 9.6
    _mm_rich_text(
        ax_a,
        cx - 1.5,
        base_y,
        [("Head:", 6.0, "normal", 0.0, 0.0), ("PPARG", 6.0, "italic", 0.0, 0.9), ("(gene)", 6.0, "normal", 0.0, 0.9)],
        ha="right",
    )
    _mm_rich_text(
        ax_a,
        cx - 1.5,
        base_y - 3.3,
        [("+ context,", 6.0, "normal", 0.0, 0.0), ("K", 6.5, "italic", 0.0, 0.9), ("h", 5.5, "normal", -0.55, 0.1), ("= 30", 6.0, "normal", 0.0, 0.9)],
        ha="right",
    )
    ax_a.text(cx + 1.5, base_y, "Candidate: disease", fontsize=6.0, color=TEXT, ha="left", va="center")
    _mm_rich_text(
        ax_a,
        cx + 1.5,
        base_y - 3.3,
        [("+ context,", 6.0, "normal", 0.0, 0.0), ("K", 6.5, "italic", 0.0, 0.9), ("c", 5.5, "normal", -0.55, 0.1), ("= 5", 6.0, "normal", 0.0, 0.9)],
        ha="left",
    )

    lx, lw = 60.0, 48.0
    ax_a.text(lx, top_a(9.5), "20 shuffled candidate tails", fontsize=7.0, fontweight="bold", color=TEXT, va="center")
    c_rows = [
        ("A)", "Prostate cancer"),
        ("B)", "Osteopenia"),
        ("K)", "Type 2 diabetes"),
        ("E)", "Migraine"),
        ("L)", "Gaucher disease"),
        ("...", ""),
        ("T)", "Sarcopenia"),
    ]
    for idx, (let, nm) in enumerate(c_rows):
        y = top_a(14.0 + idx * 4.2)
        if let == "K)":
            ax_a.add_patch(Rectangle((lx - 0.8, y - 1.8), lw, 3.6, facecolor=GOLD_HIGHLIGHT, edgecolor="none"))
            ax_a.text(lx + lw - 1.4, y, "gold", fontsize=6.0, fontweight="bold", color=NAVY, ha="right", va="center")
        if let == "...":
            for dy_dot in (-0.9, 0.0, 0.9):
                ax_a.add_patch(Circle((lx + 1.8, y + dy_dot), 0.22, facecolor=TEXT, edgecolor="none"))
        else:
            ax_a.text(lx + 0.5, y, let, fontsize=6.0, fontweight="bold", color=TEXT, va="center")
        if nm:
            ax_a.text(lx + 6.0, y, nm, fontsize=6.0, color=TEXT, va="center")
    ax_a.text(lx, top_a(44.2), "Gold is unmarked in the prompt", fontsize=6.0, color=TEXT, va="center")

    rx0, xs = 116.0, 128.0
    step, side = 1.68, 1.37
    span = 19 * step + side
    ax_a.text(rx0, top_a(9.5), "Candidate regimes", fontsize=7.0, fontweight="bold", color=TEXT, va="center")
    for t_off, rlab, nh in ((14.0, "RAND", 0), (18.0, "HARD", 10)):
        y = top_a(t_off)
        ax_a.text(rx0, y, rlab, fontsize=6.5, fontweight="bold", color=NAVY, va="center")
        for i in range(20):
            col = GOLD if i == 0 else (GREY_DARK if i <= nh else GREY_LIGHT)
            ax_a.add_patch(Rectangle((xs + i * step, y - side / 2), side, side, facecolor=col, edgecolor="none"))

    ky = top_a(22.4)
    cur = rx0
    for col, klab in ((GOLD, "gold"), (GREY_DARK, "hard (2\u20133 hops)"), (GREY_LIGHT, "random")):
        ax_a.add_patch(Rectangle((cur, ky - side / 2), side, side, facecolor=col, edgecolor="none"))
        pr = ax_a.text(cur + side + 0.9, ky, klab, fontsize=6.0, color=TEXT, va="center")
        ax_a.figure.canvas.draw()
        b = pr.get_window_extent(ax_a.figure.canvas.get_renderer())
        (x0, _), (x1, _) = ax_a.transData.inverted().transform([(b.x0, b.y0), (b.x1, b.y1)])
        cur += side + 0.9 + (x1 - x0) + 2.6

    ax_a.text(rx0, top_a(27.4), "RR = 1 / rank of gold; MRR@20 = mean RR", fontsize=6.0, fontweight="bold", color=TEXT, va="center")
    y_ax = top_a(34.2)
    ax_a.plot([xs, xs + span], [y_ax, y_ax], color=TEXT, lw=1.0)
    for val in (0.0, 1.0):
        xx = xs + val * span
        ax_a.plot([xx, xx], [y_ax - 0.9, y_ax + 0.9], color=TEXT, lw=1.0)
        ax_a.text(xx, y_ax - 3.0, f"{val:.0f}", fontsize=6.0, color=TEXT, ha="center", va="center")
    for rk in (1, 2, 3, 5, 10):
        xx = xs + span / rk
        ax_a.add_patch(Circle((xx, y_ax), 0.6, facecolor=NAVY, edgecolor="none", zorder=3))
        ax_a.text(xx, y_ax + 2.8, f"rank {rk}" if rk == 1 else str(rk), fontsize=6.0, color=TEXT, ha="center", va="center")
    xc = xs + CHANCE_MRR * span
    ax_a.plot([xc, xc], [y_ax - 2.0, y_ax], **CHANCE_LINE)
    ax_a.text(xc + 0.9, y_ax - 3.4, f"chance {CHANCE_MRR:.3f}", fontsize=6.0, color=TEXT, va="center")
    ax_a.text(rx0, y_ax, "RR", fontsize=6.5, fontweight="bold", color=TEXT, va="center")

    # ---- Panel b ----
    bw, bh = 48.0, 29.0
    xb = {"masked": 37.0, "named": 89.0}
    yb = {"masked": 2.0, "named": 34.0, "none": 66.0}
    top_yb = yb["none"] + bh
    rule_y, header_y, title_y = top_yb + 2.8, top_yb + 4.4, top_yb + 9.8

    ax_b.text(1.0, title_y, "b", fontsize=7.0, fontweight="bold", color=TEXT, va="center")
    ax_b.text(5.2, title_y, "What the model is shown in each condition", fontsize=7.0, color=NAVY, va="center")

    for col_k, col_t in (("masked", "Queried entities masked"), ("named", "Queried entities named")):
        ax_b.text(xb[col_k] + bw / 2, header_y, col_t, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=NAVY)
        ax_b.plot([xb[col_k], xb[col_k] + bw], [rule_y, rule_y], color=NAVY, lw=1.2)

    for row_k, row_t in (
        ("none", "No context"),
        ("named", "Context,\nneighbours named"),
        ("masked", "Context,\nneighbours masked\n(control)"),
    ):
        ax_b.text(xb["masked"] - 2.2, yb[row_k] + bh / 2, row_t, ha="right", va="center", fontsize=6.5, color=NAVY)

    cells = {
        ("masked", "none"): (ORANGE_25, "PH_NOCTX", "Masked, no context", [("head: E_1a2b3c4d", False)], [("neighbour: none", False)], False, None),
        ("named", "none"): (BLUE_25, "NAME_NOCTX", "Names, no context", [("head:", False), ("PPARG", True)], [("neighbour: none", False)], True, None),
        ("masked", "named"): (ORANGE_50, "PH_CTX", "Masked, named neighbours", [("head: E_1a2b3c4d", False)], [("neighbour:", False), ("ADIPOQ", True)], False, "named"),
        ("named", "named"): (BLUE_50, "NAME_CTX", "Names, named neighbours", [("head:", False), ("PPARG", True)], [("neighbour:", False), ("ADIPOQ", True)], True, "named"),
        ("masked", "masked"): ("white", "PHALL_CTX", "Masked, masked neighbours", [("head: E_1a2b3c4d", False)], [("neighbour: E_9f3a77c0", False)], False, "masked"),
    }
    for (ck, rk), (fill, code, sublbl, line1, line2, q_named, n_mode) in cells.items():
        x, y = xb[ck], yb[rk]
        is_ctrl = code == "PHALL_CTX"
        ax_b.add_patch(Rectangle((x, y), bw, bh, facecolor=fill, edgecolor=ORANGE if is_ctrl else "none", linewidth=1.2 if is_ctrl else 0.0))
        _kg_query_pair(ax_b, x + bw / 2, y + 21.2, q_named, n_mode)
        ax_b.text(x + bw / 2, y + 11.6, code, ha="center", va="center", fontsize=7.0, fontweight="bold", color=NAVY)
        ax_b.text(x + bw / 2, y + 8.4, sublbl, ha="center", va="center", fontsize=6.0, color=TEXT)
        for l_parts, dy in ((line1, 5.1), (line2, 2.2)):
            pieces = [(t, 6.0, "italic" if is_it else "normal", 0.0, 0.8 if i > 0 else 0.0) for i, (t, is_it) in enumerate(l_parts)]
            _mm_rich_text(ax_b, x + bw / 2, y + dy, pieces, ha="center")

    ax_b.add_patch(Rectangle((xb["named"], yb["masked"]), bw, bh, facecolor="none", edgecolor=GREY_LIGHT, linewidth=1.0, linestyle=(0, (3, 3))))
    ax_b.text(xb["named"] + bw / 2, yb["masked"] + bh / 2, "Not run", ha="center", va="center", fontsize=6.5, fontstyle="italic", color=TEXT)

    sx = 143.0
    ax_b.text(sx, top_yb - 2.0, "Nodes", fontsize=7.0, fontweight="bold", color=NAVY, va="center")
    ny0 = top_yb - 6.5
    for idx, (lbl, fn) in enumerate([
        ("Queried, named", lambda X, Y: _kg_queried(ax_b, X, Y, True)),
        ("Queried, placeholder", lambda X, Y: _kg_queried(ax_b, X, Y, False)),
        ("Neighbour, named", lambda X, Y: _kg_neighbour(ax_b, X, Y, True)),
        ("Neighbour, masked", lambda X, Y: _kg_neighbour(ax_b, X, Y, False)),
    ]):
        yy = ny0 - idx * 4.6
        fn(sx + 2.2, yy)
        ax_b.text(sx + 5.4, yy, lbl, fontsize=6.0, color=TEXT, va="center")
    yy_l = ny0 - 4 * 4.6
    ax_b.plot([sx, sx + 4.4], [yy_l, yy_l], color=NAVY, lw=1.0, ls=(0, (2.2, 1.6)))
    ax_b.text(sx + 5.4, yy_l, "Link to rank", fontsize=6.0, color=TEXT, va="center")

    cy_ctx = yb["named"] + bh - 8.0
    ax_b.text(sx, cy_ctx, "Context edges", fontsize=7.0, fontweight="bold", color=NAVY, va="center")
    ax_b.text(sx, cy_ctx - 2.5, "30 for head, 5 per\ncandidate; training\ngraph only", fontsize=6.0, color=TEXT, va="top")

    cy_sh = yb["masked"] + bh - 1.0
    ax_b.text(sx, cy_sh, "Always shown", fontsize=7.0, fontweight="bold", color=NAVY, va="center")
    # Pass-3 P1: "Relation labels; entity types"
    ax_b.text(sx, cy_sh - 2.5, "Relation labels;\nentity types", fontsize=6.0, color=TEXT, va="top")

    return save_nature_pdf(fig, out_dir, "Fig1.pdf", save_png=save_png)


# ==============================================================================
# FIGURE 2: Effects of names and supplied context (Fig2.pdf)
# ==============================================================================
def make_fig2(db: DataBundle, out_dir: Path, *, save_png: bool = False) -> Path:
    prim = _load_flash_template(db.primary_tpl, CONDS)
    phall = _load_flash_template(db.phall_tpl, ("PHALL_1HOPCTX",))
    neut = _load_flash_template(db.neutral_tpl, ("NAME_NOCTX", "NAME_1HOPCTX"))
    prim_s42 = _load_flash_template(db.primary_tpl, ("PH_1HOPCTX",), seeds=(42,))
    bs_s42 = _load_flash_template(db.bs_tpl, ("PH_1HOPCTX",), seeds=(42,))

    best_heur: dict[str, float] = {}
    for reg in REGIMES:
        vals: list[float] = []
        for s in SEEDS:
            p = Path(db.cand_tpl.format(seed=s, regime=reg))
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    cands = rec["candidates"]
                    gi = next(i for i, c in enumerate(cands) if c["is_gold"])
                    vals.append(_expected_tie_rr([float(c["train_degree"]) for c in cands], gi))
        best_heur[reg] = float(np.mean(vals))

    levels: dict[str, dict[str, float]] = {}
    effects: dict[tuple[str, str], tuple[float, float, float]] = {}
    neighbour: dict[str, tuple[float, float, float]] = {}
    retained: dict[str, float] = {}
    prompt_var: dict[str, tuple[float, float, float]] = {}
    block_shuf: dict[str, tuple[float, float, float]] = {}

    for reg in REGIMES:
        qids = sorted(q for (r, c, q) in prim if r == reg and c == "PH_NOCTX")
        ph_no = np.array([prim[(reg, "PH_NOCTX", q)] for q in qids])
        ph_ctx = np.array([prim[(reg, "PH_1HOPCTX", q)] for q in qids])
        nm_no = np.array([prim[(reg, "NAME_NOCTX", q)] for q in qids])
        nm_ctx = np.array([prim[(reg, "NAME_1HOPCTX", q)] for q in qids])
        pa_ctx = np.array([phall[(reg, "PHALL_1HOPCTX", q)] for q in qids])

        levels[reg] = {
            "PH_NOCTX": float(ph_no.mean()),
            "PH_1HOPCTX": float(ph_ctx.mean()),
            "NAME_NOCTX": float(nm_no.mean()),
            "NAME_1HOPCTX": float(nm_ctx.mean()),
        }
        effects[(reg, "name_no_context")] = _boot_mean(nm_no - ph_no)
        effects[(reg, "name_with_context")] = _boot_mean(nm_ctx - ph_ctx)
        effects[(reg, "context_placeholder")] = _boot_mean(ph_ctx - ph_no)
        effects[(reg, "context_name")] = _boot_mean(nm_ctx - nm_no)

        nb_est, nb_lo, nb_hi = _boot_mean(ph_ctx - pa_ctx)
        neighbour[reg] = (-nb_est, -nb_hi, -nb_lo)
        retained[reg] = float((pa_ctx - ph_no).mean() / (ph_ctx - ph_no).mean())

        nqids = sorted(q for (r, c, q) in neut if r == reg and c == "NAME_NOCTX" and (reg, "NAME_1HOPCTX", q) in neut)
        prompt_var[reg] = _boot_mean(np.array([neut[(reg, "NAME_1HOPCTX", q)] - neut[(reg, "NAME_NOCTX", q)] for q in nqids]))

        bqids = sorted(q for (r, c, q) in bs_s42 if r == reg and c == "PH_1HOPCTX" and (reg, "PH_1HOPCTX", q) in prim_s42)
        block_shuf[reg] = _boot_mean(np.array([bs_s42[(reg, "PH_1HOPCTX", q)] - prim_s42[(reg, "PH_1HOPCTX", q)] for q in bqids]))

    fig_h = 3.85
    fig = plt.figure(figsize=(WIDTH_IN, fig_h))
    a_rect = (0.66, 0.56, 2.22, 2.58)
    ax_a = fig.add_axes(inches_rect(fig, *a_rect))

    ax_a.axhline(CHANCE_MRR, zorder=0, **CHANCE_LINE)
    group_x = {"rand": 0.0, "mixed": 3.5}
    slope = 1.3
    for reg, x0 in group_x.items():
        x1 = x0 + slope
        for prefix in ("NAME", "PH"):
            s_lo = STYLE[f"{prefix}_NOCTX"]
            s_hi = STYLE[f"{prefix}_1HOPCTX"]
            y0 = levels[reg][f"{prefix}_NOCTX"]
            y1 = levels[reg][f"{prefix}_1HOPCTX"]
            ax_a.plot([x0, x1], [y0, y1], color=s_hi.line, linewidth=1.4, zorder=2)
            for xx, yy, st, side in ((x0, y0, s_lo, -1), (x1, y1, s_hi, 1)):
                ax_a.plot([xx], [yy], marker="o", markersize=5.0, markerfacecolor=st.face, markeredgecolor=st.edge, markeredgewidth=1.0, linestyle="none", zorder=3)
                dy_pt = -3.0 if (reg == "mixed" and prefix == "PH" and side < 0) else 0.0
                ax_a.annotate(
                    level_str(yy),
                    xy=(xx, yy),
                    xytext=(5.5 * side, dy_pt),
                    textcoords="offset points",
                    ha="right" if side < 0 else "left",
                    va="center",
                    fontsize=TYPE_PT["value"],
                    color=TEXT,
                    zorder=5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
                )
        ax_a.plot([x1], [best_heur[reg]], marker="s", markersize=4.4, markerfacecolor=GREY_MARK, markeredgecolor=GREY_MARK, markeredgewidth=1.0, linestyle="none", zorder=3)
        dy_heur = 2.0 if reg == "mixed" else 0.0
        ax_a.annotate(
            level_str(best_heur[reg]),
            xy=(x1, best_heur[reg]),
            xytext=(5.5, dy_heur),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=TYPE_PT["value"],
            color=TEXT,
            zorder=5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
        )
        ax_a.text((x0 + x1) / 2, 1.01, REGIME_DISPLAY[reg], transform=ax_a.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=NAVY)

    ax_a.set_xlim(-1.25, 6.05)
    ax_a.set_ylim(0, 0.80)
    ax_a.set_xticks([x for x0 in group_x.values() for x in (x0, x0 + slope)])
    ax_a.set_xticklabels(["No\ncontext", "Context", "No\ncontext", "Context"])
    ax_a.set_yticks([i / 10 for i in range(8)])
    vertical_ylabel(ax_a, "MRR@20")
    ax_a.grid(axis="y")

    sec = ax_a.secondary_yaxis("right", functions=(lambda y: y / CHANCE_MRR, lambda m: m * CHANCE_MRR))
    sec.set_yticks([1, 2, 3])
    sec.set_yticklabels(["1\u00d7", "2\u00d7", "3\u00d7"])
    sec.spines["right"].set_linewidth(AXIS_LW)
    sec.tick_params(labelsize=TYPE_PT["tick"], colors=TEXT, width=AXIS_LW)
    ax_a.annotate("\u00d7 chance", xy=(1.0, 1.0), xycoords="axes fraction", xytext=(3, 3), textcoords="offset points", ha="left", va="bottom", fontsize=6.0, color=TEXT)

    sw = {"marker": "o", "markersize": 4.5, "markeredgewidth": 1.0, "linewidth": 1.2}
    handles = [
        Line2D([], [], color=BLUE_LIGHT, linestyle="--", markerfacecolor=BLUE_LIGHT, markeredgecolor=BLUE, label="NAME_NOCTX", **sw),
        Line2D([], [], color=BLUE, linestyle="-", markerfacecolor=BLUE, markeredgecolor=BLUE, label="NAME_CTX", **sw),
        Line2D([], [], color=ORANGE_LIGHT, linestyle="--", markerfacecolor=ORANGE_LIGHT, markeredgecolor=ORANGE, label="PH_NOCTX", **sw),
        Line2D([], [], color=ORANGE, linestyle="-", markerfacecolor=ORANGE, markeredgecolor=ORANGE, label="PH_CTX", **sw),
        Line2D([], [], color=GREY_MARK, linestyle="none", marker="s", markersize=4.0, markerfacecolor=GREY_MARK, markeredgecolor=GREY_MARK, markeredgewidth=1.0, label="Best heuristic"),
        Line2D([], [], label="Chance", **CHANCE_LINE),
    ]
    ax_a.legend(
        handles=handles,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        borderaxespad=0.15,
        fontsize=5.8,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=0.7,
        labelspacing=0.25,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.95,
    )

    hdr_a = fig.add_axes(inches_rect(fig, a_rect[0], a_rect[1], a_rect[2], 3.48 - a_rect[1]))
    hdr_a.axis("off")
    panel_header(hdr_a, "a", "MRR@20 by condition (n = 300)")

    b_rows: list[str | tuple[str, str, str | None, str | None, bool, Callable[[str], tuple[float, float, float]], bool]] = [
        "Effect of entity names",
        ("NAME_NOCTX \u2212 PH_NOCTX", NAVY, None, None, False, lambda r: effects[(r, "name_no_context")], False),
        ("NAME_CTX \u2212 PH_CTX", NAVY, None, None, False, lambda r: effects[(r, "name_with_context")], False),
        "Effect of context",
        ("PH_CTX \u2212 PH_NOCTX", ORANGE, None, None, False, lambda r: effects[(r, "context_placeholder")], False),
        ("NAME_CTX \u2212 NAME_NOCTX", BLUE, None, None, False, lambda r: effects[(r, "context_name")], False),
        ("without restrictive prompt", BLUE, BLUE_LIGHT, BLUE_LIGHT, True, lambda r: prompt_var[r], False),
        "Controls vs PH_CTX",
        ("Block shuffle (seed 42)", ORANGE, None, None, False, lambda r: block_shuf[r], False),
        ("PHALL_CTX \u2212 PH_CTX", ORANGE, "white", None, False, lambda r: neighbour[r], True),
    ]
    n_r = len(b_rows)
    y_of = {i: n_r - 1 - i for i in range(n_r)}
    b_left, b_width, b_gap, b_bottom, b_height = 4.56, 1.15, 0.18, 0.48, 2.76
    label_left = 3.42

    hdr_b = fig.add_axes(inches_rect(fig, label_left, b_bottom, b_left + 2 * b_width + b_gap - label_left, 3.48 - b_bottom))
    hdr_b.axis("off")
    panel_header(hdr_b, "b", "Paired differences in MRR@20")

    b_axes = []
    for col, reg in enumerate(REGIMES):
        ax_b = fig.add_axes(inches_rect(fig, b_left + col * (b_width + b_gap), b_bottom, b_width, b_height))
        f_rows = []
        for idx, item in enumerate(b_rows):
            if isinstance(item, str):
                continue
            _lbl, edge, face, whisk, _it, getter, has_note = item
            est, lo, hi = getter(reg)
            f_rows.append(ForestRow(y_of[idx], est, lo, hi, edge=edge, face=face, whisker=whisk))
            if has_note:
                share = round(100 * retained[reg])
                ax_b.annotate(
                    f"{share}% retained",
                    xy=(hi, y_of[idx]),
                    xytext=(4, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=TYPE_PT["value"],
                    color=TEXT,
                    annotation_clip=False,
                )
        draw_forest(ax_b, f_rows, xlim=(-0.30, 0.50))
        ax_b.set_ylim(-0.7, n_r - 0.3)
        ax_b.set_yticks([])
        ax_b.spines["left"].set_visible(False)
        ticks = [-0.2, 0.0, 0.2, 0.4]
        ax_b.set_xticks(ticks)
        ax_b.set_xticklabels(["0" if t == 0 else signed(t, 1).lstrip("+") for t in ticks])
        ax_b.grid(axis="x")
        for idx, item in enumerate(b_rows):
            if isinstance(item, str) and idx > 0:
                ax_b.axhline(y_of[idx] + 0.5, color=GREY_LIGHT, linewidth=1.0, zorder=0)
        ax_b.text(0.5, 1.01, REGIME_DISPLAY[reg], transform=ax_b.transAxes, ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=NAVY)
        b_axes.append(ax_b)

    for idx, item in enumerate(b_rows):
        if isinstance(item, str):
            b_axes[0].annotate(
                item,
                xy=(0, y_of[idx]),
                xycoords=("axes fraction", "data"),
                xytext=((label_left - b_left) * 72, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=6.5,
                fontweight="bold",
                color=NAVY,
            )
        else:
            lbl, _edge, _face, _whisk, is_it, *_ = item
            b_axes[0].annotate(
                lbl,
                xy=(0, y_of[idx]),
                xycoords=("axes fraction", "data"),
                xytext=(-7, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=6.0,
                fontstyle="italic" if is_it else "normal",
                color=TEXT,
            )

    centre_b = b_left + b_width + b_gap / 2
    fig.text(centre_b / WIDTH_IN, 0.08 / fig_h, "Paired difference in MRR@20 (95% CI)", ha="center", va="bottom", fontsize=TYPE_PT["axis_label"], color=TEXT)
    return save_nature_pdf(fig, out_dir, "Fig2.pdf", save_png=save_png)


# ==============================================================================
# FIGURE 3: Context-size sweep & matched ULTRA-3g comparison (Fig3.pdf)
# ==============================================================================
ULTRA_KCS = (1, 2, 3, 5, 10, 20, 30, 50, 75, 100, 200, 300, 500, 750, 1000, 2000, 3000, 5000, 7500, 10000)


def make_fig3(db: DataBundle, out_dir: Path, *, save_png: bool = False) -> Path:
    flash_kc = {kc: _load_flash_template(db.flash_kc_tpl[kc], ("PH_1HOPCTX", "NAME_1HOPCTX")) for kc in (5, 20, 100)}
    ultra_kc = {kc: _load_ultra_template(db.ultra_kc_tpl.replace("{kc}", str(kc))) for kc in ULTRA_KCS}
    ultra_full = _load_ultra_template(db.ultra_full_tpl)
    phall_kc5 = _load_flash_template(db.phall_tpl, ("PHALL_1HOPCTX",))

    cohort_qids: dict[str, list[str]] = {}
    for reg in REGIMES:
        all_q = sorted(q for (r, q) in ultra_kc[5] if r == reg)
        keep = [
            q
            for q in all_q
            if all((reg, c, q) in flash_kc[kc] for kc in (5, 20, 100) for c in ("PH_1HOPCTX", "NAME_1HOPCTX"))
            and all((reg, q) in ultra_kc[kc] for kc in ULTRA_KCS)
        ]
        cohort_qids[reg] = keep

    keys_sorted = sorted(
        [("Gemini 3.8 Flash", c, r, kc) for c in ("NAME_1HOPCTX", "PH_1HOPCTX") for r in REGIMES for kc in (5, 20, 100)]
        + [("ULTRA-3g", "PH_1HOPCTX", r, kc) for r in REGIMES for kc in ULTRA_KCS]
    )
    s_summary: dict[tuple[str, str, str, int], tuple[float, float, float]] = {}
    for idx, (model, cond, reg, kc) in enumerate(keys_sorted):
        qids = cohort_qids[reg]
        if model == "ULTRA-3g":
            vec = np.array([ultra_kc[kc][(reg, q)] for q in qids])
        else:
            vec = np.array([flash_kc[kc][(reg, cond, q)] for q in qids])
        rng = np.random.default_rng(2301 + idx)
        reps = rng.choice(vec, size=(10000, vec.size), replace=True).mean(axis=1)
        s_summary[(model, cond, reg, kc)] = (float(vec.mean()), float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975)))

    fig_h = 4.55
    fig = plt.figure(figsize=(WIDTH_IN, fig_h))
    ab_bottom, ab_height = 2.56, 1.44
    axes_ab: list[Axes] = []

    sweep_series = (
        ("ULTRA-3g", "PH_1HOPCTX", "ULTRA", ULTRA_KCS),
        ("Gemini 3.8 Flash", "PH_1HOPCTX", "PH_1HOPCTX", (5, 20, 100)),
        ("Gemini 3.8 Flash", "NAME_1HOPCTX", "NAME_1HOPCTX", (5, 20, 100)),
    )
    for idx, reg in enumerate(REGIMES):
        ax = fig.add_axes(inches_rect(fig, 0.72 + idx * 3.28, ab_bottom, 2.96, ab_height), sharey=axes_ab[0] if axes_ab else None)
        for model, cond, skey, kcs in sweep_series:
            x = np.array(kcs)
            pts = [s_summary[(model, cond, reg, kc)] for kc in kcs]
            y = np.array([p[0] for p in pts])
            lo = np.array([p[1] for p in pts])
            hi = np.array([p[2] for p in pts])
            ax.plot(x, y, **line_kwargs(skey))
            ax.fill_between(x, lo, hi, color=STYLE[skey].line, alpha=0.14, linewidth=0)
        ax.axhline(CHANCE_MRR, label="Chance", **CHANCE_LINE)
        ax.axvline(5, color=GREY_LIGHT, linewidth=1.0, zorder=0)
        ax.text(5 * 1.16, 0.108, "Primary setting", ha="left", va="bottom", fontsize=6.0, color=TEXT)
        ax.set_xscale("log")
        ax.set_xlim(0.7, 14000)
        ax.set_ylim(0.10, 0.65)
        ax.set_xticks([1, 10, 100, 1000, 10000])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_int_house(int(v))))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks(np.arange(0.1, 0.651, 0.1))
        ax.grid(axis="y")
        panel_header(ax, "ab"[idx], f"{REGIME_DISPLAY[reg]} candidates (n = {len(cohort_qids[reg])})")
        axes_ab.append(ax)

    vertical_ylabel(axes_ab[0], "MRR@20")
    axes_ab[1].tick_params(labelleft=False)

    draw_inline_pieces(
        fig,
        (0.72 + 6.96) / 2 / WIDTH_IN,
        (ab_bottom - 0.40) / fig_h,
        [
            ("Context size, ", 7.0, "normal", 0.0),
            ("K", 7.0, "italic", 0.0),
            ("c", 5.5, "normal", -1.5),
            (" (edges per candidate)", 7.0, "normal", 0.0),
        ],
    )

    by_lbl = dict(zip(*reversed(axes_ab[0].get_legend_handles_labels()), strict=True))
    leg_order = ("NAME_CTX", "PH_CTX", "ULTRA-3g", "Chance")
    fig.legend(
        [by_lbl[k] for k in leg_order],
        list(leg_order),
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.995),
        fontsize=TYPE_PT["legend"],
    )

    c_left, c_width, c_gap, c_bottom, c_height = 2.50, 1.98, 0.42, 0.60, 0.96
    hdr_c = fig.add_axes(inches_rect(fig, 0.72, c_bottom, c_left + 2 * c_width + c_gap - 0.72, c_height + 0.25))
    hdr_c.axis("off")
    panel_header(hdr_c, "c", "Difference from ULTRA-3g (bounded, n = 300)")

    ys = (2.0, 1.0, 0.0)
    row_labels = ("ULTRA-3g (full graph)", "Flash PHALL_CTX", "Flash PH_CTX")
    for col, reg in enumerate(REGIMES):
        q300 = sorted(q for (r, q) in ultra_kc[5] if r == reg)
        u_bnd = np.array([ultra_kc[5][(reg, q)] for q in q300])
        u_ful = np.array([ultra_full[(reg, q)] for q in q300])
        f_pa = np.array([phall_kc5[(reg, "PHALL_1HOPCTX", q)] for q in q300])
        f_ph = np.array([flash_kc[5][(reg, "PH_1HOPCTX", q)] for q in q300])

        ax_c = fig.add_axes(inches_rect(fig, c_left + col * (c_width + c_gap), c_bottom, c_width, c_height))
        f_rows = [
            ForestRow(2.0, *_boot_mean(u_ful - u_bnd), edge=ULTRA, face=None, marker="D"),
            ForestRow(1.0, *_boot_mean(f_pa - u_bnd), edge=ORANGE, face="white", marker="o"),
            ForestRow(0.0, *_boot_mean(f_ph - u_bnd), edge=ORANGE, face=None, marker="o"),
        ]
        draw_forest(ax_c, f_rows, xlim=(-0.12, 0.12))
        ax_c.set_ylim(-0.6, 2.75)
        ax_c.set_yticks([])
        ax_c.spines["left"].set_visible(False)
        ticks = [-0.1, -0.05, 0.0, 0.05, 0.1]
        ax_c.set_xticks(ticks)
        ax_c.set_xticklabels(["0" if t == 0 else signed(t, 2).lstrip("+") for t in ticks])
        ax_c.grid(axis="x")
        ax_c.text(0.5, 1.03, REGIME_DISPLAY[reg], transform=ax_c.transAxes, ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=NAVY)
        if col == 0:
            for y, lbl in zip(ys, row_labels, strict=True):
                ax_c.annotate(lbl, xy=(0, y), xycoords=("axes fraction", "data"), xytext=(-8, 0), textcoords="offset points", ha="right", va="center", fontsize=6.5, color=TEXT)

    centre_c = c_left + c_width + c_gap / 2
    fig.text(centre_c / WIDTH_IN, 0.13 / fig_h, "Paired difference in MRR@20 (95% CI); positive is higher than ULTRA-3g", ha="center", va="bottom", fontsize=TYPE_PT["axis_label"], color=TEXT)
    return save_nature_pdf(fig, out_dir, "Fig3.pdf", save_png=save_png)


# ==============================================================================
# FIGURE 4 & SUPPLEMENTARY FIGURE 1: Degree profiles (Fig4.pdf, SuppFig1.pdf)
# ==============================================================================
SERIES_KEYS = ("PH_NOCTX", "PH_1HOPCTX", "NAME_NOCTX", "NAME_1HOPCTX", "ULTRA")


def _rolling_profile(degrees: np.ndarray, values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(degrees, kind="stable")
    sd, sv = degrees[order], values[order]
    wins = sorted(
        {
            (int(np.searchsorted(sd, sd[s], side="left")), int(np.searchsorted(sd, sd[s + window - 1], side="right")))
            for s in range(len(degrees) - window + 1)
        }
    )
    hx = np.array([np.log10(sd[l:r] + 1).mean() for l, r in wins])
    vy = np.array([sv[l:r].mean(axis=0) for l, r in wins])
    return hx, vy


def _build_query_score_rows(db: DataBundle) -> list[dict[str, object]]:
    deg_rel: dict[str, tuple[int, str]] = {}
    with Path(db.cand_tpl.format(seed=42, regime="rand")).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            gold_c = next(c for c in rec["candidates"] if c["is_gold"])
            deg_rel[str(rec["qid"])] = (int(gold_c["train_degree"]), str(rec["relation"]))

    prim = _load_flash_template(db.primary_tpl, CONDS)
    ultra5 = _load_ultra_template(db.ultra_kc_tpl.replace("{kc}", "5"))
    rows: list[dict[str, object]] = []
    for reg in REGIMES:
        for q in sorted(deg_rel):
            deg, rel = deg_rel[q]
            rows.append(
                {
                    "regime": reg,
                    "qid": q,
                    "relation": rel,
                    "gold_train_degree": deg,
                    "PH_NOCTX": prim[(reg, "PH_NOCTX", q)],
                    "PH_1HOPCTX": prim[(reg, "PH_1HOPCTX", q)],
                    "NAME_NOCTX": prim[(reg, "NAME_NOCTX", q)],
                    "NAME_1HOPCTX": prim[(reg, "NAME_1HOPCTX", q)],
                    "ULTRA": ultra5[(reg, q)],
                }
            )
    return rows


def make_fig4(db: DataBundle, out_dir: Path, *, rows: list[dict[str, object]] | None = None, save_png: bool = False) -> Path:
    rows = rows if rows is not None else _build_query_score_rows(db)
    max_deg = max(int(r["gold_train_degree"]) for r in rows)
    axis_max = 3000

    fig4, axes4 = plt.subplots(1, 2, figsize=(WIDTH_IN, 4.15), sharey=True)
    for p_idx, reg in enumerate(REGIMES):
        ax = axes4[p_idx]
        sel = [r for r in rows if r["regime"] == reg]
        degs = np.array([int(r["gold_train_degree"]) for r in sel], dtype=float)
        vals = np.array([[float(r[s]) for s in SERIES_KEYS] for r in sel], dtype=float)
        hx, vy = _rolling_profile(degs, vals, 50)
        step = max(1, len(hx) // 6)
        for s_idx, skey in enumerate(SERIES_KEYS):
            ax.plot(hx, vy[:, s_idx], markevery=(s_idx * step // len(SERIES_KEYS), step), **line_kwargs(skey))
        ax.axhline(CHANCE_MRR, label="Chance", **CHANCE_LINE)
        ax.plot(np.log10(degs + 1), np.full(len(degs), 0.02), "|", color=GREY_MARK, alpha=0.35, markersize=4, markeredgewidth=1.0)
        ax.set(
            xlabel="Gold-tail training degree (count + 1; log scale)",
            ylim=(0, 1),
            xlim=(0, float(np.log10(axis_max + 1)) + 0.1),
        )
        panel_header(ax, "ab"[p_idx], f"{REGIME_DISPLAY[reg]} candidates, n = {len(sel)}")
        ticks = np.arange(0, int(np.ceil(np.log10(axis_max + 1))))
        ax.set_xticks(ticks, [fmt_int_house(10 ** int(t)) for t in ticks])
        ax.grid(axis="y")
        hi_cnt = int((degs > 1000).sum())
        ax.text(
            0.98,
            0.04,
            f"Max degree: {fmt_int_house(max_deg)} (axis cut at {fmt_int_house(axis_max)})\n"
            f"{hi_cnt} queries > {fmt_int_house(1000)}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=TYPE_PT["value"],
            color=TEXT,
        )

    vertical_ylabel(axes4[0], "Running mean MRR@20")
    handles4, labels4 = axes4[0].get_legend_handles_labels()
    fig4.legend(handles4, labels4, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995), fontsize=TYPE_PT["legend"])
    fig4.tight_layout(rect=(0, 0, 1, 1 - 0.46 / 4.15))
    return save_nature_pdf(fig4, out_dir, "Fig4.pdf", save_png=save_png)


def make_suppfig1(db: DataBundle, out_dir: Path, *, rows: list[dict[str, object]] | None = None, save_png: bool = False) -> Path:
    rows = rows if rows is not None else _build_query_score_rows(db)
    axis_max = 3000
    relations = ("Target_Disease", "Biomarker_Disease", "Suppression")
    rel_disp = {
        "Target_Disease": "Target disease",
        "Biomarker_Disease": "Biomarker disease",
        "Suppression": "Suppression",
    }
    figs1, axess1 = plt.subplots(3, 2, figsize=(WIDTH_IN, 7.85), sharex=True, sharey=True)
    for r_idx, rel in enumerate(relations):
        for c_idx, reg in enumerate(REGIMES):
            ax = axess1[r_idx, c_idx]
            sel = [r for r in rows if r["relation"] == rel and r["regime"] == reg]
            degs = np.array([int(r["gold_train_degree"]) for r in sel], dtype=float)
            vals = np.array([[float(r[s]) for s in SERIES_KEYS] for r in sel], dtype=float)
            hx, vy = _rolling_profile(degs, vals, 20)
            step = max(1, len(hx) // 4)
            for s_idx, skey in enumerate(SERIES_KEYS):
                ax.plot(hx, vy[:, s_idx], markevery=(s_idx * step // len(SERIES_KEYS), step), **line_kwargs(skey))
            ax.axhline(CHANCE_MRR, label="Chance", **CHANCE_LINE)
            ax.plot(np.log10(degs + 1), np.full(len(degs), 0.02), "|", color=GREY_MARK, alpha=0.35, markersize=4, markeredgewidth=1.0)
            ax.set(ylim=(0, 1), xlim=(0, float(np.log10(axis_max + 1)) + 0.1))
            let = "abcdef"[r_idx * 2 + c_idx]
            panel_header(ax, let, f"{rel_disp[rel]}, {REGIME_DISPLAY[reg]} candidates, n = {len(sel)}")
            ax.grid(axis="y")
            if r_idx == 2:
                ax.set_xlabel("Gold-tail training degree (count + 1; log scale)")
            if c_idx == 0:
                vertical_ylabel(ax, "Running mean MRR@20")

    ticks = np.arange(0, int(np.ceil(np.log10(axis_max + 1))))
    for ax in axess1.flat:
        ax.set_xticks(ticks, [fmt_int_house(10 ** int(t)) for t in ticks])
    hs1, ls1 = axess1[0, 0].get_legend_handles_labels()
    figs1.legend(hs1, ls1, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.996), fontsize=TYPE_PT["legend"])
    figs1.tight_layout(rect=(0, 0, 1, 1 - 0.46 / 7.85))
    return save_nature_pdf(figs1, out_dir, "SuppFig1.pdf", save_png=save_png)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zenodo-dir", type=Path, default=None, help="Path to unpacked Zenodo derived-data archive")
    ap.add_argument("--revision-root", type=Path, default=None, help="Path to local revision_v2 directory")
    ap.add_argument("--output-dir", type=Path, required=True, help="Directory where PDFs will be written")
    ap.add_argument("--figures", default="1,2,3,4,S1", help="Comma-separated subset of 1,2,3,4,S1 (default: all)")
    ap.add_argument("--font-mode", choices=("arial", "helvetica"), default="arial")
    ap.add_argument("--ttf-dir", dest="font_dir", type=Path, default=None, help="Optional directory containing TrueType Arial font files")
    ap.add_argument("--helvetica-otf-dir", type=Path, default=None, help="Directory of Helvetica LT Pro OTF faces (helvetica mode only)")
    ap.add_argument("--png", action="store_true", help="Also export 300-DPI PNG previews")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    wanted = {tok.strip().upper() for tok in args.figures.split(",") if tok.strip()}
    needs_data = bool(wanted - {"1"})
    if needs_data and args.zenodo_dir is None and args.revision_root is None:
        raise SystemExit("Provide --zenodo-dir or --revision-root when rendering data figures (2, 3, 4, S1).")

    fam = configure_nature_style(
        font_mode=args.font_mode,
        font_dir=args.font_dir,
        helvetica_otf_dir=args.helvetica_otf_dir,
    )
    print(f"Configured font family: {fam!r} (mode={args.font_mode})")
    db = DataBundle(zenodo_dir=args.zenodo_dir, revision_root=args.revision_root)

    rendered: list[Path] = []
    if "1" in wanted:
        rendered.append(make_fig1(args.output_dir, save_png=args.png))
    if "2" in wanted:
        configure_nature_style(font_mode=args.font_mode, font_dir=args.font_dir, helvetica_otf_dir=args.helvetica_otf_dir)
        rendered.append(make_fig2(db, args.output_dir, save_png=args.png))
    if "3" in wanted:
        configure_nature_style(font_mode=args.font_mode, font_dir=args.font_dir, helvetica_otf_dir=args.helvetica_otf_dir)
        rendered.append(make_fig3(db, args.output_dir, save_png=args.png))
    q_rows = _build_query_score_rows(db) if ({"4", "S1"} & wanted) else None
    if "4" in wanted:
        configure_nature_style(font_mode=args.font_mode, font_dir=args.font_dir, helvetica_otf_dir=args.helvetica_otf_dir)
        rendered.append(make_fig4(db, args.output_dir, rows=q_rows, save_png=args.png))
    if "S1" in wanted:
        configure_nature_style(font_mode=args.font_mode, font_dir=args.font_dir, helvetica_otf_dir=args.helvetica_otf_dir)
        rendered.append(make_suppfig1(db, args.output_dir, rows=q_rows, save_png=args.png))

    for p in rendered:
        print(f"Rendered: {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
