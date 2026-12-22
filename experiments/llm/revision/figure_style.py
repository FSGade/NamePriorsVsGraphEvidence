"""Shared style tokens and layout helpers for figure scripts.

Configures Arial (when available) or Liberation Sans / DejaVu Sans, colour-blind-safe
palette tokens, forest-plot markers, and panel headers. No randomness is used.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.text import Text
from matplotlib.transforms import offset_copy

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

FONT_ROOT = Path("fonts")
WIDTH_MM = 180
WIDTH_IN = WIDTH_MM / 25.4

# Colour tokens (spec section 1).
NAVY = "#00008F"  # titles, panel letters, annotations, name-effect rows
ORANGE = "#E56C1A"  # names masked, context
ORANGE_LIGHT = "#FFB96F"  # names masked, no context
BLUE = "#0878CF"  # names visible, context
BLUE_LIGHT = "#92CDFF"  # names visible, no context; named-neighbour nodes
ULTRA = "#000000"
GREY_MARK = "#808080"  # placeholder nodes, chance line, rugs (never text)
GREY_LIGHT = "#D9D9D9"  # masked-neighbour nodes, placeholder cells, gridlines
GREY_DARK = "#404040"  # hard negatives; all running text
TEXT = GREY_DARK
GOLD = "#E6A700"
GOLD_HIGHLIGHT = "#FFEDC5"
# Box fills: the spec's 25% / 50% tints of orange_light / blue_light, which are the
# brand's Coral and Nordic Blue 25/50% tints (VI p.39).
ORANGE_25, ORANGE_50 = "#FFEEDB", "#FFDCB7"
BLUE_25, BLUE_50 = "#E4F3FF", "#C9E6FF"
AXIS_GREY = "#BFBFBF"

# Type scale in points (spec section 1). ``minimum`` is the brand figure floor.
TYPE_PT = {
    "panel_letter": 10,
    "panel_title": 9,
    "axis_label": 8,
    "legend": 8,
    "tick": 7,
    "value": 7,
    "minimum": 7,
}

LINE_WIDTH = 1.4
CHANCE_LINE = {
    "color": GREY_MARK,
    "linestyle": (0, (1, 1.5)),
    "linewidth": 0.8,
    "dash_capstyle": "butt",
}
# Uniform-random MRR for 20 candidates, H_20 / 20 (about 0.180).
CHANCE_MRR = float(np.mean(1 / np.arange(1, 21)))


@dataclass(frozen=True)
class SeriesStyle:
    """Visual encoding of one condition (spec section 2, rules 1-2).

    Hue is name access; strength is context. No-context marks use the light
    colour with a dashed line and a saturated marker edge.
    """

    label: str
    line: str
    edge: str
    face: str
    linestyle: object
    marker: str


_DASHED = "--"  # matplotlib's default dashes at 1.4 pt equal the spec's 5.18/2.24
STYLE = {
    "PH_NOCTX": SeriesStyle(
        "Masked, no context", ORANGE_LIGHT, ORANGE, ORANGE_LIGHT, _DASHED, "o"
    ),
    "PH_1HOPCTX": SeriesStyle("Masked, context", ORANGE, ORANGE, ORANGE, "-", "o"),
    "NAME_NOCTX": SeriesStyle(
        "Names, no context", BLUE_LIGHT, BLUE, BLUE_LIGHT, _DASHED, "o"
    ),
    "NAME_1HOPCTX": SeriesStyle("Names, context", BLUE, BLUE, BLUE, "-", "o"),
    "ULTRA": SeriesStyle("ULTRA-3g", ULTRA, ULTRA, ULTRA, "-", "D"),
}
# Fully masked control (PHALL_CTX): open marker, orange edge (rule 3).
CONTROL_STYLE = SeriesStyle(
    "Masked, neighbours masked", ORANGE, ORANGE, "white", "-", "o"
)

REGIME_DISPLAY = {"rand": "RAND", "mixed": "HARD"}


def line_kwargs(
    key: str, *, markersize: float = 3.2, linewidth: float = LINE_WIDTH
) -> dict[str, object]:
    """Return ``Axes.plot`` keywords for one condition."""
    style = STYLE[key]
    return {
        "color": style.line,
        "linestyle": style.linestyle,
        "marker": style.marker,
        "markersize": markersize,
        "markerfacecolor": style.face,
        "markeredgecolor": style.edge,
        "markeredgewidth": 0.8,
        "linewidth": linewidth,
        "label": style.label,
        "dash_capstyle": "butt",
        "solid_capstyle": "butt",
    }


def configure_style() -> None:
    """Configure sans-serif font family and Matplotlib rcParams."""
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = "Arial" if "Arial" in available else ("Liberation Sans" if "Liberation Sans" in available else "DejaVu Sans")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [family, "Liberation Sans", "DejaVu Sans"],
            "font.size": TYPE_PT["axis_label"],
            "text.color": TEXT,
            "axes.labelsize": TYPE_PT["axis_label"],
            "axes.labelcolor": TEXT,
            "axes.titlesize": TYPE_PT["panel_title"],
            "axes.titlecolor": NAVY,
            "axes.titleweight": "regular",
            "axes.titlelocation": "left",
            "axes.edgecolor": AXIS_GREY,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.color": GREY_LIGHT,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "xtick.labelsize": TYPE_PT["tick"],
            "ytick.labelsize": TYPE_PT["tick"],
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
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
            "mathtext.rm": family,
            "mathtext.it": f"{family}:italic",
            "mathtext.bf": f"{family}:bold",
            "mathtext.cal": family,
            "mathtext.sf": family,
            "mathtext.tt": family,
            "mathtext.fallback": None,
        }
    )


def signed(value: float, decimals: int = 3) -> str:
    """Format a difference with an explicit sign and a Unicode minus."""
    return f"{value:+.{decimals}f}".replace("-", "\u2212")


def level(value: float, decimals: int = 3) -> str:
    """Format an unsigned level with a decimal point."""
    return f"{value:.{decimals}f}"


def vertical_ylabel(ax: Axes, text: str) -> None:
    """Set a y-axis label rotated 90 degrees, reading bottom to top.

    """
    ax.set_ylabel(text, rotation=90, labelpad=4)


PANEL_TITLE_GID = "panel_title"


def panel_header(ax: Axes, letter: str, title: str, *, note: str | None = None) -> None:
    """Draw a bold navy panel letter and a descriptive title above ``ax``.

    ``note`` adds a 7 pt line directly under the title text, still above the axes.
    """
    figure = ax.figure
    base = ax.transAxes
    ax.text(
        0,
        1.0,
        letter,
        transform=offset_copy(base, fig=figure, x=0, y=5, units="points"),
        ha="left",
        va="bottom",
        fontsize=TYPE_PT["panel_letter"],
        fontweight="bold",
        color=NAVY,
    )
    title_text = ax.text(
        0,
        1.0,
        title,
        transform=offset_copy(base, fig=figure, x=12, y=5, units="points"),
        ha="left",
        va="bottom",
        fontsize=TYPE_PT["panel_title"],
        color=NAVY,
    )
    title_text.set_gid(PANEL_TITLE_GID)  # lets audit_figure check the title fits
    if note:
        ax.text(
            0,
            1.0,
            note,
            transform=offset_copy(base, fig=figure, x=12, y=-1, units="points"),
            ha="left",
            va="top",
            fontsize=TYPE_PT["value"],
            color=TEXT,
        )


def inches_rect(
    figure: Figure, left: float, bottom: float, width: float, height: float
) -> tuple[float, float, float, float]:
    """Convert an axes rectangle in inches to figure fractions."""
    fig_w, fig_h = figure.get_size_inches()
    return (left / fig_w, bottom / fig_h, width / fig_w, height / fig_h)


@dataclass(frozen=True)
class ForestRow:
    """One row of a forest plot (estimate with a 95% interval)."""

    y: float
    est: float
    lo: float
    hi: float
    edge: str
    face: str | None = None  # None = filled with ``edge``; "white" = open control
    whisker: str | None = None  # None = ``edge``
    marker: str = "o"


# Forest plots: the intervals are often only a few points wide, so the dot must not
# hide them. A marker is at most FOREST_MARKER_PT across (fill plus edge), and each
# whisker ends in a cap that stands taller than the dot.
# Spec: dot at most 3.5 pt, whisker 1.4 pt, 2 pt end caps. A cap is read as 2 pt
# long on each side of the whisker (4 pt tall); the spec does not say whether 2 pt
# is the half or the whole length.
FOREST_MARKER_PT = 3.0
FOREST_OPEN_MARKER_PT = 4.0  # open (white) markers need room for the ring
FOREST_CAP_PT = 4.0
FOREST_WHISKER_PT = 1.4
FOREST_LABEL_PAD_PT = 1.2
SUBSCRIPT_MIN_PT = 6.5


def forest_marker_style(marker: str, *, open_marker: bool) -> tuple[float, float]:
    """Return ``(markersize, markeredgewidth)`` for a marker of the forest size.

    Filled markers are ``FOREST_MARKER_PT`` across, open ones
    ``FOREST_OPEN_MARKER_PT``. matplotlib draws the edge centred on the outline,
    so the marker spans ``markersize + markeredgewidth``; a diamond spans
    ``markersize * sqrt(2)`` along its diagonal.
    """
    edge = 1.0 if open_marker else 0.6
    across = (FOREST_OPEN_MARKER_PT if open_marker else FOREST_MARKER_PT) - edge
    return (across / np.sqrt(2) if marker == "D" else across), edge


def draw_forest(
    ax: Axes,
    rows: Sequence[ForestRow],
    *,
    xlim: tuple[float, float],
) -> None:
    """Draw interval rows: small dot, capped whisker, value above on white."""
    ax.axvline(0, color=TEXT, linewidth=0.8, zorder=1)
    for row in rows:
        whisker = row.whisker or row.edge
        ax.plot(
            [row.lo, row.hi],
            [row.y, row.y],
            color=whisker,
            linewidth=FOREST_WHISKER_PT,
            solid_capstyle="butt",
            zorder=2,
        )
        ax.plot(
            [row.lo, row.hi],
            [row.y, row.y],
            marker="|",
            markersize=FOREST_CAP_PT,
            markeredgewidth=FOREST_WHISKER_PT,
            color=whisker,
            linestyle="none",
            zorder=2,
        )
        open_marker = row.face == "white"
        size, edge = forest_marker_style(row.marker, open_marker=open_marker)
        ax.plot(
            [row.est],
            [row.y],
            marker=row.marker,
            markersize=size,
            markerfacecolor=row.edge if row.face is None else row.face,
            markeredgecolor=row.edge,
            markeredgewidth=edge,
            linestyle="none",
            zorder=3,
        )
        ax.annotate(
            signed(row.est),
            xy=(row.est, row.y),
            xytext=(0, FOREST_CAP_PT / 2 + 2.5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=TYPE_PT["value"],
            color=TEXT,
            annotation_clip=False,
            zorder=5,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "pad": FOREST_LABEL_PAD_PT,
            },
        )
    ax.set_xlim(*xlim)


def label_with_subscript(
    figure: Figure,
    x: float,
    y: float,
    parts: Sequence[tuple[str, float]],
    *,
    color: str = TEXT,
) -> None:
    """Draw one centred line made of pieces, each with its own font size.

    ``x`` and ``y`` are figure fractions. matplotlib draws a mathtext subscript at
    70% of the text size, so a subscript of at least ``SUBSCRIPT_MIN_PT`` needs the
    piece that contains it set larger than the surrounding text: pass it as its
    own part. Pieces are laid out left to right on a shared baseline.
    """
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    fig_w = figure.get_size_inches()[0] * figure.dpi
    probes = []
    for text, size in parts:
        probe = figure.text(0, 0, text, fontsize=size)
        probes.append(probe.get_window_extent(renderer).width / fig_w)
        probe.remove()
    cursor = x - sum(probes) / 2
    for (text, size), width in zip(parts, probes, strict=True):
        figure.text(
            cursor, y, text, ha="left", va="baseline", fontsize=size, color=color
        )
        cursor += width


def forest_report(ax: Axes, rows: Sequence[ForestRow]) -> list[dict[str, float]]:
    """Measure, in points, how far each whisker extends beyond its marker.

    Also reports value labels whose white box lies over the zero line, which is
    intended (the box hides the line behind the number). Call after the axes
    limits and figure size are final.
    """
    figure = ax.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    scale = 72 / figure.dpi  # pixels to points
    to_px = ax.transData.transform
    out = []
    for row in rows:
        marker_pt = FOREST_OPEN_MARKER_PT if row.face == "white" else FOREST_MARKER_PT
        left = (to_px((row.est, row.y))[0] - to_px((row.lo, row.y))[0]) * scale
        right = (to_px((row.hi, row.y))[0] - to_px((row.est, row.y))[0]) * scale
        out.append(
            {
                "est": row.est,
                "left_overhang_pt": left - marker_pt / 2,
                "right_overhang_pt": right - marker_pt / 2,
            }
        )
    zero_px = to_px((0, rows[0].y))[0]
    for text in ax.texts:
        if text.get_text().lstrip("+\u2212").replace(".", "").isdigit():
            box = text.get_bbox_patch().get_window_extent(renderer)
            if box.x0 < zero_px < box.x1:
                out.append({"label": text.get_text(), "label_over_zero_line": 1.0})
    return out


def _drawn_texts(figure: Figure) -> list[Text]:
    """Collect visible text objects, skipping tick labels outside the view."""
    skipped: set[Text] = set()
    texts: list[Text] = []
    for ax in figure.axes:
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks():
                inside = low - 1e-9 <= tick.get_loc() <= high + 1e-9
                for label in (tick.label1, tick.label2):
                    skipped.add(label)
                    # Axes switched off draw no tick labels.
                    if (
                        ax.axison
                        and inside
                        and label.get_visible()
                        and label.get_text().strip()
                    ):
                        texts.append(label)
    texts.extend(
        text
        for text in figure.findobj(Text)
        if text not in skipped and text.get_visible() and text.get_text().strip()
    )
    return texts


def audit_figure(figure: Figure, name: str) -> list[str]:
    """Return problems found in a laid-out figure.

    Checks that no text is below the brand size floor, that no two text boxes
    overlap, that panel titles end before the right edge of their axes, and that
    no text falls outside the figure canvas. It cannot see overlaps between text
    and data marks, so it does not replace looking at the figure.
    """
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    texts = _drawn_texts(figure)
    problems: list[str] = []
    boxes = []
    canvas = figure.bbox
    for text in texts:
        size = text.get_fontsize()
        if size < TYPE_PT["minimum"] - 1e-6:
            problems.append(f"{name}: {size:g} pt text {text.get_text()!r}")
        box = text.get_window_extent(renderer)
        if box.width > 0 and box.height > 0:
            boxes.append((text, box.padded(-1.0)))
            if (
                box.x0 < canvas.x0 - 0.5
                or box.x1 > canvas.x1 + 0.5
                or box.y0 < canvas.y0 - 0.5
                or box.y1 > canvas.y1 + 0.5
            ):
                problems.append(f"{name}: text outside figure {text.get_text()!r}")
    for ax in figure.axes:
        right = ax.get_window_extent(renderer).x1
        for text in ax.texts:
            if text.get_gid() == PANEL_TITLE_GID:
                overflow = (text.get_window_extent(renderer).x1 - right) * 72 / figure.dpi
                if overflow > 0.5:
                    problems.append(
                        f"{name}: title runs {overflow:.1f} pt past its axes: "
                        f"{text.get_text()!r}"
                    )
    for i, (first, box_a) in enumerate(boxes):
        for second, box_b in boxes[i + 1 :]:
            if box_a.overlaps(box_b):
                problems.append(
                    f"{name}: text overlap {first.get_text()!r} / {second.get_text()!r}"
                )
    return problems


def save_figure(
    figure: Figure, base: Path, *, tight: bool = False, audit: bool = True
) -> list[str]:
    """Write ``base``.pdf and ``base``.png (300 dpi), auditing the layout first."""
    problems = audit_figure(figure, base.name) if audit else []
    options = {"bbox_inches": "tight"} if tight else {}
    figure.savefig(base.with_suffix(".pdf"), **options)
    figure.savefig(base.with_suffix(".png"), dpi=300, **options)
    plt.close(figure)
    for problem in problems:
        print(f"AUDIT {problem}", file=sys.stderr)
    return problems
