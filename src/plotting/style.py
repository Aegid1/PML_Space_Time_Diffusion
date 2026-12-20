"""Shared report figure style, typography, colorbars, panel rows, and export helpers."""
from pathlib import Path

from cycler import cycler
import matplotlib as mpl
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox
import numpy as np

SINGLE_COLUMN_WIDTH = 3.60
DOUBLE_COLUMN_WIDTH = 5.30
FIGURE_HEIGHT = 2.20
ENERGY_CMAP = "turbo"

ENERGY_MAX = 8.332745259195112
COLORBAR_WIDTH = 0.08
ENERGY_LABEL = r"Energy / $k_BT$"
ENERGY_TICKS = [0, 2, 4, 6, 8]

# Figure export configuration
DPI = 300
FORMATS = ("pdf", "png")

# Fixed square-panel row geometry (matches Milestone 1 panel height and outer margins)
BOX_HEIGHT = 1.2532726692
ROW_HEIGHT = 1.84
BOX_BOTTOM = 0.26
ROW_LEFT, ROW_RIGHT = 0.4413888889, 5.22
ROW_PADDING = 0.04


def add_panel_headings(fig, titles):
    """Align panel headings to group margins using the Figure 3 convention."""
    headings = [fig.suptitle(titles[0], x=0.01, ha="left", fontsize=8, fontweight="bold")]
    for index, title in enumerate(titles[1:], start=1):
        headings.append(
            fig.text(
                0.01 + index / len(titles),
                0.98,
                title,
                ha="left",
                va="top",
                fontsize=8,
                fontweight="bold",
                in_layout=False,
            )
        )

    def align_headings(event):
        for heading in headings[1:]:
            heading.set_y(headings[0].get_position()[1])

    fig.canvas.mpl_connect("draw_event", align_headings)
    fig._panel_heading_artists = headings
    return headings


def relative_free_energy(density, reference=None):
    """Return dimensionless -log(p/p_star), masking unsampled bins."""
    density = np.asarray(density, dtype=float)
    reference = float(density.max()) if reference is None else float(reference)
    return -np.ma.log(np.ma.masked_less_equal(density, 0) / reference)


def add_colorbar_box(fig, mappable, bounds, label, *, extend="neither", ticks=None, labelpad=1.0):
    """Attach a formatted colorbar inside explicit figure-fraction bounds."""
    cax = fig.add_axes(bounds)
    if isinstance(ticks, MaxNLocator):
        lower, upper = mappable.get_clim()
        ticks = [value for value in ticks.tick_values(lower, upper) if lower <= value <= upper]
    bar = fig.colorbar(mappable, cax=cax, extend=extend, ticks=ticks, format="%g", extendfrac=0.05)
    cax.tick_params(length=2, pad=1)
    bar.set_label(label, labelpad=labelpad)


def align_outer_xticklabels(ax):
    """Align outermost x-axis tick labels flush with the axes spines."""
    xticklabels = ax.get_xticklabels()
    xticklabels[0].set_horizontalalignment("left")
    xticklabels[-1].set_horizontalalignment("right")


def create_panels(titles, heading=None, *, with_colorbar=False):
    """Create a standardized 3-panel row with square axes and optional right-edge colorbar space."""
    setup_plotting()
    if with_colorbar:
        x_positions = np.linspace(ROW_LEFT, 3.55, len(titles))
    else:
        gutter = (ROW_RIGHT - ROW_LEFT - len(titles) * BOX_HEIGHT) / max(1, len(titles) - 1)
        x_positions = [ROW_LEFT + i * (BOX_HEIGHT + gutter) for i in range(len(titles))]
    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, ROW_HEIGHT))
    if heading:
        fig.text(0.01, (ROW_HEIGHT - 0.03) / ROW_HEIGHT, heading, ha="left", va="top", fontsize=8, fontweight="bold")
    axes = []
    for left, title in zip(x_positions, titles):
        bounds = [
            left / DOUBLE_COLUMN_WIDTH,
            BOX_BOTTOM / ROW_HEIGHT,
            BOX_HEIGHT / DOUBLE_COLUMN_WIDTH,
            BOX_HEIGHT / ROW_HEIGHT,
        ]
        ax = fig.add_axes(bounds)
        ax.set_title(title, fontsize=7.5, pad=2.5)
        axes.append(ax)
    return fig, axes


def create_colorbar(fig, mappable, ax, label, *, extend="neither", ticks=None):
    """Attach a colorbar immediately to the right of ``ax``."""
    pos = ax.get_position(original=True)
    right = pos.x1 + 0.065 / DOUBLE_COLUMN_WIDTH
    bounds = [right, pos.y0, COLORBAR_WIDTH / DOUBLE_COLUMN_WIDTH, pos.height]
    add_colorbar_box(fig, mappable, bounds, label, extend=extend, ticks=ticks, labelpad=1.5)


def save_cropped_figure(fig, path):
    """Crop vertically to the tight bounding box without rescaling the fixed figure width."""
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    if bounds.x0 < -0.01 or bounds.x1 > DOUBLE_COLUMN_WIDTH + 0.01:
        raise ValueError(f"{path} has labels outside the standard figure width")
    bbox = Bbox.from_extents(0, bounds.y0 - ROW_PADDING, DOUBLE_COLUMN_WIDTH, bounds.y1 + ROW_PADDING)
    fig.savefig(path, bbox_inches=bbox, pad_inches=0)
    plt.close(fig)


def add_energy_colorbar(fig, mappable, axes, label=None, extend="neither", ticks=None):
    """Align a fixed-width colorbar, including arrow tips, with all associated plot rows."""
    label = ENERGY_LABEL if label is None else label
    parents = np.atleast_1d(axes).ravel().tolist()
    bar = fig.colorbar(mappable, ax=axes, label=label, pad=0.025, fraction=0.04, extend=extend, extendfrac=0.05)
    if label == ENERGY_LABEL:
        ticks = [
            tick
            for tick in (ENERGY_TICKS if ticks is None else ticks)
            if mappable.get_clim()[0] <= tick <= mappable.get_clim()[1]
        ]
        bar.set_ticks(ticks, labels=[f"{tick:g}" for tick in ticks])

    def locate(ax, renderer):
        allocated = ax.get_position(original=True)
        plots = Bbox.union([parent.get_position() for parent in parents])
        lower = 0.05 if bar.extend in ["min", "both"] else 0
        upper = 0.05 if bar.extend in ["max", "both"] else 0
        body_height = plots.height / (1 + lower + upper)
        ax.set_box_aspect(None)
        return Bbox.from_bounds(
            allocated.x0,
            plots.y0 + lower * body_height,
            COLORBAR_WIDTH * fig.dpi / fig.bbox.width,
            body_height,
        )

    bar.ax.set_axes_locator(locate)
    return bar


def import_scientific_palette():
    scientific_palette = [
        "#926DFF",  # Purple (Intense)
        "#C3B0FA",  # Purple (Soft)
        "#EF7175",  # Red (Intense)
        "#F7B8BA",  # Red (Soft)
        "#2876F4",  # Blue (Intense)
        "#8EB5F4",  # Blue (Soft)
        "#24DBFF",  # Cyan (Intense)
        "#91EDFF",  # Cyan (Soft)
        "#FDEABE",  # Yellow (Soft)
        "#787878",  # Grey (Soft)
    ]
    plt.rc("axes", prop_cycle=(cycler(color=scientific_palette)))
    return scientific_palette


def register_fonts(font_dir=Path(__file__).resolve().parent / "fonts"):
    if font_dir.exists():
        for font_file in sorted(font_dir.rglob("*.ttf")):
            try:
                fm.fontManager.addfont(str(font_file))
            except Exception as exc:
                print(f"[warn] could not add {font_file}: {exc}")


def setup_plotting_style():
    mpl.rcParams.update(
        {
            "figure.figsize": (SINGLE_COLUMN_WIDTH, 2.4),
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 8,
            "legend.fontsize": 6,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica"],
            "lines.linewidth": 1,
            "lines.markersize": 3,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.4,
            "ytick.major.width": 0.4,
            "xtick.minor.width": 0.3,
            "ytick.minor.width": 0.3,
            "axes.labelpad": 1,
            "xtick.major.pad": 1,
            "xtick.minor.pad": 1,
            "ytick.major.pad": 1,
            "ytick.minor.pad": 1,
            "patch.linewidth": 0.3,
            "axes.titlepad": 3,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def setup_plotting():
    register_fonts()
    import_scientific_palette()
    setup_plotting_style()
