import matplotlib.pyplot as plt
from cycler import cycler
from pathlib import Path
from matplotlib import font_manager as fm
import matplotlib as mpl
import numpy as np
from matplotlib.transforms import Bbox

SINGLE_COLUMN_WIDTH = 3.60
DOUBLE_COLUMN_WIDTH = 5.30
FIGURE_HEIGHT = 2.20
ENERGY_CMAP = "turbo"

ENERGY_MAX = 8.332745259195112
COLORBAR_WIDTH = 0.08

# figure style configuration
DPI = 300
FORMATS = ("pdf", "png")
PAD_INCHES = 0.01

# Constrained layout paddings (as in save_figure)
W_PAD = 0.08
H_PAD = 0.04


def new_figure(height=FIGURE_HEIGHT, width=DOUBLE_COLUMN_WIDTH):
    """Figure with the report's width, constrained layout and paddings."""
    setup_plotting()
    fig = plt.figure(figsize=(width, height), layout="constrained")
    fig.get_layout_engine().set(w_pad=W_PAD, h_pad=H_PAD)
    return fig


def add_panel_headings(fig, titles):
    """Align panel headings to group margins using the Figure 3 convention."""
    headings = [fig.suptitle(titles[0], x=0.01, ha="left", fontsize=8, fontweight="bold")]
    for index, title in enumerate(titles[1:], start=1):
        headings.append(fig.text(0.01 + index / len(titles), 0.98, title, ha="left", va="top", fontsize=8, fontweight="bold", in_layout=False))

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


def add_energy_colorbar(fig, mappable, axes, label=None, extend="neither", ticks=None):
    """Align a fixed-width colorbar, including arrow tips, with all associated plot rows."""
    label = r"Energy / $k_BT$" if label is None else label
    parents = np.atleast_1d(axes).ravel().tolist()
    bar = fig.colorbar(mappable, ax=axes, label=label, pad=0.025, fraction=0.04, extend=extend, extendfrac=0.05)
    if label == r"Energy / $k_BT$":
        ticks = [tick for tick in ([0, 2, 4, 6, 8] if ticks is None else ticks) if mappable.get_clim()[0] <= tick <= mappable.get_clim()[1]]
        bar.set_ticks(ticks, labels=[f"{tick:g}" for tick in ticks])

    def locate(ax, renderer):
        allocated = ax.get_position(original=True)
        plots = Bbox.union([parent.get_position() for parent in parents])
        lower = 0.05 if bar.extend in ["min", "both"] else 0
        upper = 0.05 if bar.extend in ["max", "both"] else 0
        body_height = plots.height / (1 + lower + upper)
        ax.set_box_aspect(None)
        return Bbox.from_bounds(allocated.x0, plots.y0 + lower * body_height, COLORBAR_WIDTH * fig.dpi / fig.bbox.width, body_height)

    bar.ax.set_axes_locator(locate)
    return bar


def import_scientific_palette():
    # Default color palette.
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
    # Recursively find all .ttf files under the project's fonts directory
    if font_dir.exists():
        ttf_files = sorted(font_dir.rglob("*.ttf"))

        # Register them with Matplotlib's font manager
        for f in ttf_files:
            try:
                fm.fontManager.addfont(str(f))
            except Exception as e:
                print(f"[warn] could not add {f}: {e}")


def setup_plotting_style():
    mpl.rcParams.update(
        {
            "figure.figsize": (SINGLE_COLUMN_WIDTH, 2.4),
            "font.size": 7,  # base size
            "axes.labelsize": 7,
            "axes.titlesize": 8,
            "legend.fontsize": 6,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica"],
            "lines.linewidth": 1,
            "lines.markersize": 3,
            "axes.linewidth": 0.5,  # thinner black borders around the plot
            "xtick.major.width": 0.4,  # thinner xtick lineticks
            "ytick.major.width": 0.4,  # thinner ytick lineticks
            "xtick.minor.width": 0.3,  # thinner minor xtick lineticks
            "ytick.minor.width": 0.3,  # thinner minor ytick lineticks
            "axes.labelpad": 1,  # set x and y axis labelpad to 0
            "xtick.major.pad": 1,
            "xtick.minor.pad": 1,
            "ytick.major.pad": 1,
            "ytick.minor.pad": 1,
            "patch.linewidth": 0.3,  # default edge linewidth for scatter, bar, etc
            "axes.titlepad": 3,  # reduce the distance from the title to the plot
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def setup_plotting():
    register_fonts()
    import_scientific_palette()
    setup_plotting_style()


def save(fig, path):
    """Save as PDF and PNG with the report settings and close the figure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()   # resolve constrained layout, colorbar locators and heading alignment
    for suffix in FORMATS:
        fig.savefig(path.with_suffix("." + suffix), dpi=DPI, bbox_inches="tight", pad_inches=PAD_INCHES)
    plt.close(fig)
    print(f"Saved {path.with_suffix('.pdf')}")
