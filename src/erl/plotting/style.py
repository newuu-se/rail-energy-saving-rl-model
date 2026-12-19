"""The house style of every chart: colours, sizes, formatters, saving.

Every image holds ONE chart, saved as PNG and PDF under results/<trip>/plots/.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from erl.config.paths import plots_dir
from erl.route.trips import TRIP_NAMES  # noqa: F401 — re-exported for the charts

# One main colour for the policy, grey for context, red only for the deadline.
BLUE = "#2a78d6"
GREY = "#8a8984"
RED = "#d1453b"
INK = "#1b1b19"
MUTED = "#5f5e5a"  # secondary text in the comparison table
FIGSIZE = (7.0, 3.2)
# Charts with every ERL copy: one colour per action space (the number of discrete
# actions, or "continuous"), the same in every chart; others get the next free one.
RUN_COLORS = {7: "#2a78d6", 19: "#eb6834", 87: "#1baf7a", "continuous": "#6250d6"}
SPARE_COLORS = ["#eda100", "#e87ba4"]

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        # Arial first: the macOS Helvetica lacks the → used in the trip names
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e4e3df",
        "grid.linewidth": 0.6,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 1.6,
    }
)

thousands = FuncFormatter(lambda v, _pos: f"{v:,.0f}")


def save(fig, name: str, trip: str) -> str:
    """Write results/<trip>/plots/<name>.png and .pdf."""
    outdir = str(plots_dir(trip))
    os.makedirs(outdir, exist_ok=True)
    png = os.path.join(outdir, f"{name}.png")
    fig.savefig(png)
    fig.savefig(os.path.join(outdir, f"{name}.pdf"))
    plt.close(fig)
    return png


def new_chart(title: str, xlabel: str, ylabel: str):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.set_title(title, pad=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return fig, ax


def hours_minutes(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60:02d} min"


def hr_min(seconds: float) -> str:
    """Trip time for axes and legends: '3hr', '2hr 30mins', '2hr 1min'."""
    h, m = divmod(round(seconds / 60), 60)
    if m == 0:
        return f"{h}hr"
    return f"{h}hr {m}min{'' if m == 1 else 's'}"


def h_min(seconds: float) -> str:
    """Trip time for the table: '1 h 35 min', '9 min'."""
    h, m = divmod(round(seconds / 60), 60)
    return f"{h} h {m} min" if h else f"{m} min"


def target_text(frac: float) -> str:
    """A target given as a fraction of the limit, for labels: 'coast', '70%', '72.5%'."""
    return "coast" if frac == 0 else f"{round(100 * frac, 1):g}%"


def assign_colors(runs: list) -> None:
    """Give each run (a dict with n_actions, None for the continuous copy, and
    action_space) the colour of its action space."""
    spare = iter(SPARE_COLORS)
    for r in runs:
        key = r.get("n_actions") or r.get("action_space")
        r["color"] = RUN_COLORS.get(key) or next(spare, GREY)
