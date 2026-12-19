"""The comparison table of every ERL copy (forward trip), as PNG, PDF and CSV in the
comparison/ folder beside the ERL copies, rewritten on every plots run."""

import csv
import os
import time

import matplotlib.pyplot as plt

from erl.analysis.comparison import TABLE_MODES, TABLE_TRIP, comparison_rows
from erl.config.paths import COMPARISON_DIR, WORK_DIR
from erl.config.schedule import ARRIVAL_MARGIN_S, DEADLINE_STEPS
from erl.plotting.style import GREY, INK, MUTED, RED, assign_colors, h_min


def fig_comparison_table(rows: list):
    """The table as one figure, laid out in inches from the top left."""
    row_h, top = 0.5, 1.1
    width, height = 6.1 + 2.2 * (len(TABLE_MODES) - 1), top + row_h * len(rows) + 0.91
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    def text(x, y, s, ha="right", size=11, color=INK, bold=False):
        ax.text(
            x,
            y,
            s,
            ha=ha,
            va="center",
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
        )

    # right edges of the training column and of the trip time and kWh columns of
    # each action mode
    train_x = 3.85
    cols = {mode: (5.2 + 2.2 * k, 6.0 + 2.2 * k) for k, (mode, _suffix, _title) in enumerate(TABLE_MODES)}
    titles = {mode: title for mode, _suffix, title in TABLE_MODES}
    # bold: per column group, the on-time RL run with the least energy, when it
    # beats the driver
    bold = {}
    for mode in cols:
        on_time = [r for r in rows if r["kind"] == "rl" and r.get(mode, {}).get("on_time")]
        if on_time:
            best = min(on_time, key=lambda r: r[mode]["kwh"])
            drv = rows[0].get(mode)
            if drv is None or best[mode]["kwh"] < drv["kwh"]:
                bold[mode] = best

    text(0.1, 0.85, "Run", ha="left", size=10, color=MUTED, bold=True)
    text(train_x, 0.85, "Training", size=10, color=MUTED, bold=True)
    for mode, (t_x, e_x) in cols.items():
        mid = (t_x - 1.0 + e_x) / 2
        text(mid, 0.22, titles[mode], ha="center", size=12.5, bold=True)
        text(
            mid,
            0.48,
            f"{TABLE_TRIP} trip, deadline {h_min(DEADLINE_STEPS[TABLE_TRIP])}",
            ha="center",
            size=9.5,
            color=MUTED,
        )
        text(t_x, 0.85, "Trip time", size=10, color=MUTED, bold=True)
        text(e_x, 0.85, "kWh", size=10, color=MUTED, bold=True)
    ax.hlines(top, 0.05, width - 0.05, color="#cfcfca", lw=0.9)

    for i, row in enumerate(rows):
        y = top + row_h * (i + 0.5)
        ax.plot(0.17, y, "o", ms=6, color=row["color"])
        text(0.32, y, row["run"], ha="left")
        trained = row.get("training")
        if trained:
            minutes, epochs = trained
            text(train_x, y - 0.09, f"{minutes:.0f} min")
            if epochs:
                text(train_x, y + 0.13, f"{epochs} epochs", size=9, color=MUTED)
        else:
            text(train_x, y, "–", color=MUTED)
        for mode, (t_x, e_x) in cols.items():
            cell = row.get(mode)
            if cell is None:
                text(t_x, y, "–", color=MUTED)
                text(e_x, y, "–", color=MUTED)
                continue
            color, note = INK, cell["note"]
            if not cell["arrived"]:
                color, note = RED, "did not arrive"
            elif not cell["on_time"]:
                late = cell["late_s"]
                color = RED
                note = f"{late} s late" if late < 60 else f"{h_min(late)} late"
            y_main = y - 0.09 if note else y
            text(t_x, y_main, h_min(cell["time_s"]), color=color)
            if note:
                text(t_x, y + 0.13, note, size=9, color=RED if color == RED else MUTED)
            text(e_x, y_main, f"{cell['kwh']:,.0f}", bold=bold.get(mode) is row)
        ax.hlines(top + row_h * (i + 1), 0.05, width - 0.05, color="#e4e3df", lw=0.6)

    notes = [
        (
            "RL policies: best checkpoint of each ERL copy, driven deterministically "
            "(mean or argmax) and with sampled actions. kWh: energy consumed."
        ),
        (
            f"Deadline: timetable minus {ARRIVAL_MARGIN_S // 60} min. Bold: least "
            "energy among on-time RL runs in a column, when below the NeTrainSim driver."
        ),
        (
            "Training: wall-clock minutes and epochs of each copy's newest forward "
            "training (its training log)."
        ),
        (f"Updated {time.strftime('%Y-%m-%d %H:%M')} by main.py plots ({os.path.basename(WORK_DIR)})."),
    ]
    y = top + row_h * len(rows) + 0.25
    for k, line in enumerate(notes):
        text(0.1, y + 0.16 * k, line, ha="left", size=8, color=MUTED)
    return fig


def write_comparison_table():
    """Write comparison_table.png, .pdf and .csv into ../comparison/; return the
    PNG path, or None if no copy has an evaluated run yet."""
    rows = comparison_rows()
    rows[0]["color"], rows[-1]["color"] = INK, GREY  # the driver, the constant target
    assign_colors(rows[1:-1])
    if not any(r.get(mode) for r in rows[1:-1] for mode, *_ in TABLE_MODES):
        return None
    os.makedirs(COMPARISON_DIR, exist_ok=True)
    base = os.path.join(COMPARISON_DIR, "comparison_table")
    fig = fig_comparison_table(rows)
    fig.savefig(base + ".png")
    fig.savefig(base + ".pdf")
    plt.close(fig)
    with open(base + ".csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "trip",
                "actions",
                "run",
                "trip_time_s",
                "trip_time",
                "deadline_s",
                "arrived",
                "on_time",
                "late_s",
                "energy_consumed_kwh",
                "note",
                "training_min",
                "training_epochs",
            ]
        )
        for row in rows:
            # the driver and the constant target are the same in every mode
            modes = [m for m, *_ in TABLE_MODES] if row["kind"] == "rl" else ["-"]
            trained = row.get("training") or ("", "")
            for mode in modes:
                c = row.get(TABLE_MODES[0][0] if mode == "-" else mode)
                if c:
                    out.writerow(
                        [
                            TABLE_TRIP,
                            c.get("actions", mode) if row["kind"] == "rl" else mode,
                            row["run"],
                            c["time_s"],
                            h_min(c["time_s"]),
                            DEADLINE_STEPS[TABLE_TRIP],
                            c["arrived"],
                            c["on_time"],
                            c["late_s"],
                            round(c["kwh"], 2),
                            c["note"] or "",
                            *trained,
                        ]
                    )
    return base + ".png"
