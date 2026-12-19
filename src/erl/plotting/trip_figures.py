"""Charts of one evaluated trip, and of the policy against the constant targets."""

import numpy as np
from matplotlib.ticker import FuncFormatter, MultipleLocator

from erl.analysis.result_files import baseline_frac, best_on_time_baseline, target_seconds
from erl.config.schedule import ARRIVAL_MARGIN_S, DEADLINE_STEPS, SCHEDULE_S
from erl.plotting.style import (
    BLUE,
    GREY,
    INK,
    RED,
    TRIP_NAMES,
    hours_minutes,
    hr_min,
    new_chart,
    save,
    target_text,
    thousands,
)


def fig_energy_vs_time(trip, baselines, profile):
    if baselines is None:
        return None
    fig, ax = new_chart(
        f"Energy vs trip time, {TRIP_NAMES[trip]}",
        "trip time",
        "energy consumed (kWh)",
    )
    times = [r["steps"] for r in baselines]
    energies = [r["energy_kwh"] for r in baselines]
    ax.plot(times, energies, color=GREY, lw=1, zorder=1)
    ax.scatter(
        times,
        energies,
        s=28,
        color="white",
        edgecolors=GREY,
        linewidths=1.2,
        zorder=2,
        label="constant target: the train holds the labelled % of the speed limit\n"
        "for the whole trip (60% = 60 % of the limit everywhere)",
    )
    best = best_on_time_baseline(trip, baselines)
    for r in baselines:
        # with many targets measured, label only every 10 % and the best on-time one
        if len(baselines) > 12 and round(100 * baseline_frac(r)) % 10 and r is not best:
            continue
        ax.annotate(
            target_text(baseline_frac(r)),
            (r["steps"], r["energy_kwh"]),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=GREY,
        )
    ax.axvline(
        DEADLINE_STEPS[trip],
        color=RED,
        ls="--",
        lw=1.2,
        label=f"deadline {hr_min(DEADLINE_STEPS[trip])}: {ARRIVAL_MARGIN_S // 60} min "
        f"before the {hr_min(SCHEDULE_S[trip])} timetable",
    )
    if profile is not None and profile[1] is not None:
        s = profile[1]
        ax.scatter(
            [s["trip_time_s"]],
            [s["energy_consumed_kwh"]],
            s=70,
            color=BLUE,
            zorder=3,
            label=f"RL policy ({profile[2]}): {s['energy_consumed_kwh']:,.0f} kWh, "
            f"{hr_min(s['trip_time_s'])}",
        )
    # trip time as hours and minutes, a tick every 30 min (every hour if wide)
    span = max(times) - min(times)
    ax.xaxis.set_major_locator(MultipleLocator(1800 if span <= 4 * 3600 else 3600))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: hr_min(v)))
    ax.yaxis.set_major_formatter(thousands)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=1)  # below the chart
    return save(fig, "energy_vs_time", trip)


def fig_speed(trip, profile):
    if profile is None:
        return None
    p, s, label = profile
    title = f"Speed along the {TRIP_NAMES[trip]} ({label})"
    if s:
        title += f", trip time {hours_minutes(s['trip_time_s'])}"
    fig, ax = new_chart(title, "distance from the start (km)", "speed (m/s)")
    ax.step(
        p["km"],
        p["speed_limit_mps"],
        where="post",
        color=GREY,
        lw=1.2,
        label="speed limit",
    )
    ax.plot(p["km"], p["speed_mps"], color=BLUE, lw=1.1, label="train speed")
    ax.set_xlim(0, p["km"][-1])
    ax.set_ylim(0, max(p["speed_limit_mps"].max(), p["speed_mps"].max()) * 1.08)
    ax.legend(loc="upper right", ncol=2)
    return save(fig, "speed", trip)


def fig_actions(trip, profile):
    if profile is None:
        return None
    p, _s, label = profile
    fig, ax = new_chart(
        f"Target chosen along the {TRIP_NAMES[trip]} ({label})",
        "distance from the start (km)",
        "target (% of the speed limit)",
    )
    # the target a in % of the limit; coast is a = 0, drawn at 0
    ax.step(p["km"], 100 * p["action"], where="post", color=BLUE, lw=0.8)
    ax.set_yticks(range(0, 101, 10))
    ax.set_yticklabels(["coast"] + [f"{t}%" for t in range(10, 101, 10)])
    ax.set_ylim(-4, 104)
    ax.set_xlim(0, p["km"][-1])
    return save(fig, "actions", trip)


def fig_action_share(trip, profile):
    if profile is None:
        return None
    p, _s, label = profile
    # coast, then 10-point bands of the target: [10, 20) %, ..., [90, 100] %
    labels = ["coast"] + [f"{b}-{b + 10} %" for b in range(10, 100, 10)]
    seconds = target_seconds(p["action"], p["coast"])
    share = 100.0 * seconds / seconds.sum()
    fig, ax = new_chart(
        f"Share of trip time per target, {TRIP_NAMES[trip]} ({label})",
        "share of trip time (%)",
        "",
    )
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.barh(labels, share, color=BLUE, height=0.6)
    for y, v in enumerate(share):
        ax.text(v + 0.5, y, f"{v:.0f} %", va="center", fontsize=8.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(share.max() * 1.15, 10))
    return save(fig, "action_share", trip)


def fig_notch(trip, profile):
    if profile is None:
        return None
    p, _s, label = profile
    fig, ax = new_chart(
        f"Notch chosen by the simulator, {TRIP_NAMES[trip]} ({label})",
        "distance from the start (km)",
        "notch",
    )
    ax.step(p["km"], p["notch"], where="post", color=BLUE, lw=0.8)
    ax.set_yticks(range(9))
    ax.set_ylim(-0.3, 8.3)
    ax.set_xlim(0, p["km"][-1])
    return save(fig, "notch", trip)


def fig_elevation(trip, profile):
    """Height along the trip, from the grade the train saw each second."""
    if profile is None:
        return None
    p, _s, _label = profile
    step_m = np.diff(p["position_m"], prepend=p["position_m"][0])
    height = np.cumsum(step_m * p["grade_perc"] / 100.0)
    fig, ax = new_chart(
        f"Route height profile, {TRIP_NAMES[trip]} (net {height[-1]:+,.0f} m)",
        "distance from the start (km)",
        "height above the start (m)",
    )
    ax.fill_between(p["km"], height, height.min(), color=GREY, alpha=0.25, lw=0)
    ax.plot(p["km"], height, color=INK, lw=1.0)
    ax.set_xlim(0, p["km"][-1])
    return save(fig, "elevation", trip)


def fig_energy_cumulative(trip, profile):
    if profile is None:
        return None
    p, _s, label = profile
    km, e = p["km"], p["energy_consumed_kwh_cum"]
    fig, ax = new_chart(
        f"Energy consumed: {e[-1]:,.0f} kWh over {km[-1]:.1f} km, {TRIP_NAMES[trip]} ({label})",
        "distance from the start (km)",
        "energy consumed (kWh)",
    )
    ax.plot(
        [0, km[-1]],
        [0, e[-1]],
        color=GREY,
        ls="--",
        lw=1.0,
        label=f"uniform rate ({e[-1] / km[-1]:.1f} kWh/km)",
    )
    ax.plot(km, e, color=BLUE, label="RL policy")
    ax.set_xlim(0, km[-1])
    ax.yaxis.set_major_formatter(thousands)
    ax.legend(loc="upper left")
    return save(fig, "energy_cumulative", trip)


def fig_energy_per_km(trip, profile):
    if profile is None:
        return None
    p, _s, label = profile
    km, e = p["km"], p["energy_consumed_kwh_cum"]
    edges = np.arange(0.0, np.floor(km[-1]) + 1.0)
    per_km = np.diff(np.interp(edges, km, e))
    fig, ax = new_chart(
        f"Energy consumed in each kilometre, {TRIP_NAMES[trip]} ({label})",
        "distance from the start (km)",
        "energy (kWh per km)",
    )
    ax.bar(edges[:-1] + 0.5, per_km, width=0.8, color=BLUE)
    ax.set_xlim(0, km[-1])
    return save(fig, "energy_per_km", trip)
