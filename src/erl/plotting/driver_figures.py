"""The two driver-comparison charts: speed along the trip, energy over time."""

from erl.plotting.style import GREY, INK, RED, TRIP_NAMES, hr_min, new_chart, save, thousands

KMH = 3.6
DASHED = (0, (4, 2))


def fig_compare_speed(trip: str, driver: dict, driver_label: str, runs: list, real) -> str:
    """Speed (km/h) along the trip, every run on one chart, no title."""
    fig, ax = new_chart("", "distance from departure (km)", "speed (km/h)")
    if real is not None:
        ax.step(*real, where="post", color=GREY, lw=1.0, alpha=0.8, label="Real-life speed")
    ax.plot(driver["km"], driver["speed"] * KMH, color=INK, lw=1.0, ls=DASHED, label=driver_label)
    for r in runs:
        ax.plot(r["km"], r["speed"] * KMH, color=r["color"], lw=0.9, label=r["label"])
    ends = [driver["km"][-1]] + [r["km"][-1] for r in runs]
    if real is not None:
        ends.append(real[0][-1])  # the recording keeps its own length
    ax.set_xlim(0, max(ends))
    ax.set_ylim(0, None)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=3)
    return save(fig, "compare_speed", trip)


def fig_compare_energy(
    trip: str, driver: dict, driver_label: str, runs: list, table: dict, deadline: int
) -> str:
    """Energy consumed (kWh) over time (h), with the deadline."""
    fig, ax = new_chart(
        f"Energy consumed over the {TRIP_NAMES[trip]}",
        "time since departure (h)",
        "energy consumed (kWh)",
    )
    t = table["NeTrainSim driver"]
    ax.plot(
        driver["time_s"] / 3600,
        driver["consumed"],
        color=INK,
        lw=1.4,
        ls=DASHED,
        label=f"{driver_label}: {t['energy_consumed_kwh']:,.0f} kWh, {hr_min(t['trip_time_s'])}",
    )
    for r in runs:
        t = table[r["label"]]
        late = "" if t["on_time"] else (", late" if r["arrived"] else ", did not arrive")
        ax.plot(
            r["time_s"] / 3600,
            r["consumed"],
            color=r["color"],
            lw=1.4,
            label=f"{r['label']}: {t['energy_consumed_kwh']:,.0f} kWh, {hr_min(t['trip_time_s'])}{late}",
        )
    ax.axvline(deadline / 3600, color=RED, ls="--", lw=1.2, label=f"deadline {hr_min(deadline)}")
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(thousands)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=1)
    return save(fig, "compare_energy", trip)
