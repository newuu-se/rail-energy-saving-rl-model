"""Charts of a training run, from its log: reward, energy, trip time, arrivals."""

from erl.analysis.result_files import baseline_frac, best_on_time_baseline
from erl.config.control import TARGET_SEMANTICS
from erl.config.schedule import DEADLINE_STEPS
from erl.plotting.style import BLUE, GREY, RED, TRIP_NAMES, new_chart, save, target_text, thousands


def fig_training_reward(trip, train):
    if train is None or not len(train["reward_epoch"]):
        return None
    fig, ax = new_chart(f"Test reward per epoch, {TRIP_NAMES[trip]}", "epoch", "episode reward")
    ax.plot(
        train["reward_epoch"],
        train["best_reward"],
        color=GREY,
        ls="--",
        label="best so far",
    )
    ax.plot(
        train["reward_epoch"],
        train["test_reward"],
        color=BLUE,
        marker="o",
        ms=3,
        label="test reward",
    )
    ax.yaxis.set_major_formatter(thousands)
    ax.legend(loc="lower right")
    return save(fig, "training_reward", trip)


def fig_training_energy(trip, train, baselines):
    if train is None or not len(train["epoch"]):
        return None
    fig, ax = new_chart(
        f"Energy consumed per trip, {TRIP_NAMES[trip]} (test trips)",
        "epoch",
        "energy (kWh)",
    )
    ax.plot(train["epoch"], train["energy"], color=BLUE, marker="o", ms=3, label="RL policy")
    # the frontier only when the log trained under the baselines' semantics
    # (load_baselines keeps only this copy's current TARGET_SEMANTICS)
    best = best_on_time_baseline(trip, baselines)
    if best and train.get("target_semantics", "target") != TARGET_SEMANTICS:
        print(
            f"    {train['log']} trained under '{train['target_semantics']}' target "
            f"semantics: the '{TARGET_SEMANTICS}' constant-target line is left out"
        )
        best = None
    if best:
        ax.axhline(
            best["energy_kwh"],
            color=GREY,
            ls="--",
            label=f"best on-time constant target: {target_text(baseline_frac(best))} "
            f"({best['energy_kwh']:,.0f} kWh)",
        )
    ax.yaxis.set_major_formatter(thousands)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)  # below the chart
    return save(fig, "training_energy", trip)


def fig_training_time(trip, train):
    if train is None or not len(train["epoch"]):
        return None
    fig, ax = new_chart(
        f"Trip time per epoch, {TRIP_NAMES[trip]} (test trips)",
        "epoch",
        "trip time (s)",
    )
    ax.plot(train["epoch"], train["time"], color=BLUE, marker="o", ms=3, label="RL policy")
    ax.axhline(
        DEADLINE_STEPS[trip],
        color=RED,
        ls="--",
        lw=1.2,
        label=f"deadline {DEADLINE_STEPS[trip]:,} s",
    )
    ax.yaxis.set_major_formatter(thousands)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)  # below the chart
    return save(fig, "training_time", trip)


def fig_training_arrivals(trip, train):
    if train is None or not len(train["epoch"]):
        return None
    fig, ax = new_chart(f"Test trips that reached the end, {TRIP_NAMES[trip]}", "epoch", "arrived (%)")
    ax.plot(train["epoch"], train["arrived_pct"], color=BLUE, marker="o", ms=3)
    ax.set_ylim(0, 105)
    return save(fig, "training_arrivals", trip)
