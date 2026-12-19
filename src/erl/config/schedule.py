"""The timetable: per-trip deadline, episode ceiling and decision interval.

Each trip has its own timetable running time (s from departure), and the train must
arrive at least ARRIVAL_MARGIN_S before it, so the deadline the reward and the
observation use is SCHEDULE_S - ARRIVAL_MARGIN_S. At least one constant target must
arrive by the deadline (re-check with `python main.py baselines`, and --return-trip),
else every episode is late.
"""

from erl.config.env_vars import env_int

TRIPS = ("forward", "return")

SCHEDULE_S = {
    "forward": env_int("RL_SCHEDULE_FORWARD_S", 7_980),  # 2 h 13 min
    "return": env_int("RL_SCHEDULE_RETURN_S", 7_860),  # 2 h 11 min
}
ARRIVAL_MARGIN_S = env_int("RL_ARRIVAL_MARGIN_S", 300)  # 5 min before the timetable
DEADLINE_STEPS = {trip: s - ARRIVAL_MARGIN_S for trip, s in SCHEDULE_S.items()}
# Episode ceiling per trip: twice the deadline. A trip still running then ends as a
# timeout, and time_frac (step / deadline) stays within its 0-2 range.
MAX_STEPS = {trip: 2 * d for trip, d in DEADLINE_STEPS.items()}

# Action repeat: hold each chosen action this many simulator seconds, so the agent
# makes ~470 decisions per trip instead of ~7,000. Shortening the decision horizon
# ~15x makes the long-horizon credit assignment tractable — the prerequisite for
# terrain-aware speed modulation (1-second control kept collapsing to a single
# near-constant notch).
CONTROL_INTERVAL = 15
