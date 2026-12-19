"""How the agent's target reaches the simulator, and the optional training trace.

What a target a >= COAST_BELOW makes the simulator do (RL_TARGET_SEMANTICS in .env):
  "target" — hold a × limit: drive up to it, and SERVICE-BRAKE down to it whenever
             the train is faster (simulator.cpp, cap = max(target, v - decel·dt)).
             The first continuous run (2026-11-28) trained with this.
  "floor"  — a × limit is a floor, not a hold: drive up to it, but whenever the train
             is faster than it by more than FLOOR_BAND_MPS, send coast instead, so the
             train rolls on downhill instead of braking its energy away. Also coast for
             one second after the simulator braked under a target (erl.env.commands).
Either way the simulator still brakes for a lower speed limit ahead and for every
station (its critical points apply in coast too), so the train never exceeds a limit.
The agent's own a is what the smoothness penalty and the observation use.

Measured (reward rethink 2026-11-28, constant targets, one trip each, 1 % grid):
cheapest on-time constant forward 0.73 = 804.6 kWh (target) vs 0.72 = 768.3 kWh
(floor); return 0.72 = 316.4 kWh vs 0.47 = 133.2 kWh. Sampling noise at sigma_a 0.02
costs 50-70 kWh per trip under "target" (every sample below the current speed
brakes) and, under "floor", 1-15 kWh for constant targets below 1.00 and 8-17 kWh for
the reference profiles (reward-theory, 10 seeds).
"""

import os

from erl.config.env_vars import env_choice, env_str

TARGET_SEMANTICS = env_choice("RL_TARGET_SEMANTICS", "target", ("target", "floor"))
# Measured: 0.01 m/s keeps the cheapest constants on time; 0.05 made forward 0.72
# late (7,684 s) and 0.10 stretched return 0.47 to 9,180 s.
FLOOR_BAND_MPS = 0.01

# Ablation: when set, zero the two schedule features (time_frac, behind_frac) in the
# observation, recreating the non-Markovian-reward failure mode for study.
ABLATE_TIME_FEATURES = os.environ.get("RL_ABLATE_TIME", "0") == "1"

# Optional training trace (off unless RL_TRACE_DIR is set): one CSV per episode of an
# env with a trace_tag (training tags its train and test envs; evaluation, baselines
# and reward-theory set none, so they never write one). See erl.env.trace.
TRACE_ROOT = env_str("RL_TRACE_DIR")
