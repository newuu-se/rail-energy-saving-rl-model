"""The env, unchanged, plus one row per decision with the reward's ingredients."""

from erl.env.actions import action_value, effective_target, target_change
from erl.env.netrainsim_env import NeTrainSimEnv

# The columns of a decision row
ENERGY, BEHIND, OVERSPEED, LATE, CHANGE = range(5)


class RecordingEnv(NeTrainSimEnv):
    """One row per decision (step() call): [energy kWh, sum of behind_frac, sum of
    overspeed m/s, late seconds, target change]."""

    decisions: list[list[float]]

    def reset(self, *args, **kwargs):
        self.decisions = []
        return super().reset(*args, **kwargs)

    def step(self, action):
        # exactly what step() charges W_SMOOTH for: 0 on the first decision
        a = effective_target(action_value(action))
        prev = self.prev_action
        change = target_change(a, prev) if prev is not None else 0.0
        self.decisions.append([0.0, 0.0, 0.0, 0.0, change])
        return super().step(action)

    def _sim_step(self, action):
        out = super()._sim_step(action)
        st = self.last_state
        row = self.decisions[-1]
        row[ENERGY] += self.last_step_energy_kwh
        row[BEHIND] += self.behind_frac(float(st["position_m"]))
        # speed_limit_mps is the limit the env's overspeed term uses
        row[OVERSPEED] += max(0.0, float(st["speed_mps"]) - float(st["speed_limit_mps"]))
        row[LATE] += self.step_count > self.deadline_s
        return out
