"""The command the simulator gets for the agent's target, under the target semantics
(RL_TARGET_SEMANTICS, see erl.config.control)."""

from erl.config.control import FLOOR_BAND_MPS
from erl.env.actions import action_command, effective_target

ENERGY_EPS_KWH = 1e-9


def simulator_command(
    action: float,
    semantics: str,
    last_state: dict,
    last_cmd_coast: bool,
    last_step_regen_kwh: float,
    last_step_energy_kwh: float,
) -> dict:
    """The simulator command for the next second, for the effective target `action`
    (0.0 = coast).

    "target": action_command(action). "floor": coast instead of the target when, in the
    state the simulator last reported, the train is faster than action × limit +
    FLOOR_BAND_MPS, or when the simulator braked in the last second (energy
    regenerated, none consumed) while it had a target (a lower target from a limit
    change, or the band edge)."""
    action = effective_target(action)  # idempotent; step() already applied it
    if semantics == "target" or action == 0.0:
        return action_command(action)
    faster = float(last_state["speed_mps"]) > action * float(last_state["speed_limit_mps"]) + FLOOR_BAND_MPS
    braked = (
        not last_cmd_coast and last_step_regen_kwh > ENERGY_EPS_KWH and last_step_energy_kwh <= ENERGY_EPS_KWH
    )
    return {"coast": True} if faster or braked else {"target_frac": action}
