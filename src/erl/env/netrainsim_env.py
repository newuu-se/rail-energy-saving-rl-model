"""NeTrainSimEnv: the Gymnasium environment wrapping NeTrainSim's interactive mode.

reset() starts the simulator in interactive mode, then sends {"coast": true} once to
get the first timestep state (the train is still standing). step(action) holds the
action for CONTROL_INTERVAL simulator seconds, sending one command per second
({"target_frac": f} or {"coast": true}) and reading the next state each time.

The agent chooses a target speed, not a notch: NeTrainSim's own driver model picks the
throttle needed to reach and hold min(speed limit, target). Coasting cuts traction to
zero and lets the train roll on resistance and grade.

Energy: everything the RL uses — the reward, the energy observation and the episode
total — is energy CONSUMED. Regenerated energy is never credited; it is only reported
at the end of a trip, together with net = consumed - regenerated.

Episode end: arrival or the MAX_STEPS timeout, both terminated=True (truncated is
always False: the timeout is a rule of the task and the clock is in the observation,
so PPO must not bootstrap past it); `arrived` tells them apart.
"""

import contextlib
import os
import time
from typing import Any

import gymnasium as gym
import numpy as np

from erl.config import external
from erl.config.control import ABLATE_TIME_FEATURES, TARGET_SEMANTICS, TRACE_ROOT
from erl.config.paths import LOGS_DIR
from erl.config.reward import WEIGHTS, RewardWeights
from erl.config.schedule import CONTROL_INTERVAL, DEADLINE_STEPS, MAX_STEPS
from erl.env.actions import ACTION_SPACE, action_value, effective_target
from erl.env.commands import simulator_command
from erl.env.observation import OBSERVATION_SPACE, build_observation
from erl.env.pace import behind_fraction, measure_pace_schedule
from erl.env.reward import second_reward, smoothness_penalty
from erl.env.trace import DecisionTrace, outcome_of, write_trace
from erl.route.links import Route, load_route
from erl.route.trips import trip_of
from erl.simulator.process import SimulatorProcess

# Trip -> pace schedule (erl.env.pace), measured at the first reset() of each trip in
# each process.
_PACE_SCHEDULE: dict[str, np.ndarray] = {}


class NeTrainSimEnv(gym.Env):
    metadata: dict[str, Any] = {"render_modes": []}  # noqa: RUF012 — typed like gymnasium.Env

    observation_space = OBSERVATION_SPACE
    action_space = ACTION_SPACE

    def __init__(
        self,
        trains_file: str = external.TRAINS_FILE,
        weights: RewardWeights = WEIGHTS,
        target_semantics: str = TARGET_SEMANTICS,
    ):
        super().__init__()
        # trains_file selects the trip: TRAIN_FILE (A→B) or TRAIN_RETURN_FILE (B→A,
        # the reversed path). Route length and links are identical either way.
        self._trains_file = trains_file
        self.trip = trip_of(trains_file)
        self.weights = weights
        self.target_semantics = target_semantics
        self._deadline = DEADLINE_STEPS[self.trip]  # s; late after this
        self._max_steps = MAX_STEPS[self.trip]
        self._sim: SimulatorProcess | None = None
        self._last_state: dict | None = None
        self._cum_energy_kwh: float = 0.0  # energy consumed so far (no regeneration)
        self._last_step_energy_kwh: float = 0.0  # consumed in the last simulator second
        self._step_count: int = 0
        self._episode_count: int = 0
        self._episode_start: float = 0.0
        self._episode_reward: float = 0.0
        self._prev_action: float | None = None  # for the smoothness penalty and the obs
        # Floor semantics (erl.env.commands): the regenerated-energy running total, the
        # energy regenerated in the last simulator second, and whether the last
        # command was coast.
        self._regen_cum_kwh: float = 0.0
        self._last_step_regen_kwh: float = 0.0
        self._last_cmd_coast: bool = True
        # True once the train has reached the end of the route. An episode also ends
        # (terminated) at the MAX_STEPS timeout, so terminated alone does not mean
        # arrived.
        self.arrived: bool = False
        # Evaluation only: when True, every simulator second is kept in self.trace.
        self.record_trace: bool = False
        self.trace: list[dict] = []
        # Training trace (erl.env.trace): written only when RL_TRACE_DIR is set AND this
        # tag is ('train' / 'test', set by training).
        self.trace_tag: str | None = None
        self._decisions = DecisionTrace()
        # the policy's own a summed over the episode's decisions, and their number
        self._a_sum: float = 0.0
        self._n_dec: int = 0

        if not os.path.isfile(external.SIMULATOR_BIN):
            raise FileNotFoundError(
                f"Simulator binary not found: {external.SIMULATOR_BIN}\n"
                f"The simulator lives in its own repo, not this one:\n"
                f"    git clone https://github.com/newuu-se/NeTrainSim\n"
                f"    cd NeTrainSim && make {external.BUILD}\n"
                f"or point NETRAINSIM_BIN at an existing checkout."
            )
        for path in (external.NODES_FILE, external.LINKS_FILE, self._trains_file):
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"NeTrainSim input file not found: {path}\n"
                    f"The route data lives in its own repo, not this one. Set "
                    f"NODE_FILE, LINK_FILE, TRAIN_FILE, and TRAIN_RETURN_FILE "
                    f"to point to the appropriate files."
                )
        self.route: Route = load_route(external.LINKS_FILE)

    # ── read-only views for evaluation and analysis ─────────────────────────

    @property
    def last_state(self) -> dict:
        """The state the simulator reported last."""
        if self._last_state is None:
            raise RuntimeError("no state yet: call reset() first")
        return self._last_state

    @property
    def step_count(self) -> int:
        """Simulated seconds since departure (the bootstrap second included)."""
        return self._step_count

    @property
    def deadline_s(self) -> int:
        return self._deadline

    @property
    def energy_consumed_kwh(self) -> float:
        """Energy consumed so far this episode."""
        return self._cum_energy_kwh

    @property
    def last_step_energy_kwh(self) -> float:
        """Energy consumed in the last simulated second."""
        return self._last_step_energy_kwh

    @property
    def episode_reward(self) -> float:
        return self._episode_reward

    @property
    def prev_action(self) -> float | None:
        """The previous decision's effective target (None before the first one)."""
        return self._prev_action

    # ── Gymnasium API ───────────────────────────────────────────────────────

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.close()
        self._pace_schedule()  # once per trip and process, before the episode starts
        self._step_count = 0
        self._episode_reward = 0.0
        self._cum_energy_kwh = 0.0
        self._prev_action = None
        self.arrived = False
        self.trace = []
        self._decisions = DecisionTrace()
        self._a_sum = 0.0
        self._n_dec = 0
        self._episode_start = time.time()
        self._episode_count += 1
        self._sim = self._new_simulator()
        self._sim.start()
        state = self._sim.send({"coast": True})
        self._last_state = state
        self._regen_cum_kwh = float(state["energy_regenerated_kwh_cum"])
        self._last_step_regen_kwh = 0.0
        self._last_cmd_coast = True  # the bootstrap second coasted
        # energy consumed in the bootstrap step (the simulator's running total)
        step_energy = float(state["energy_consumed_kwh_cum"])
        self._cum_energy_kwh = step_energy  # include bootstrap step-0 energy
        self._last_step_energy_kwh = step_energy
        # The bootstrap consumed one simulator timestep, so _step_count starts at 1 and
        # tracks actual simulator steps.
        self._step_count = 1
        obs = self._observe(state, step_energy)
        # An empty info dict: tianshou's Batch cannot create new keys via index
        # assignment, so a non-empty info dict causes a ValueError.
        return obs, {}

    def step(self, action):
        a_policy = action_value(action)  # a float in [0, 1]; raises if out of range
        self._a_sum += a_policy
        self._n_dec += 1
        # The coast dead zone, applied once here: everything below (smoothness
        # penalty, observed previous action, simulator command, evaluation trace) sees
        # the effective target, 0.0 for any a < COAST_BELOW.
        action = effective_target(a_policy)

        # Smoothness penalty, once per decision: discourages erratic target jumping so
        # the speed profile stays smooth/realistic.
        change_penalty = smoothness_penalty(self.weights, action, self._prev_action)
        self._prev_action = action
        self._episode_reward -= change_penalty

        # Action repeat: hold the action for CONTROL_INTERVAL simulator seconds,
        # summing the reward, then decide again.
        total_reward = -change_penalty
        terminated = truncated = False
        step_energy_kwh = 0.0
        self._decisions.start_decision()
        for _ in range(CONTROL_INTERVAL):
            r, terminated, truncated, step_energy_kwh = self._sim_step(action)
            total_reward += r
            if terminated or truncated:
                break

        if TRACE_ROOT and self.trace_tag:
            self._trace_decision(a_policy, action, change_penalty, total_reward)
            if terminated or truncated:
                write_trace(
                    TRACE_ROOT,
                    self.trip,
                    self.trace_tag,
                    self._episode_count,
                    outcome_of(self.arrived, self._step_count, self._deadline),
                    self._cum_energy_kwh,
                    self._decisions.rows,
                )

        obs = self._observe(self.last_state, step_energy_kwh)
        return obs, float(total_reward), terminated, truncated, {}

    def close(self):
        if self._sim is not None:
            self._sim.close()
            self._sim = None

    def __del__(self):
        with contextlib.suppress(Exception):  # interpreter shutdown: nothing to clean up
            self.close()

    # ── one simulated second ────────────────────────────────────────────────

    def _sim_step(self, action: float):
        """Advance the simulator one second under the given action; return
        (reward, terminated, truncated, step_energy_kwh). truncated is always False:
        the timeout is a termination."""
        if self._sim is None:
            raise RuntimeError("Interactive simulator process is not running.")
        command = simulator_command(
            action,
            self.target_semantics,
            self.last_state,
            self._last_cmd_coast,
            self._last_step_regen_kwh,
            self._last_step_energy_kwh,
        )
        state = self._sim.send(command)
        self._last_state = state
        self._step_count += 1
        if self.record_trace:
            # state["coasting"] is the command actually sent (coast or a target)
            self.trace.append({"time_s": self._step_count, "action": action, **state})

        # Energy CONSUMED this second: the change in the simulator's running consumed
        # total. Its energy_kwh field is net of regeneration, so it is not used.
        consumed_cum = float(state["energy_consumed_kwh_cum"])
        step_energy_kwh = consumed_cum - self._cum_energy_kwh
        self._cum_energy_kwh = consumed_cum
        self._last_step_energy_kwh = step_energy_kwh
        # regenerated this second and the command: only the floor rule reads them
        regen_cum = float(state["energy_regenerated_kwh_cum"])
        self._last_step_regen_kwh = regen_cum - self._regen_cum_kwh
        self._regen_cum_kwh = regen_cum
        self._last_cmd_coast = "coast" in command
        position_m = float(state["position_m"])

        self.arrived = bool(state["terminated"]) or position_m >= self.route.length_m
        timeout = self._step_count >= self._max_steps and not self.arrived
        terminated = self.arrived or timeout
        truncated = False

        late_s = self._step_count - self._deadline
        terms = second_reward(
            self.weights,
            energy_kwh=step_energy_kwh,
            behind_frac=self.behind_frac(position_m),
            speed_mps=float(state["speed_mps"]),
            speed_limit_mps=float(state["speed_limit_mps"]),
            late_s=late_s,
            arrived=self.arrived,
            timeout=timeout,
        )
        self._decisions.add_second(step_energy_kwh, terms, self._last_cmd_coast)
        self._episode_reward += terms.reward

        if terminated or truncated:
            self._print_episode_end(state, position_m, late_s)
        return terms.reward, terminated, truncated, step_energy_kwh

    def _print_episode_end(self, state: dict, position_m: float, late_s: int) -> None:
        elapsed = time.time() - self._episode_start
        pct = 100.0 * position_m / self.route.length_m
        status = "✓ ARRIVED" if self.arrived else "✗ TIMEOUT"
        # energy= is the energy consumed (what the reward uses). Regenerated and net
        # energy are reported only, at the end: the training-log parser
        # (erl.plotting.training_log) reads "energy=... kWh  reward=...", so they must
        # not go in between.
        print(
            f"[{status}]  ep={self._episode_count:>4d}"
            f"  {self._step_count:>5,} steps"
            f"  {position_m:>7,.0f}m ({pct:4.1f}%)"
            f"  energy={self._cum_energy_kwh:>7.1f} kWh"
            f"  reward={self._episode_reward:>+8.1f}"
            f"  {elapsed:.1f}s"
            f"  (not used: regenerated="
            f"{float(state['energy_regenerated_kwh_cum']):.1f} kWh"
            f"  net={float(state['energy_net_kwh_cum']):.1f} kWh)"
            + (f"  LATE {late_s:,} s" if late_s > 0 else "")
            # the policy's mean a over the trip's decisions: on test trips, the mean
            # action, so its drift shows epoch by epoch
            + (f"  mean a={self._a_sum / self._n_dec:.3f}" if self._n_dec else ""),
            flush=True,
        )

    # ── helpers ─────────────────────────────────────────────────────────────

    def _new_simulator(self) -> SimulatorProcess:
        return SimulatorProcess(
            external.SIMULATOR_BIN,
            external.NODES_FILE,
            external.LINKS_FILE,
            self._trains_file,
            logs_dir=LOGS_DIR,
            output_dir=external.SIMULATOR_OUTPUT_DIR,
        )

    def _trace_decision(self, a_policy: float, target: float, change_penalty: float, reward: float) -> None:
        """Keep one training-trace row for the decision just made."""
        state = self.last_state
        position_m = float(state["position_m"])
        self._decisions.end_decision(
            {
                "time_s": self._step_count,
                "position_m": round(position_m, 2),
                "speed_mps": round(float(state["speed_mps"]), 4),
                "speed_limit_mps": round(float(state["speed_limit_mps"]), 4),
                "a_policy": a_policy,
                "target": target,
                "coasting": int(bool(state["coasting"])),
                "behind_frac": round(self.behind_frac(position_m), 6),
            },
            r_smooth=-change_penalty,
            reward=reward,
        )

    def _pace_schedule(self) -> np.ndarray:
        """The trip's pace schedule, measured on first use, then cached per process."""
        if self.trip not in _PACE_SCHEDULE:
            _PACE_SCHEDULE[self.trip] = measure_pace_schedule(
                self._new_simulator(),
                self._deadline,
                self._max_steps,
                self.route.length_m,
                self.trip,
            )
        return _PACE_SCHEDULE[self.trip]

    def behind_frac(self, position_m: float) -> float:
        """How far the train is behind the pace schedule now, as a fraction of the
        route (0 when on or ahead of it)."""
        return behind_fraction(self._pace_schedule(), self._step_count, position_m, self.route.length_m)

    def _observe(self, state: dict, step_energy_kwh: float) -> np.ndarray:
        time_frac = self._step_count / self._deadline
        behind_frac = self.behind_frac(float(state["position_m"]))
        if ABLATE_TIME_FEATURES:
            # Non-Markov ablation: hide the clock from the policy (the reward still
            # depends on it). Keeps the 19-dim shape so the network is unchanged.
            time_frac = behind_frac = 0.0
        return build_observation(
            state, step_energy_kwh, time_frac, behind_frac, self._prev_action, self.route
        )
