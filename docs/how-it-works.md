# How it works

Design of the model, the route, and the results. For setup and running, see the [README](../README.md).

## What it does

- **Target speed every 15 seconds**: the model gives one number, the target speed as a share of the current speed limit, or tells the driver to coast.
- **Least energy by the deadline**: the reward charges for energy used and penalizes a late arrival, so the model learns where to drive and where to coast.
- **Both directions**: one policy for Tashkent → Khodjikent and one for the return.
- **Result**: forward, 8.5 % less energy than the best constant target speed that still arrives on time (see [Results](#results-floor-rule-run-of-29-nov-2026) below).
- **Speed plan for drivers**: a trained trip can be exported as a speed plan per 50 m of track (CSV or Excel).

Training uses PPO from [Tianshou](https://github.com/thu-ml/tianshou); Python drives the simulator one second at a time over a JSON pipe.

## Design

```
  src/erl/agent/            src/erl/env/                    NeTrainSim (C++)
 ┌─────────────────┐      ┌────────────────────┐         ┌────────────────────┐
 │ PPO: one number │─────>│ Gymnasium env:     │─stdin──>│ one train,         │
 │ a in [0, 1],    │      │ JSON bridge, floor │  JSON   │ one second of      │
 │ every 15 s      │<─────│ rule, reward       │<─stdout─│ physics per call   │
 └─────────────────┘      └────────────────────┘  JSON   └────────────────────┘
```

- **Action.** `a` in [0, 1] is the target as a fraction of the current limit.
  - Below 0.1 the train coasts (`COAST_BELOW` in `src/erl/env/actions.py`). So the choice is
    coast, or any target from 10 to 100 % of the limit.
  - The policy is a Gaussian. Its raw output is clipped to [−1, 1] and mapped to
    a = (raw + 1) / 2.
  - Test trips and `main.py evaluate` use the policy's mean; `--stochastic` samples instead.
- **Starting point.**
  - **Sampling std:** starts at 0.02 in `a` (`RL_SIGMA_INIT_A`). With Tianshou's default
    (0.5 in `a`), every sampled trip was late whatever the mean.
  - **Mean:** starts at the same value in every state: 0.85 forward and 0.75 on the
    return (`RL_MU_INIT_A_FORWARD`, `RL_MU_INIT_A_RETURN`). That is on the on-time side
    of the cheapest on-time constants (0.72 and 0.47), and training pulls it down from
    there.
- **Decisions.** The env repeats each action for 15 one-second simulator steps, so a trip
  takes about 500 decisions. Training runs 8 simulators in parallel.
- **Floor rule** (`RL_TARGET_SEMANTICS=floor`). The target is a *minimum* speed. Below it
  the train drives up to it. When the train is faster than the target by more than
  0.01 m/s, it coasts instead of braking, so it rolls on downhill. The simulator still
  brakes for lower limits ahead and for stations. The target follows the limit, re-read
  every second.
  - The other setting, `target`, also service-brakes down to the target. It is the code
    default and was used by the first continuous run.
- **Observation.** 19 numbers about the train and the route, plus the previous action:
  - speed, position, grade, curvature, energy used in the last second, and the speed
    limit;
  - time used and distance behind the pace line, then acceleration and notch;
  - the grade ahead (3 values), the lowest limit ahead (3 values) and the distance to the
    next stop;
  - the previous target, and a flag set when the previous action was coast.
- **Reward.** Counted per simulated second and summed over each decision. The values are
  from `.envexample`:

  ```
  r = − 3.0 × energy consumed this second (kWh)    regenerated energy is not credited
      − 1.0 × speed over the limit (m/s)            safety net; the simulator caps speed
      − 5000 once when the train becomes late, then − 5 per late second
      − 0   × distance behind the pace line         pace penalty, off (RL_W_PACE=0)
    + 200 on arrival, and + 2000 more if by the deadline
    − 1500 if the trip times out at 2 × the deadline (this ends the episode)
    − 0.15 per 10 points of target change between decisions    smoothness; coast counts as 0 %
  ```

  The on-time bonus is the same however early the train arrives, so the agent gains
  nothing by burning energy to arrive sooner. With the pace penalty at 20, the reward
  preferred trips 17–19 kWh above the cheapest on-time one, which is why it is now off.
- **Deadline.** The timetable allows 7,980 s forward (2 h 13 min) and 7,860 s for the
  return (2 h 11 min). The train must arrive 300 s before that, so the deadlines are
  **7,680 s** and **7,560 s**.
- **Training:**
  - **PPO setup:** an update after every 8 whole trips, each batch reused 4 times,
    discount 0.9999.
  - **Entropy bonus:** starts at 0.0112 and falls linearly to 0 at epoch 140.
  - **Stopping:** at least 140 epochs, then stop after 50 epochs without a better test
    reward; at most 500.
  - **Checkpoints:** each epoch ends with one mean-action test trip, and the best is saved
    as `checkpoints/policy_best.pth` (`checkpoints/return/` for the return trip).
- **Advantage** (`RL_ADVANTAGE=batch`, `BatchBaselinePPO` in `src/erl/agent/advantage.py`):
  - **What it is:** each decision's return-to-go minus the mean return-to-go of the other
    7 trips at the same decision number. The critic is still trained, but it is not used
    for the advantage.
  - **Why:** we measured 64 sampled trips per checkpoint. The critic-based GAE advantage
    (`gae`, Tianshou's default) pointed the wrong way at 3 of 4 checkpoints; `batch`
    pointed the right way at all 4.
- **Training trace** (optional). Set `RL_TRACE_DIR` and every training and test trip
  writes one CSV, with one row per decision and each reward term.

## The route and the train

- **Route:** Tashkent–Khodjikent, 74.89 km, 1,498 links of 50 m, 24 stations including
  both ends.
- **Speed limits:** 40, 60, 70 or 80 km/h.
- **Grade:** −2.70 % to +4.09 % in the forward direction.
  - The forward trip climbs a net 346.5 m, so the return runs mostly downhill and needs
    far less energy.
- **Curvature:** 0 to 0.54 %. This is 100 ÷ radius in m, so the tightest curve is about
  185 m.
- **Train:** ER9E electric multiple unit, 295 t.
  - 3 motor cars of 1,213 kW and 60 t each.
  - 3 trailers: 2 of 39 t and 1 of 37 t.

## Results (floor rule, run of 29 Nov 2026)

- **Energy:** energy consumed; regenerated energy is not subtracted. On the mean trips the
  regenerated energy was 23.6 kWh forward and 78.5 kWh on the return.
- **Sampled trips:** use `--seed 0`.

| Trip (deadline) | Mean-action trip (the plan) | Sampled trip | Cheapest on-time constant target (1 % steps) |
|---|---|---|---|
| Forward (7,680 s) | 7,656 s · **702.7 kWh** | 7,650 s · 713.1 kWh | 72 %: 7,660 s · 768.3 kWh |
| Return (7,560 s) | 7,556 s · **131.2 kWh** | 7,490 s · 133.0 kWh | 47 %: 7,546 s · 133.2 kWh |

- **Forward:** 65.6 kWh (8.5 %) less than the cheapest on-time constant target, arriving
  24 s before the deadline. The best discrete test trip used 757.2 kWh (7 actions).
- **Return:** 2.0 kWh less, arriving 4 s before the deadline. The train coasts for 6,493
  of the 7,556 s, so a constant target already does well here.
- **Sampled vs mean:** the sampled trips cost only 1.8–10.4 kWh more than the mean trips,
  so the policy is nearly certain.

## Known limitations

- **One training run per trip.** No repeat with other seeds yet.
- **The return gain is small** (2 kWh), because the return is mostly downhill coasting.
- **Compare only like with like.** Baselines and results under the `target` rule are not
  comparable with the `floor` rule used here: the same constant target costs far more
  under `target` (forward 804.6 vs 768.3 kWh, return 316.4 vs 133.2 kWh for the cheapest
  on-time constants).
