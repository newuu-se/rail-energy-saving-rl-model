# Development

## Code layout

`main.py` is the one entry point; the code is the package `src/erl/`, one module per job.
Its sub-packages form layers, and a layer imports only from layers above it in this list:

| Package | Purpose |
|---|---|
| `erl/config/` | Every setting, read once from the environment and `.env`: paths, reward weights, timetable, target semantics, PPO hyperparameters |
| `erl/route/` | The route files: links, node coordinates, a trip's path and track profile |
| `erl/simulator/` | The NeTrainSim process: JSON protocol, interactive subprocess, the simulator's own driver |
| `erl/env/` | The Gymnasium env (`netrainsim_env.py`) and its parts: actions, simulator commands and the floor rule, reward, observation, pace schedule, training trace |
| `erl/agent/` | PPO: the Gaussian policy, the batch-baseline advantage, early stopping, checkpoints and `run_config.json`, the training loop |
| `erl/evaluation/` | One trip of a policy second by second, and the constant-target baselines |
| `erl/analysis/` | Reading results and training logs, the comparison with NeTrainSim's driver, the speed plan (CSV and Excel) and the reward-theory study (`reward_theory/`, with `reference_profiles.json`: the cheapest on-time speed profiles found by a local search over about 3,000 simulator trips) |
| `erl/plotting/` | The charts and the comparison table |
| `erl/cli/` | The command-line application: `app.py` and one module per command in `commands/` |

`main.py reward-theory` drives the following through the env, as mean-action trips and as
sampled trips (10 paired seeds):
- constant targets on a 1 % grid;
- the reference profiles;
- optionally a checkpoint.

It then checks that the reward's best trip is on time and within 1–2 kWh of the cheapest
on-time trip. It writes `results/<trip>/reward_theory.json`; `--quick` gives a 40 s smoke
test.

## Tests and static checks

The tests need neither the simulator nor the route data: they drive a small fake
simulator (`tests/fakes/fake_netrainsim.py`, same JSON protocol, simple physics) on a
synthetic 2 km route (`tests/fixtures/route/`), in a temporary folder, so they never touch
this checkout's `results/`, `checkpoints/` or `logs/`.

```bash
pytest                    # unit + integration tests, about 2 minutes
pytest -m "not slow"      # skip the end-to-end pipeline (train → evaluate → plots ...)
pytest --cov=erl          # with coverage (CLI subprocesses included)
ruff check .              # lint: pyflakes, bugbear, pylint subset, imports, naming ...
ruff format .             # formatting
mypy                      # static types of src/erl
```

- `tests/unit/`: actions, simulator commands and floor rule, reward, observation,
  advantage, early stopping, settings, protocol, route files, training-log parsing,
  result files, reward-theory scoring and settings, checkpoints, speed plan,
  `scripts/check_policies.py`.
- `tests/integration/`: the env against the fake simulator (Gymnasium's `check_env`,
  arrival, lateness, timeout, floor vs target semantics, training trace), baselines and
  policy trips, and every `main.py` command end to end.
- CI (`.github/workflows/ci.yml`) runs ruff, mypy and pytest on every push and pull
  request. `pre-commit install` runs ruff on each commit (`.pre-commit-config.yaml`).

A passing test suite does not show that the policy works on the real route: only the
real simulator and data can do that.

`AGENTS.md` is a longer technical reference written for coding agents. Parts of it still
describe older versions; where it disagrees with the code or these docs, the code is right.
