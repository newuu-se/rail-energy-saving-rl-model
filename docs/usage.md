# Usage details

Every command, its outputs, and the speed plan. The short version is in the [README](../README.md).

## Getting the simulator and route data

### Clone

```bash
git clone https://github.com/newuu-se/uzrail-interactive-simulator NeTrainSim
git clone https://github.com/newuu-se/uzrail-route-data
git clone https://github.com/newuu-se/uzrail-energy-saving-rl-model
```

The simulator is UzRailSim-Interactive, a modified NeTrainSim that understands the
target-speed and coast commands; the original NeTrainSim does not. The route files are in `uzrail-route-data/tash-khodji/netrainsim_v2/`:

| File | Contents |
|---|---|
| `nodesFile_24_stations.dat` | 1,500 nodes, 24 of them stations |
| `linksFile_v2_clean.dat` | 50 m links: speed limit, grade, curvature |
| `trainsFile.dat` | the train and the forward path (node 1 → 1499) |
| `trainsFile_return.dat` | the same train, return path (node 1499 → 1) |

### Build the simulator (macOS)

```bash
brew install cmake qt uv
cmake -S NeTrainSim -B NeTrainSim/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$(brew --prefix qt)"
cmake --build NeTrainSim/build -j
ls NeTrainSim/build/src/NeTrainSimConsole/NeTrainSim
```

The last line checks the binary that `NETRAINSIM_BIN` must point to.

- **Linux:** install cmake, qt6-base-dev and uv, then run the same two cmake commands, or
  use the prebuilt binary from the simulator's
  [releases](https://github.com/newuu-se/uzrail-interactive-simulator/releases).
- **Build in place:** the binary stores an absolute path to its library. A moved or copied
  build stops at startup with `Library not loaded`; rebuild it instead.

### Python environment (Python 3.14)

```bash
cd uzrail-energy-saving-rl-model
uv sync          # creates .venv with the package and the dev tools (tests, linters)
```

Without uv: `python3.14 -m venv .venv && .venv/bin/pip install -e . --group dev`
(pip 25.1 or newer), or `.venv/bin/pip install -r requirements.txt` for the runtime only.
macOS's own `python3` is too old.

### Settings: `.env`

```bash
cp .envexample .env
```

- **Paths:** set the six at the top (`NETRAINSIM_BIN`, `NETRAINSIM_OUTPUT_DIR`,
  `NODE_FILE`, `LINK_FILE`, `TRAIN_FILE`, `TRAIN_RETURN_FILE`) to the files above.
- **Comparison only:** `DRIVER_*` and `REAL_SPEED_LINK_FILE` are used by
  `main.py compare-driver` and nothing else.
- **Keep the `RL_*` lines.** Without them the code falls back to older defaults: the
  `target` rule, a pace penalty of 2 and the critic-based GAE advantage. Those are not the
  settings of the runs reported in [how-it-works.md](how-it-works.md).

### Check it

```bash
source .venv/bin/activate
python main.py check-env                      # --return-trip checks the return trip's env
```

It must print `OK`. If it fails, the problem is the simulator build or a path in `.env`.

## All commands

Run these with `.venv` active:


```bash
python main.py baselines                      # constant targets 10-100 %, forward → results/forward/baselines.json
python main.py baselines --return-trip        #                            return → results/return/baselines.json
python main.py baselines 71 72 73             # any targets, in % of the limit
mkdir -p logs
python main.py train 2>&1 | tee logs/train_run_$(date +%Y%m%d_%H%M%S).log
python main.py train --return-trip 2>&1 | tee logs/train_return_$(date +%Y%m%d_%H%M%S).log
python main.py evaluate                       # mean-action trip → results/forward/action_profile.csv + eval_summary.json
python main.py evaluate --stochastic --seed 0 # one sampled trip → *_stochastic.csv / .json
python main.py evaluate --return-trip         # the same for the return (and --return-trip --stochastic --seed 0)
python main.py plots                          # charts → results/<trip>/plots/*.png + .pdf
python main.py compare-driver                 # against NeTrainSim's own driver (--return-trip too)
python main.py speed-plan                     # the forward trip as a plan per 50 m → results/forward/speed_plan_50m.csv
python main.py speed-plan --return-trip       # → results/return/speed_plan_50m.csv
python main.py speed-plan --xlsx              # both trips → results/speed_plan_50m.xlsx (needs openpyxl: pip install -e ".[xlsx]")
python main.py reward-theory --quick          # reward checks before training (docs/development.md)
```

`python main.py --help` lists the commands and `python main.py <command> --help` explains
each one. After `pip install -e .` the same commands are also available as `erl <command>`
and `python -m erl <command>`.

- **Keep the `| tee`:** `main.py plots` reads the training curves from `logs/`.
- **Old checkpoints:** a training run refuses a `checkpoints/` folder that still holds
  `.pth` files, so move old ones away first.
- **Run settings:** each run writes its settings to `run_config.json` next to its
  checkpoints.
- **Not committed:** `results/`, `checkpoints/` and `logs/`.
- **Changed route, train or timetable:** re-run the baselines first. At least one constant
  target must arrive by the deadline; otherwise every trip is late and the agent learns
  nothing useful.

## Speed plan for a driver

`main.py speed-plan` turns the evaluated mean-action trip (`action_profile.csv`) into one row
per 50 m of track. The mean trip is the plan to follow; `--stochastic` uses the sampled
trip instead. `--bin` changes the 50 m.

- **CSV columns:** `from_m`, `to_m`, `clock_in`, `time_in_s`, `limit_kmh`, `target_pct`,
  `target_kmh`, `mode` (drive or coast), `speed_in_kmh`, `speed_out_kmh`, `stop`,
  `energy_kwh`, `grade_perc`, `curvature_perc`.
- **Excel workbook** (`--xlsx`): sheets Forward and Return, with these columns:
  - Time and Distance;
  - Speed limit, the model's chosen speed, Energy spent, Train speed and Drive / coast;
  - Grade (%) and Curvature (%).

  A Total row sums the energy.
- **Energy:** energy consumed, without regeneration, so the totals equal the evaluation's
  `energy_consumed_kwh`.
- **Grade and curvature:** come from the links file and are length-weighted over each
  50 m. Grade is in the direction of travel (+ uphill); curvature is 100 ÷ radius in m.
