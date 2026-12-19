# Rail Energy-Saving RL Model Training

Trains an RL model that suggests target speeds to the driver of an electric train on the
Tashkent–Khodjikent line, so the train uses less energy and still arrives on time. It runs on
the [UzRailSim-Interactive](https://github.com/newuu-se/uzrail-interactive-simulator)
simulator; [erl-inference-server](https://github.com/newuu-se/erl-inference-server) serves
the trained policies.

## Setup

You need the simulator, built, and the route data. [docs/usage.md](docs/usage.md) explains how
to build the simulator; `.env` says where both are.

```bash
git clone https://github.com/newuu-se/uzrail-interactive-simulator NeTrainSim
git clone https://github.com/newuu-se/uzrail-route-data
git clone https://github.com/newuu-se/uzrail-energy-saving-rl-model
cd uzrail-energy-saving-rl-model
uv sync                    # Python 3.14; without uv: pip install -e . --group dev
cp .envexample .env        # set the simulator and route paths at the top; keep the RL_* lines
python main.py check-env   # must print OK
```

## Run

```bash
python main.py baselines                                # constant-speed trips to beat
mkdir -p logs
python main.py train 2>&1 | tee logs/train_run_$(date +%Y%m%d_%H%M%S).log
python main.py evaluate                                 # drive one trip with the trained policy
python main.py plots                                    # charts in results/<trip>/plots/
```

Add `--return-trip` for the other direction. `python main.py --help` lists all commands
(also `compare-driver`, `speed-plan`, `reward-theory`).

## Test

```bash
pytest && ruff check . && mypy   # no simulator needed
```

## More

- [docs/usage.md](docs/usage.md): every command and its outputs, the speed plan
- [docs/how-it-works.md](docs/how-it-works.md): action, reward, training, route, results
- [docs/development.md](docs/development.md): code layout, tests, CI
- [docs/policies.md](docs/policies.md): published policies, loading contract, releases

## Published policies

Trained policies are published as GitHub Releases (`policy-vX.Y.Z`), not committed. Layout,
loading contract and release steps: [docs/policies.md](docs/policies.md).
