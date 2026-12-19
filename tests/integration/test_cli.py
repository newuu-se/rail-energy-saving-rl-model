"""`python main.py ...` end to end, against the fake simulator, in a temporary work dir."""

import json

import pytest

from tests.conftest import run_cli

COMMANDS = [
    "check-env", "train", "evaluate", "baselines", "plots",
    "speed-plan", "compare-driver", "reward-theory",
]  # fmt: skip


def ok(result):
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_help_lists_every_command(cli_work_dir):
    out = ok(run_cli("--help", work_dir=cli_work_dir))
    for command in COMMANDS:
        assert command in out


@pytest.mark.parametrize("command", COMMANDS)
def test_help_of_each_command_needs_no_route_data(cli_work_dir, command):
    no_route = {"LINK_FILE": "", "NODE_FILE": "", "TRAIN_FILE": "", "TRAIN_RETURN_FILE": ""}
    ok(run_cli(command, "--help", work_dir=cli_work_dir, env=no_route))


def test_no_command_prints_usage_and_fails(cli_work_dir):
    assert run_cli(work_dir=cli_work_dir).returncode != 0


def test_check_env(cli_work_dir):
    ok(run_cli("check-env", work_dir=cli_work_dir))


def test_evaluate_without_a_checkpoint_explains(cli_work_dir):
    result = run_cli("evaluate", work_dir=cli_work_dir)
    assert result.returncode != 0
    assert "checkpoint" in (result.stdout + result.stderr).lower()


def test_plots_with_no_results_say_what_to_run(cli_work_dir):
    out = ok(run_cli("plots", work_dir=cli_work_dir))
    assert "main.py baselines" in out


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """baselines → train → evaluate (mean and sampled) on the forward trip."""
    work = tmp_path_factory.mktemp("pipeline") / "ERL-pipeline"
    work.mkdir()
    ok(run_cli("baselines", "100", "80", "60", work_dir=work))
    log = work / "logs" / "train_run_test.log"
    log.parent.mkdir(exist_ok=True)
    log.write_text(ok(run_cli("train", "--seed", "0", "--save-every", "0", work_dir=work, timeout=900)))
    ok(run_cli("evaluate", work_dir=work))
    ok(run_cli("evaluate", "--stochastic", "--seed", "1", work_dir=work))
    return work


@pytest.mark.slow
def test_pipeline_outputs(pipeline):
    results = pipeline / "results" / "forward"
    baselines = json.loads((results / "baselines.json").read_text())
    assert [r["action"] for r in baselines["records"]] == [0.6, 0.8, 1.0]  # sorted
    config = json.loads((pipeline / "checkpoints" / "run_config.json").read_text())
    assert config["trip"] == "forward"
    assert config["target_semantics"] == "floor"
    assert (pipeline / "checkpoints" / "policy_best.pth").is_file()
    summary = json.loads((results / "eval_summary.json").read_text())
    assert summary["arrived"]
    assert (results / "action_profile_stochastic.csv").is_file()


@pytest.mark.slow
def test_training_refuses_a_used_checkpoint_folder(pipeline):
    result = run_cli("train", work_dir=pipeline)
    assert result.returncode != 0
    assert "still holds" in result.stdout + result.stderr


@pytest.mark.slow
def test_plots(pipeline):
    ok(run_cli("plots", work_dir=pipeline))
    plots = pipeline / "results" / "forward" / "plots"
    pngs = {p.stem for p in plots.glob("*.png")}
    assert any("training" in p for p in pngs), pngs
    assert any("speed" in p for p in pngs), pngs


@pytest.mark.slow
def test_speed_plan(pipeline):
    ok(run_cli("speed-plan", work_dir=pipeline))
    lines = (pipeline / "results" / "forward" / "speed_plan_50m.csv").read_text().splitlines()
    assert len(lines) == 41  # header + 2,000 m / 50 m


@pytest.mark.slow
def test_compare_driver(pipeline):
    ok(run_cli("compare-driver", work_dir=pipeline))
    table = json.loads((pipeline / "results" / "forward" / "compare_driver.json").read_text())
    assert len(table) > 0


@pytest.mark.slow
def test_reward_theory_quick_with_the_checkpoint(pipeline):
    ckpt = pipeline / "checkpoints" / "policy_best.pth"
    args = ("reward-theory", "--quick", "--trip", "forward", "--workers", "2", "--checkpoint", str(ckpt))
    ok(run_cli(*args, work_dir=pipeline, timeout=900))
    assert (pipeline / "results" / "forward" / "reward_theory.json").is_file()
