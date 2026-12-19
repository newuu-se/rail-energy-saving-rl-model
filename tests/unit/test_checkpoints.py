import json

import pytest
import torch

from erl.agent import checkpoints
from erl.agent.policy import build_algorithm, choose_action, sigma_a
from erl.config.training import SIGMA_INIT_A


def test_find_latest_checkpoint_prefers_best_then_final_then_last_epoch(tmp_path):
    with pytest.raises(FileNotFoundError):
        checkpoints.find_latest_checkpoint(tmp_path / "none")
    with pytest.raises(FileNotFoundError):
        checkpoints.find_latest_checkpoint(tmp_path)
    for name in ("policy_epoch010.pth", "policy_epoch020.pth"):
        (tmp_path / name).touch()
    assert checkpoints.find_latest_checkpoint(tmp_path).endswith("policy_epoch020.pth")
    (tmp_path / "policy_final.pth").touch()
    assert checkpoints.find_latest_checkpoint(tmp_path).endswith("policy_final.pth")
    (tmp_path / "policy_best.pth").touch()
    assert checkpoints.find_latest_checkpoint(tmp_path).endswith("policy_best.pth")


def test_checkpoint_semantics_default_to_target(tmp_path):
    ckpt = str(tmp_path / "policy_best.pth")
    assert checkpoints.checkpoint_semantics(ckpt) == "target"
    (tmp_path / "run_config.json").write_text('{"target_semantics": "floor"}')
    assert checkpoints.checkpoint_semantics(ckpt) == "floor"


def test_refuses_a_folder_with_old_checkpoints(tmp_path):
    checkpoints.ensure_fresh_checkpoint_dir(tmp_path / "new")
    (tmp_path / "new" / "policy_best.pth").touch()
    with pytest.raises(RuntimeError, match="still holds 1 checkpoints"):
        checkpoints.ensure_fresh_checkpoint_dir(tmp_path / "new")


def test_run_config_has_what_the_inference_server_reads(tmp_path):
    config = checkpoints.run_config("return", 0.75, seed=3)
    checkpoints.write_run_config(tmp_path, config)
    stored = json.loads((tmp_path / "run_config.json").read_text())
    assert stored["trip"] == "return"
    assert stored["target_semantics"] == "floor"
    assert stored["deadline_s"] == 200
    assert stored["seed"] == 3


def test_save_and_load_a_policy(tmp_path, capsys):
    algorithm = build_algorithm(mu_init_a=0.8)
    path = tmp_path / "policy_best.pth"
    torch.save(algorithm.state_dict(), path)
    (tmp_path / "run_config.json").write_text('{"target_semantics": "target"}')
    policy = checkpoints.load_policy(str(path))
    assert "WARNING" in capsys.readouterr().out  # trained under other semantics
    a = choose_action(policy, torch.zeros(19).numpy(), stochastic=False)
    assert a == pytest.approx(0.8, abs=0.01)


def test_load_policy_refuses_a_checkpoint_of_another_kind(tmp_path):
    path = tmp_path / "old.pth"
    torch.save({"actor.weight": torch.zeros(1)}, path)
    with pytest.raises(ValueError, match="not a checkpoint of this continuous policy"):
        checkpoints.load_policy(str(path))


def test_policy_starts_at_the_configured_mean_and_noise():
    algorithm = build_algorithm(mu_init_a=0.85)
    assert sigma_a(algorithm) == pytest.approx(SIGMA_INIT_A)
    for _ in range(3):
        obs = torch.rand(19).numpy()
        assert choose_action(algorithm.policy, obs, stochastic=False) == pytest.approx(0.85, abs=0.01)
