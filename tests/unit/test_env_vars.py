import pytest

from erl.config.env_vars import env_choice, env_float, env_int, env_str


def test_env_float(monkeypatch):
    monkeypatch.delenv("ERL_T", raising=False)
    assert env_float("ERL_T", 1.5) == 1.5
    monkeypatch.setenv("ERL_T", "")
    assert env_float("ERL_T", 1.5) == 1.5
    monkeypatch.setenv("ERL_T", "2.25")
    assert env_float("ERL_T", 1.5) == 2.25


def test_env_float_refuses_a_typo_instead_of_using_the_default(monkeypatch):
    monkeypatch.setenv("ERL_T", "3.0  # weight")
    with pytest.raises(ValueError, match="is not a number"):
        env_float("ERL_T", 1.0)


def test_env_int_and_str(monkeypatch):
    monkeypatch.setenv("ERL_T", "140.0")
    assert env_int("ERL_T", 1) == 140
    monkeypatch.setenv("ERL_S", "")
    assert env_str("ERL_S", "dflt") == "dflt"


def test_env_choice(monkeypatch):
    monkeypatch.setenv("ERL_C", " Floor ")
    assert env_choice("ERL_C", "target", ("target", "floor")) == "floor"
    monkeypatch.setenv("ERL_C", "brake")
    with pytest.raises(ValueError, match="must be 'target' or 'floor'"):
        env_choice("ERL_C", "target", ("target", "floor"))
