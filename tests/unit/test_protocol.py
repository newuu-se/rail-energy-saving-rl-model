import pytest

from erl.simulator.protocol import encode_command, parse_state_line


def test_encode_command_is_one_json_line():
    assert encode_command({"coast": True}) == '{"coast": true}\n'


def test_parse_state_line():
    assert parse_state_line('NTS_JSON {"speed_mps": 1.5}\n') == {"speed_mps": 1.5}
    assert parse_state_line("some log output") is None


def test_parse_state_line_rejects_broken_json():
    with pytest.raises(RuntimeError, match="Invalid simulator state JSON"):
        parse_state_line("NTS_JSON {broken")
