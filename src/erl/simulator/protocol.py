"""The interactive protocol (-I) between this package and NeTrainSim.

stdin, one JSON object per line, one per simulated second:
    {"coast": true}              throttle off, roll on resistance and grade
    {"target_frac": 0.734}       drive to and hold 73.4 % of the current speed limit
stdout, one line per second, prefixed by STATE_PREFIX (other lines are log output):
    NTS_JSON {"timestep": 42, "speed_mps": 15.3, "position_m": 1230.0, ...}
"""

import json

STATE_PREFIX = "NTS_JSON "


def encode_command(command: dict) -> str:
    """One command as the line the simulator reads."""
    return json.dumps(command) + "\n"


def parse_state_line(line: str) -> dict | None:
    """The state in an output line, or None when the line is not a state line."""
    line = line.strip()
    if not line.startswith(STATE_PREFIX):
        return None
    raw_json = line[len(STATE_PREFIX) :]
    try:
        return json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid simulator state JSON: {raw_json}") from exc
