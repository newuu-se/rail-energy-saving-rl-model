"""Reading settings from the environment, after loading the project's .env.

Unset or empty → the default; anything else must be a number, so a typo or a trailing
note in .env stops the run instead of silently using the default.
"""

import os

from dotenv import load_dotenv

from erl.config.root import PROJECT_ROOT

# The project's .env, whatever the working directory. Variables already set in the
# environment win over the file (python-dotenv's default).
load_dotenv(PROJECT_ROOT / ".env")


def env_float(name: str, default: float) -> float:
    """A numeric setting: the environment variable as a float, or the default."""
    value = os.environ.get(name)
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        raise ValueError(f"{name}={value!r} (environment or .env) is not a number") from None


def env_int(name: str, default: int) -> int:
    """A whole-number setting (read as a float, so "140.0" is fine, then truncated)."""
    return int(env_float(name, default))


def env_str(name: str, default: str = "") -> str:
    """A text setting: the environment variable, or the default when unset or empty."""
    return os.environ.get(name) or default


def env_choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    """A setting that must be one of choices (case and surrounding spaces ignored)."""
    value = (os.environ.get(name) or default).strip().lower()
    if value not in choices:
        allowed = " or ".join(repr(c) for c in choices)
        raise ValueError(f"{name}={value!r} (environment or .env) must be {allowed}")
    return value
