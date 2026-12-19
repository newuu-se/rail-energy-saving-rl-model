"""The repository root (where .env and the source live)."""

from pathlib import Path

# src/erl/config/root.py → the repository root
PROJECT_ROOT = Path(__file__).resolve().parents[3]
