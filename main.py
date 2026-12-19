"""The application: one entry point for every task of this project.

    python main.py --help                  the commands
    python main.py <command> --help        one command's options

Works from a plain checkout (no install needed): it puts src/ on the import path.
After `pip install -e .` the same commands are also available as `erl <command>`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from erl.cli import main

if __name__ == "__main__":
    sys.exit(main())
