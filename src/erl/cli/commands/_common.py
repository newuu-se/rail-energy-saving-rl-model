"""Arguments several commands share."""

import argparse


def add_return_trip(parser: argparse.ArgumentParser, what: str = "the B→A return trip") -> None:
    parser.add_argument("--return-trip", action="store_true", help=what)


def trip_of_args(args: argparse.Namespace) -> str:
    return "return" if args.return_trip else "forward"
