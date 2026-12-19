"""The two trips: forward (A→B, path 1→1503) and return (B→A, the reversed path)."""

from erl.config.external import TRAINS_FILE, TRAINS_FILE_RETURN
from erl.config.schedule import TRIPS

TRIP_NAMES = {"forward": "forward trip A→B", "return": "return trip B→A"}
TRIP_LABELS = {
    "forward": "A→B (Toshkent→Ho'jakent)",
    "return": "B→A return (Ho'jakent→Toshkent, path 1503→1)",
}


def trip_of(trains_file: str) -> str:
    """'forward' or 'return', from the trains file the trip runs on."""
    return "return" if trains_file == TRAINS_FILE_RETURN else "forward"


def trains_file_for(trip: str) -> str:
    """The trains file of a trip (TRAIN_FILE or TRAIN_RETURN_FILE)."""
    if trip not in TRIPS:
        raise ValueError(f"trip must be one of {TRIPS}, got {trip!r}")
    return TRAINS_FILE_RETURN if trip == "return" else TRAINS_FILE


def read_trip_path(trains_file: str) -> list[int]:
    """The node path of the (first) train in a trains file, e.g. [1, ..., 1503]."""
    with open(trains_file) as f:
        f.readline()  # description
        f.readline()  # count
        return [int(node) for node in f.readline().split()[1].split(",")]
