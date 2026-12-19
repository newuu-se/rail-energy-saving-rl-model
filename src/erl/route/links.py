"""The links file: NeTrainSim's route segments, in route order.

Format (ASCII, tab-separated): a description line, a "<count> <lengthScale>
<speedScale>" line, then one link per line:

    <id> <from> <to> <length_m> <speed_mps> <signalNo> <grade_pct> <curvature>
    <directions> <speedVariation> <hasCatenary>
"""

import functools
from dataclasses import dataclass

from erl.config.external import LINKS_FILE


def read_links_file(path: str) -> list[dict]:
    """The links of a links file, in file order: link_id, from_node, to_node,
    length_m, speed_limit_mps, grade (%) and curvature."""
    with open(path) as f:
        rows = [line.split() for line in f.readlines()[2:] if line.strip()]
    return [
        {
            "link_id": int(row[0]),
            "from_node": int(row[1]),
            "to_node": int(row[2]),
            "length_m": float(row[3]),
            "speed_limit_mps": float(row[4]),
            "grade": float(row[6]),
            "curvature": float(row[7]),
        }
        for row in rows
    ]


@dataclass(frozen=True)
class Route:
    """What the environment needs to know about the route: its length and the
    largest speed limit and grade (the observation's normalisers)."""

    length_m: float
    max_speed_limit_mps: float
    max_abs_grade_pct: float

    @classmethod
    def from_links(cls, links: list[dict]) -> Route:
        if not links:
            raise ValueError("the links file holds no links")
        return cls(
            length_m=sum(link["length_m"] for link in links),
            max_speed_limit_mps=max(link["speed_limit_mps"] for link in links),
            max_abs_grade_pct=max(abs(link["grade"]) for link in links),
        )


@functools.cache
def load_route(links_file: str = LINKS_FILE) -> Route:
    """The route of a links file, read once per process (default: LINK_FILE)."""
    if not links_file:
        raise FileNotFoundError(
            "LINK_FILE is not set: point it (environment or .env) at the route's links "
            "file from the train-routes checkout"
        )
    return Route.from_links(read_links_file(links_file))
