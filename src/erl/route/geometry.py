"""Where along the route a position is on the map (x, y), from the nodes file."""

import numpy as np

from erl.config.external import LINKS_FILE, NODES_FILE


def read_nodes_xy(nodes_file: str) -> dict[int, tuple[float, float]]:
    """Node id → (x, y) in metres. The nodes file's second line holds the x and y scale
    factors that convert its coordinates to metres."""
    nodes: dict[int, tuple[float, float]] = {}
    with open(nodes_file) as f:
        f.readline()  # description
        _count, x_scale, y_scale = (float(v) for v in f.readline().split()[:3])
        for line in f:
            parts = line.split()
            if len(parts) >= 3:
                nodes[int(parts[0])] = (float(parts[1]) * x_scale, float(parts[2]) * y_scale)
    return nodes


def load_route_xy(
    nodes_file: str = NODES_FILE, links_file: str = LINKS_FILE
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map distance along the route (forward direction, from the first link) to (x, y).

    Returns three parallel arrays (chainage_m, x_m, y_m) for np.interp. The links file
    lists the route's links in order."""
    nodes = read_nodes_xy(nodes_file)
    chainage: list[float] = [0.0]
    xs: list[float] = []
    ys: list[float] = []
    with open(links_file) as f:
        f.readline()  # description
        f.readline()  # count / scales
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            from_id, to_id, length = int(parts[1]), int(parts[2]), float(parts[3])
            if not xs:
                xs.append(nodes[from_id][0])
                ys.append(nodes[from_id][1])
            chainage.append(chainage[-1] + length)
            xs.append(nodes[to_id][0])
            ys.append(nodes[to_id][1])
    return np.array(chainage), np.array(xs), np.array(ys)
