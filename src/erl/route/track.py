"""The track of one trip in its own direction: grade and curvature by distance from
departure."""

import bisect

from erl.route.trips import read_trip_path

# (start m, end m, grade % in the direction of travel, curvature %)
Segment = tuple[float, float, float, float]


def trip_track(links_file: str, trains_file: str) -> tuple[list[Segment], float]:
    """The trip's track as (link start, link end, grade, curvature) in the trip's own
    distance from departure, grade signed in the direction of travel, and the trip's
    length. The links file lists the route's links in order; a link's grade is stored
    from its from-node to its to-node and reverses the other way (NetLink::setGrade).
    The trains file names the trip's first and last node."""
    with open(links_file) as f:
        f.readline()  # description
        f.readline()  # count / scales
        links = [p for p in (line.split() for line in f) if len(p) >= 8]
    chainage, node_at, grades, curves = [0.0], {int(links[0][1]): 0.0}, [], []
    for p in links:
        if int(p[1]) not in node_at or node_at[int(p[1])] != chainage[-1]:
            raise ValueError(f"links file: link {p[0]} does not continue the route")
        chainage.append(chainage[-1] + float(p[3]))
        node_at[int(p[2])] = chainage[-1]
        grades.append(float(p[6]))
        curves.append(float(p[7]))
    path = read_trip_path(trains_file)
    a, b = node_at[path[0]], node_at[path[-1]]
    sign = 1.0 if b > a else -1.0
    segs = []
    for k in range(len(grades)):
        s0, s1 = sign * (chainage[k] - a), sign * (chainage[k + 1] - a)
        lo, hi = min(s0, s1), max(s0, s1)
        if hi > 0 and lo < abs(b - a):
            segs.append((lo, hi, sign * grades[k], curves[k]))
    segs.sort()
    return segs, abs(b - a)


def averaged(segs: list[Segment], lo: float, hi: float, k: int) -> float:
    """Length-weighted mean of field k (2 grade, 3 curvature) of the track between lo
    and hi."""
    i = max(bisect.bisect_right([s[0] for s in segs], lo) - 1, 0)
    total = weight = 0.0
    while i < len(segs) and segs[i][0] < hi:
        w = min(hi, segs[i][1]) - max(lo, segs[i][0])
        if w > 0:
            total, weight = total + w * segs[i][k], weight + w
        i += 1
    return total / weight if weight else 0.0
