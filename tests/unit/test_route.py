from pathlib import Path

import numpy as np
import pytest

from erl.route.geometry import load_route_xy, read_nodes_xy
from erl.route.links import Route, load_route, read_links_file
from erl.route.track import averaged, trip_track
from erl.route.trips import read_trip_path, trains_file_for, trip_of
from tests.conftest import ROUTE

LINKS = str(ROUTE / "linksFile_test.dat")
NODES = str(ROUTE / "nodesFile_test.dat")
FORWARD = str(ROUTE / "trainsFile_test.dat")
RETURN = str(ROUTE / "train_return_test.dat")


def test_read_links_file():
    links = read_links_file(LINKS)
    assert len(links) == 40
    first = links[0]
    assert first == {
        "link_id": 1,
        "from_node": 1,
        "to_node": 2,
        "length_m": 50.0,
        "speed_limit_mps": 12.0,
        "grade": 0.0,
        "curvature": 0.1,
    }


def test_route_summary():
    route = load_route(LINKS)
    assert route.length_m == pytest.approx(2000.0)
    assert route.max_speed_limit_mps == pytest.approx(20.0)
    assert route.max_abs_grade_pct == pytest.approx(1.5, abs=0.01)


def test_route_needs_links():
    with pytest.raises(ValueError, match="no links"):
        Route.from_links([])


def test_load_route_without_a_links_file_explains_what_to_set():
    with pytest.raises(FileNotFoundError, match="LINK_FILE is not set"):
        load_route("")


def test_route_xy():
    nodes = read_nodes_xy(NODES)
    assert nodes[2][0] == pytest.approx(50.0)
    chainage, xs, _ys = load_route_xy(NODES, LINKS)
    assert len(chainage) == len(xs) == 41
    assert chainage[-1] == pytest.approx(2000.0)
    assert np.interp(1000.0, chainage, xs) == pytest.approx(1000.0)


def test_trips():
    assert trip_of(RETURN) == "return"
    assert trip_of(FORWARD) == "forward"
    assert trains_file_for("return") == RETURN
    with pytest.raises(ValueError):
        trains_file_for("sideways")
    assert read_trip_path(RETURN) == [41, 1]


def test_trip_track_reverses_grade_on_the_return_trip():
    fwd, length = trip_track(LINKS, FORWARD)
    ret, length_ret = trip_track(LINKS, RETURN)
    assert length == length_ret == pytest.approx(2000.0)
    # the first stretch of the return trip is the last link, its grade reversed
    assert ret[0][2] == pytest.approx(-fwd[-1][2])
    assert averaged(fwd, 0.0, 50.0, 3) == pytest.approx(0.1)  # link 1's curvature
    assert averaged(fwd, 0.0, 100.0, 3) == pytest.approx(0.05)


def test_trip_track_refuses_links_out_of_order(tmp_path):
    lines = Path(LINKS).read_text().splitlines()
    lines[2], lines[3] = lines[3], lines[2]
    bad = tmp_path / "links.dat"
    bad.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="does not continue the route"):
        trip_track(str(bad), FORWARD)
