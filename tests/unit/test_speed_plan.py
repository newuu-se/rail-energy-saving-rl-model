import csv

import pytest

from erl.analysis.speed_plan.plan import FIELDS, build_plan, clock, write_csv

PROFILE_FIELDS = [
    "time_s", "position_m", "speed_mps", "speed_limit_mps",
    "action", "coasting", "energy_consumed_kwh_cum",
]  # fmt: skip


def write_profile(results_root, rows, trip="forward"):
    d = results_root / trip
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "action_profile.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PROFILE_FIELDS)
        w.writeheader()
        w.writerows(rows)


def uniform_trip(speed=10.0, length=2000.0, action=0.6, coast_from=None):
    """One row per second at a constant speed, 0.01 kWh per second."""
    rows, t = [], 0
    while t * speed < length:
        t += 1
        pos = min(t * speed, length)
        coasting = int(coast_from is not None and pos > coast_from)
        rows.append(
            {
                "time_s": t,
                "position_m": pos,
                "speed_mps": speed,
                "speed_limit_mps": 15.0,
                "action": 0.0 if coasting else action,
                "coasting": coasting,
                "energy_consumed_kwh_cum": 0.01 * t,
            }
        )
    return rows


def test_clock():
    assert clock(0) == "0:00:00"
    assert clock(3725.4) == "1:02:05"


def test_build_plan_rows(results_root):
    write_profile(results_root, uniform_trip(coast_from=1000.0))
    rows, info = build_plan("forward")
    assert len(rows) == 40  # 2,000 m in 50 m stretches
    assert set(rows[0]) == set(FIELDS)
    assert rows[0]["from_m"] == 0
    assert rows[-1]["to_m"] == 2000
    assert rows[0]["target_pct"] == 60.0
    assert rows[0]["target_kmh"] == pytest.approx(0.6 * 15 * 3.6, abs=0.05)
    assert rows[0]["mode"] == "drive"
    assert rows[-1]["mode"] == "coast"
    assert rows[-1]["target_pct"] == "coast"
    assert sum(r["energy_kwh"] for r in rows) == pytest.approx(info["energy_kwh"], abs=0.01)
    assert info["arrival_s"] == 200


def test_build_plan_refuses_another_route(results_root):
    write_profile(results_root, uniform_trip(length=1500.0))
    with pytest.raises(ValueError, match=r"the links file's route is 2000\.0 m"):
        build_plan("forward")


def test_build_plan_refuses_positions_going_backwards(results_root):
    rows = uniform_trip()
    rows[3]["position_m"] = 1.0
    write_profile(results_root, rows)
    with pytest.raises(ValueError, match="goes backwards"):
        build_plan("forward")


def test_write_csv(results_root):
    write_profile(results_root, uniform_trip())
    path = write_csv("forward", stochastic=False, bin_m=100.0)
    with open(path) as f:
        assert len(list(csv.DictReader(f))) == 20


def test_xlsx_has_a_sheet_per_trip(results_root):
    openpyxl = pytest.importorskip("openpyxl")
    from erl.analysis.speed_plan.xlsx_export import write_xlsx

    for trip in ("forward", "return"):
        write_profile(results_root, uniform_trip(), trip)
        (results_root / trip / "eval_summary.json").write_text('{"energy_consumed_kwh": 2.0}')
    path = write_xlsx(stochastic=False, bin_m=50.0)
    book = openpyxl.load_workbook(path)
    assert len(book.worksheets) == 2
    sheet = book.worksheets[0]
    assert sheet.max_row == 42  # header + 40 stretches + total
    assert str(sheet["E42"].value).startswith("=SUM(")
