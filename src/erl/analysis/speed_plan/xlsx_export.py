"""Both trips' speed plans in one Excel workbook (needs openpyxl)."""

import json
import os
import re
import zipfile

from erl.analysis.speed_plan.plan import build_plan, clock
from erl.config import paths
from erl.config.paths import results_dir
from erl.config.schedule import TRIPS


def write_xlsx(stochastic: bool, bin_m: float) -> str:
    """Both trips in one workbook, a sheet per trip. The energy total is a formula; its value is
    also stored in the file (computed here the same way), so viewers that do not calculate show it."""
    try:
        from openpyxl import Workbook
        from openpyxl.comments import Comment
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter
    except ImportError:
        raise SystemExit('the Excel export needs openpyxl: pip install -e ".[xlsx]"') from None

    suffix = "_stochastic" if stochastic else ""
    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    head_fill = PatternFill("solid", fgColor="EEF0F3")
    head_line = Border(bottom=Side(style="thin", color="9AA0A8"))
    wb = Workbook()
    cached = {}  # (sheet, cell) -> the value its formula computes

    def put(ws, cell, value, fmt=None, f=font):
        ws[cell] = value
        ws[cell].font = f
        if fmt:
            ws[cell].number_format = fmt

    def formula(ws, cell, text, value, fmt=None, f=font):
        put(ws, cell, text, fmt, f)
        cached[(ws.title, cell)] = value

    # (header, column width, number format, comment)
    cols = [
        (
            "Time (h:mm:ss)",
            15,
            "[h]:mm:ss",
            "Time after departure when the simulated train reached this distance.",
        ),
        (
            "Distance (m)",
            13,
            "#,##0",
            "Distance from the departure station. Each row is the 50 m of track starting here "
            "(the last row is shorter: it ends at the arrival station).",
        ),
        ("Speed limit (km/h)", 17, "0.0", "The lowest speed limit on this 50 m."),
        (
            "Model's chosen speed (km/h)",
            26,
            "0.0",
            "The continuous model's target here: its chosen share of the speed limit × the limit. It is a lower bound "
            "(floor rule): below it the train powers up to it; above it the train coasts. The model picks a new target "
            "every 15 s, so several rows share one target.",
        ),
        (
            "Energy spent (kWh)",
            18,
            "0.000",
            "Energy drawn by the train on this 50 m. Regenerated energy (braking) "
            "is not subtracted, so it is never negative; 0 where the train coasted or "
            "braked the whole 50 m.",
        ),
        (
            "Train speed (km/h)",
            18,
            "0.0",
            "The simulated train's speed when it reached this distance: the speed to be "
            "at here. When coasting it is above the chosen speed.",
        ),
        (
            "Drive / coast",
            13,
            None,
            "drive: power to the chosen speed and hold it. coast: throttle off, because the "
            "train was faster than the chosen speed. Braking for a lower limit or a station "
            "happens in either. More than half of the 50 m's seconds decide.",
        ),
        (
            "Grade (%)",
            11,
            "0.000",
            "The track's grade on this 50 m, in % in the direction of travel: + uphill, "
            "- downhill (1 % = 1 m rise per 100 m). Averaged over the 50 m, from the route's "
            "links file.",
        ),
        (
            "Curvature (%)",
            14,
            "0.000",
            "The track's curvature on this 50 m as NeTrainSim takes it: 100 / curve radius "
            "in m. 0 = straight; 0.500 = a 200 m radius curve. Averaged over the 50 m, from "
            "the route's links file.",
        ),
    ]
    infos = {}
    for n, trip in enumerate(TRIPS):
        out, info = build_plan(trip, stochastic, bin_m)
        infos[trip] = (out, info)
        ws = wb.active if n == 0 else wb.create_sheet()
        ws.title = trip.capitalize()
        for j, (name, width, _, note) in enumerate(cols, start=1):
            c = ws.cell(row=1, column=j, value=name)
            c.font, c.fill, c.border = bold, head_fill, head_line
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.comment = Comment(note, "speed_plan.py", width=320, height=120)
            ws.column_dimensions[get_column_letter(j)].width = width
        ws.row_dimensions[1].height = 30
        for i, r in enumerate(out, start=2):
            put(ws, f"A{i}", r["time_in_s"] / 86400, "[h]:mm:ss")
            put(ws, f"B{i}", r["from_m"], "#,##0")
            put(ws, f"C{i}", r["limit_kmh"], "0.0")
            put(ws, f"D{i}", r["target_kmh"], "0.0")
            put(ws, f"E{i}", r["energy_kwh"], "0.000")
            put(ws, f"F{i}", r["speed_in_kmh"], "0.0")
            put(ws, f"G{i}", r["mode"])
            put(ws, f"H{i}", r["grade_perc"], "0.000")
            put(ws, f"I{i}", r["curvature_perc"], "0.000")
        last = len(out) + 1
        tot = last + 1
        put(ws, f"A{tot}", "Total", f=bold)
        formula(
            ws, f"E{tot}", f"=SUM(E2:E{last})", round(sum(r["energy_kwh"] for r in out), 6), "0.000", bold
        )
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:I{last}"

    summaries = {}  # the evaluation's totals, to check the sheets' sums against
    for trip in TRIPS:
        with open(os.path.join(results_dir(trip), f"eval_summary{suffix}.json")) as f:
            summaries[trip] = json.load(f)

    dst = os.path.join(paths.RESULTS_DIR, f"speed_plan_{bin_m:g}m{suffix}.xlsx")
    wb.calculation.fullCalcOnLoad = True  # Excel and others recalculate the formulas when opening
    wb.save(dst)
    _store_formula_values(dst, [ws.title for ws in wb.worksheets], cached)
    for trip in TRIPS:
        out, info = infos[trip]
        print(
            f"{trip}: {len(out)} rows, {sum(r['energy_kwh'] for r in out):.1f} kWh "
            f"(evaluation {summaries[trip]['energy_consumed_kwh']:.1f} kWh), arrival {clock(info['arrival_s'])}"
        )
    print(f"→ {os.path.relpath(dst)}")
    return dst


def _store_formula_values(path: str, sheets: list, cached: dict) -> None:
    """openpyxl saves formulas without their values (<v/>); put the values computed here in, so
    that viewers which do not calculate (previews, pandas) show them. Excel recalculates anyway."""
    with zipfile.ZipFile(path) as z:
        parts = {name: z.read(name) for name in z.namelist()}
    for n, title in enumerate(sheets, start=1):
        name = f"xl/worksheets/sheet{n}.xml"
        xml = parts[name].decode("utf-8")

        def fill(m, title=title):
            value = cached[(title, m.group(2))]
            return (
                f"{m.group(1)}<v>{value!r}</v>" if isinstance(value, float) else f"{m.group(1)}<v>{value}</v>"
            )

        xml, count = re.subn(r'(<c r="([A-Z]+\d+)"[^>]*><f>[^<]*</f>)<v\s*/>', fill, xml)
        expected = sum(1 for s, _ in cached if s == title)
        if count != expected:
            raise RuntimeError(f"{name}: filled {count} formula values, expected {expected}")
        parts[name] = xml.encode("utf-8")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in parts.items():
            z.writestr(name, data)
