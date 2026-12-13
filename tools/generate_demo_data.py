"""
generate_demo_data.py - Synthetic thermal probe wafer readings for trying the analyzer.

Every number here is made up. The model is the same one the analyzer fits, plus a few
effects that real measurements show, so every part of the tool has something to find:

  T(x, y, t) = setpoint + offset + b*r^2 + c*x + d*y + local cold spot
               + exponential approach to steady state + sensor noise

Usage
  python tools/generate_demo_data.py                 # writes demo/*.tsv (paste into the window)
  python tools/generate_demo_data.py --db demo.db    # also builds a database with several weekly
                                                     # runs, so the History and Trend tabs have data

Each .tsv file is laid out like an Excel sheet: times across the top, one row per channel.
Open it in a text editor or Excel, select everything, copy, and press the paste button
in the 「輸入讀值」 tab.
"""

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# Same 13-point example layout as the analyzer (units of wafer radius).
LAYOUT = [
    (1, 0.000, 0.000), (2, -0.354, -0.354), (3, -0.354, 0.354), (4, 0.354, 0.354),
    (5, 0.354, -0.354), (6, -0.550, 0.000), (7, 0.000, 0.550), (8, 0.550, 0.000),
    (9, 0.000, -0.550), (10, -0.636, -0.636), (11, -0.636, 0.636), (12, 0.636, 0.636),
    (13, 0.636, -0.636),
]


def simulate(setpoint, week=0, n_readings=6, step_min=5, start="09:00", seed=0):
    """Readings for one run. `week` slowly grows a local cold spot near CH10, the kind of
    drift the Trend tab is meant to catch. Returns (times, {channel: [values]})."""
    rng = np.random.default_rng(seed)
    offset = -0.8           # whole wafer sits a little below the setpoint
    b = -0.6                # edge cooler than center
    c, d = 0.15, 0.45       # one-sided gradient, mostly along y
    spot_xy, spot_w = (-0.636, -0.636), 0.25
    spot_depth = -0.15 - 0.12 * week
    tau = 8.0               # minutes; readings start before full steady state
    h0, m0 = map(int, start.split(":"))
    t = np.arange(n_readings) * step_min
    times = [f"{(h0 + (m0 + k) // 60) % 24:02d}:{(m0 + k) % 60:02d}" for k in t]
    readings = {}
    for ch, x, y in LAYOUT:
        r2 = x * x + y * y
        spot = spot_depth * np.exp(-((x - spot_xy[0]) ** 2 + (y - spot_xy[1]) ** 2) / spot_w ** 2)
        steady = setpoint + offset + b * r2 + c * x + d * y + spot
        approach = -0.25 * np.exp(-(t + 10) / tau)
        noise_sd = 0.06 if ch == 7 else 0.012     # one noisy sensor, flagged as "Noisy"
        values = steady + approach + rng.normal(0, noise_sd, len(t))
        readings[ch] = [f"{v:.2f}" for v in values]
    return times, readings


def to_tsv(times, readings, title):
    lines = [title, "\t" + "\t".join(times)]
    lines += [f"CH{ch}\t" + "\t".join(v) for ch, v in readings.items()]
    return "\n".join(lines) + "\n"


def build_db(path, weeks=6, setpoints=(60.0, 80.0), tool="DEMO-1"):
    sys.path.insert(0, str(ROOT))
    import wafer_temp_gui as w          # needs tkinter only for import; no window is opened

    store = w.Store(path)
    channels, _ = store.get_channels()
    first = dt.date(2026, 1, 5)
    for k in range(weeks):
        day = (first + dt.timedelta(weeks=k)).isoformat()
        for j, sp in enumerate(setpoints):
            times, readings = simulate(sp, week=k, seed=100 * k + j)
            rec = {"date": day, "tool": tool, "setpoint_C": sp, "note": "synthetic demo data",
                   "times": times, "readings": {str(ch): v for ch, v in readings.items()}}
            mid = store.save_measurement(rec)
            t, values = w.build_dataset(times, readings)
            res, fit = w.analyze(t, values, channels, sp)
            store.save_result(mid, res, fit, {"last": 3, "band": 0.1}, sp)
    return store


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "demo"), help="folder for the .tsv files")
    ap.add_argument("--db", help="also build a demo SQLite database at this path")
    ap.add_argument("--weeks", type=int, default=6, help="number of weekly runs in the database")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for sp in (60, 80):
        times, readings = simulate(sp, week=0, seed=sp)
        (out / f"demo_readings_{sp}C.tsv").write_text(to_tsv(times, readings, f"{sp}C"), encoding="utf-8")
    print(f"wrote demo readings to {out}")
    if args.db:
        build_db(args.db, weeks=args.weeks)
        print(f"wrote demo database {args.db} ({args.weeks} weekly runs x 2 setpoints)")


if __name__ == "__main__":
    main()
