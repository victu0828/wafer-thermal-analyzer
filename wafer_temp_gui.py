# =============================================================================
#  Wafer Thermal Analyzer
#  Vic Tu, 2026. Released under the MIT License.
# =============================================================================

"""
wafer_temp_gui.py - Thermal probe wafer analysis with a GUI and an SQLite history (v2.5).

v2.5: add/remove channels in 「通道座標」 (kept in sync with 「輸入讀值」); "還原預設座標";
      開新紀錄 jumps to the input tab; and an "Info" tab.

Same window as v1 (paste readings, Analyze, Export), but every measurement and its
analysis result is kept in one SQLite database next to this script:

  wafer_temp.db   channels, measurements, times, readings, results, per-channel results

New tabs:
  歷史紀錄   list / load / delete past runs, import v1 .json records, back up the database
  趨勢       per-channel deviation from the wafer mean over dates (early-warning heatmap)

Do not open or edit wafer_temp.db with other tools while the window is running.
Use "備份資料庫" to make a copy.

Start:   python wafer_temp_gui.py     (or double-click run_windows.bat / WaferTemp.exe)
Needs:   pip install numpy pandas matplotlib     (tkinter and sqlite3 come with Python)
"""

import datetime as dt
import json
import re
import sqlite3
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

# When packed into an .exe (PyInstaller), __file__ points to a temporary folder, so keep
# the database and results next to the .exe instead.
if getattr(sys, "frozen", False):
    APP_DIR = Path(sys.executable).resolve().parent
else:
    APP_DIR = Path(__file__).resolve().parent

# Example 13-point sensor layout in units of wafer radius (notch = +y).
# Replace it with the coordinates of your own sensor wafer in the "通道座標" tab;
# the values are then kept in the database.
DEFAULT_CHANNELS = [
    (1, 0.000, 0.000, "center"),
    (2, -0.354, -0.354, "inner"), (3, -0.354, 0.354, "inner"),
    (4, 0.354, 0.354, "inner"), (5, 0.354, -0.354, "inner"),
    (6, -0.550, 0.000, "outer"), (7, 0.000, 0.550, "outer"),
    (8, 0.550, 0.000, "outer"), (9, 0.000, -0.550, "outer"),
    (10, -0.636, -0.636, "outer"), (11, -0.636, 0.636, "outer"),
    (12, 0.636, 0.636, "outer"), (13, 0.636, -0.636, "outer"),
]

APP_VERSION = "2.5"
APP_AUTHOR = "Vic Tu"

TIME_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*$")
CH_RE = re.compile(r"^\s*ch\s*(\d+)\s*$", re.IGNORECASE)
RING_ORDER = {"center": 0, "inner": 1, "outer": 2}
STATUS_COLORS = {"Stable": "#2e7d32", "Not stable": "#c62828",
                 "Check data": "#ef6c00", "Noisy": "#6a1b9a"}
BAD_BG, OK_BG = "#ffd7d7", "white"


# ---------------------------------------------------------------------------
# Analysis (no window code here, so it can be tested on its own)
# ---------------------------------------------------------------------------

class InputError(Exception):
    """A problem with the entered data, shown to the user as a message."""


def parse_time(text):
    m = TIME_RE.match(str(text))
    if not m:
        return None
    h, mi, s = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
    if h > 23 or mi > 59 or s > 59:
        return None
    return h * 60 + mi + s / 60


def to_number(text):
    try:
        return float(str(text).strip())
    except ValueError:
        return None


def build_dataset(times, readings):
    """times: list of 'HH:MM' strings; readings: {channel: [value strings]}.
    Drops columns that are completely empty. Returns minutes and {channel: np.array}.
    Raises InputError listing every bad cell."""
    keep = [j for j, t in enumerate(times)
            if str(t).strip() or any(str(v[j]).strip() for v in readings.values())]
    if len(keep) < 2:
        raise InputError("至少需要兩個時間點的讀值。")
    problems = []
    minutes = []
    for j in keep:
        m = parse_time(times[j])
        if m is None:
            problems.append(f"第 {j + 1} 欄的時間「{times[j]}」看不懂，請用 HH:MM，例如 16:20。")
        minutes.append(m)
    values = {}
    for ch, row in readings.items():
        arr = []
        for j in keep:
            v = to_number(row[j])
            if v is None:
                problems.append(f"CH{ch} 第 {j + 1} 欄「{row[j]}」不是數字或是空白。")
            arr.append(v)
        values[ch] = arr
    if problems:
        raise InputError("\n".join(problems[:15]) + ("\n……" if len(problems) > 15 else ""))
    # Readings that run past midnight: keep time increasing.
    t = []
    offset = 0.0
    for i, m in enumerate(minutes):
        if i and m + offset < t[-1]:
            offset += 24 * 60
        t.append(m + offset)
    t = np.array(t) - t[0]
    if np.any(np.diff(t) <= 0):
        raise InputError("時間要由早到晚排列，而且不能重複。")
    return t, {ch: np.array(v, float) for ch, v in values.items()}


def fit_model(x, y, temp):
    """T = a + b*r^2 + c*x + d*y, least squares."""
    X = np.column_stack([np.ones(len(x)), x**2 + y**2, x, y])
    coef, *_ = np.linalg.lstsq(X, temp, rcond=None)
    return coef, X @ coef


def loocv_rmse(x, y, temp):
    """Leave-one-out: fit without each channel, predict it. Small = model generalizes."""
    if len(x) < 6:
        return np.nan
    errs = []
    for i in range(len(x)):
        m = np.ones(len(x), bool)
        m[i] = False
        coef, _ = fit_model(x[m], y[m], temp[m])
        pred = coef @ np.array([1, x[i]**2 + y[i]**2, x[i], y[i]])
        errs.append(temp[i] - pred)
    return float(np.sqrt(np.mean(np.square(errs))))


def status_of(r, band):
    if r["suspiciously_linear"]:
        return "Check data"
    if r["noise_C"] > band / 2:
        return "Noisy"
    if abs(r["drift_over_window_C"]) > band:
        return "Not stable"
    return "Stable"


def analyze(t, values, channels, setpoint, last=3, band=0.1):
    """Per-channel statistics plus the radial + tilt model fit."""
    pos = {c["channel"]: c for c in channels}
    missing = [ch for ch in values if ch not in pos]
    if missing:
        raise InputError("這些通道沒有座標：" + "、".join(f"CH{c}" for c in missing)
                         + "\n請到「通道座標」分頁補上。")
    last = max(1, min(last, len(t)))
    rows = []
    for ch, v in sorted(values.items()):
        slope = np.polyfit(t, v, 1)[0]
        steps = np.diff(v)
        too_linear = bool(len(steps) >= 3 and np.ptp(steps) < 0.005 and abs(steps.mean()) > 0.005)
        detrended = v - np.polyval(np.polyfit(t, v, 1), t) if len(v) >= 3 else v - v.mean()
        steady = v[-last:].mean()
        rows.append({
            "channel": ch, "ring": pos[ch].get("ring", ""),
            "x": float(pos[ch]["x"]), "y": float(pos[ch]["y"]),
            "steady_C": steady,
            "drift_C_per_h": slope * 60,
            "drift_over_window_C": slope * (t[-1] - t[0]),
            "noise_C": float(detrended.std(ddof=1)) if len(v) > 2 else 0.0,
            "suspiciously_linear": too_linear,
        })
    res = pd.DataFrame(rows)
    coef, pred = fit_model(res.x.to_numpy(), res.y.to_numpy(), res.steady_C.to_numpy())
    res["model_C"] = pred
    res["residual_C"] = res.steady_C - pred
    ss_res = float((res.residual_C**2).sum())
    ss_tot = float(((res.steady_C - res.steady_C.mean())**2).sum())
    fit = {"a": coef[0], "b": coef[1], "c": coef[2], "d": coef[3],
           "r2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
           "rms_resid": float(np.sqrt((res.residual_C**2).mean())),
           "loocv_rmse": loocv_rmse(res.x.to_numpy(), res.y.to_numpy(), res.steady_C.to_numpy())}
    res["status"] = [status_of(r, band) for _, r in res.iterrows()]
    return res, fit


def headline(res, sp, band):
    v = res.steady_C
    n_stable = int((res.status == "Stable").sum())
    cold = int(res.loc[v.idxmin(), "channel"])
    hot = int(res.loc[v.idxmax(), "channel"])
    counts = res.status.value_counts()
    stab = (f"all {len(res)} channels stable (drift within ±{band:g} °C)" if n_stable == len(res)
            else f"{n_stable} of {len(res)} channels stable"
            + "".join(f", {counts[k]} {k.lower()}" for k in ("Not stable", "Noisy", "Check data") if k in counts))
    return (f"Setpoint {sp:g} °C: {stab}; mean {v.mean():.2f} °C ({v.mean() - sp:+.2f} vs setpoint), "
            f"range {v.max() - v.min():.2f} °C (coolest CH{cold}, warmest CH{hot}).")


def report_text(meta, res, fit, n_readings, last, band):
    sp = meta["setpoint_C"]
    v = res.steady_C
    lines = [
        f"Date {meta['date']}   Tool {meta['tool'] or '-'}   Setpoint {sp:g} °C   "
        f"{n_readings} readings, steady state = mean of last {last}",
        headline(res, sp, band),
        "",
        f"Model T = a + b·r² + c·x + d·y",
        f"  a = {fit['a']:.3f}   b = {fit['b']:+.3f} (radial)   c = {fit['c']:+.3f} (x tilt)   d = {fit['d']:+.3f} (y tilt)",
        f"  R² = {fit['r2']:.3f}   RMS residual = {fit['rms_resid']:.3f} °C   "
        f"LOOCV RMSE = {fit['loocv_rmse']:.3f} °C",
    ]
    if fit["b"] != 0:
        # Where the fitted surface peaks (or bottoms out), from d/dx = d/dy = 0.
        x0, y0 = -fit["c"] / (2 * fit["b"]), -fit["d"] / (2 * fit["b"])
        kind = "hottest" if fit["b"] < 0 else "coolest"
        lines.append(f"  Model {kind} point at x = {x0:+.2f}, y = {y0:+.2f}"
                     + ("  (outside the measured area)" if np.hypot(x0, y0) > np.hypot(res.x, res.y).max() else ""))
    if fit["loocv_rmse"] > 2 * fit["rms_resid"] > 0:
        lines.append("  Note: LOOCV RMSE is much larger than the RMS residual; the fit may lean on one or two channels.")
    lines += ["", "Channel  Ring    Steady °C  Offset °C  Drift °C/h  Noise σ  Residual  Status"]
    for _, r in res.sort_values("channel").iterrows():
        lines.append(f"CH{int(r.channel):<6} {r.ring:<7} {r.steady_C:9.2f}  {r.steady_C - sp:+9.2f}  "
                     f"{r.drift_C_per_h:+10.3f}  {r.noise_C:7.3f}  {r.residual_C:+8.2f}  {r.status}")
    flagged = res[res.status != "Stable"]
    if len(flagged):
        lines += ["", "Flags:"]
        for _, r in flagged.iterrows():
            why = {"Check data": "identical steps every reading; check that the values came from the instrument",
                   "Noisy": f"scatter after removing drift > {band / 2:g} °C",
                   "Not stable": f"drift over the window > {band:g} °C; consider waiting longer"}[r.status]
            lines.append(f"  CH{int(r.channel)}: {r.status} ({why})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Figures (matplotlib Figure objects: shown in the window and saved on export)
# ---------------------------------------------------------------------------

def fig_map(res, fit, sp, radius):
    vmin, vmax = res.steady_C.min(), res.steady_C.max()
    fig = Figure(figsize=(11, 5.2), layout="constrained")
    ax = fig.subplots(1, 2)
    ax[0].scatter(res.x, res.y, c=res.steady_C, cmap="coolwarm", s=700,
                  vmin=vmin, vmax=vmax, edgecolors="k")
    for _, r in res.iterrows():
        ax[0].text(r.x, r.y, f"{int(r.channel)}\n{r.steady_C:.2f}", ha="center", va="center", fontsize=8)
    ax[0].set_title(f"Measured, steady state (setpoint {sp:g} °C)")
    r_max = np.sqrt(res.x**2 + res.y**2).max()
    g = np.linspace(-radius, radius, 300)
    gx, gy = np.meshgrid(g, g)
    m = fit["a"] + fit["b"] * (gx**2 + gy**2) + fit["c"] * gx + fit["d"] * gy
    m[gx**2 + gy**2 > r_max**2] = np.nan
    im = ax[1].imshow(m, extent=[-radius, radius, -radius, radius], origin="lower",
                      cmap="coolwarm", vmin=vmin, vmax=vmax)
    for _, r in res.iterrows():
        ax[1].plot(r.x, r.y, "ko", ms=4)
        ax[1].text(r.x, r.y + 0.06 * radius, f"{r.residual_C:+.2f}", ha="center", fontsize=8)
    ax[1].set_title(f"Model fit, R² = {fit['r2']:.2f}, RMS residual = {fit['rms_resid']:.2f} °C\n"
                    "labels = measured − model; blank = beyond outer sensors", fontsize=10)
    for a in ax:
        a.add_patch(Circle((0, 0), radius, fill=False, color="grey"))
        a.set_aspect("equal")
        a.set_xlim(-1.1 * radius, 1.1 * radius)
        a.set_ylim(-1.1 * radius, 1.1 * radius)
        a.set_xlabel("x")
        a.set_ylabel("y")
    fig.colorbar(im, ax=list(ax), label="°C", shrink=0.8)
    return fig


def fig_timeseries(t, values, res, sp):
    fig = Figure(figsize=(11, 5.2), layout="constrained")
    ax = fig.subplots()
    colors = matplotlib.colormaps["tab20"](np.linspace(0, 1, 20))
    flagged = set(res.loc[res.status != "Stable", "channel"])
    for i, (ch, v) in enumerate(sorted(values.items())):
        ax.plot(t, v, "--" if ch in flagged else "-", marker="o", ms=3,
                color=colors[i % 20], label=f"CH{ch}")
    ax.axhline(sp, color="grey", lw=1, ls=":", label=f"setpoint {sp:g} °C")
    ax.set_xlabel("minutes since first reading")
    ax.set_ylabel("°C")
    ax.set_title(f"Setpoint {sp:g} °C: channels over time (dashed = flagged)")
    ax.legend(ncol=2, fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    return fig


def fig_table(t, values, res, sp, band):
    res = res.copy()
    res["order"] = res.ring.map(RING_ORDER).fillna(9)
    res = res.sort_values(["order", "channel"])
    devs = {ch: v - res.loc[res.channel == ch, "steady_C"].iloc[0] for ch, v in values.items()}
    lim = max(band * 1.5, max(np.abs(d).max() for d in devs.values()) * 1.1)
    headers = ["Channel", "Ring", "Trend (vs steady state)", "Steady °C", "Offset °C",
               "Drift °C/h", "Noise σ °C", "Status"]
    xs = [0.02, 0.11, 0.21, 0.45, 0.56, 0.67, 0.78, 0.89]
    n = len(res)
    row_h = 1 / (n + 3.2)
    fig = Figure(figsize=(11.5, 0.42 * (n + 4)))
    fig.text(0.02, 1 - 0.35 * row_h, headline(res, sp, band), fontsize=10, weight="bold", va="center")
    y0 = 1 - 1.5 * row_h
    for x, h in zip(xs, headers):
        fig.text(x, y0, h, fontsize=9, weight="bold", va="center")
    fig.add_artist(Line2D([0.02, 0.98], [y0 - row_h / 2] * 2, color="black", lw=0.8))
    for i, (_, r) in enumerate(res.iterrows()):
        y = y0 - (i + 1) * row_h
        if r.status != "Stable":
            fig.add_artist(Rectangle((0.015, y - row_h / 2), 0.97, row_h, color="#fff3e0", zorder=-1))
        vals = [f"CH{int(r.channel)}", r.ring, None, f"{r.steady_C:.2f}", f"{r.steady_C - sp:+.2f}",
                f"{r.drift_C_per_h:+.2f}", f"{r.noise_C:.3f}", r.status]
        for x, val in zip(xs, vals):
            if val is not None:
                fig.text(x, y, val, fontsize=9, va="center", color=STATUS_COLORS.get(val, "black"),
                         weight="bold" if val in STATUS_COLORS else None)
        ax = fig.add_axes([xs[2], y - row_h * 0.4, 0.2, row_h * 0.8])
        ax.axhspan(-band, band, color="#e8f5e9")
        d = devs[int(r.channel)]
        ax.plot(t, d, color="#37474f", lw=1)
        ax.plot(t[-1], d[-1], "o", ms=2.5, color="#37474f")
        ax.set_ylim(-lim, lim)
        ax.axis("off")
    fig.text(0.02, 0.5 * row_h,
             f"Sparklines share one scale (±{lim:.2f} °C), relative to each channel's steady state; "
             f"green band = ±{band:g} °C. Not stable: drift over the window > {band:g} °C. "
             f"Noisy: scatter after removing drift > {band / 2:g} °C. Check data: identical steps every reading.",
             fontsize=7.5, color="#555", va="center")
    return fig


# ---------------------------------------------------------------------------
# Pasting from Excel
# ---------------------------------------------------------------------------

def parse_pasted(text, n_channels):
    """Read a block copied from Excel (tab-separated). Accepts:
      - channels as rows, times across the top (labels such as CH1 may be in any column),
      - times as rows, channels as columns.
    Title rows (e.g. '70C') and AVG rows are ignored.
    Returns (times, {channel: [values]})."""
    rows = [[c.strip() for c in line.split("\t")] for line in text.splitlines() if line.strip()]
    if not rows:
        raise InputError("剪貼簿是空的。請先在 Excel 選取表格並按 Ctrl+C。")

    def is_avg(row):
        return any(c.upper() in ("AVG", "AVERAGE", "MEAN", "平均") for c in row)

    # Case 1: a row of times across the top.
    for i, row in enumerate(rows):
        tcols = [j for j, c in enumerate(row) if parse_time(c) is not None]
        if len(tcols) >= 2:
            times = [row[j] for j in tcols]
            readings, order = {}, 0
            for other in rows[i + 1:]:
                if is_avg(other):
                    continue
                cells = [other[j] if j < len(other) else "" for j in tcols]
                if not any(to_number(c) is not None for c in cells):
                    continue
                label = next((int(m.group(1)) for c in other if (m := CH_RE.match(c))), None)
                order += 1
                readings[label or order] = cells
            if readings:
                return times, readings

    # Case 2: times down the first column.
    trows = [r for r in rows if r and parse_time(r[0]) is not None]
    if len(trows) >= 2:
        header = next((r for r in rows if any(CH_RE.match(c) for c in r)), None)
        width = max(len(r) for r in trows)
        if header:
            chans = {j: int(CH_RE.match(c).group(1)) for j, c in enumerate(header) if CH_RE.match(c)}
        else:
            numeric_cols = [j for j in range(1, width)
                            if any(to_number(r[j]) is not None for r in trows if j < len(r))]
            chans = {j: k + 1 for k, j in enumerate(numeric_cols[:n_channels])}
        times = [r[0] for r in trows]
        readings = {ch: [r[j] if j < len(r) else "" for r in trows] for j, ch in chans.items()}
        return times, readings

    # Case 3: numbers only, channels as rows; times to be typed in.
    num_rows = [r for r in rows if not is_avg(r) and any(to_number(c) is not None for c in r)]
    if num_rows:
        width = max(len(r) for r in num_rows)
        readings = {k + 1: [r[j] if j < len(r) else "" for j in range(width)]
                    for k, r in enumerate(num_rows)}
        return [""] * width, readings
    raise InputError("看不懂貼上的內容。請貼上含時間（HH:MM）與各通道讀值的表格。")


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Window
# ---------------------------------------------------------------------------

class ScrollFrame(ttk.Frame):
    """A frame with scrollbars; put widgets in .inner."""

    def __init__(self, master):
        super().__init__(master)
        self.canvas = tk.Canvas(self, highlightthickness=0)
        vs = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        hs = ttk.Scrollbar(self, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
        self.inner = ttk.Frame(self.canvas)
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vs.grid(row=0, column=1, sticky="ns")
        hs.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)


class ReadingsGrid(ScrollFrame):
    """Channels as rows, reading times as columns, every cell editable."""

    def __init__(self, master, channels):
        super().__init__(master)
        self.channels = channels
        self.times = []          # list of StringVar
        self.cells = {}          # channel -> list of StringVar
        self.entries = {}        # (channel, col) -> Entry, for colouring
        self.time_entries = []

    def set_data(self, times, readings):
        self.times = [tk.StringVar(value=t) for t in times]
        self.cells = {ch: [tk.StringVar(value=str(v) if v is not None else "")
                           for v in (readings.get(ch, [""] * len(times)) + [""] * len(times))[:len(times)]]
                      for ch in self.channels}
        self.redraw()

    def get_data(self):
        return ([v.get().strip() for v in self.times],
                {ch: [v.get().strip() for v in vals] for ch, vals in self.cells.items()})

    def redraw(self):
        for w in self.inner.winfo_children():
            w.destroy()
        self.entries.clear()
        self.time_entries = []
        ttk.Label(self.inner, text="通道 \\ 時間", font=("", 9, "bold")).grid(row=0, column=0, padx=4, pady=2)
        for j, var in enumerate(self.times):
            e = tk.Entry(self.inner, textvariable=var, width=8, justify="center", font=("", 9, "bold"))
            e.grid(row=0, column=j + 1, padx=1, pady=2)
            self.time_entries.append(e)
        for i, ch in enumerate(self.channels):
            ttk.Label(self.inner, text=f"CH{ch}").grid(row=i + 1, column=0, padx=4)
            for j, var in enumerate(self.cells[ch]):
                e = tk.Entry(self.inner, textvariable=var, width=8, justify="right")
                e.grid(row=i + 1, column=j + 1, padx=1, pady=1)
                self.entries[(ch, j)] = e

    def set_channels(self, channels):
        """Change the channel rows, keeping readings already typed for channels that stay."""
        n = len(self.times)
        self.cells = {ch: self.cells.get(ch) or [tk.StringVar() for _ in range(n)] for ch in channels}
        self.channels = list(channels)
        self.redraw()

    def add_column(self):
        self.times.append(tk.StringVar())
        for ch in self.channels:
            self.cells[ch].append(tk.StringVar())
        self.redraw()

    def remove_column(self):
        if len(self.times) > 2:
            self.times.pop()
            for ch in self.channels:
                self.cells[ch].pop()
            self.redraw()

    def highlight(self):
        """Colour empty or non-numeric cells; return True if all good."""
        ok = True
        for j, e in enumerate(self.time_entries):
            used = self.times[j].get().strip() or any(self.cells[ch][j].get().strip() for ch in self.channels)
            bad = used and parse_time(self.times[j].get()) is None
            e.configure(bg=BAD_BG if bad else OK_BG)
            ok &= not bad
        for (ch, j), e in self.entries.items():
            used = self.times[j].get().strip() or any(self.cells[c][j].get().strip() for c in self.channels)
            bad = used and to_number(self.cells[ch][j].get()) is None
            e.configure(bg=BAD_BG if bad else OK_BG)
            ok &= not bad
        return ok



# ---------------------------------------------------------------------------
# SQLite storage
# ---------------------------------------------------------------------------

DB_FILE = APP_DIR / "wafer_temp.db"
EXPORT_DIR = APP_DIR / "results"

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS channels (
    channel INTEGER PRIMARY KEY, x REAL NOT NULL, y REAL NOT NULL, ring TEXT);
CREATE TABLE IF NOT EXISTS measurements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL, tool TEXT NOT NULL DEFAULT '', setpoint_c REAL NOT NULL,
    note TEXT, created_at TEXT, updated_at TEXT,
    UNIQUE (date, tool, setpoint_c));
CREATE TABLE IF NOT EXISTS times (
    measurement_id INTEGER NOT NULL REFERENCES measurements(id) ON DELETE CASCADE,
    col INTEGER NOT NULL, time TEXT, PRIMARY KEY (measurement_id, col));
CREATE TABLE IF NOT EXISTS readings (
    measurement_id INTEGER NOT NULL REFERENCES measurements(id) ON DELETE CASCADE,
    col INTEGER NOT NULL, channel INTEGER NOT NULL, value TEXT,
    PRIMARY KEY (measurement_id, col, channel));
CREATE TABLE IF NOT EXISTS results (
    measurement_id INTEGER PRIMARY KEY REFERENCES measurements(id) ON DELETE CASCADE,
    analyzed_at TEXT, last_n INTEGER, band REAL,
    a REAL, b REAL, c REAL, d REAL, r2 REAL, rms_resid REAL, loocv_rmse REAL,
    mean_c REAL, range_c REAL, coolest INTEGER, warmest INTEGER,
    n_stable INTEGER, n_channels INTEGER);
CREATE TABLE IF NOT EXISTS channel_results (
    measurement_id INTEGER NOT NULL REFERENCES measurements(id) ON DELETE CASCADE,
    channel INTEGER NOT NULL, x REAL, y REAL, steady_c REAL, offset_c REAL,
    drift_c_per_h REAL, noise_c REAL, residual_c REAL, status TEXT,
    PRIMARY KEY (measurement_id, channel));
"""


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


class Store:
    """All reading and writing of wafer_temp.db. Every write is a transaction."""

    def __init__(self, path=DB_FILE):
        self.path = Path(path)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        if not self.conn.execute("SELECT 1 FROM channels LIMIT 1").fetchone():
            with self.conn:
                self.conn.executemany("INSERT INTO channels VALUES (?, ?, ?, ?)", DEFAULT_CHANNELS)
                self.conn.execute("INSERT OR REPLACE INTO settings VALUES ('radius', '1.0')")

    # channel layout
    def get_channels(self):
        rows = self.conn.execute("SELECT * FROM channels ORDER BY channel").fetchall()
        r = self.conn.execute("SELECT value FROM settings WHERE key = 'radius'").fetchone()
        return [dict(row) for row in rows], float(r["value"]) if r else 1.0

    def save_channels(self, channels, radius):
        with self.conn:
            self.conn.execute("DELETE FROM channels")
            self.conn.executemany("INSERT INTO channels VALUES (:channel, :x, :y, :ring)", channels)
            self.conn.execute("INSERT OR REPLACE INTO settings VALUES ('radius', ?)", (str(radius),))

    # measurements
    def find(self, date, tool, sp):
        r = self.conn.execute("SELECT id FROM measurements WHERE date = ? AND tool = ? AND setpoint_c = ?",
                              (date, tool, sp)).fetchone()
        return r["id"] if r else None

    def save_measurement(self, rec, mid=None):
        """Insert, or replace the readings of measurement `mid`. Returns the id."""
        with self.conn:
            if mid is None:
                cur = self.conn.execute(
                    "INSERT INTO measurements (date, tool, setpoint_c, note, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (rec["date"], rec["tool"], rec["setpoint_C"], rec["note"], now(), now()))
                mid = cur.lastrowid
            else:
                self.conn.execute("UPDATE measurements SET date = ?, tool = ?, setpoint_c = ?, note = ?, "
                                  "updated_at = ? WHERE id = ?",
                                  (rec["date"], rec["tool"], rec["setpoint_C"], rec["note"], now(), mid))
                for table in ("times", "readings", "results", "channel_results"):
                    self.conn.execute(f"DELETE FROM {table} WHERE measurement_id = ?", (mid,))
            self.conn.executemany("INSERT INTO times VALUES (?, ?, ?)",
                                  [(mid, j, t) for j, t in enumerate(rec["times"])])
            self.conn.executemany("INSERT INTO readings VALUES (?, ?, ?, ?)",
                                  [(mid, j, int(ch), v) for ch, vals in rec["readings"].items()
                                   for j, v in enumerate(vals)])
        return mid

    def load_measurement(self, mid):
        m = self.conn.execute("SELECT * FROM measurements WHERE id = ?", (mid,)).fetchone()
        times = [r["time"] for r in self.conn.execute(
            "SELECT time FROM times WHERE measurement_id = ? ORDER BY col", (mid,))]
        readings = {}
        for r in self.conn.execute("SELECT channel, col, value FROM readings WHERE measurement_id = ? "
                                   "ORDER BY channel, col", (mid,)):
            readings.setdefault(r["channel"], [""] * len(times))[r["col"]] = r["value"]
        return {"date": m["date"], "tool": m["tool"], "setpoint_C": m["setpoint_c"],
                "note": m["note"] or "", "times": times, "readings": readings}

    def delete(self, mid):
        with self.conn:
            self.conn.execute("DELETE FROM measurements WHERE id = ?", (mid,))

    def save_result(self, mid, res, fit, params, sp):
        v = res.steady_C
        with self.conn:
            self.conn.execute("DELETE FROM channel_results WHERE measurement_id = ?", (mid,))
            self.conn.execute(
                "INSERT OR REPLACE INTO results VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (mid, now(), params["last"], params["band"], fit["a"], fit["b"], fit["c"], fit["d"],
                 fit["r2"], fit["rms_resid"], fit["loocv_rmse"], float(v.mean()), float(v.max() - v.min()),
                 int(res.loc[v.idxmin(), "channel"]), int(res.loc[v.idxmax(), "channel"]),
                 int((res.status == "Stable").sum()), len(res)))
            self.conn.executemany(
                "INSERT INTO channel_results VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(mid, int(r.channel), r.x, r.y, r.steady_C, r.steady_C - sp, r.drift_C_per_h,
                  r.noise_C, r.residual_C, r.status) for r in res.itertuples()])

    def list_measurements(self, tool=None):
        sql = ("SELECT m.id, m.date, m.tool, m.setpoint_c, m.note, "
               "(SELECT COUNT(*) FROM times t WHERE t.measurement_id = m.id AND t.time <> '') AS n_times, "
               "r.r2, r.range_c, r.mean_c, r.coolest, r.warmest, r.n_stable, r.n_channels "
               "FROM measurements m LEFT JOIN results r ON r.measurement_id = m.id")
        args = ()
        if tool:
            sql += " WHERE m.tool = ?"
            args = (tool,)
        return self.conn.execute(sql + " ORDER BY m.date DESC, m.tool, m.setpoint_c", args).fetchall()

    def tools(self):
        return [r["tool"] for r in self.conn.execute("SELECT DISTINCT tool FROM measurements ORDER BY tool")]

    def setpoints(self, tool):
        return [r["setpoint_c"] for r in self.conn.execute(
            "SELECT DISTINCT setpoint_c FROM measurements WHERE tool = ? ORDER BY setpoint_c", (tool,))]

    def trend(self, tool, sp):
        """Per-channel results for one tool and setpoint, oldest first."""
        q = ("SELECT m.id, m.date, c.channel, c.steady_c, r.range_c, r.mean_c, r.r2 "
             "FROM channel_results c JOIN measurements m ON m.id = c.measurement_id "
             "JOIN results r ON r.measurement_id = m.id "
             "WHERE m.tool = ? AND m.setpoint_c = ? ORDER BY m.date, m.id, c.channel")
        return pd.read_sql_query(q, self.conn, params=(tool, sp))

    def backup(self, dest):
        with sqlite3.connect(dest) as target:
            self.conn.backup(target)


def week_folder(day):
    year, week, _ = day.isocalendar()
    return f"{year}W{week:02d}_{day:%Y_%m_%d}"


def safe_name(text):
    return re.sub(r"[^\w\-]+", "_", text.strip()).strip("_")


def fig_trend(df, tool, sp):
    """Range and mean offset over time, and each channel's deviation from the wafer mean."""
    runs = df.drop_duplicates("id")[["id", "date", "range_c", "mean_c", "r2"]].reset_index(drop=True)
    labels = [f"{d}\n#{i}" if (runs.date == d).sum() > 1 else d for d, i in zip(runs.date, runs.id)]
    fig = Figure(figsize=(11, 6.5), layout="constrained")
    ax1, ax2 = fig.subplots(2, 1, height_ratios=[1, 1.4])
    x = np.arange(len(runs))
    ax1.plot(x, runs.range_c, "o-", color="#c62828", label="range (max − min) °C")
    ax1.plot(x, runs.mean_c - sp, "s-", color="#1565c0", label="mean − setpoint °C")
    ax1.axhline(0, color="#999", lw=0.6)
    ax1.set_xticks(x, labels, fontsize=8)
    ax1.set_title(f"{tool or '(no tool)'}, setpoint {sp:g} °C: uniformity over time")
    ax1.legend(fontsize=8, loc="best", framealpha=0.8)
    ax1.grid(alpha=0.3)
    pivot = df.pivot_table(index="channel", columns="id", values="steady_c")
    dev = pivot - pivot.mean(axis=0)              # each run relative to its own wafer mean
    lim = max(0.1, float(np.nanmax(np.abs(dev.to_numpy()))))
    im = ax2.imshow(dev.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-lim, vmax=lim)
    ax2.set_yticks(range(len(dev.index)), [f"CH{c}" for c in dev.index], fontsize=8)
    ax2.set_xticks(range(len(dev.columns)), labels, fontsize=8)
    for i in range(dev.shape[0]):
        for j in range(dev.shape[1]):
            val = dev.iat[i, j]
            if not np.isnan(val):
                ax2.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7)
    ax2.set_title("Each channel vs. the wafer mean of that run (°C): a pattern that changes over time is the early warning",
                  fontsize=9)
    fig.colorbar(im, ax=ax2, label="°C vs. wafer mean", shrink=0.9)
    return fig


# ---------------------------------------------------------------------------
# Window
# ---------------------------------------------------------------------------

class App(tk.Tk):
    def __init__(self, db_path=DB_FILE):
        super().__init__()
        self.title(f"Wafer 溫度分析 v{APP_VERSION}（SQLite 版） - {Path(db_path).name}")
        self.geometry("1300x900")
        self.store = Store(db_path)
        self.channels, self.radius = self.store.get_channels()
        self.current_id = None   # id of the measurement shown in the input tab, if it came from the database
        self.result = None
        self.canvases = []

        top = ttk.Frame(self, padding=6)
        top.pack(fill="x")
        self.var_date = tk.StringVar()
        self.var_tool = tk.StringVar()
        self.var_sp = tk.StringVar(value="70")
        self.var_note = tk.StringVar()
        for label, var, w in (("日期 (YYYY-MM-DD)", self.var_date, 12), ("機台", self.var_tool, 10),
                              ("設定溫度 °C", self.var_sp, 6), ("備註", self.var_note, 40)):
            ttk.Label(top, text=label).pack(side="left", padx=(8, 2))
            ttk.Entry(top, textvariable=var, width=w).pack(side="left")

        bar = ttk.Frame(self, padding=(6, 0))
        bar.pack(fill="x")
        for text, cmd in (("開新紀錄", self.new_record), ("存到資料庫", self.save_record),
                          ("分析", self.run_analysis), ("匯出結果", self.export)):
            ttk.Button(bar, text=text, command=cmd).pack(side="left", padx=3, pady=4)
        self.status = tk.StringVar()
        ttk.Label(bar, textvariable=self.status, foreground="#555").pack(side="left", padx=12)

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=6, pady=6)
        self.build_input_tab()
        self.build_channels_tab()
        self.build_results_tab()
        self.build_history_tab()
        self.build_trend_tab()
        self.build_info_tab()
        self.new_record()
        self.refresh_history()

    # ----- tabs -----
    def build_input_tab(self):
        tab = ttk.Frame(self.nb, padding=6)
        self.nb.add(tab, text="輸入讀值")
        row = ttk.Frame(tab)
        row.pack(fill="x")
        ttk.Button(row, text="從 Excel 貼上（先在 Excel 按 Ctrl+C）", command=self.paste).pack(side="left", padx=2)
        ttk.Button(row, text="＋ 時間欄", command=lambda: self.grid_.add_column()).pack(side="left", padx=2)
        ttk.Button(row, text="－ 最後一欄", command=lambda: self.grid_.remove_column()).pack(side="left", padx=2)
        ttk.Button(row, text="檢查空白與錯字", command=self.check_cells).pack(side="left", padx=2)
        ttk.Label(row, text="紅色格子 = 空白或不是數字。完全空白的欄會被忽略。",
                  foreground="#555").pack(side="left", padx=10)
        self.grid_ = ReadingsGrid(tab, [c["channel"] for c in self.channels])
        self.grid_.pack(fill="both", expand=True, pady=6)

    def build_channels_tab(self):
        tab = ttk.Frame(self.nb, padding=6)
        self.nb.add(tab, text="通道座標")
        ttk.Label(tab, text="x、y 用晶圓半徑為單位（中心 = 0，邊緣 = 1），或用 mm 並把半徑設成 150。"
                            "改完按「儲存座標」存進資料庫；按「還原預設座標」可填回內建的 probe wafer 位置。",
                  foreground="#555").pack(anchor="w")
        bar = ttk.Frame(tab)
        bar.pack(anchor="w", pady=(6, 0))
        ttk.Button(bar, text="＋ 新增通道", command=self.add_channel).pack(side="left", padx=2)
        ttk.Button(bar, text="－ 移除最後一個通道", command=self.remove_last_channel).pack(side="left", padx=2)
        ttk.Label(bar, text="新增或移除的通道會同步到「輸入讀值」；座標要填好並儲存後才能分析。",
                  foreground="#555").pack(side="left", padx=10)
        self.ch_frame = ttk.Frame(tab)
        self.ch_frame.pack(anchor="w", pady=6)
        self.ch_vars = [(c["channel"], [tk.StringVar(value=f"{c['x']:g}"), tk.StringVar(value=f"{c['y']:g}"),
                                       tk.StringVar(value=c["ring"] or "")]) for c in self.channels]
        self.redraw_channel_table()
        rr = ttk.Frame(tab)
        rr.pack(anchor="w")
        ttk.Label(rr, text="晶圓半徑（座標單位）").pack(side="left")
        self.var_radius = tk.StringVar(value=f"{self.radius:g}")
        ttk.Entry(rr, textvariable=self.var_radius, width=8).pack(side="left", padx=4)
        ttk.Button(rr, text="儲存座標", command=self.store_channels).pack(side="left", padx=8)
        ttk.Button(rr, text="還原預設座標", command=self.reset_channels).pack(side="left")
        ttk.Label(tab, text="每次分析都會把當時的座標一起存進結果，之後改座標不會影響舊結果。",
                  foreground="#555").pack(anchor="w", pady=6)

    def redraw_channel_table(self):
        for w in self.ch_frame.winfo_children():
            w.destroy()
        for j, h in enumerate(("通道", "x", "y", "ring（center/inner/outer）")):
            ttk.Label(self.ch_frame, text=h, font=("", 9, "bold")).grid(row=0, column=j, padx=4)
        for i, (ch, vs) in enumerate(self.ch_vars):
            ttk.Label(self.ch_frame, text=f"CH{ch}").grid(row=i + 1, column=0)
            for j, v in enumerate(vs):
                ttk.Entry(self.ch_frame, textvariable=v, width=10 if j < 2 else 14).grid(
                    row=i + 1, column=j + 1, padx=2, pady=1)

    def sync_grid_channels(self):
        self.grid_.set_channels([ch for ch, _ in self.ch_vars])

    def add_channel(self, ch=None):
        existing = [c for c, _ in self.ch_vars]
        ch = ch if ch is not None else (max(existing) + 1 if existing else 1)
        if ch in existing:
            return
        self.ch_vars.append((ch, [tk.StringVar(), tk.StringVar(), tk.StringVar(value="outer")]))
        self.ch_vars.sort(key=lambda cv: cv[0])
        self.redraw_channel_table()
        self.sync_grid_channels()
        self.status.set(f"已新增 CH{ch}：請填 x、y 後按「儲存座標」。")

    def remove_last_channel(self):
        if len(self.ch_vars) <= 4:
            messagebox.showinfo("通道座標", "至少要保留 4 個通道，模型才算得出來。")
            return
        ch = self.ch_vars[-1][0]
        if not messagebox.askyesno("移除通道", f"確定移除 CH{ch}？輸入頁這個通道的讀值也會一起清掉。\n"
                                              "（按「儲存座標」後才會從資料庫移除）"):
            return
        self.ch_vars.pop()
        self.redraw_channel_table()
        self.sync_grid_channels()
        self.status.set(f"已移除 CH{ch}，記得按「儲存座標」。")

    def build_results_tab(self):
        tab = ttk.Frame(self.nb, padding=6)
        self.nb.add(tab, text="分析結果")
        params = ttk.Frame(tab)
        params.pack(fill="x")
        self.var_last = tk.StringVar(value="3")
        self.var_band = tk.StringVar(value="0.1")
        ttk.Label(params, text="穩態取最後幾筆").pack(side="left")
        ttk.Entry(params, textvariable=self.var_last, width=4).pack(side="left", padx=(2, 12))
        ttk.Label(params, text="穩定帶 ± °C").pack(side="left")
        ttk.Entry(params, textvariable=self.var_band, width=5).pack(side="left", padx=2)
        ttk.Button(params, text="重新分析", command=self.run_analysis).pack(side="left", padx=12)
        pane = ttk.PanedWindow(tab, orient="vertical")
        pane.pack(fill="both", expand=True, pady=6)
        self.text = tk.Text(pane, height=8, font=("Consolas", 10), wrap="none")
        pane.add(self.text, weight=1)
        self.fig_nb = ttk.Notebook(pane)
        pane.add(self.fig_nb, weight=4)

    def build_history_tab(self):
        tab = ttk.Frame(self.nb, padding=6)
        self.nb.add(tab, text="歷史紀錄")
        row = ttk.Frame(tab)
        row.pack(fill="x")
        ttk.Label(row, text="機台").pack(side="left")
        self.var_filter = tk.StringVar(value="全部")
        self.cb_filter = ttk.Combobox(row, textvariable=self.var_filter, width=14, state="readonly")
        self.cb_filter.pack(side="left", padx=4)
        self.cb_filter.bind("<<ComboboxSelected>>", lambda e: self.refresh_history())
        for text, cmd in (("載入到輸入頁", self.load_selected), ("刪除", self.delete_selected),
                          ("重新整理", self.refresh_history), ("匯入 v1 的 JSON 紀錄…", self.import_json),
                          ("備份資料庫…", self.backup_db)):
            ttk.Button(row, text=text, command=cmd).pack(side="left", padx=3)
        cols = ("date", "tool", "sp", "n", "r2", "range", "mean", "cool", "warm", "stable", "note")
        heads = ("日期", "機台", "設定 °C", "讀值數", "R²", "溫差 °C", "平均 °C", "最冷", "最熱", "穩定通道", "備註")
        widths = (95, 90, 65, 55, 55, 65, 70, 55, 55, 70, 300)
        frame = ttk.Frame(tab)
        frame.pack(fill="both", expand=True, pady=6)
        self.tree = ttk.Treeview(frame, columns=cols, show="headings", selectmode="browse")
        for c, h, w in zip(cols, heads, widths):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="w" if c in ("tool", "note") else "center")
        vs = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vs.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vs.pack(side="left", fill="y")
        self.tree.bind("<Double-1>", lambda e: self.load_selected())
        ttk.Label(tab, text="雙擊一筆紀錄即可載入。沒有分析過的紀錄，R² 等欄位會是空白。",
                  foreground="#555").pack(anchor="w")

    def build_trend_tab(self):
        tab = ttk.Frame(self.nb, padding=6)
        self.nb.add(tab, text="趨勢")
        row = ttk.Frame(tab)
        row.pack(fill="x")
        ttk.Label(row, text="機台").pack(side="left")
        self.var_ttool = tk.StringVar()
        self.cb_ttool = ttk.Combobox(row, textvariable=self.var_ttool, width=14, state="readonly")
        self.cb_ttool.pack(side="left", padx=4)
        self.cb_ttool.bind("<<ComboboxSelected>>", lambda e: self.update_setpoints())
        ttk.Label(row, text="設定溫度 °C").pack(side="left", padx=(12, 0))
        self.var_tsp = tk.StringVar()
        self.cb_tsp = ttk.Combobox(row, textvariable=self.var_tsp, width=8, state="readonly")
        self.cb_tsp.pack(side="left", padx=4)
        ttk.Button(row, text="畫趨勢", command=self.draw_trend).pack(side="left", padx=8)
        ttk.Label(row, text="同一台機台、同一個設定溫度的所有已分析紀錄，依日期排列。",
                  foreground="#555").pack(side="left", padx=8)
        self.trend_frame = ttk.Frame(tab)
        self.trend_frame.pack(fill="both", expand=True, pady=6)

    # ----- input actions -----
    def build_info_tab(self):
        tab = ttk.Frame(self.nb, padding=24)
        self.nb.add(tab, text="Info")
        ttk.Label(tab, text="Wafer 溫度分析工具", font=("", 16, "bold")).pack(anchor="w")
        ttk.Label(tab, text=f"Version {APP_VERSION}　·　October 2026", foreground="#555").pack(anchor="w", pady=(2, 16))
        ttk.Label(tab, text=f"Tool by {APP_AUTHOR}", font=("", 12)).pack(anchor="w")
        ttk.Separator(tab).pack(fill="x", pady=16)
        lines = [
            "用途：Thermal probe wafer 的穩態判定、徑向＋傾斜模型擬合（LOOCV 驗證）、",
            "　　　Wafer map 與報表輸出，並用 SQLite 累積歷次量測、追蹤各通道趨勢。",
            f"資料庫：{self.store.path}",
            "注意：不要用其他軟體開啟或編輯資料庫檔；要複製請用「歷史紀錄」裡的「備份資料庫」。",
        ]
        for t in lines:
            ttk.Label(tab, text=t, foreground="#333").pack(anchor="w", pady=1)

    def new_record(self):
        self.current_id = None
        self.var_date.set(dt.date.today().isoformat())
        self.var_note.set("")
        self.grid_.set_data([""] * 6, {})
        self.nb.select(0)
        self.status.set("新紀錄：輸入或貼上讀值後按「分析」。")

    def paste(self):
        try:
            text = self.clipboard_get()
        except tk.TclError:
            messagebox.showinfo("貼上", "剪貼簿是空的。請先在 Excel 選取表格並按 Ctrl+C。")
            return
        try:
            times, readings = parse_pasted(text, len(self.channels))
        except InputError as err:
            messagebox.showerror("貼上", str(err))
            return
        unknown = [ch for ch in readings if ch not in self.grid_.channels]
        if unknown and messagebox.askyesno(
                "貼上", "這些通道不在座標表裡：" + "、".join(f"CH{c}" for c in unknown)
                + "\n要新增它們嗎？（新增後請到「通道座標」填 x、y 並儲存）\n選「否」則略過這些通道。"):
            for ch in unknown:
                self.add_channel(ch)
        self.grid_.set_data(times, {ch: v for ch, v in readings.items() if ch in self.grid_.channels})
        self.grid_.highlight()
        msg = f"已貼上 {len(readings)} 個通道 × {len(times)} 個時間點。"
        if not any(times):
            msg += " 沒有讀到時間，請在第一列填上時間。"
        self.status.set(msg)

    def check_cells(self):
        ok = self.grid_.highlight()
        self.status.set("沒有發現問題。" if ok else "紅色格子需要修正。")

    def store_channels(self):
        try:
            chans = [{"channel": ch, "x": float(vx.get()), "y": float(vy.get()), "ring": vr.get().strip()}
                     for ch, (vx, vy, vr) in self.ch_vars]
            radius = float(self.var_radius.get())
        except ValueError:
            empty = [f"CH{ch}" for ch, (vx, vy, _) in self.ch_vars if not vx.get().strip() or not vy.get().strip()]
            messagebox.showerror("通道座標", "x、y 和半徑都要是數字。"
                                 + ("\n還沒填座標：" + "、".join(empty) if empty else ""))
            return
        self.store.save_channels(chans, radius)
        self.channels, self.radius = chans, radius
        self.sync_grid_channels()
        self.status.set("座標已存進資料庫。")

    def reset_channels(self):
        """Fill the table with the built-in layout. Nothing is saved until 「儲存座標」."""
        self.ch_vars = [(c, [tk.StringVar(value=f"{x:g}"), tk.StringVar(value=f"{y:g}"), tk.StringVar(value=ring)])
                        for c, x, y, ring in DEFAULT_CHANNELS]
        self.var_radius.set("1")
        self.redraw_channel_table()
        self.sync_grid_channels()
        self.status.set("已填入預設座標，確認後按「儲存座標」寫進資料庫。")

    def meta(self):
        try:
            day = dt.date.fromisoformat(self.var_date.get().strip())
        except ValueError:
            raise InputError("日期請用 YYYY-MM-DD，例如 2026-10-05。")
        sp = to_number(self.var_sp.get())
        if sp is None:
            raise InputError("設定溫度要是數字，例如 70。")
        return {"date": day.isoformat(), "tool": self.var_tool.get().strip(),
                "setpoint_C": sp, "note": self.var_note.get().strip()}

    def record(self):
        times, readings = self.grid_.get_data()
        return {**self.meta(), "times": times, "readings": {str(ch): v for ch, v in readings.items()}}

    def save_record(self, quiet=False):
        """Save the input tab to the database. Returns the id, or None if cancelled."""
        try:
            rec = self.record()
        except InputError as err:
            messagebox.showerror("儲存", str(err))
            return None
        existing = self.store.find(rec["date"], rec["tool"], rec["setpoint_C"])
        if existing is not None and existing != self.current_id:
            if not messagebox.askyesno("已有同一筆紀錄",
                                       f"資料庫裡已有 {rec['date']}、{rec['tool'] or '（未填機台）'}、"
                                       f"{rec['setpoint_C']:g} °C 的紀錄。\n要用目前的內容覆蓋它嗎？"):
                return None
            self.current_id = existing
        try:
            self.current_id = self.store.save_measurement(rec, self.current_id)
        except sqlite3.IntegrityError:
            messagebox.showerror("儲存", "日期、機台、設定溫度和另一筆紀錄重複。請修改其中一項。")
            return None
        self.refresh_history()
        if not quiet:
            self.status.set(f"已存進資料庫（#{self.current_id}）。")
        return self.current_id

    def run_analysis(self):
        self.grid_.highlight()
        try:
            meta = self.meta()
            times, readings = self.grid_.get_data()
            t, values = build_dataset(times, readings)
            last = int(self.var_last.get())
            band = float(self.var_band.get())
            res, fit = analyze(t, values, self.channels, meta["setpoint_C"], last, band)
        except InputError as err:
            messagebox.showerror("無法分析", str(err))
            return
        except ValueError:
            messagebox.showerror("無法分析", "「穩態取最後幾筆」要是整數，「穩定帶」要是數字。")
            return
        mid = self.save_record(quiet=True)
        if mid is None:
            return
        params = {"last": last, "band": band}
        self.store.save_result(mid, res, fit, params, meta["setpoint_C"])
        self.refresh_history()
        self.result = (meta, t, values, res, fit, params)
        self.text.delete("1.0", "end")
        self.text.insert("1.0", report_text(meta, res, fit, len(t), last, band))
        for c in self.canvases:
            c.get_tk_widget().master.destroy()
        self.canvases = []
        for title, fig in self.figures():
            frame = ttk.Frame(self.fig_nb)
            self.fig_nb.add(frame, text=title)
            self.canvases.append(self.embed(fig, frame))
        self.nb.select(2)
        self.status.set(f"#{mid} " + headline(res, meta["setpoint_C"], band))

    def embed(self, fig, frame):
        canvas = FigureCanvasTkAgg(fig, master=frame)
        NavigationToolbar2Tk(canvas, frame).update()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()
        return canvas

    def figures(self):
        meta, t, values, res, fit, p = self.result
        sp = meta["setpoint_C"]
        return [("溫度 map", fig_map(res, fit, sp, self.radius)),
                ("隨時間變化", fig_timeseries(t, values, res, sp)),
                ("穩定度總表", fig_table(t, values, res, sp, p["band"]))]

    def export(self):
        if not self.result:
            messagebox.showinfo("匯出", "請先按「分析」。")
            return
        meta, t, values, res, fit, p = self.result
        day = dt.date.fromisoformat(meta["date"])
        tag = f"{day:%Y_%m_%d}_{safe_name(meta['tool']) or 'tool'}_{meta['setpoint_C']:g}C"
        out = EXPORT_DIR / week_folder(day) / tag
        out.mkdir(parents=True, exist_ok=True)
        for (title, fig), name in zip(self.figures(), ("map", "timeseries", "table")):
            fig.savefig(out / f"{tag}_{name}.png", dpi=150, bbox_inches="tight")
        (out / f"{tag}_report.txt").write_text(report_text(meta, res, fit, len(t), p["last"], p["band"]),
                                               encoding="utf-8")
        summary = {"meta": meta, "params": p, "fit": {k: float(v) for k, v in fit.items()},
                   "channels": json.loads(res.to_json(orient="records"))}
        (out / f"{tag}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        self.status.set(f"已匯出到 results/{week_folder(day)}/{tag}")
        if messagebox.askyesno("匯出完成", f"結果已存到\n{out}\n\n要打開這個資料夾嗎？"):
            try:
                import os
                os.startfile(out)            # Windows
            except AttributeError:
                import subprocess
                subprocess.run(["xdg-open", str(out)])

    # ----- history -----
    def refresh_history(self):
        tools = self.store.tools()
        self.cb_filter["values"] = ["全部"] + tools
        self.cb_ttool["values"] = tools
        if self.var_filter.get() not in ["全部"] + tools:
            self.var_filter.set("全部")
        tool = None if self.var_filter.get() == "全部" else self.var_filter.get()
        self.tree.delete(*self.tree.get_children())
        for r in self.store.list_measurements(tool):
            def f(v, fmt):
                return "" if v is None else format(v, fmt)
            stable = "" if r["n_stable"] is None else f"{r['n_stable']}/{r['n_channels']}"
            self.tree.insert("", "end", iid=str(r["id"]), values=(
                r["date"], r["tool"], f(r["setpoint_c"], "g"), r["n_times"], f(r["r2"], ".2f"),
                f(r["range_c"], ".2f"), f(r["mean_c"], ".2f"),
                "" if r["coolest"] is None else f"CH{r['coolest']}",
                "" if r["warmest"] is None else f"CH{r['warmest']}", stable, r["note"] or ""))

    def selected_id(self):
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("歷史紀錄", "請先點選一筆紀錄。")
            return None
        return int(sel[0])

    def load_selected(self):
        mid = self.selected_id()
        if mid is None:
            return
        rec = self.store.load_measurement(mid)
        self.current_id = mid
        self.var_date.set(rec["date"])
        self.var_tool.set(rec["tool"])
        self.var_sp.set(f"{rec['setpoint_C']:g}")
        self.var_note.set(rec["note"])
        self.grid_.set_data(rec["times"], rec["readings"])
        self.grid_.highlight()
        self.nb.select(0)
        self.status.set(f"已載入 #{mid}。修改後按「存到資料庫」或「分析」會更新這一筆。")

    def delete_selected(self):
        mid = self.selected_id()
        if mid is None:
            return
        vals = self.tree.item(str(mid), "values")
        if messagebox.askyesno("刪除", f"確定要刪除 {vals[0]}、{vals[1] or '（未填機台）'}、{vals[2]} °C 這筆紀錄？\n"
                                       "讀值與分析結果都會一起刪除，無法復原。"):
            self.store.delete(mid)
            if self.current_id == mid:
                self.current_id = None
            self.refresh_history()
            self.status.set(f"已刪除 #{mid}。")

    def import_json(self):
        paths = filedialog.askopenfilenames(title="選擇 v1 的紀錄（records 資料夾裡的 .json）",
                                            initialdir=APP_DIR, filetypes=[("v1 紀錄", "*.json")])
        done, skipped = 0, []
        for p in paths:
            try:
                rec = json.loads(Path(p).read_text(encoding="utf-8"))
                rec = {"date": rec["date"], "tool": rec.get("tool", ""), "setpoint_C": float(rec["setpoint_C"]),
                       "note": rec.get("note", ""), "times": rec["times"], "readings": rec["readings"]}
            except (ValueError, KeyError, TypeError, UnicodeDecodeError):
                skipped.append(f"{Path(p).name}（讀不出來，檔案可能損毀或不是紀錄檔）")
                continue
            if self.store.find(rec["date"], rec["tool"], rec["setpoint_C"]) is not None:
                skipped.append(f"{Path(p).name}（資料庫裡已有同一筆）")
                continue
            self.store.save_measurement(rec)
            done += 1
        self.refresh_history()
        if paths:
            msg = f"匯入 {done} 筆。"
            if skipped:
                msg += "\n略過：\n" + "\n".join(skipped)
            messagebox.showinfo("匯入", msg + "\n\n匯入的紀錄還沒分析，載入後按「分析」即可。")

    def backup_db(self):
        dest = filedialog.asksaveasfilename(title="資料庫備份存到…", defaultextension=".db",
                                            initialfile=f"wafer_temp_backup_{dt.date.today():%Y_%m_%d}.db",
                                            filetypes=[("SQLite 資料庫", "*.db")])
        if dest:
            self.store.backup(dest)
            self.status.set(f"已備份到 {dest}")

    # ----- trend -----
    def update_setpoints(self):
        sps = self.store.setpoints(self.var_ttool.get())
        self.cb_tsp["values"] = [f"{s:g}" for s in sps]
        if sps:
            self.var_tsp.set(f"{sps[0]:g}")

    def draw_trend(self):
        tool, sp = self.var_ttool.get(), to_number(self.var_tsp.get())
        if sp is None:
            messagebox.showinfo("趨勢", "請先選機台和設定溫度。")
            return
        df = self.store.trend(tool, sp)
        if df.empty:
            messagebox.showinfo("趨勢", "這個機台和設定溫度還沒有分析過的紀錄。")
            return
        for w in self.trend_frame.winfo_children():
            w.destroy()
        self.embed(fig_trend(df, tool, sp), self.trend_frame)


if __name__ == "__main__":
    App().mainloop()
