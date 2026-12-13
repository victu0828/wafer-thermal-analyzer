# Wafer Thermal Analyzer

**English** | [繁體中文](README.zh-TW.md)

A desktop tool for checking temperature uniformity on a heated wafer chuck, using readings from a thermal probe wafer (a wafer with temperature sensors at known positions).

You paste the readings from a spreadsheet. The tool checks whether each sensor has reached steady state, fits a low-order temperature model to the wafer, reports what it finds, and keeps every run in a local database so slow changes show up over weeks.

![Analysis results](docs/images/gui_results.png)

*All data in this repository is synthetic, produced by `tools/generate_demo_data.py`.*

## Why

On a heated chuck the set temperature is only the chuck's temperature. What the wafer actually sees depends on contact, airflow and the mechanical state of the chuck, and it changes as parts wear. A single snapshot hides most of this, so the tool looks at three things instead:

1. **Is the data trustworthy?** Each channel is checked over time before its value is used.
2. **What shape is the temperature field?** A model with physical terms separates a center-to-edge difference from a one-sided gradient and a local cold spot.
3. **Is it changing?** Each run is stored, and each channel's deviation from the wafer mean is trended per tool and setpoint.

## Features

- **Paste from Excel.** Times across the top or down the side; title rows and AVG rows are skipped. Empty or non-numeric cells are highlighted before analysis.
- **Steady-state check per channel**, with a drift limit, a noise limit and a check for suspicious data:
  - *Stable*: drift within the band.
  - *Not stable*: still drifting; wait longer.
  - *Noisy*: scatter after removing drift is too large.
  - *Check data*: every step between readings is identical, which real sensors do not produce. This usually means the values were typed in or interpolated rather than read from the instrument.
- **Model fit**: T = a + b·r² + c·x + d·y, by least squares.
  - *a*: overall level.
  - *b*: center to edge (bowl or dome).
  - *c* and *d*: one-sided gradients along x and y.
  - The residual of each channel is what the model cannot explain, such as a local cold spot.
- **Honest fit statistics**: R², RMS residual, and leave-one-out cross-validation (LOOCV) RMSE. A LOOCV error much larger than the residual means the fit leans on one or two channels.
- **Figures**: measured map next to the fitted field, channels over time, and a stability table.
- **History in SQLite**: every run with its readings and results; load, edit, delete, back up.
- **Trend view**: range and mean offset over time, plus a heat map of each channel's deviation from the wafer mean. A pattern that changes over weeks is an early sign of wear in the chuck or its supports.
- **Export**: figures and a text report into a dated folder.
- **Channel layout editor**: sensor positions in units of the wafer radius or in mm; add or remove channels.

| Fitted map | Trend over weeks |
| --- | --- |
| ![Map](docs/images/map.png) | ![Trend](docs/images/trend.png) |

## Getting started

Requires Python 3.9 or later with tkinter (included in the standard Windows and macOS installers).

```bash
pip install -r requirements.txt
python wafer_temp_gui.py
```

On Windows you can double-click `run_windows.bat`; it installs the libraries on first use. `build_exe.bat` builds a single `WaferTemp.exe` with PyInstaller for PCs without Python.

The database (`wafer_temp.db`) and the `results` folder are created next to the script.

### Try it with demo data

```bash
python tools/generate_demo_data.py --db wafer_temp.db
python wafer_temp_gui.py
```

This writes six weekly runs at two setpoints into the database, with a cold spot that slowly grows near one sensor, so the History and Trend tabs have something to show. The files in `demo/` can be opened in Excel, copied and pasted into the input tab.

## Method notes

- **Steady state** is the mean of the last *n* readings (default 3). Drift is the slope of a straight-line fit over the window; noise is the standard deviation after removing that line. The default band is ±0.1 °C and should be set from the sensor's real noise.
- **Why r² and not r**: the temperature field must be smooth at the center, and r² is what the heat equation predicts for a uniformly heated disc losing heat at its edge.
- **Why a low-order model**: with 13 sensors, a higher-order surface fits the noise. The model describes the shape; it does not explain the cause. A gradient term says one side is cooler, not why. Physical causes need independent evidence, such as a flatness map of the chuck.
- **Limits**: features smaller than the sensor spacing cannot be resolved, and nothing outside the outer ring of sensors is guaranteed by the model.

## Project layout

```
wafer_temp_gui.py           the application (analysis functions are at the top and have no GUI code)
tools/generate_demo_data.py synthetic readings and a demo database
demo/                       example readings to paste
docs/images/                screenshots, all from synthetic data
run_windows.bat             start on Windows
run_windows_debug.bat       start with a console window, to see error messages
build_exe.bat               build a standalone .exe with PyInstaller
```

The interface labels are in Traditional Chinese; reports, figures and code comments are in English.

## About

Written by Vic Tu, an equipment engineer, to make chuck temperature uniformity checks repeatable and traceable over time. Developed with AI assistance.

Released under the MIT License.
