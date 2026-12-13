@echo off
rem Start Wafer Thermal Analyzer (Python version) without a console window.
rem Needs Python with numpy, pandas, matplotlib (installed automatically the first time).
cd /d "%~dp0"
set "PY=python"
set "PYW=pythonw"
where py >nul 2>nul && (set "PY=py" & set "PYW=pyw")
%PY% -c "import numpy, pandas, matplotlib, tkinter, sqlite3" >nul 2>nul
if errorlevel 1 (
    echo Installing numpy, pandas, matplotlib ...
    %PY% -m pip install numpy pandas matplotlib
    if errorlevel 1 (
        echo.
        echo Install failed. Check that Python is installed and pip can reach the internet.
        pause
        exit /b 1
    )
)
start "" %PYW% wafer_temp_gui.py
