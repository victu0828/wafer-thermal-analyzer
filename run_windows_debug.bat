@echo off
rem Same as run_windows.bat, but keeps a console open so error messages stay visible.
cd /d "%~dp0"
set "PY=python"
where py >nul 2>nul && set "PY=py"
%PY% --version
%PY% wafer_temp_gui.py
echo.
echo Program closed. Any error message is shown above.
pause
