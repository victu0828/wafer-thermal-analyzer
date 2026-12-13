@echo off
rem Build WaferTemp.exe from wafer_temp_gui.py with PyInstaller.
rem Run once on a Windows PC that has Python. The .exe then runs on PCs without Python.
cd /d "%~dp0"
set "PY=python"
where py >nul 2>nul && set "PY=py"

echo [1/3] Installing build tools and libraries ...
%PY% -m pip install --upgrade pyinstaller numpy pandas matplotlib
if errorlevel 1 goto fail

echo [2/3] Building the .exe (takes a few minutes) ...
%PY% -m PyInstaller --noconfirm --onefile --windowed --name WaferTemp ^
    --hidden-import matplotlib.backends.backend_tkagg wafer_temp_gui.py
if errorlevel 1 goto fail

echo [3/3] Copying the .exe next to this script ...
copy /y "dist\WaferTemp.exe" "WaferTemp.exe" >nul
rmdir /s /q build >nul 2>nul
del /q WaferTemp.spec >nul 2>nul
echo.
echo Done: WaferTemp.exe
echo The database (wafer_temp.db) and the results folder are created next to the .exe.
pause
exit /b 0

:fail
echo.
echo Build failed. The messages above show why.
pause
exit /b 1
