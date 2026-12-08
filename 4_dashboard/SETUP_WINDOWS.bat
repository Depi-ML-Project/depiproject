@echo off
rem Creates .venv in the project root (one folder above this file) and installs requirements.
cd /d "%~dp0.."
if exist ".venv\Scripts\python.exe" goto install
py -3.11 -m venv .venv
if not errorlevel 1 goto install
py -3.12 -m venv .venv
if not errorlevel 1 goto install
py -3 -m venv .venv
if errorlevel 1 goto failed
:install
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo Setup complete. Open 4_dashboard\RUN_APP.bat to start the dashboard.
pause
exit /b 0
:failed
echo Setup failed. Install Python 3.11 or newer, or use your conda environment as described in README.md.
pause
exit /b 1
