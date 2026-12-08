@echo off
rem Starts the dashboard from the project root (one folder above this file).
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
 echo Run 4_dashboard\SETUP_WINDOWS.bat first, or use the conda commands in README.md.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py
pause
