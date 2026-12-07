@echo off
cd /d "%~dp0"
python run_project.py --test
if errorlevel 1 pause
