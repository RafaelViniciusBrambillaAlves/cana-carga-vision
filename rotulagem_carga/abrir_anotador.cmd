@echo off
python -B "%~dp0servir.py" --abrir
if errorlevel 1 pause
