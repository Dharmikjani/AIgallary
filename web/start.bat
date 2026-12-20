@echo off
title DJ Gallery Desktop (100% Offline)
cd /d "%~dp0"
echo Starting DJ Gallery Desktop on http://127.0.0.1:8765 ...
start "" http://127.0.0.1:8765
python server.py
pause
