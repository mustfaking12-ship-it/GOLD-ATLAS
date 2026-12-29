@echo off
title GOLD ATLAS MT5 Auto-Trading Bot
cd /d "%~dp0"
echo Starting GOLD ATLAS MT5 Trader on http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
".venv\Scripts\python.exe" -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
pause
