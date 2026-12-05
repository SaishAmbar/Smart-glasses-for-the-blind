@echo off
title Smart Glasses v2 - Context-Aware Compute Server
echo ============================================================
echo   Starting Smart Glasses v2 Compute Server on Port 8000
echo ============================================================
echo.
cd /d "%~dp0.."
echo Opening Dashboard at http://localhost:8000 ...
start "" http://localhost:8000
"%~dp0..\tfjs_env\Scripts\python.exe" -m server.main --host 0.0.0.0 --port 8000 --source webcam
pause
