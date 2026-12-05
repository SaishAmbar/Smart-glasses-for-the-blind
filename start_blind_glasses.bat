@echo off
title Blind Glasses - Local Server
echo ==============================================
echo    Starting Blind Glasses Local Web Server
echo ==============================================
echo.
echo Launching your browser to http://localhost:8081...
start http://localhost:8081

echo.
echo Press CTRL+C at any time to stop the server.
echo.
python -m http.server 8081
