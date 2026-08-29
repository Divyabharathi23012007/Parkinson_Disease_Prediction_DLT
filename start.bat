@echo off
title NeuroScan - Parkinson's AI System
echo.
echo ===================================================
echo      NeuroScan - Parkinson's AI Web Platform
echo ===================================================
echo.

cd /d "%~dp0parkinsons_app\backend"
echo [1/2] Starting Flask backend server...
start "" http://localhost:5000
python app.py

pause

