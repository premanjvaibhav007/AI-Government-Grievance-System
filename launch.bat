@echo off
REM =========================================================================
REM AI-Based Government Grievance Classification System Launcher (Windows)
REM =========================================================================
title Grievance AI Full-Stack Web Application

echo.
echo =========================================================================
echo    AI Government Grievance Classification & Intelligent Priority System
echo =========================================================================
echo.
echo   [1] Launch Full-Stack Web Application (Opens in Browser: http://localhost:8000)
echo   [2] Interactive CLI Triage Assistant (Console Demo)
echo   [3] Display ML Research Benchmark Table
echo   [4] Run Full System End-to-End Self-Test
echo   [5] Run React Development Server (Vite port 3000)
echo   [6] Exit
echo.

set /p choice="Enter your choice [1-6] (Default 1): "

if "%choice%"=="" set choice=1

if "%choice%"=="1" (
    echo Starting Full-Stack Web App...
    python run_system.py --web
) else if "%choice%"=="2" (
    python run_system.py --demo
    pause
) else if "%choice%"=="3" (
    python run_system.py --benchmark
    pause
) else if "%choice%"=="4" (
    python run_system.py --test
    pause
) else if "%choice%"=="5" (
    cd frontend && npm run dev
) else (
    echo Exiting...
)
