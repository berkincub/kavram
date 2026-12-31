@echo off
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0.."
title Kavram MAS Launcher
echo ============================================================
echo   Kavram Facility OS - MAS Launcher
echo ============================================================

echo [1/2] Checking Ollama...
curl -s http://localhost:11434/api/tags > nul
if %errorlevel% neq 0 (
    echo [WARN] Ollama is not running. SEMANTIC_GOVERNOR will fall back to heuristic mode.
)

echo [2/2] Launching INFERENCE_ENGINE MAS...
if exist .venv\Scripts\python.exe (
    set "PYTHON=.venv\Scripts\python.exe"
) else if exist venv\Scripts\python.exe (
    set "PYTHON=venv\Scripts\python.exe"
) else (
    set "PYTHON=python"
)
"%PYTHON%" scripts\run_mas.py
pause