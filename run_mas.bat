@echo off
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
title INFERENCE_ENGINE MAS Launcher
echo ============================================================
echo   INFERENCE_ENGINE Facility OS - MAS v2 Launcher
echo ============================================================

echo [1/2] Checking Ollama...
curl -s http://localhost:11434/api/tags > nul
if %errorlevel% neq 0 (
    echo [WARN] Ollama is not running. SEMANTIC_GOVERNOR will fall back to heuristic mode.
)

echo [2/2] Launching INFERENCE_ENGINE MAS...
if exist venv\Scripts\python.exe (
    echo [MAS] Using Virtual Environment venv Python...
    venv\Scripts\python.exe mas_launch.py
) else (
    echo [MAS] Using System Python...
    python mas_launch.py
)
pause