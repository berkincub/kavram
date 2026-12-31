@echo off
echo ===================================================
echo INFERENCE_ENGINE Facility OS - Desktop Application Build Script
echo ===================================================

echo.
echo Installing requirements...
pip install -r requirements.txt
pip install -r requirements_desktop.txt
pip install pyinstaller

echo.
echo Building PyInstaller executable...
pyinstaller --noconfirm ^
    --onedir ^
    --windowed ^
    --name "INFERENCE_ENGINE_Facility_OS" ^
    --hidden-import "tkinterdnd2" ^
    --hidden-import "customtkinter" ^
    --hidden-import "pyvista" ^
    --hidden-import "reportlab" ^
    defender_agent/app/main_app.py

echo.
echo Build Complete!
echo You can find the executable in: dist\INFERENCE_ENGINE_Facility_OS\INFERENCE_ENGINE_Facility_OS.exe
pause
