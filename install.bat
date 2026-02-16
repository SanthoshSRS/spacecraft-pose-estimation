@echo off
echo Installing dependencies for Classical Canny + PnP Pose Estimation...
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://www.python.org/
    pause
    exit /b 1
)

echo Python found. Installing packages...
echo.

REM Install requirements
pip install -r requirements.txt

if errorlevel 0 (
    echo.
    echo ===================================
    echo Installation complete!
    echo ===================================
    echo.
    echo Quick start:
    echo   cd src
    echo   python main.py --build_database
    echo   python main.py --evaluate --n_test_images 50
    echo.
    echo For more details, see QUICKSTART.md
    echo.
) else (
    echo.
    echo ERROR: Installation failed
    echo Please check the error messages above
    echo.
)

pause
