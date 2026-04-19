@echo off
REM Breast Cancer Detection - Windows Startup Script

echo.
echo ========================================
echo Breast Cancer Detection System
echo ========================================
echo.

REM Check if venv exists
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
call venv\Scripts\activate.bat

REM Check if requirements installed
echo Installing/checking dependencies...
pip install -q -r requirements.txt

REM Run the application
echo.
echo ========================================
echo Starting Flask Application
echo ========================================
echo.
echo Server will be available at: http://localhost:5000
echo.
python app.py

pause
