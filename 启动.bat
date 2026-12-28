@echo off
title WatermarkEraser

set "PYTHON_EXE="

where python >nul 2>&1
if not errorlevel 1 (
    for /f "delims=" %%i in ('where python') do (
        set "PYTHON_EXE=%%i"
        goto :found
    )
)

if exist "C:\Program Files\Python313\python.exe" set "PYTHON_EXE=C:\Program Files\Python313\python.exe"
if exist "C:\Program Files\Python312\python.exe" set "PYTHON_EXE=C:\Program Files\Python312\python.exe"
if exist "C:\Program Files\Python311\python.exe" set "PYTHON_EXE=C:\Program Files\Python311\python.exe"
if exist "C:\Program Files\Python310\python.exe" set "PYTHON_EXE=C:\Program Files\Python310\python.exe"
if exist "C:\Program Files\Python39\python.exe"  set "PYTHON_EXE=C:\Program Files\Python39\python.exe"
if exist "C:\Python313\python.exe"               set "PYTHON_EXE=C:\Python313\python.exe"
if exist "C:\Python312\python.exe"               set "PYTHON_EXE=C:\Python312\python.exe"
if exist "C:\Python311\python.exe"               set "PYTHON_EXE=C:\Python311\python.exe"
if exist "C:\Python310\python.exe"               set "PYTHON_EXE=C:\Python310\python.exe"
if exist "C:\Python39\python.exe"                set "PYTHON_EXE=C:\Python39\python.exe"
if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" set "PYTHON_EXE=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PYTHON_EXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "PYTHON_EXE=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if exist "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" set "PYTHON_EXE=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if exist "%LOCALAPPDATA%\Programs\Python\Python39\python.exe"  set "PYTHON_EXE=%LOCALAPPDATA%\Programs\Python\Python39\python.exe"
if exist "%~dp0venv\Scripts\python.exe" set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"

:found
if "%PYTHON_EXE%"=="" (
    echo.
    echo   [ERROR] Python not found!
    echo.
    echo   Please install Python 3.9+ from https://www.python.org/downloads/
    echo   Make sure to check "Add Python to PATH" during installation.
    echo.
    pause
    exit /b 1
)

echo.
echo ================================================
echo   WatermarkEraser
echo ================================================
echo.
echo   Python: %PYTHON_EXE%
echo   Starting...
echo.

set "PYTHONW=%PYTHON_EXE:python.exe=pythonw.exe%"
if exist "%PYTHONW%" (
    start "" "%PYTHONW%" "%~dp0watermark_eraser.py"
) else (
    start "" "%PYTHON_EXE%" "%~dp0watermark_eraser.py"
)
