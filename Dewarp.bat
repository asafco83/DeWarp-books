@echo off
chcp 65001 >nul
title Dewarp
cd /d "%~dp0"

rem Double-click to open the dewarp tool. You can also drag a PDF onto this file.

where py >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install it from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during setup, then try again.
  pause
  exit /b 1
)

if not exist "dewarp_gui.py" (
  echo dewarp_gui.py is missing. Put Dewarp.bat, dewarp_gui.py and dewarp_pdf.py in the same folder.
  pause
  exit /b 1
)

py -c "import pymupdf, onnxruntime, numpy, PIL, docuwarp" >nul 2>nul
if errorlevel 1 (
  echo First run: installing what the tool needs. This takes a minute or two...
  py -m pip install pymupdf pillow numpy onnxruntime
  py -m pip install --no-deps docuwarp
  py -c "import pymupdf, onnxruntime, numpy, PIL, docuwarp" >nul 2>nul
  if errorlevel 1 (
    echo Installing failed. See the messages above.
    pause
    exit /b 1
  )
)

echo Opening Dewarp in your browser. Keep this window open while you work; close it when done.
if "%~1"=="" (
  py dewarp_gui.py
) else (
  py dewarp_gui.py "%~1"
)
pause
