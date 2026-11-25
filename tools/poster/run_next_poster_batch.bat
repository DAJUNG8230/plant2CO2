@echo off
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv\Scripts\python.exe - please activate your project environment.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" "tools\poster\poster_batch_picker.py" --count 12 --model deeplabv3plus --open
if errorlevel 1 pause
