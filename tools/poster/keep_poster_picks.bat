@echo off
cd /d "%~dp0..\.."
set /p "PICKS=Enter image numbers to keep (example: 003 007): "
if "%PICKS%"=="" exit /b 0
".venv\Scripts\python.exe" "tools\poster\poster_batch_picker.py" --keep %PICKS%
pause
