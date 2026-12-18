@echo off
if "%~1"=="" if exist "%~dp0models\colsmol-500m-local-0aaa9726\adapter_model.safetensors" if exist "%~dp0.venv-colsmol-gpu\Scripts\python.exe" (
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_local_answer.ps1" -Multimodal
  if errorlevel 1 pause
  exit /b
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_local_answer.ps1" %*
if errorlevel 1 pause
