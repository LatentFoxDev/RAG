@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_with_local_embedding.ps1" -EmbeddingPython "D:\conda\python.exe" -LongText
pause
