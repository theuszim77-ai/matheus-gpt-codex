@echo off
setlocal
set "DIR=%~dp0"
if exist "%DIR%.venv\Scripts\python.exe" (
  "%DIR%.venv\Scripts\python.exe" "%DIR%cli\matheus_codex.py" %*
) else (
  python "%DIR%cli\matheus_codex.py" %*
)
