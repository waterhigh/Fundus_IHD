@echo off
setlocal
set "PY_EXE=D:\anaconda3\envs\torch\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"
"%PY_EXE%" -X utf8 -u "%~dp0infer_fundus.py" %*
set "RUN_RESULT=%errorlevel%"
if "%~1"=="" pause
exit /b %RUN_RESULT%
