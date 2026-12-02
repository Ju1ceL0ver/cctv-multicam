@echo off
REM ---------------------------------------------------------------------------
REM  Retail entrance analytics - supervised launcher.
REM
REM  Runs the pipeline forever and restarts it if it ever exits, for any reason:
REM  a crash, a driver reset, a camera that never comes back. Task Scheduler
REM  starts THIS file at boot; this file is what keeps the pipeline alive.
REM
REM  Edit REPO and PYTHON below if the install moves.
REM ---------------------------------------------------------------------------

setlocal

set "REPO=C:\Users\ArykovAA\cctv_ai\retail_analytics"
set "PYTHON=C:\Users\ArykovAA\AppData\Local\miniconda3\envs\cctv_base\python.exe"
set "ARGS=--crm --hours 10-21"
set "RESTART_DELAY=15"

set "LOGDIR=%REPO%\runs\live\logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%" 2>nul

cd /d "%REPO%" || (echo [supervisor] cannot cd to %REPO% & exit /b 1)

if not exist "%PYTHON%" (
    echo [supervisor] python not found: %PYTHON%
    echo [supervisor] edit PYTHON in %~f0
    exit /b 1
)

:loop
echo [supervisor] %DATE% %TIME% starting: %PYTHON% scripts\run_live.py %ARGS% >> "%LOGDIR%\supervisor.log"
"%PYTHON%" "%REPO%\scripts\run_live.py" %ARGS% >> "%LOGDIR%\stdout.log" 2>&1
echo [supervisor] %DATE% %TIME% exited with code %ERRORLEVEL%, restarting in %RESTART_DELAY%s >> "%LOGDIR%\supervisor.log"

REM timeout fails without a console (which is how Task Scheduler runs us), so
REM ping is used as the portable sleep.
ping -n %RESTART_DELAY% 127.0.0.1 >nul 2>&1
goto loop
