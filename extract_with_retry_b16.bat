@echo off
REM Auto-retry wrapper for CLIP-B/16 extraction. Same logic as the B/32 one.
REM Usage: extract_with_retry_b16.bat [test|train|both]
setlocal enabledelayedexpansion
set SPLIT=%1
if "%SPLIT%"=="" set SPLIT=test
set LOGFILE=clip_extract_b16_%SPLIT%.log
set MAX_RETRIES=15

for /l %%i in (1,1,%MAX_RETRIES%) do (
    echo.
    echo ===== Attempt %%i of %MAX_RETRIES%  ^(split=%SPLIT%, model=B/16^) =====
    echo Log: %LOGFILE%   Heartbeat: clip_extract_heartbeat_b16.txt
    python -u extract_clip_features_b16.py --split %SPLIT% >> %LOGFILE% 2>&1
    set EXITCODE=!errorlevel!
    echo Exit code: !EXITCODE!
    if !EXITCODE! EQU 0 (
        findstr /C:"Total time:" %LOGFILE% > nul && (
            echo Clean exit. Stopping retries.
            goto :END
        )
    )
    echo Process appears to have been killed. Retrying in 5 seconds...
    timeout /t 5 /nobreak > nul
)
echo MAX_RETRIES reached. Check %LOGFILE% and clip_extract_failures_b16.log.

:END
echo Final feature count:
if "%SPLIT%"=="test" (
    dir /b "E:\MT24MCS022\New folder (2)\clip-features-b16\test\*.npy" 2>nul | find /c /v ""
) else if "%SPLIT%"=="train" (
    dir /b "E:\MT24MCS022\New folder (2)\clip-features-b16\train\*.npy" 2>nul | find /c /v ""
) else (
    echo Test:
    dir /b "E:\MT24MCS022\New folder (2)\clip-features-b16\test\*.npy"  2>nul | find /c /v ""
    echo Train:
    dir /b "E:\MT24MCS022\New folder (2)\clip-features-b16\train\*.npy" 2>nul | find /c /v ""
)
pause
