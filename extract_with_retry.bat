@echo off
REM Auto-retry wrapper for extract_clip_features.py.
REM Re-launches up to 10 times if Python exits non-zero or is silently killed.
REM Each restart picks up where the previous left off (skips already-extracted .npy).
REM
REM Usage:
REM    extract_with_retry.bat test
REM    extract_with_retry.bat train
REM    extract_with_retry.bat both

setlocal enabledelayedexpansion

set SPLIT=%1
if "%SPLIT%"=="" set SPLIT=test

set LOGFILE=clip_extract_%SPLIT%.log
set MAX_RETRIES=10

for /l %%i in (1,1,%MAX_RETRIES%) do (
    echo.
    echo ===== Attempt %%i of %MAX_RETRIES%  ^(split=%SPLIT%^) =====
    echo Log: %LOGFILE%   Heartbeat: clip_extract_heartbeat.txt
    echo.
    python -u extract_clip_features.py --split %SPLIT% >> %LOGFILE% 2>&1
    set EXITCODE=!errorlevel!
    echo Exit code: !EXITCODE!  ^(0 = clean^)

    REM Look for the "Done." marker in the tail of the log — clean completion.
    findstr /C:"Saved " %LOGFILE% > nul && (
        for /f "tokens=*" %%L in ('findstr /C:"Saved " %LOGFILE%') do set LASTDONE=%%L
        echo Last "Saved" line: !LASTDONE!
    )

    REM If exit was clean AND log ends with a Done line, stop.
    if !EXITCODE! EQU 0 (
        findstr /C:"Total time:" %LOGFILE% > nul && (
            echo Clean exit. Stopping retries.
            goto :END
        )
    )
    echo Process appears to have been killed. Will retry in 5 seconds...
    timeout /t 5 /nobreak > nul
)

echo MAX_RETRIES reached. Check %LOGFILE% and clip_extract_failures.log.

:END
echo Final feature count:
if "%SPLIT%"=="test" (
    dir /b "E:\MT24MCS022\New folder (2)\clip-features\test\*.npy" 2>nul | find /c /v ""
) else if "%SPLIT%"=="train" (
    dir /b "E:\MT24MCS022\New folder (2)\clip-features\train\*.npy" 2>nul | find /c /v ""
) else (
    echo Test:
    dir /b "E:\MT24MCS022\New folder (2)\clip-features\test\*.npy"  2>nul | find /c /v ""
    echo Train:
    dir /b "E:\MT24MCS022\New folder (2)\clip-features\train\*.npy" 2>nul | find /c /v ""
)
pause
