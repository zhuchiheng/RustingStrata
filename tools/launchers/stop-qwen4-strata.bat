@echo off
rem Stop the RustingStrata server on the given port without killing it: the server polls logs\stop.flag,
rem answers the requests it already accepted, writes the prompt cache once and exits.
rem taskkill /f is only the fallback, and only after the wait below.
rem
rem Why the wait is 90 s and not 15: on a stop, main.rs writes every parked prompt-cache state
rem (up to 4, `--cache-ram` bounds the set) back from device/host memory into one file, then renames
rem it over the old one. The file was 1.0 GB at 2 states and 2.4 GB at 3, and the cost grows with
rem both the state count and the conversation length. Measured here 2026-12-07: a 2.4 GB stop took
rem 6.5 s, so 15 s held then - but a wider cache or a slower moment (page cache cold, AV scan on the
rem .tmp) runs past 15 s, and then taskkill /f cut the write and left the previous file in place.
rem That is exactly what happened at 21:50 (timed out at 15 s, prompt-cache.bin stayed at its old
rem 1.0 GB version). The server removes the flag itself once it reads it, so a longer wait costs
rem nothing when the stop is quick.
rem Override the wait with STOP_WAIT=<seconds> in the environment.
setlocal
if "%1"=="" (set "PORT=8091") else (set "PORT=%1")
if not defined STOP_WAIT set "STOP_WAIT=90"
set "FLAG=%~dp0logs\stop.flag"

set "PID="
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /r /c:"LISTENING" ^| findstr /c:":%PORT% "') do set "PID=%%P"

if not defined PID (
  echo No server listens on port %PORT%.
  exit /b 0
)

echo Stopping pid %PID% on port %PORT% (graceful, up to %STOP_WAIT% s; it writes the prompt cache first) ...
echo   The pointer keeps listening while the cache is written. Ctrl+C is safe; it only stops waiting.
if not exist "%~dp0logs" mkdir "%~dp0logs"
> "%FLAG%" echo stop
set /a WAITED=0
:wait
ping -n 2 127.0.0.1 >nul
netstat -ano | findstr /c:":%PORT% " | findstr /c:"LISTENING" >nul || goto done
set /a WAITED+=1
if %WAITED% lss %STOP_WAIT% goto wait
echo [warn] still running after %STOP_WAIT% s; the prompt cache may still be writing.
echo [warn] waiting 20 s more before forcing it ...
for /l %%i in (1,1,20) do (
  ping -n 2 127.0.0.1 >nul
  netstat -ano | findstr /c:":%PORT% " | findstr /c:"LISTENING" >nul || goto done
)
echo [error] pid %PID% did not stop. The prompt cache was NOT written.
echo         The previous prompt-cache.bin is still intact, so the next start reuses
echo         whatever prefix it already holds. Raise STOP_WAIT to wait longer.
echo         Force it with:  taskkill /f /pid %PID%
exit /b 1
:done
del "%FLAG%" >nul 2>&1
echo Stopped after %WAITED% s.
endlocal
