@echo off
rem Qwen4-35B-A3B on one RX 7900 XTX: pick a backend and start it.
rem
rem This file used to be the whole launcher with a STRATA_BACKEND switch. The two backends now have their own
rem files so each can carry its own notes and its own prompt cache; this one keeps the old invocation working:
rem
rem   start-qwen4-strata.bat [ctx] [port]        HIP (the measurements favour it)
rem   set STRATA_BACKEND=vulkan ^& start-qwen4-strata.bat  -> start-qwen4-vulkan.bat
rem
rem Measured 2026-12-08, same build, 61 tool schemas on the first three cases:
rem   case          Vulkan (prefill/decode/wall)      HIP (prefill/decode/wall)
rem   2K            1434 / 133.7 /  9.84 s           2128 /  97.2 /  8.20 s
rem   16K           1396 / 172.6 / 12.08 s           2722 / 110.0 /  8.04 s
rem   93K           1322 / 169.1 / 65.55 s           2527 / 101.6 / 37.06 s
rem HIP wins the wall clock everywhere; Vulkan decodes faster and needs no ROCm.
setlocal

if "%STRATA_BACKEND%"=="vulkan" (
  endlocal
  call "%~dp0start-qwen4-vulkan.bat" %*
  exit /b %errorlevel%
)
endlocal
call "%~dp0start-qwen4-hip.bat" %*
exit /b %errorlevel%