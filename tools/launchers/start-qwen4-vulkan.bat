@echo off
rem Qwen4-35B-A3B (i1 IQ4_XS) on one RX 7900 XTX, RustingStrata, Vulkan backend.
rem
rem The other side of the A/B with start-qwen4-hip.bat. Measured 2026-12-08, same build and flags:
rem   case              prefill   decode   wall
rem   Vulkan  2K        1434      133.7    9.84 s    (HIP: 2128 / 97.2 / 8.20 s)
rem   Vulkan  16K       1396      172.6   12.08 s    (HIP: 2722 / 110.0 / 8.04 s)
rem   Vulkan  93K       1322      169.1   65.55 s    (HIP: 2527 / 101.6 / 37.06 s)
rem
rem Vulkan decodes 1.3-1.7x faster but prefills about 1.9x slower, so its wall time is behind HIP on every prompt
rem length measured. It is kept because the trade is real on short prompts with long replies (pure decode), and
rem because it needs nothing but the AMD graphics driver: no ROCm, no HIP SDK, no first-start kernel compile.
rem
rem Prefill here uses the QSA gather kernel this branch added for Vulkan (has_qsa_gather on), from 8K on; below
rem that threshold the tile sweep is faster, which is why the 2K case does not show the gather's benefit.
rem `STRATA_QSA_GATHER=0` forces the sweep for an A/B in the same binary.
rem
rem Usage: start-qwen4-vulkan.bat [ctx] [port]      (defaults: 409600, 8091)
setlocal

if "%1"=="" (set "CTX=409600") else (set "CTX=%1")
if "%2"=="" (set "PORT=8091") else (set "PORT=%2")

rem Paths: the engine comes from this checkout, the models from STRATA_MODELS (default: the folder this
rem script was written for). Set STRATA_MODELS before calling this to point at another model tree.
if not defined STRATA_MODELS set "STRATA_MODELS=D:\software\llama_cpp\model\qwen4"
set "ENGINE=%~dp0..\..\target\release\rustingstrata.exe"
set "MODEL=%STRATA_MODELS%\iq4xs\Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf"
rem A standalone MTP drafter instead of the head inside the model file: the Q4_K one accepts noticeably more drafts.
rem Drop the --mtp-model flag below to go back to the in-file head (that is what the earlier measurements used).
rem
rem MTP depth, measured 2026-12-08 on this card with the Q4_K drafter (HIP side; --mtp is not backend-specific):
rem   --mtp 0 73/79    --mtp 2 93/102 (accept 88%/83%)    --mtp 3 and 4: slower, acceptance falls to 67%
rem 2 is what this file uses. Raising it needs a fresh sweep.
set "MTPMODEL=%STRATA_MODELS%\mtp-Qwen4-35B-A3B-Q4_K.gguf"
set "MMPROJ=%STRATA_MODELS%\mmproj-Qwen4-35B-A3B-BF16.gguf"
rem A separate cache file: the parked states carry the backend that made them, and mixing the two in one file
rem would make each backend load states it cannot reuse.
if not defined STRATA_LOGS set "STRATA_LOGS=%~dp0..\..\..\logs"
set "PCACHE=%STRATA_LOGS%\prompt-cache-vulkan.bin"
rem Stop scripts create this file instead of taskkill /f: the server drains, writes the prompt cache, exits.
set "STRATA_STOP_FILE=%~dp0logs\stop.flag"

if not exist "%ENGINE%" (echo [error] rustingstrata not found: %ENGINE% & exit /b 1)
if not exist "%MODEL%"  (echo [error] model not found: %MODEL% & exit /b 1)
if not exist "%MTPMODEL%" (echo [error] MTP drafter not found: %MTPMODEL% & exit /b 1)
if not exist "%MMPROJ%" (echo [error] mmproj not found: %MMPROJ% & exit /b 1)

netstat -ano | findstr /r /c:"LISTENING" | findstr /c:":%PORT% " >nul 2>&1
if not errorlevel 1 (
  echo [error] something already listens on port %PORT%.
  echo         Run stop-qwen4-strata.bat %PORT% first, or pass another port.
  exit /b 1
)

echo Serving Qwen4-35B-A3B with RustingStrata (Vulkan) on 127.0.0.1:%PORT%, ctx %CTX%, kv q4, MTP 2 ...
rem `--vram-margin 1024`, not 0. Measured 2026-12-08 on this card, Qwen4-35B-A3B IQ4_XS, a 900-token reply asked of
rem a 2K prompt (3 interleaved pairs, every count identical within an arm):
rem   margin 0     decode 71.2-71.6   MTP accepted 443/912 (48.6%)   reply 12.6-12.8 s
rem   margin 1024  decode 85.4-86.7   MTP accepted 343/505 (67.9%)   reply 10.4-10.7 s
rem   margin 2048  decode 86.7        MTP accepted 349/505 (69.1%)   reply 10.5 s
rem   margin 3072  decode 81.1        MTP accepted 352/519 (67.8%)   reply 11.2 s
rem The curve is a step, not a line: 0 starves the workspace a generation needs, so the speculative verify window is
rem cut down part way (acceptance 68% -> 49%, ~396 more drafts for the same 900 tokens) and the reply takes 18%
rem longer. 1024 and 2048 tie inside the noise; past that the margin eats into the expert pool and decode falls back.
rem 1024 keeps the most room for the 409600-token KV cache. This is PolyStrata's "Gen Reserve" seen from the other
rem side: the loss never shows up as expert evictions (0 at every margin), it shows up as acceptance.
rem The HIP side measures identical at every margin (57.1/57.5/57.2, acceptance 463/874 throughout), so that file
rem keeps 0.
set "VRAM_MARGIN=1024"

rem `--chunk 4096`: the engine default. The bench sweep preferred 2048 here, but bench and serve differ
rem (see start-qwen4-hip.bat for the HIP measurement of that gap), so serve keeps the default until it is measured. Measured 2026-12-08 with bench --mtp 0 --kv q4 --ctx 409600,
rem one rep a point:
rem   pp 64K   chunk 2048 -> 1444   chunk 4096 -> 1431   chunk 8192 -> 1409   chunk 16384 -> 1384
rem   pp 128K  chunk 2048 -> 1337   chunk 4096 -> 1332   chunk 8192 -> 1328   chunk 16384 -> 1314
rem The smallest chunk wins here, the opposite of HIP (which takes 8192, +4.2%). The gain is small, +0.4 to +0.9%,
rem and inside the run-to-run spread at these depths -- but it is the direction every point agrees on, so it costs
rem nothing to take. Do not copy HIP's 8192 here.
set "CHUNK=4096"

start "qwen4-strata-vulkan" "%ENGINE%" serve ^
  --model "%MODEL%" --mmproj "%MMPROJ%" --gpu --backend vulkan --ctx %CTX% --kv q4 ^
  --alias qwen4-35b-a3b --addr 127.0.0.1:%PORT% ^
  --mtp 2 --mtp-model "%MTPMODEL%" --vram-margin %VRAM_MARGIN% --chunk %CHUNK% --no-webui ^
  --cache-ram 8192 --prompt-cache "%PCACHE%"
echo.
echo   endpoint  http://127.0.0.1:%PORT%/v1
echo   stop      stop-qwen4-strata.bat %PORT%
echo.
echo Loading the weights takes about 15 s once they are in the page cache. No ROCm needed on this backend.
echo For the backend the measurements favour: start-qwen4-hip.bat %CTX% %PORT%
endlocal