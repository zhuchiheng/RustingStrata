@echo off
rem Qwen4-35B-A3B (i1 IQ4_XS) on one RX 7900 XTX, RustingStrata, HIP backend (gfx1100).
rem
rem Measured 2026-12-08 on the DSH-shaped workloads (61 tool schemas in the first three), same build:
rem   case              prefill   decode   wall
rem   Vulkan  2K        1434      133.7    9.84 s
rem   HIP     2K        2128       97.2    8.20 s   <- faster overall
rem   Vulkan  16K       1396      172.6   12.08 s
rem   HIP     16K       2722      110.0    8.04 s   <- 33% faster overall
rem   Vulkan  93K       1322      169.1   65.55 s
rem   HIP     93K       2527      101.6   37.06 s   <- 43% faster overall
rem
rem HIP prefills about 1.9x faster and decodes about 0.6x (Vulkan is the faster decoder), but prefill wins the
rem wall clock on every prompt length measured, and by more the longer the prompt. That is why this file is the
rem recommended one; start-qwen4-vulkan.bat is the other side of the A/B.
rem
rem Why the HIP prefills are faster: the QSA gather kernel (`has_qsa_gather`) exists on HIP and on this branch's
rem Vulkan too, but the HIP one also has the int8 WMMA prefill GEMM (#240) and the RDNA3 GEMV row sizing (#271).
rem
rem Usage: start-qwen4-hip.bat [ctx] [port]      (defaults: 409600, 8091)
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
rem MTP depth. Measured 2026-12-09 across three loads, 900-token replies, interleaved, every expert resident:
rem   load      --mtp 1        --mtp 2
rem   prose     89.25 ±6.70    67.70 ±1.11     depth 1 is 31.8% faster
rem   json     100.77 ±1.03    93.61 ±1.93     depth 1 is  7.6% faster
rem   counting 111.26 ±0.72   109.26 ±1.28     depth 1 is  1.8% faster
rem Depth 1 wins everywhere. Depth 2 pays only when BOTH drafts land, and free-form text throws the second one away;
rem the 2026-12-08 note above recorded 93-101 for depth 2 on a workload that was not named, which the counting row
rem reproduces (109-111) - so that note was measuring a predictable load, not what DSH actually sends.
rem Tool calls: 4/4 valid JSON with the array argument at both depths, so this is purely a speed choice.
rem The engine also has an adaptive rule (upstream #311, hit window lowers depth when drafts stop landing) but it is
rem gated on partial_moe, i.e. experts NOT fully resident, and opening that gate here measured worse than fixed 1
rem (prose -0.7%, json -9.1%) - its 12-step window is too slow to react within one reply.
set "MTP=1"
set "MTPMODEL=%STRATA_MODELS%\mtp-Qwen4-35B-A3B-Q4_K.gguf"
set "MMPROJ=%STRATA_MODELS%\mmproj-Qwen4-35B-A3B-BF16.gguf"
if not defined STRATA_LOGS set "STRATA_LOGS=%~dp0..\..\..\logs"
set "PCACHE=%STRATA_LOGS%\prompt-cache.bin"
rem Stop scripts create this file instead of taskkill /f: the server drains, writes the prompt cache, exits.
set "STRATA_STOP_FILE=%~dp0logs\stop.flag"

rem The engine dlopens the runtime itself; HIP_PATH lets it find <root>\bin\amdhip64_6.dll next to its own
rem dependencies (amd_comgr, hsa-runtime64), which is what `ffi::candidates` looks for first on Windows.
if not defined HIP_PATH set "HIP_PATH=C:\Program Files\AMD\ROCm\6.4\"
if exist "%HIP_PATH%bin" set "PATH=%HIP_PATH%bin;%PATH%"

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

echo Serving Qwen4-35B-A3B with RustingStrata (HIP) on 127.0.0.1:%PORT%, ctx %CTX%, kv q4, MTP %MTP% ...
rem `--chunk 4096`: the ENGINE DEFAULT, and the only safe value on serve. A bench sweep said 8192 was best
rem (+4.2% at 64K, +4.7% at 128K), but bench and serve are not the same path: on serve, measured 2026-12-09 on the
rem same binary and the same 113K prompt,
rem   chunk 4096  prefill 2883 tok/s  TTFT  39.2 s
rem   chunk 8192  prefill  269 tok/s  TTFT 420.1 s     <- 10.7x slower
rem so 8192 must not be used here. Left explicit rather than omitted so the next person does not try it again.
set "CHUNK=4096"

rem `STRATA_DIRECT_ROWS=1`: read the PLE table's rows straight from the file, past the memory map.
rem Every page-cache hint in weights.rs is a no-op off Linux (the `madvise` there compiles to an empty function), so on
rem Windows the mapped 15 GB n-gram table still pays the map's readahead - and a token asks for 16 scattered rows, which
rem is the access pattern that readahead is worst for. `DirectRows` already answered this with pread on Linux; 12cf05fed
rem gives it a Windows body through `seek_read`. Measured 2026-12-09, six interleaved rounds, each arm booted fresh:
rem   map         decode 62.87 tok/s  sigma 1.07
rem   seek_read   decode 67.18 tok/s  sigma 1.21      +6.9%
rem The arms do not overlap (62.1-64.6 against 65.3-69.0) and no row fell back to the map. That is the largest measured
rem win of the day; everything else tried (hc_silu folding +0.7%, ten env switches, graph on/off) was inside the noise.
rem The engine defaults it off, as on Linux outside ZFS: on a cold table and a slow drive 16 serial preads could lose to
rem the readahead they replace, and that case was not measured. Delete this line to go back to the map.
set "STRATA_DIRECT_ROWS=1"

  rem `--vram-margin 0`. This backend does not care: measured 2026-12-08 at 0 / 512 / 1024 on a 900-token reply, decode
rem 57.1 / 57.5 / 57.2 and MTP acceptance 463/874 in all three. The Vulkan side is NOT the same -- there 0 costs 18%
rem of the reply because it starves the generation workspace (see start-qwen4-vulkan.bat). Do not copy that file's
rem 1024 here without re-measuring: it would only shrink this side's expert pool for nothing.

start "qwen4-strata-hip" "%ENGINE%" serve ^
  --model "%MODEL%" --mmproj "%MMPROJ%" --gpu --backend hip --ctx %CTX% --kv q4 ^
  --alias qwen4-35b-a3b --addr 127.0.0.1:%PORT% ^
  --mtp %MTP% --mtp-model "%MTPMODEL%" --vram-margin 0 --chunk %CHUNK% --no-webui ^
  --cache-ram 8192 --prompt-cache "%PCACHE%"
echo.
echo   endpoint  http://127.0.0.1:%PORT%/v1
echo   stop      stop-qwen4-strata.bat %PORT%
echo.
echo The first HIP start compiles the gfx1100 kernels with hiprtc (~100 s); later starts reuse them.
echo Loading the weights takes about 15 s once they are in the page cache.
echo For the Vulkan side of the A/B: start-qwen4-vulkan.bat %CTX% %PORT%
endlocal