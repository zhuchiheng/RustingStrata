@call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
@set "PATH=C:\Users\X\AppData\Local\puccinialin\puccinialin\Cache\rustup\toolchains\stable-x86_64-pc-windows-msvc\bin;%PATH%"
@set "HTTPS_PROXY=http://127.0.0.1:7890"
@set "HTTP_PROXY=http://127.0.0.1:7890"
@cd /d "%~dp0..\.."
@cargo build --release >..\logs\build\bld_rs.log 2>&1
@echo BUILD_EXIT=%errorlevel%
