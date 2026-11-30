@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 >nul 2>&1
nvcc -std=c++20 -arch=sm_89 -lineinfo -I include -I src -I third_party -c src/ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_kernels.cu -o %TEMP%\gdn_test.obj -Xcompiler /Zc:preprocessor -Xcompiler /utf-8 2>&1
echo gdn-exit=%ERRORLEVEL%
