@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 >nul 2>&1
nvcc -std=c++20 -arch=sm_89 -lineinfo -I include -I src -I third_party -c src/ops/softmax_attention/dense/causal_cache/prompt_k8v4.cu -o %TEMP%\pk8v4_test.obj -Xcompiler /Zc:preprocessor -Xcompiler /utf-8 2>&1
echo pk8v4-exit=%ERRORLEVEL%
