@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 >nul 2>&1
cd /d D:\H3\ninfer-4090\build-win
D:\vcpkg-ninfer\downloads\tools\ninja-1.13.2-windows\ninja.exe -j 8 %*
