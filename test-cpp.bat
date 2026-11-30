@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 >nul 2>&1
cl /std:c++20 /utf-8 /Zc:preprocessor /EHsc /DNOMINMAX /DWIN32_LEAN_AND_MEAN /I include /I src /I third_party /I third_party/utf8proc /c src/artifact/reader.cpp /Fo%TEMP%\reader_test.obj 2>&1
echo reader-exit=%ERRORLEVEL%
cl /std:c++20 /utf-8 /Zc:preprocessor /EHsc /DNOMINMAX /I include /I src /I third_party /c src/ops/linear/hif4/hif4_format.cpp /Fo%TEMP%\hif4fmt_test.obj 2>&1
echo hif4fmt-exit=%ERRORLEVEL%
cl /std:c++20 /utf-8 /Zc:preprocessor /EHsc /DNOMINMAX /I include /I src /I third_party /I third_party/cpp-httplib /c src/serve/http_server.cpp /Fo%TEMP%\httpsrv_test.obj 2>&1
echo httpsrv-exit=%ERRORLEVEL%
