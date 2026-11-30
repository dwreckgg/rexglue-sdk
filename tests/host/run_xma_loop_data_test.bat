@echo off
rem Builds and runs the XMA loop-data host test with clang-cl (no CMake, no Catch2), at the product's -march.
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=amd64 -host_arch=amd64 >nul 2>&1
set "PATH=C:\Program Files\LLVM\bin;%PATH%"
set "SDK=%~dp0..\.."
set "OUT=%TEMP%\rex_xma_loop_data_test"
if not exist "%OUT%" mkdir "%OUT%"
if exist "%OUT%\xma_loop_data_host_test.exe" del "%OUT%\xma_loop_data_host_test.exe"
clang-cl /nologo /std:c++latest /EHsc /O2 -march=x86-64-v2 -I "%SDK%\include" -I "%SDK%\thirdparty\fmt\include" -I "%SDK%\thirdparty\spdlog\include" -I "%SDK%\thirdparty\simde" "%~dp0xma_loop_data_host_test.cpp" /Fo"%OUT%\\" /Fe"%OUT%\xma_loop_data_host_test.exe"
if errorlevel 1 (
  echo BUILD FAILED
  exit /b 1
)
"%OUT%\xma_loop_data_host_test.exe"
