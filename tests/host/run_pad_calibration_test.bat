@echo off
rem Builds and runs the pad_calibration host test with clang-cl (no CMake, no Catch2).
setlocal
if not defined DOA4_VSDEVCMD set "DOA4_VSDEVCMD=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat"
call "%DOA4_VSDEVCMD%" -arch=amd64 -host_arch=amd64 >nul 2>&1
if not defined DOA4_LLVM_BIN set "DOA4_LLVM_BIN=C:\Program Files\LLVM\bin"
set "PATH=%DOA4_LLVM_BIN%;%PATH%"
set "OUT=%TEMP%\rex_pad_calibration_test"
if not exist "%OUT%" mkdir "%OUT%"
set "FLAGS=/nologo /std:c++latest /EHsc /O2 -march=x86-64-v2"
clang-cl %FLAGS% -I "%~dp0..\..\include" "%~dp0pad_calibration_host_test.cpp" /Fo"%OUT%\\" /Fe"%OUT%\pad_calibration_host_test.exe"
if errorlevel 1 (
  echo BUILD FAILED
  exit /b 1
)
"%OUT%\pad_calibration_host_test.exe"
exit /b %ERRORLEVEL%
