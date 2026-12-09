@echo off
rem Builds and runs the upload segment host test with clang-cl (no CMake, no Catch2).
rem   %1 = source root holding include\, src\ and tests\host\ (default: this checkout)
rem   %2 = output folder (default: %TEMP%\rex_upload_segment_test)
rem Exit code: the test's (1 when any check failed), or 1 with BUILD FAILED on a compile error.
setlocal
set "ROOT=%~1"
if "%ROOT%"=="" set "ROOT=%~dp0..\.."
set "OUT=%~2"
if "%OUT%"=="" set "OUT=%TEMP%\rex_upload_segment_test"
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=amd64 -host_arch=amd64 >nul 2>&1
set "PATH=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Tools\Llvm\x64\bin;C:\Program Files\LLVM\bin;%PATH%"
if not exist "%OUT%" mkdir "%OUT%"
if exist "%OUT%\upload_segment_host_test.exe" del "%OUT%\upload_segment_host_test.exe"
clang-cl /nologo /clang:-std=c++23 /EHsc /O2 /W4 -I "%ROOT%\include" -I "%ROOT%\src" "%ROOT%\tests\host\upload_segment_host_test.cpp" /Fo"%OUT%\\" /Fe"%OUT%\upload_segment_host_test.exe"
if errorlevel 1 (
  echo BUILD FAILED
  exit /b 1
)
"%OUT%\upload_segment_host_test.exe"
exit /b %ERRORLEVEL%
