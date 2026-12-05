@echo off
rem Builds and runs the command processor drain's host test (T15s, ledger R201) with clang-cl (no CMake, no Catch2):
rem the pure part include/rex/graphics/cp_drain.h with a fake worker loop. Prints "PASSED: N checks, 0 failures" (or
rem FAILED) as its last line; the exit code is non-zero on a failure. Time bound: the test's own watchdog ends it
rem after 30 s with a FAIL line (a drain that never ends). Outside inputs: DOA4_VSDEVCMD, DOA4_LLVM_BIN (defaults
rem below), TEMP.
setlocal
if not defined DOA4_VSDEVCMD set "DOA4_VSDEVCMD=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat"
call "%DOA4_VSDEVCMD%" -arch=amd64 -host_arch=amd64 >nul 2>&1
if not defined DOA4_LLVM_BIN set "DOA4_LLVM_BIN=C:\Program Files\LLVM\bin"
set "PATH=%DOA4_LLVM_BIN%;%PATH%"
set "OUT=%TEMP%\rex_cp_drain_test"
if not exist "%OUT%" mkdir "%OUT%"
set "FLAGS=/nologo /std:c++latest /EHsc /O2 -march=x86-64-v2"
clang-cl %FLAGS% -I "%~dp0..\..\include" "%~dp0cp_drain_host_test.cpp" /Fo"%OUT%\\" /Fe"%OUT%\cp_drain_host_test.exe"
if errorlevel 1 (
  echo BUILD FAILED
  exit /b 1
)
"%OUT%\cp_drain_host_test.exe"
exit /b %ERRORLEVEL%
