@echo off
rem Builds and runs the unlocked frame rate units' host test with clang-cl (no CMake, no Catch2).
rem Flags: C++20 (the units need no more; the product is C++23), and the product's -march=x86-64-v2
rem -ffp-contract=off (spelled /clang:-ffp-contract=off here: clang-cl ignores the bare form with a warning; the
rem game builds with clang++), so a bit-pattern check sees the same rounding as the game build.
rem Output folder: %UNLOCKED_TEST_OUT% when set, else %TEMP%\rex_unlocked_test.
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=amd64 -host_arch=amd64 >nul 2>&1
set "PATH=C:\Program Files\LLVM\bin;%PATH%"
if defined UNLOCKED_TEST_OUT (set "OUT=%UNLOCKED_TEST_OUT%") else (set "OUT=%TEMP%\rex_unlocked_test")
if not exist "%OUT%" mkdir "%OUT%"
echo compile: clang-cl /nologo /std:c++20 /EHsc /O2 -march=x86-64-v2 /clang:-ffp-contract=off -I "%~dp0..\..\include" "%~dp0unlocked_host_test.cpp" /Fo"%OUT%\\" /Fe"%OUT%\unlocked_host_test.exe"
clang-cl /nologo /std:c++20 /EHsc /O2 -march=x86-64-v2 /clang:-ffp-contract=off -I "%~dp0..\..\include" "%~dp0unlocked_host_test.cpp" /Fo"%OUT%\\" /Fe"%OUT%\unlocked_host_test.exe"
set "CC=%ERRORLEVEL%"
rem Exit codes are tested with `neq 0` so a negative NTSTATUS reads as failure.
if %CC% neq 0 echo BUILD FAILED
if %CC% neq 0 exit /b 1
"%OUT%\unlocked_host_test.exe"
set "RC=%ERRORLEVEL%"
if %RC% neq 0 echo TEST EXE EXIT %RC%
exit /b %RC%
