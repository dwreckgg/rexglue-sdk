@echo off
rem Builds and runs the rex::savestate save view host test (T7) with clang-cl (no CMake, no Catch2).
rem It also compiles savestate_view.cpp once more, object only, with REX_SAVESTATE_PROTECT_FALLBACK on: the
rem fallback must compile; nothing calls it.
rem Last line: "savestate_view: N checks, F failures"; the exit code is non-zero on any failure or missing group.
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=amd64 -host_arch=amd64 >nul 2>&1
set "PATH=C:\Program Files\LLVM\bin;%PATH%"
set "OUT=%TEMP%\rex_savestate_view_test"
if not exist "%OUT%" mkdir "%OUT%"
set "FLAGS=/nologo /std:c++latest /EHsc /O2 -march=x86-64-v3 /DREX_SAVESTATE_STATIC /DREX_PHYSICAL_OFFSET_IN_CODE=0 /DREX_BUILDING_BASE -I "%~dp0..\..\src\base" -I "%~dp0..\..\thirdparty\simde" -I "%~dp0..\..\thirdparty\spdlog\include""
clang-cl %FLAGS% /DREX_SAVESTATE_PROTECT_FALLBACK -I "%~dp0..\..\include" /c "%~dp0..\..\src\base\savestate\savestate_view.cpp" /Fo"%OUT%\savestate_view_fallback.obj"
if errorlevel 1 (
  echo FALLBACK BUILD FAILED
  exit /b 1
)
echo fallback: savestate_view.cpp compiled with REX_SAVESTATE_PROTECT_FALLBACK, not run
clang-cl %FLAGS% -I "%~dp0..\..\include" "%~dp0savestate_view_host_test.cpp" "%~dp0..\..\src\base\savestate\savestate_map.cpp" "%~dp0..\..\src\base\savestate\savestate_view.cpp" "%~dp0..\..\src\base\memory_win.cpp" "%~dp0savestate_test_log_stub.cpp" /Fo"%OUT%\\" /Fe"%OUT%\savestate_view_host_test.exe"
if errorlevel 1 (
  echo BUILD FAILED
  exit /b 1
)
"%OUT%\savestate_view_host_test.exe"
