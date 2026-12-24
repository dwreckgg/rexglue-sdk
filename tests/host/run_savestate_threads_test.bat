@echo off
rem Builds and runs the rex::savestate wait count, thread kinds and counters host test (T9) with clang-cl (no CMake,
rem no Catch2). savestate_threads.cpp is compiled with the log, map, view and announce sources it reaches (the
rem detector's counter and the record seams live in savestate_log.cpp; HostThreadKind in savestate_announce.cpp),
rem the miss on its own line with -mno-vzeroupper, as src/system/CMakeLists.txt compiles it.
rem T15s fix 1 (K3): savestate_switch.cpp (DisableCore, for the cut-against-Disable groups dc, dd, de) and the
rem savestate_observe.cpp it reaches (SetMemObserver, SetThreadObserver).
rem With an argument "only <mode>" the driver runs that one mode.
rem Last line: "savestate_threads: N checks, F failures"; the exit code is non-zero on any failure or missing group.
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=amd64 -host_arch=amd64 >nul 2>&1
set "PATH=C:\Program Files\LLVM\bin;%PATH%"
set "OUT=%TEMP%\rex_savestate_threads_test"
if not exist "%OUT%" mkdir "%OUT%"
rem REX_SAVESTATE_TEST_SEAMS (T14 fix 2): the leave's two test hooks (savestate.h, test_seams); production never sets it.
set "FLAGS=/nologo /std:c++latest /EHsc /O2 -march=x86-64-v3 /DREX_SAVESTATE_STATIC /DREX_PHYSICAL_OFFSET_IN_CODE=0 /DREX_BUILDING_BASE -I "%~dp0..\..\src\base" -I "%~dp0..\..\thirdparty\simde" -I "%~dp0..\..\thirdparty\spdlog\include" /DREX_SAVESTATE_TEST_SEAMS"
clang-cl %FLAGS% /clang:-mno-vzeroupper -I "%~dp0..\..\include" /c "%~dp0..\..\src\base\savestate\savestate_miss.cpp" /Fo"%OUT%\savestate_miss.obj"
if errorlevel 1 (
  echo BUILD FAILED
  exit /b 1
)
clang-cl %FLAGS% -I "%~dp0..\..\include" -I "%~dp0..\..\thirdparty\fmt\include" -I "%~dp0..\..\thirdparty\simde" "%~dp0savestate_threads_host_test.cpp" "%~dp0..\..\src\base\savestate\savestate_threads.cpp" "%~dp0..\..\src\base\savestate\savestate_announce.cpp" "%~dp0..\..\src\base\savestate\savestate_log.cpp" "%~dp0..\..\src\base\savestate\savestate_map.cpp" "%~dp0..\..\src\base\savestate\savestate_view.cpp" "%~dp0..\..\src\base\savestate\savestate_switch.cpp" "%~dp0..\..\src\base\savestate\savestate_observe.cpp" "%~dp0..\..\src\base\memory_win.cpp" "%~dp0savestate_test_log_stub.cpp" "%OUT%\savestate_miss.obj" /Fo"%OUT%\\" /Fe"%OUT%\savestate_threads_host_test.exe"
if errorlevel 1 (
  echo BUILD FAILED
  exit /b 1
)
"%OUT%\savestate_threads_host_test.exe" %1 %2
