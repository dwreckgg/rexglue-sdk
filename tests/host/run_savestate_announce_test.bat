@echo off
rem Builds and runs the rex::savestate announce and detector host test (T8) with clang-cl (no CMake, no Catch2).
rem Every source is compiled with REX_SAVESTATE_ANNOUNCE defined, as the DLL's site targets compile them (the
rem helpers in rex/types.h and rex/memory/utils.h announce). The miss is compiled on its own line with
rem -mno-vzeroupper, as src/system/CMakeLists.txt compiles it.
rem With an argument "only <mode>" the driver runs that one mode.
rem Last line: "savestate_announce: N checks, F failures"; the exit code is non-zero on any failure or missing group.
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=amd64 -host_arch=amd64 >nul 2>&1
set "PATH=C:\Program Files\LLVM\bin;%PATH%"
set "OUT=%TEMP%\rex_savestate_announce_test"
if not exist "%OUT%" mkdir "%OUT%"
set "FLAGS=/nologo /std:c++latest /EHsc /O2 -march=x86-64-v3 /DREX_SAVESTATE_STATIC /DREX_PHYSICAL_OFFSET_IN_CODE=0 /DREX_BUILDING_BASE -I "%~dp0..\..\src\base" -I "%~dp0..\..\thirdparty\simde" -I "%~dp0..\..\thirdparty\spdlog\include" /DREX_SAVESTATE_ANNOUNCE"
clang-cl %FLAGS% /clang:-mno-vzeroupper -I "%~dp0..\..\include" /c "%~dp0..\..\src\base\savestate\savestate_miss.cpp" /Fo"%OUT%\savestate_miss.obj"
if errorlevel 1 (
  echo BUILD FAILED
  exit /b 1
)
clang-cl %FLAGS% -I "%~dp0..\..\include" -I "%~dp0..\..\thirdparty\fmt\include" -I "%~dp0..\..\thirdparty\simde" "%~dp0savestate_announce_host_test.cpp" "%~dp0..\..\src\base\savestate\savestate_announce.cpp" "%~dp0..\..\src\base\savestate\savestate_log.cpp" "%~dp0..\..\src\base\savestate\savestate_map.cpp" "%~dp0..\..\src\base\savestate\savestate_view.cpp" "%~dp0..\..\src\base\memory_win.cpp" "%~dp0savestate_test_log_stub.cpp" "%OUT%\savestate_miss.obj" /Fo"%OUT%\\" /Fe"%OUT%\savestate_announce_host_test.exe"
if errorlevel 1 (
  echo BUILD FAILED
  exit /b 1
)
"%OUT%\savestate_announce_host_test.exe" %1 %2
