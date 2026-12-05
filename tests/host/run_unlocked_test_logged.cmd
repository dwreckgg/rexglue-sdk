@echo off
rem Runs run_unlocked_test.bat (by absolute path) with all output to the log named by the first argument, then
rem appends "exit N" on its own line (N = the .bat's exit code; a crash shows as a negative NTSTATUS) and exits
rem with N. Run from PowerShell: cmd /d /c <this file's absolute path> <absolute log path>
rem
rem The log path is refused (exit 2, one "refused:" line naming the reason) before anything is deleted: when a
rem second argument is present (cmd cuts an unquoted argument at a space , ; or =, so the log would land at the
rem cut-short path); when the path holds any of * ? , ; = (a quoted argument keeps them, and a wildcard would let
rem the delete below remove other files); or when it names an existing folder (the delete would empty it).
rem
rem A redirect that fails (the log held by another process, or its folder missing) skips the call and leaves
rem ERRORLEVEL as it was. So: the old log is deleted first and the run refused (exit 9) if it is still there;
rem ERRORLEVEL is primed non-zero before the call; and the line the .bat echoes before it compiles
rem ("compile: clang-cl ...", found by findstr as a line starting "compile:") must be in the log, else N = 9.
rem On exit 9 the exit code, not the log, is the verdict: a refused held log keeps the previous run's `exit 0`
rem as its last line.
rem After a failed compile the log can be held by another process for up to about a second ("being used by
rem another process"), so the reads and the append are confirmed with findstr and retried: the read retries
rem twice (about 1 s, then 2 s: ping -n 2, -n 3); the append retries three times (about 1, 2 and 4 s: ping -n 2,
rem -n 3, -n 5). A missing exit line still means the run's end was not recorded.
setlocal
if "%~1"=="" (
  echo usage: run_unlocked_test_logged.cmd ^<log path^>
  exit /b 2
)
if not "%~2"=="" (
  echo refused: more than one argument
  exit /b 2
)
echo(%~1| findstr /r /c:"[*?,;=]" >nul 2>&1 && (
  echo refused: the log path holds one of * ? , ; =: "%~1"
  exit /b 2
)
if exist "%~1\" (
  echo refused: the log path names an existing folder: %~1
  exit /b 2
)
if exist "%~1" del /f /q "%~1" >nul 2>&1
if exist "%~1" (
  echo refused: the old log could not be deleted, it may be held by another process: %~1
  exit /b 9
)
cmd /d /c exit 9
call "%~dp0run_unlocked_test.bat" > "%~1" 2>&1
set "RC=%ERRORLEVEL%"
findstr /b /c:"compile:" "%~1" >nul 2>&1 || (ping -n 2 127.0.0.1 >nul & findstr /b /c:"compile:" "%~1" >nul 2>&1) || (ping -n 3 127.0.0.1 >nul & findstr /b /c:"compile:" "%~1" >nul 2>&1) || set "RC=9"
>> "%~1" echo exit %RC%
findstr /x /c:"exit %RC%" "%~1" >nul 2>&1 || (ping -n 2 127.0.0.1 >nul & >> "%~1" echo exit %RC%)
findstr /x /c:"exit %RC%" "%~1" >nul 2>&1 || (ping -n 3 127.0.0.1 >nul & >> "%~1" echo exit %RC%)
findstr /x /c:"exit %RC%" "%~1" >nul 2>&1 || (ping -n 5 127.0.0.1 >nul & >> "%~1" echo exit %RC%)
if %RC% neq 0 exit /b %RC%
exit /b 0
