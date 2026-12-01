@echo off
rem Uruchamia backend\wykryj.cmd z katalogu glownego, np.: wykryj.cmd --app
call "%~dp0backend\wykryj.cmd" %*
exit /b %ERRORLEVEL%
