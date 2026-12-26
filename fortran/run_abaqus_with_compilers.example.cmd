@echo off
setlocal

set "VSVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
set "ONEAPI=D:\Intel\oneAPI\setvars.bat"
set "ABAQUS=D:\SIMULIA\Commands\abaqus.bat"

if not exist "%VSVARS%" (
  echo Visual Studio compiler environment was not found: %VSVARS%
  exit /b 1
)

if not exist "%ONEAPI%" (
  echo Intel oneAPI environment was not found: %ONEAPI%
  exit /b 1
)

if not exist "%ABAQUS%" (
  echo Abaqus command was not found: %ABAQUS%
  exit /b 1
)

call "%VSVARS%" >nul
if errorlevel 1 exit /b 1

call "%ONEAPI%" >nul
if errorlevel 1 exit /b 1

call "%ABAQUS%" %*
exit /b %ERRORLEVEL%
