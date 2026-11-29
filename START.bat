@echo off
rem ToonCrafter starten: laedt das Modell und oeffnet die Web-UI unter http://127.0.0.1:7860
cd /d "%~dp0"

set "PYEXE=C:\Users\sebas\.venvs\tooncrafter\Scripts\python.exe"
if not exist "%PYEXE%" (
    echo Fehler: Python-Umgebung nicht gefunden: %PYEXE%
    pause
    exit /b 1
)

rem Laeuft schon eine Instanz auf Port 7860? Dann nicht zweimal starten (sonst ist das Log gesperrt und der Port belegt).
netstat -ano | findstr /R /C:"127\.0\.0\.1:7860 *0\.0\.0\.0:0 " >nul
if not errorlevel 1 (
    echo ToonCrafter laeuft bereits auf http://127.0.0.1:7860
    echo Beende zuerst das andere Fenster mit Strg+C und starte dann erneut.
    pause
    exit /b 1
)

rem Log mit Zeitstempel, damit sich einzelne Starts nicht gegenseitig sperren
if not exist "%~dp0logs" mkdir "%~dp0logs"
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmmss"') do set "TS=%%i"
set "LOG=%~dp0logs\app-%TS%.log"

rem Triton gibt es unter Windows nicht; xformers ueberspringt dann den Import-Versuch
set XFORMERS_FORCE_DISABLE_TRITON=1

echo ToonCrafter wird gestartet... (erster Start laedt einmalig ~4 GB Encoder-Gewichte)
echo Log: %LOG%
"%PYEXE%" -u gradio_app.py 2>&1 | powershell -NoProfile -Command "$input | Tee-Object -FilePath '%LOG%'"

echo.
echo ToonCrafter wurde beendet.
pause
