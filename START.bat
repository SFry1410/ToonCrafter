@echo off
rem ToonCrafter starten: laedt das Modell und oeffnet die Web-UI im Browser (http://127.0.0.1:7860)
cd /d "%~dp0"

set "PYEXE=C:\Users\sebas\.venvs\tooncrafter\Scripts\python.exe"
if not exist "%PYEXE%" (
    echo Fehler: Python-Umgebung nicht gefunden: %PYEXE%
    pause
    exit /b 1
)

rem weniger VRAM-Fragmentierung (wird ignoriert, falls die Plattform es nicht unterstuetzt)
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo ToonCrafter wird gestartet... (erster Start laedt einmalig ~4 GB Encoder-Gewichte)
"%PYEXE%" -u gradio_app.py 2>&1 | powershell -NoProfile -Command "$input | Tee-Object -FilePath '%~dp0app.log'"

echo.
echo ToonCrafter wurde beendet.
pause
