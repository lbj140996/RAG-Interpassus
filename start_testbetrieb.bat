@echo off
REM Startet das RAG-Frontend fuer Testnutzer im lokalen Netzwerk.
REM Doppelklick genuegt. Beenden: dieses Fenster schliessen oder Strg+C.
cd /d "%~dp0"

if "%GEMINI_API_KEY%"=="" (
    echo FEHLER: Umgebungsvariable GEMINI_API_KEY ist nicht gesetzt.
    pause
    exit /b 1
)

echo.
echo  RAG Rahmenvertrag Ergotherapie - Testbetrieb
echo  ============================================
echo  Testnutzer im selben Netzwerk oeffnen im Browser:
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "(Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike '127.*' -and $_.PrefixOrigin -ne 'WellKnown' }).IPAddress"`) do echo     http://%%i:8501
echo.
echo  Der erste Aufruf dauert etwas (Modelle werden geladen).
echo  Zum Beenden dieses Fenster schliessen.
echo.

".venv\Scripts\python.exe" -m streamlit run app.py
pause
