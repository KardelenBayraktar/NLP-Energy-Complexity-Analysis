@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
venv\Scripts\python.exe tee.py deney_log.txt run_experiments.py
if errorlevel 1 (
  echo Deney durdu. deney_log.txt dosyasini gonder. Tekrar calistirirsan kaldigi yerden devam eder.
  pause
  exit /b 1
)
for /d %%D in (results\full_*) do venv\Scripts\python.exe analyze.py %%D
echo BITTI. results klasorunu gonder.
pause
