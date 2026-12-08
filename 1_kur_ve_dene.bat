@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
if exist venv\Scripts\python.exe goto kur
rem Uygun bir Python (3.11, 3.12 veya 3.13) ara
set "PY="
for %%C in ("py -3.12" "py -3.13" "py -3.11" "python") do call :dene %%C
if not defined PY if exist "%USERPROFILE%\anaconda3\python.exe" set PY="%USERPROFILE%\anaconda3\python.exe"
if not defined PY (
  echo Uygun Python bulunamadi. 3.11, 3.12 veya 3.13 gerekli.
  py -0p
  pause
  exit /b 1
)
echo Kullanilan Python: %PY%
%PY% -m venv venv
if errorlevel 1 goto hata
:kur
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 goto hata
venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto hata
venv\Scripts\python.exe tee.py deneme_log.txt run_experiments.py --quick
if errorlevel 1 goto hata
echo.
echo DENEME BASARILI. deneme_log.txt dosyasini sohbete gonder.
pause
exit /b 0
:hata
echo.
echo HATA OLUSTU. Bu pencerenin ekran goruntusunu veya deneme_log.txt dosyasini gonder.
pause
exit /b 1

:dene
if defined PY exit /b 0
set "ADAY=%~1"
%ADAY% -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>&1
if not errorlevel 1 set "PY=%ADAY%"
exit /b 0
