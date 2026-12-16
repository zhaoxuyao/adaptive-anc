@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
python -X utf8 anc_app.py
if errorlevel 1 (
    echo.
    echo 程序异常退出，请查看上面的错误信息。
    pause
)
