@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set HF_ENDPOINT=https://hf-mirror.com

if not exist ".venv\Scripts\python.exe" (
    echo [首次运行] 正在创建虚拟环境...
    "C:\Users\Administrator\AppData\Local\Programs\Python\Python311\python.exe" -m venv .venv
    if errorlevel 1 (
        echo 创建虚拟环境失败，请确认 Python 3.11 已安装。
        pause
        exit /b 1
    )
    echo [首次运行] 正在安装依赖，请稍候...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
    if errorlevel 1 (
        echo 依赖安装失败。
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -m app.main
if errorlevel 1 pause
