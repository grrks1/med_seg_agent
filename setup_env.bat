@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ================================================
echo   医学图像病灶分割智能体 - 环境一键安装脚本
echo ================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python 3.10 ~ 3.13 并勾选 "Add Python to PATH"。
    pause
    exit /b 1
)

if not exist ".venv" (
    echo [1/3] 正在创建独立虚拟环境 .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [错误] 虚拟环境创建失败。
        pause
        exit /b 1
    )
)

echo [2/3] 正在通过阿里云国内镜像安装依赖包（首次安装需几分钟）...
.venv\Scripts\python.exe -m pip install --upgrade pip -i https://mirrors.aliyun.com/pypi/simple/
.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/ --default-timeout=300
if errorlevel 1 (
    echo [错误] 依赖安装过程中出现异常，请检查网络连接后重试。
    pause
    exit /b 1
)

echo.
echo [3/3] 安装完成！请直接双击 start_app.bat 启动 Web 系统。
pause
