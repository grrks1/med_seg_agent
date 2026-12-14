@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else (
    set "PY=python"
)

echo 正在启动医学图像病灶分割智能体 Web 界面...
echo 如浏览器未自动弹出，请手动访问终端中显示的 Local URL（默认 http://localhost:8501）
echo.
"%PY%" -m streamlit run app.py
pause
