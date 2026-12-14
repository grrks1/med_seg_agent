@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else (
    set "PY=python"
)

echo 正在运行 20 条智能体工作流自动化测试...
"%PY%" tests/eval_agent_workflow.py
echo.
pause
